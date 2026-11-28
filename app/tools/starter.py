#!/usr/bin/env python3
"""AI Trainer: the small window that is the front door to this folder.

    Windows:  AI Trainer.cmd
    Linux:    bash start.sh

The first time it sets the folder up: after one click it runs the folder's own setup
(SETUP.cmd or setup.sh) out of sight and shows how far it is. After that it is the home
screen: whether this PC is set up, whether TICK runs, which version this is, and one button
each for starting TICK, opening the control panel, updating, linking the PC to the website
and checking the PC. "What's new" on the version's line opens the update log (CHANGES.md:
what each version brought), and after an update the line at the bottom points to it once.

It runs on plain Python (no packages), because it is open before any package is installed.
What it decides (which screen to show, which command a button runs, how far the setup is,
where TICK is) is in plain functions and classes above the line "The window"; the window is
a thin layer over them and is the only part that needs a screen.

TICK is another author's program. The starter looks whether it runs, starts it when it
knows where it is, and opens its page. It never downloads it. The same goes for Openplanet,
which only the optional game plugins need: the starter looks whether it is installed and
opens its page, and copies the two plugins into Openplanet's Plugins folder when the person
asks for that (the only place outside this folder it writes to).

No command here goes through a shell with text from outside: every program is started from
a list of arguments. The two start files that are batch files are named by fixed words and
found through the working folder, so the folder's own path never becomes command text.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import functools
import importlib.util
import json
import math
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import traceback
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPException
from pathlib import Path, PurePosixPath, PureWindowsPath
from tkinter import filedialog, messagebox
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
APP_TITLE = "AI Trainer"
APP_ID = "TrackmaniaAI.Starter"  # its own taskbar button, with the trainer's icon

# The same two values as in tools/pc_setup.py (a test keeps them equal).
TICK_ADDRESS = "http://127.0.0.1:46323"
TICK_PAGE = "https://tmtas.exchange/tas-tools"
TICK_PORT = urllib.parse.urlsplit(TICK_ADDRESS).port or 46323
TICK_TIMEOUT_S = 1.5  # how long one look at TICK may take
TICK_EVERY_S = 3.0  # the pause between two looks
TICK_FIND_EVERY_S = 60.0  # how often a running TICK's program file is looked for
TICK_START_GRACE_S = 30.0  # after a start, how long a second click is answered with "wait"

# How a started program is shown.
HIDDEN = "hidden"  # no window; the starter reads what it prints
CONSOLE = "console"  # in a console window of its own (it talks to the person)
APART = "apart"  # on its own, with its own window if it has one; it outlives the starter

# Windows' process creation flags, by number so that this file also loads on Linux.
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_CONSOLE = 0x00000010
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,19}")
_AVAILABLE = re.compile(r"^Version (\S+) is available", re.MULTILINE)
_NOTES = re.compile(r"What is new:[ \t]*(.+)")
NOTES_LIMIT = 400  # characters of an offered version's "what is new" that are kept
LINE_LIMIT = 500  # characters of one printed line that are kept
LINES_KEPT = 4000


# --------------------------------------------------------------------------------------
# The folder, and the command behind each button
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Launch:
    """One program to start: its arguments, its working folder, and how it is shown."""

    argv: tuple[str, ...]
    cwd: str
    show: str = HIDDEN
    env: tuple[tuple[str, str], ...] = ()  # environment variables added for this program


@dataclass(frozen=True)
class Folder:
    """The trainer's folder on one kind of system, and the commands its buttons run.

    ``windows`` says which system's file names and commands to build, so the Linux ones
    can be checked on Windows and the other way round.
    """

    root: str
    windows: bool = WINDOWS
    system_root: str = ""  # Windows' own folder; "" asks the environment

    def path(self, *parts: str) -> str:
        """A file in the folder, written the way this system writes paths."""

        pure = PureWindowsPath if self.windows else PurePosixPath
        return str(pure(self.root, *parts))

    def system(self, *parts: str) -> str:
        """One of Windows' own programs, by its full path (never looked up by name)."""

        base = self.system_root or os.environ.get("SYSTEMROOT") or r"C:\Windows"
        return str(PureWindowsPath(base, "System32", *parts))

    def python(self, *, window: bool = False) -> str:
        """The Python of the folder's environment; ``window`` asks for the one without a
        console (Windows only: on Linux there is one Python for both)."""

        if self.windows:
            return self.path(".venv", "Scripts", "pythonw.exe" if window else "python.exe")
        return self.path(".venv", "bin", "python")

    def setup_file(self) -> str:
        return self.path("SETUP.cmd" if self.windows else "setup.sh")

    def setup(self) -> Launch:
        """The folder's real setup, out of sight. On Windows the batch file is named by
        fixed words and found through the working folder; with no keyboard attached its
        closing "press a key" passes at once."""

        if self.windows:
            return Launch((self.system("cmd.exe"), "/d", "/c", r".\SETUP.cmd"), self.root)
        return Launch(("bash", "setup.sh"), self.root)

    def check(self) -> Launch:
        """What CHECK_PC.cmd / check_pc.sh run: the setup's look-only mode."""

        return Launch((self.python(), self.path("tools", "pc_setup.py"), "--check"), self.root)

    def control_panel(self) -> Launch:
        """What FOREVER_CONTROL_PANEL.cmd / control_panel.sh start."""

        script = self.path("tools", "forever_control_panel.py")
        return Launch((self.python(window=True), script), self.root, APART)

    def panel_link(self, terminal: Sequence[str] = ()) -> Launch | None:
        """PANEL_LINK.cmd / panel_link.sh in a console window of its own. On Linux
        ``terminal`` is the terminal program and its "run this" option (see
        ``find_terminal``); without one there is nothing to start."""

        if self.windows:
            command = (self.system("cmd.exe"), "/d", "/c", r".\PANEL_LINK.cmd")
            return Launch(command, self.root, CONSOLE)
        if not terminal:
            return None
        # Fixed words: the window stays until a key is pressed, so an error can be read.
        script = 'bash panel_link.sh; echo; read -r -n 1 -s -p "Press a key to close."'
        return Launch((*terminal, "bash", "-c", script), self.root, APART)

    def update_check(self) -> Launch:
        return Launch((self.python(), self.path("tools", "update.py"), "check"), self.root)

    def update_apply(self) -> Launch:
        script = self.path("tools", "update.py")
        return Launch((self.python(), script, "apply", "--yes"), self.root)

    def tick(self, program: str) -> Launch:
        """TICK's own program, started the way a double-click starts it."""

        pure = PureWindowsPath if self.windows else PurePosixPath
        return Launch((program,), str(pure(program).parent), CONSOLE if self.windows else APART)

    def shortcut(self) -> Launch:
        """Windows: the PowerShell command that puts the shortcut on the Desktop. Its text
        is fixed; the folder's path travels in an environment variable, never as text of
        the command (PowerShell would read anything after -Command as more script)."""

        powershell = self.system("WindowsPowerShell", "v1.0", "powershell.exe")
        command = (powershell, "-NoProfile", "-NonInteractive", "-Command", SHORTCUT_SCRIPT)
        return Launch(command, self.root, HIDDEN, ((SHORTCUT_FOLDER_VARIABLE, self.root),))


def is_set_up(folder: Folder) -> bool:
    """Whether the setup has been through: the folder has its Python environment and the
    record the setup writes last (this-pc.json)."""

    return Path(folder.python()).is_file() and Path(folder.path("this-pc.json")).is_file()


def read_json(path: str | Path) -> dict[str, Any]:
    """A JSON file's record; {} when the file is missing, broken or not a record."""

    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def version_of(folder: Folder) -> str:
    """The version written in version.json; "" when there is none that can be shown."""

    version = read_json(folder.path("version.json")).get("version")
    return version if isinstance(version, str) and _VERSION.fullmatch(version) else ""


def pc_words(record: dict[str, Any]) -> str:
    """What this-pc.json says about the PC, in a few plain words."""

    learner = record.get("gpu_learner")
    where = "the processor" if learner == "none" else "the graphics card"
    words = f"Trains on {where}" if learner in ("here", "wsl", "none") else ""
    cars = record.get("cars")
    if isinstance(cars, int) and not isinstance(cars, bool) and 0 < cars < 100:
        words += (", " if words else "") + f"{cars} cars at once"
    return words


def update_look_wanted(folder: Folder) -> bool:
    """Whether the website may be asked for a newer version: not when the person switched
    that off on the control panel's Settings tab."""

    panel = read_json(folder.path("runs", "forever", "control-panel.json"))
    settings = panel.get("settings")
    return not (isinstance(settings, dict) and settings.get("check_updates") is False)


def find_terminal(which: Callable[[str], str | None] = shutil.which) -> tuple[str, ...]:
    """Linux: a terminal program and its "run this" option; () when none is installed."""

    for name, option in (
        ("x-terminal-emulator", "-e"),
        ("gnome-terminal", "--"),
        ("konsole", "-e"),
        ("xfce4-terminal", "-x"),
        ("xterm", "-e"),
    ):
        found = which(name)
        if found:
            return (found, option)
    return ()


# --------------------------------------------------------------------------------------
# Starting programs and reading what they print
# --------------------------------------------------------------------------------------


def spawn(
    launch: Launch, *, windows: bool = WINDOWS, popen: Callable[..., Any] = subprocess.Popen
) -> Any:
    """Start a program from its list of arguments. Never through a shell."""

    options: dict[str, Any] = {"cwd": launch.cwd, "shell": False}
    env = {**os.environ, **dict(launch.env)} if launch.env else None
    if launch.show == HIDDEN:
        # Python programs are asked to print line by line, in UTF-8.
        env = {**(env or os.environ), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        options.update(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if windows:
            options["creationflags"] = CREATE_NO_WINDOW
        else:
            options["start_new_session"] = True  # a group of its own, to end it whole
    elif launch.show == CONSOLE and windows:
        # No handles are passed on, so the program gets its new console's own.
        options["creationflags"] = CREATE_NEW_CONSOLE
    else:
        options.update(
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        if windows:
            options["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        else:
            options["start_new_session"] = True
    if env is not None:
        options["env"] = env
    return popen(list(launch.argv), **options)


def end_process_tree(process: Any, *, windows: bool = WINDOWS) -> None:
    """End a program and everything it started (a setup is a chain of programs)."""

    if process.poll() is not None:
        return
    if windows:
        taskkill = Folder("", windows=True).system("taskkill.exe")
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [taskkill, "/PID", str(int(process.pid)), "/T", "/F"],
                capture_output=True, timeout=20, creationflags=CREATE_NO_WINDOW, check=False,
            )  # fmt: skip
        with contextlib.suppress(OSError):
            process.kill()
        return
    kill_group: Callable[[int, int], None] = getattr(os, "killpg")  # noqa: B009 - POSIX only
    try:
        kill_group(process.pid, signal.SIGTERM)
    except OSError:
        with contextlib.suppress(OSError):
            process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            kill_group(process.pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def clean_line(raw: bytes) -> str:
    """One printed line as text: no line end, no colour codes, and of a line that was
    rewritten in place (a progress line) only its last state."""

    text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
    if "\r" in text:
        text = text.rsplit("\r", 1)[-1]
    return _ANSI.sub("", text).replace("\x00", "")[:LINE_LIMIT]


class Job:
    """A hidden program whose printed lines are collected while it runs.

    ``start`` returns at once: a thread starts the program and reads its lines. The window
    asks now and then for the new lines (``take_new``) and whether it has ended (``ended``,
    ``exit_code``). ``on_line`` is called in that thread for every line.
    """

    def __init__(
        self,
        launch: Launch,
        *,
        on_line: Callable[[str], None] | None = None,
        windows: bool = WINDOWS,
    ) -> None:
        self.launch = launch
        self.exit_code: int | None = None  # stays None when the program could not start
        self.ended = False
        self.stopped = False  # ``stop`` was asked for
        self._on_line = on_line
        self._windows = windows
        self._lock = threading.Lock()
        self._lines: list[str] = []
        self._taken = 0
        self._process: Any = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="starter-job")

    def start(self) -> None:
        self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the end; whether it has ended."""

        self._thread.join(timeout)
        return self.ended

    def take_new(self) -> list[str]:
        """The lines printed since the last call."""

        with self._lock:
            fresh = self._lines[self._taken :]
            self._taken = len(self._lines)
        return fresh

    def stop(self) -> None:
        """End the program and everything it started."""

        with self._lock:
            self.stopped = True
            process = self._process
        if process is not None:
            end_process_tree(process, windows=self._windows)

    def _keep(self, line: str) -> None:
        with self._lock:
            self._lines.append(line)
        if self._on_line is not None:
            self._on_line(line)

    def _run(self) -> None:
        try:
            try:
                process = spawn(self.launch, windows=self._windows)
            except (OSError, ValueError) as exc:
                self._keep(f"It could not be started: {exc}")
                return
            with self._lock:
                self._process = process
                stop_now = self.stopped
            if stop_now:  # ``stop`` came before the program was there
                end_process_tree(process, windows=self._windows)
            for raw in process.stdout:
                self._keep(clean_line(raw))
            self.exit_code = process.wait()
        finally:
            self.ended = True  # whatever happened, the window is not left waiting


def run_quietly(
    launch: Launch, timeout: float = 60.0, *, windows: bool = WINDOWS
) -> tuple[int | None, str]:
    """Run a hidden program to its end: its exit code and what it printed. The code is
    None when it could not be started or took longer than ``timeout``."""

    try:
        process = spawn(launch, windows=windows)
    except (OSError, ValueError):
        return None, ""
    try:
        printed, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        end_process_tree(process, windows=windows)
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            process.communicate(timeout=5)
        return None, ""
    return process.returncode, (printed or b"").decode("utf-8", errors="replace")


# --------------------------------------------------------------------------------------
# The setup: from printed lines to a step and a bar
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One stretch of the setup."""

    key: str
    words: str  # what the window says while it runs
    begins: float  # how full the bar is when it begins (0 to 1)
    ends: float  # the bar creeps towards this while it runs
    usual_s: float  # about how long it takes; sets how fast the bar creeps


STEPS = (
    Step("python", "Getting Python", 0.02, 0.10, 30.0),
    Step("environment", "Making this folder's own Python environment", 0.10, 0.16, 20.0),
    Step("look", "Looking at this PC", 0.16, 0.20, 8.0),
    Step("packages", "Installing the trainer's packages", 0.20, 0.42, 60.0),
    Step("pytorch", "Installing PyTorch (the big download)", 0.42, 0.88, 240.0),
    Step("try", "Checking that everything works", 0.88, 0.98, 25.0),
)
STEP_KEYS = tuple(step.key for step in STEPS)
DONE_KEY = "done"
# What SETUP.cmd, setup.sh and tools/pc_setup.py print when a step begins.
STEP_MARKS = (
    ("Fetching this folder's own Python", "python"),
    ("Making this folder's own Python environment", "environment"),
    ("AI trainer: looking at this PC", "look"),
    ("Installing the trainer's packages", "packages"),
    ("Installing PyTorch", "pytorch"),
    ("PyTorch   ", "try"),  # the line of facts once the packages have loaded
    ("Saved in this-pc.json", DONE_KEY),
)
STARTING_WORDS = "Starting ..."
DONE_WORDS = "This PC is set up"
# Lines that say nothing about why a setup failed.
_EMPTY_TALK = ("Press any key to continue",)


def step_for_line(line: str, current: str = "") -> str:
    """The step a printed line begins: its key, "done" for the setup's last line, or ""
    when the line begins none. ``current`` is the step that is running."""

    text = line.strip()
    for mark, key in STEP_MARKS:
        if text.startswith(mark):
            return key
    # pip's closing line of the PyTorch install: next the packages are loaded as a test.
    if current == "pytorch" and text.startswith("Successfully installed"):
        return "try"
    return ""


class SetupProgress:
    """How far a setup is, worked out from the lines it prints.

    The bar never goes back. Inside a step it creeps towards the step's end with time, so
    a long download does not look stuck; a new step moves it on at once.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._began = clock()  # when the step that is running began
        self._lines: deque[str] = deque(maxlen=LINES_KEPT)
        self.step: Step | None = None
        self.done = False

    def feed(self, line: str) -> None:
        """Take in one printed line."""

        with self._lock:
            self._lines.append(line)
            key = step_for_line(line, self.step.key if self.step else "")
            if key == DONE_KEY:
                self.done = True
            elif key and not self.done:
                index = STEP_KEYS.index(key)
                if self.step is None or index > STEP_KEYS.index(self.step.key):
                    self.step = STEPS[index]
                    self._began = self._clock()

    def words(self) -> str:
        if self.done:
            return DONE_WORDS
        return self.step.words if self.step else STARTING_WORDS

    def fraction(self) -> float:
        """How full the bar is, 0 to 1."""

        with self._lock:
            if self.done:
                return 1.0
            waited = max(0.0, self._clock() - self._began)
            begins, ends, usual = (
                (self.step.begins, self.step.ends, self.step.usual_s)
                if self.step
                else (0.0, STEPS[0].begins, 5.0)
            )
        return begins + (ends - begins) * (1.0 - math.exp(-waited / usual))

    def last_lines(self, count: int = 6) -> list[str]:
        """The last lines that say something, for when the setup failed."""

        with self._lock:
            lines = [line.strip() for line in self._lines]
        said = [line for line in lines if line and not any(line.startswith(t) for t in _EMPTY_TALK)]
        return said[-count:]


WORKING = "working"
DONE = "done"
FAILED = "failed"
STOPPED = "stopped"


class SetupRun:
    """One run of the setup: its program, how far it is, and how it ended.

    ``launch`` is the command to run. The window passes the folder's real setup; a test
    passes a small stand-in script, so the real one never runs in a test.
    """

    def __init__(
        self,
        launch: Launch,
        *,
        clock: Callable[[], float] = time.monotonic,
        windows: bool = WINDOWS,
    ) -> None:
        self._clock = clock
        self.started = clock()
        self.progress = SetupProgress(clock)
        self.job = Job(launch, on_line=self.progress.feed, windows=windows)

    def start(self) -> None:
        self.job.start()

    def stop(self) -> None:
        self.job.stop()

    def wait(self, timeout: float | None = None) -> bool:
        return self.job.wait(timeout)

    def minutes(self) -> int:
        return int((self._clock() - self.started) // 60)

    @property
    def state(self) -> str:
        if not self.job.ended:
            return WORKING
        if self.job.exit_code == 0:
            return DONE
        return STOPPED if self.job.stopped else FAILED


def minutes_words(minutes: int) -> str:
    return "under a minute" if minutes < 1 else f"{minutes} min"


# --------------------------------------------------------------------------------------
# TICK: is it running, and where is its program
# --------------------------------------------------------------------------------------

# 127.0.0.1 is asked directly, never through a proxy the PC may have set.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def tick_answers(
    opener: Callable[..., Any] | None = None,
    address: str = TICK_ADDRESS,
    timeout: float = TICK_TIMEOUT_S,
) -> bool:
    """Whether TICK's simulator service answers on this PC. Any HTTP answer counts, also
    "401 not allowed": it shows that TICK is there."""

    try:
        (opener or _DIRECT.open)(address, timeout=timeout).close()
    except urllib.error.HTTPError as answer:
        answer.close()
        return True
    except (OSError, ValueError, HTTPException):
        return False
    return True


def tick_words(running: bool | None) -> tuple[str, str, str]:
    """The TICK light: its colour, its words and the smaller words below."""

    if running is None:
        return MUTED, "Looking for TICK ...", "The simulator the cars drive in"
    if running:
        return GOOD, "TICK is running", "The simulator the cars drive in"
    return WARNING, "TICK is not running", "Start it before training"


def home_hint(tick_running: bool | None) -> str:
    """The quiet line under the home screen's buttons: what to do next."""

    if tick_running is None:
        return ""
    if tick_running:
        return "Ready. Open the control panel to train."
    return "Next: start TICK, then open the control panel."


# The game plugins in the folder's openplanet/ (optional: training does not need them).
# Openplanet is another author's program: the starter looks whether it is there and opens
# its page, but never downloads it. The plugins are copied into Openplanet's Plugins folder
# only on a click, after a question. On Linux the game, and Openplanet with it, run inside a
# Wine folder of Steam's Proton, Lutris or Bottles: game_folders.py (standard library only)
# finds it.
OPENPLANET_PAGE = "https://openplanet.dev/download"
OPENPLANET_LINUX_PAGE = "https://openplanet.dev/docs/linux"  # setting it up under Wine
GAME_PLUGINS = ("TMRLSpeedrunBridge", "TMRLKillBlocks")
PLUGIN_FILES = ("info.toml", "Main.as")
PLUGINS_ELSEWHERE = "elsewhere"  # Linux: the game's Wine folder was not found
PLUGINS_NO_OPENPLANET = "no openplanet"
PLUGINS_MISSING = "missing"
PLUGINS_OLD = "old"
PLUGINS_INSTALLED = "installed"


@functools.cache
def _game_folders_module() -> Any:
    """src/tmrl_speedrun/game_folders.py, loaded by its path: the starter runs before any
    package is installed, and that file uses the standard library only."""

    path = PROJECT_ROOT / "src" / "tmrl_speedrun" / "game_folders.py"
    spec = importlib.util.spec_from_file_location("tm_ai_game_folders", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def openplanet_folder(home: Path | None = None, *, windows: bool = WINDOWS) -> Path | None:
    """Openplanet's own folder: in the person's home on Windows, in the game's Wine folder
    on Linux (None when that was not found). It is there once the game has run with
    Openplanet installed."""

    if windows:
        return (home or Path.home()) / "OpenplanetNext"
    try:
        return _game_folders_module().game_folders(windows=False, home=home).openplanet
    except (ImportError, OSError):
        return None


def plugin_state(folder: Folder, home: Path | None = None) -> str:
    """Whether this folder's game plugins are in Openplanet's Plugins folder, as files equal
    to this folder's (an older copy counts as old)."""

    openplanet = openplanet_folder(home, windows=folder.windows)
    if openplanet is None:
        return PLUGINS_ELSEWHERE
    if not openplanet.is_dir():
        return PLUGINS_NO_OPENPLANET
    state = PLUGINS_INSTALLED
    for name in GAME_PLUGINS:
        for file in PLUGIN_FILES:
            try:
                theirs = (openplanet / "Plugins" / name / file).read_bytes()
            except OSError:
                return PLUGINS_MISSING
            try:
                ours = Path(folder.path("openplanet", name, file)).read_bytes()
            except OSError:
                continue  # nothing of ours to compare with
            if theirs != ours:
                state = PLUGINS_OLD
    return state


def plugin_words(state: str) -> tuple[str, str, str]:
    """The game plugins' light: its colour, its words and the smaller words below."""

    return {
        PLUGINS_ELSEWHERE: (
            MUTED, "Game plugins", "Optional. The game's Wine folder was not found"
        ),
        PLUGINS_NO_OPENPLANET: (
            MUTED, "Openplanet is not installed", "Optional: training does not need it"
        ),
        PLUGINS_MISSING: (
            MUTED, "Game plugins are not installed", "Optional extras in the game; Club access"
        ),
        PLUGINS_OLD: (
            WARNING, "Game plugins are out of date", "Install them again for this version"
        ),
        PLUGINS_INSTALLED: (
            GOOD, "Game plugins are installed", "Load them in Openplanet's Developer mode (F3)"
        ),
    }[state]  # fmt: skip


def plugin_question(home: Path | None = None, *, windows: bool = WINDOWS) -> str:
    """What is asked before the plugins are copied."""

    openplanet = openplanet_folder(home, windows=windows)
    where = "" if openplanet is None else f"{openplanet / 'Plugins'}\n\n"
    return (
        "Copy the two game plugins into Openplanet's Plugins folder?\n\n"
        f"{where}"
        "They are optional: training does not need them. They let the control panel follow "
        "the map you are on, record a lap you drive for a new map, train in the live game, "
        "and show kill blocks in the game.\n\n"
        "They load only with Club access, in Openplanet's Developer mode (in the game: F3, "
        "Openplanet > Signature Mode > Developer). Developer mode also turns on Openplanet's "
        "School Mode: no online play and no leaderboard times on most maps while it is on."
    )


def install_plugins(folder: Folder, home: Path | None = None) -> list[str]:
    """Copy this folder's game plugins into Openplanet's Plugins folder and check every
    file afterwards. Returns the plugins' names; raises OSError, in words, when it cannot."""

    openplanet = openplanet_folder(home, windows=folder.windows)
    if openplanet is None:
        raise OSError(
            "the game's Wine folder was not found; set TM_AI_WINE_PREFIX to it (see the guide)"
        )
    if not openplanet.is_dir():
        raise OSError(
            "Openplanet's folder is not there: install Openplanet and start the game once"
        )
    plugins = openplanet / "Plugins"
    for name in GAME_PLUGINS:
        if (plugins / f"{name}.op").exists():
            raise OSError(f"{name}.op is in Openplanet's Plugins folder: move it away first")
        for file in PLUGIN_FILES:
            if not Path(folder.path("openplanet", name, file)).is_file():
                raise OSError(f"this folder has no openplanet/{name}/{file}: download it again")
    for name in GAME_PLUGINS:
        (plugins / name).mkdir(parents=True, exist_ok=True)
        for file in PLUGIN_FILES:
            data = Path(folder.path("openplanet", name, file)).read_bytes()
            target = plugins / name / file
            temporary = target.with_name(file + ".new")
            temporary.write_bytes(data)
            temporary.replace(target)
            if target.read_bytes() != data:
                raise OSError(f"{target} did not come out the same; try again")
    return list(GAME_PLUGINS)


STARTER_KIND = "starter_v1"
FROM_CHOSEN = "chosen"  # the person pointed at the file
FROM_RUNNING = "seen running"  # read from a TICK that was running


def starter_file(folder: Folder) -> Path:
    """Where the starter keeps what it remembers. The runs folder survives updates."""

    return Path(folder.path("runs", "starter.json"))


def remembered_tick(path: Path) -> str:
    """TICK's program as remembered; "" when nothing usable is written there."""

    program = read_json(path).get("tick_program")
    return program if isinstance(program, str) and "\x00" not in program else ""


def tick_program_problem(program: str, *, windows: bool = WINDOWS) -> str:
    """Why this file cannot be started as TICK; "" when it can. Only a program file that
    is there is ever started: on Windows an .exe, never a script or a shortcut."""

    if not program:
        return "TICK's program is not known yet."
    path = Path(program)
    if not path.is_absolute():
        return "TICK's program must be given with its full path."
    if not path.is_file():
        return f"TICK's program is no longer at {program}."
    if windows and path.suffix.lower() != ".exe":
        return f"{path.name} is not a program (.exe)."
    if not windows and not os.access(path, os.X_OK):
        return f"{path.name} is not a program that can be run."
    return ""


def remember(path: Path, **values: Any) -> bool:
    """Write values into the starter's file; whether that worked. What else the file
    holds is kept."""

    record = read_json(path)
    record.update(kind=STARTER_KIND, **values)
    fresh = path.with_name(path.name + ".new")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        fresh.replace(path)
    except OSError:
        return False
    return True


def remember_tick(path: Path, program: str, how: str) -> bool:
    """Remember TICK's program, and how it was learned."""

    return remember(path, tick_program=program, tick_program_from=how)


def seen_version(path: Path) -> str:
    """The version the starter last opened with, as remembered; "" for none."""

    version = read_json(path).get("seen_version")
    return version if isinstance(version, str) and _VERSION.fullmatch(version) else ""


def _numbers(version: str) -> tuple[int, ...] | None:
    """A version written as numbers with dots (0.10.2), to tell newer from older; None
    when it is written another way."""

    parts = version.split(".")
    if not all(part.isascii() and part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def version_notice(installed: str, seen: str, has_log: bool = True) -> str:
    """The line that is said once after the folder's version changed; "" when there is
    nothing to say: no version, the same version as last time, or nothing remembered yet
    (a first start only remembers)."""

    if not installed or not seen or installed == seen:
        return ""
    now, before = _numbers(installed), _numbers(seen)
    if now is not None and before is not None and now < before:
        return f"Back on version {installed}."  # after "update rollback"
    return f"Updated to version {installed}." + (" See what's new." if has_log else "")


def usual_tick_folder(folder: Folder, environ: Any = None) -> str:
    """Windows: the folder TICK 3 keeps its versions in, if this PC has it; "" otherwise.
    Only where the "choose TICK's program" window opens: the person still picks the file."""

    if not folder.windows:
        return ""
    base = (os.environ if environ is None else environ).get("LOCALAPPDATA", "")
    place = Path(base, "TICK", "versions")
    return str(place) if base and place.is_dir() else ""


def looks_like_tick(program: str) -> bool:
    """Whether a program file's name says TICK (a guard against remembering some other
    program that happens to use TICK's port)."""

    name = program.replace("\\", "/").rsplit("/", 1)[-1]
    return "tick" in name.lower()


def port_owner_windows(port: int) -> int | None:
    """Windows: the process that listens on a TCP port of this PC, from the system's own
    table. Reads only; nothing is sent to that process."""

    class Row(ctypes.Structure):
        _fields_ = (
            ("state", ctypes.c_ulong),
            ("local_address", ctypes.c_ulong),
            ("local_port", ctypes.c_ulong),
            ("remote_address", ctypes.c_ulong),
            ("remote_port", ctypes.c_ulong),
            ("process", ctypes.c_ulong),
        )

    get_table = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable  # type: ignore[attr-defined]
    size = ctypes.c_ulong(0)
    listeners_with_owner, ipv4 = 3, 2
    get_table(None, ctypes.byref(size), False, ipv4, listeners_with_owner, 0)
    for _ in range(4):  # the table can grow between the two calls
        buffer = ctypes.create_string_buffer(max(size.value, 4))
        if get_table(buffer, ctypes.byref(size), False, ipv4, listeners_with_owner, 0) == 0:
            break
    else:
        return None
    count = ctypes.c_ulong.from_buffer(buffer).value
    first = ctypes.sizeof(ctypes.c_ulong)
    if first + count * ctypes.sizeof(Row) > len(buffer):
        return None
    for row in (Row * count).from_buffer(buffer, first):
        if socket.ntohs(row.local_port & 0xFFFF) == port:
            return int(row.process)
    return None


def process_path_windows(process_id: int) -> str:
    """Windows: the program file of a running process; "" when it may not be asked."""

    kernel = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel.QueryFullProcessImageNameW.argtypes = (
        ctypes.c_void_p, ctypes.c_ulong, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong),
    )  # fmt: skip
    query_limited_information = 0x1000
    handle = kernel.OpenProcess(query_limited_information, False, process_id)
    if not handle:
        return ""
    try:
        size = ctypes.c_ulong(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return ""
        return buffer.value
    finally:
        kernel.CloseHandle(handle)


def process_parents_windows() -> dict[int, int]:
    """Windows: for every running process, the process that started it."""

    class Entry(ctypes.Structure):
        _fields_ = (
            ("size", ctypes.c_ulong),
            ("usage", ctypes.c_ulong),
            ("process", ctypes.c_ulong),
            ("heap", ctypes.c_void_p),
            ("module", ctypes.c_ulong),
            ("threads", ctypes.c_ulong),
            ("parent", ctypes.c_ulong),
            ("priority", ctypes.c_long),
            ("flags", ctypes.c_ulong),
            ("name", ctypes.c_wchar * 260),
        )

    kernel = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
    kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel.Process32FirstW.argtypes = (ctypes.c_void_p, ctypes.POINTER(Entry))
    kernel.Process32NextW.argtypes = (ctypes.c_void_p, ctypes.POINTER(Entry))
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    all_processes, failed = 2, ctypes.c_void_p(-1).value
    snapshot = kernel.CreateToolhelp32Snapshot(all_processes, 0)
    if not snapshot or snapshot == failed:
        return {}
    parents: dict[int, int] = {}
    try:
        entry = Entry()
        entry.size = ctypes.sizeof(Entry)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            parents[int(entry.process)] = int(entry.parent)
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    return parents


def pid_in_ss_output(text: str, port: int) -> int | None:
    """Linux: the process that listens on a port, in what ``ss -H -ltnp`` prints."""

    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 5 or not fields[3].endswith(f":{port}"):
            continue
        found = re.search(r"pid=(\d+)", line)
        if found:
            return int(found.group(1))
    return None


def parent_in_stat(text: str) -> int | None:
    """Linux: the process that started another, in that one's /proc/<number>/stat. The
    program's name stands in brackets and may itself hold brackets and spaces."""

    fields = text.rpartition(")")[2].split()
    return int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else None


def top_tick_program(
    process_id: int,
    parent_of: Callable[[int], int | None],
    program_of: Callable[[int], str],
) -> str:
    """The program a person starts to get TICK, found from one of TICK's processes.

    What listens on TICK's port is a helper that TICK itself starts (TickOptimizer inside
    TICK 3). So the chain of "started by" is followed upwards for as long as the programs'
    names say TICK; the highest one is TICK's own program. "" when not even the first
    one's name says TICK.
    """

    found = ""
    seen: set[int] = set()
    current: int | None = process_id
    while current and current not in seen and len(seen) < 8:
        seen.add(current)
        program = program_of(current)
        if not program or not looks_like_tick(program):
            break
        found = program
        current = parent_of(current)
    return found


def find_tick_program(*, windows: bool = WINDOWS, port: int = TICK_PORT) -> str:
    """The program file of the TICK that is running now; "" when it cannot be told. Only
    the system is asked (which process listens on TICK's port, and what started it);
    nothing is sent to TICK."""

    def linux_program(process_id: int) -> str:
        with contextlib.suppress(OSError):
            return os.readlink(f"/proc/{process_id}/exe")
        return ""

    def linux_parent(process_id: int) -> int | None:
        with contextlib.suppress(OSError):
            return parent_in_stat(Path(f"/proc/{process_id}/stat").read_text(encoding="utf-8"))
        return None

    try:
        if windows:
            owner = port_owner_windows(port)
            program = (
                top_tick_program(owner, process_parents_windows().get, process_path_windows)
                if owner
                else ""
            )
        else:
            tool = shutil.which("ss")
            code, printed = (
                run_quietly(Launch((tool, "-H", "-ltnp"), "/"), 10.0, windows=False)
                if tool
                else (None, "")
            )
            owner = pid_in_ss_output(printed, port) if code == 0 else None
            program = top_tick_program(owner, linux_parent, linux_program) if owner else ""
    except (OSError, AttributeError, ValueError):
        return ""
    return "" if not program or tick_program_problem(program, windows=windows) else program


# --------------------------------------------------------------------------------------
# A newer version
# --------------------------------------------------------------------------------------

ABSENT = "absent"  # this folder has no updater
OFF = "off"  # the person switched the look off
LOOKING = "looking"
NEWER = "newer"
NONE_NEWER = "none"
UNKNOWN = "unknown"  # the look failed (often: no internet)


@dataclass(frozen=True)
class UpdateLook:
    """What a look for a newer version found."""

    state: str
    version: str = ""  # the newer version, when there is one
    notes: str = ""  # what is new in it, in the website's words; "" when it gave none


def plain_words(text: str, limit: int) -> str:
    """Text as one line of printable characters, at most ``limit`` long (words from a
    file or from the website are shown to the person)."""

    printable = "".join(mark if mark.isprintable() else " " for mark in text)
    words = " ".join(printable.split())
    return words if len(words) <= limit else words[: limit - 3].rstrip() + "..."


def available_version(printed: str) -> str:
    """The newer version named in what ``tools/update.py check`` printed; "" for none."""

    found = _AVAILABLE.search(printed)
    version = found.group(1) if found else ""
    return version if _VERSION.fullmatch(version) else ""


def available_notes(printed: str) -> str:
    """What is new in the offered version, from what ``tools/update.py check`` printed:
    the words after "What is new:", on the offer's own line or on a line after it; ""
    when there is no offer or it says nothing about itself."""

    offer = _AVAILABLE.search(printed)
    found = _NOTES.search(printed, offer.end()) if offer else None
    return plain_words(found.group(1), NOTES_LIMIT) if found else ""


def has_updater(folder: Folder) -> bool:
    return Path(folder.path("tools", "update.py")).is_file()


def look_for_update(
    folder: Folder, run: Callable[[Launch, float], tuple[int | None, str]] = run_quietly
) -> UpdateLook:
    """Ask the updater whether the website offers a newer version. The updater is another
    program in this folder and is only ever run, never imported: when it is missing there
    is nothing to offer, and when it fails the answer is "unknown"."""

    if not has_updater(folder):
        return UpdateLook(ABSENT)
    code, printed = run(folder.update_check(), 45.0)
    if code != 0:
        return UpdateLook(UNKNOWN)
    version = available_version(printed)
    if not version:
        return UpdateLook(NONE_NEWER)
    return UpdateLook(NEWER, version, available_notes(printed))


def version_words(installed: str, look: UpdateLook, updated: bool) -> tuple[str, str, str]:
    """The version light: its colour, its words and the smaller words below."""

    here = f"Version {installed}" if installed else "This version"
    if updated:
        title = f"Updated to version {installed}" if installed else "Updated"
        return GOOD, title, "Close this window and open it again"
    if look.state == NEWER:
        detail = f"This is version {installed}" if installed else ""
        return BLUE, f"Version {look.version} is available", detail
    detail = {
        NONE_NEWER: "Up to date",
        LOOKING: "Looking for a new version ...",
        UNKNOWN: "Could not look for a new version",
    }.get(look.state, "")
    return (GOOD if look.state == NONE_NEWER else MUTED), here, detail


UPDATE_QUESTION = (
    "Version {version} will be downloaded from the trainer's website, checked, and put in "
    "place of this version's code.\n\n"
    "{notes}"
    "Your runs, your maps and this PC's setup are kept. Training must be stopped first.\n\n"
    "Update now?"
)


def update_question(look: UpdateLook) -> str:
    """What the person agrees to before an update starts, with all of what is new in it."""

    notes = f"What is new: {look.notes}\n\n" if look.notes else ""
    return UPDATE_QUESTION.format(version=look.version, notes=notes)


def fit_lines(
    text: str, width: int, measure: Callable[[str], int], lines: int = 2
) -> tuple[str, bool]:
    """Words laid out on at most ``lines`` lines of ``width`` pixels: the text to show
    (lines parted by a line break) and whether some of it had to be left out. What is
    left out is marked with three dots. ``measure`` tells how wide a piece of text is."""

    words = text.split()
    shown: list[str] = []
    while words and len(shown) < lines:
        line = words.pop(0)
        while measure(line) > width and len(line) > 1:  # one word wider than the line
            line = line[:-1]
        while words and measure(f"{line} {words[0]}") <= width:
            line = f"{line} {words.pop(0)}"
        shown.append(line)
    cut = bool(words) or " ".join(shown) != " ".join(text.split())
    if cut and shown:
        last = shown[-1].split()
        while last and measure(" ".join(last) + " ...") > width:
            last.pop()
        shown[-1] = (" ".join(last) + " ...") if last else "..."
    return "\n".join(shown), cut


# --------------------------------------------------------------------------------------
# The update log (CHANGES.md): what each version brought
# --------------------------------------------------------------------------------------

CHANGES_FILE = "CHANGES.md"
# The file is shown to the person, so an odd or huge one must stay harmless.
CHANGES_MAX_BYTES = 100_000  # only this much of the file is read
CHANGES_MAX_VERSIONS = 40
CHANGES_MAX_POINTS = 20  # of one version
CHANGES_MAX_POINT_CHARS = 300
_RELEASE = re.compile(r"##[ \t]+(\S+)(.*)")
_LOG_VERSION = re.compile(r"[0-9][0-9A-Za-z.+_-]{0,19}")
_LOG_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)  # fmt: skip


@dataclass(frozen=True)
class Release:
    """One version in the update log."""

    version: str
    date: str = ""  # year-month-day as written; "" when the file gives none
    points: tuple[str, ...] = ()


def date_words(date: str) -> str:
    """A date written 2026-11-26 as "26 November 2026"; "" when it is not a real date."""

    try:
        day = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return ""
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def parse_changes(text: str) -> tuple[Release, ...]:
    """The versions in the text of CHANGES.md, in the file's order (newest first).

    The shape: a line "## 0.2 (2026-11-26)" opens a version (the date may be missing), and
    each line "- ..." below it is one point; an indented line goes on with the point
    before it. Every other line is passed over, a heading that names no version closes
    the version before it, and a version that comes twice counts the first time. So a
    file written differently gives fewer entries, never an error. Counts and lengths
    are limited (see the constants above).
    """

    releases: list[Release] = []
    named: set[str] = set()
    current: list[Any] | None = None  # version, date, points of the version being read
    goes_on = False  # whether an indented line would belong to the last point

    def close() -> None:
        if current is not None:
            releases.append(Release(current[0], current[1], tuple(current[2])))

    for raw in text.lstrip("﻿").splitlines():
        line = raw.strip()
        if raw.startswith("#"):
            close()
            current, goes_on = None, False
            found = _RELEASE.fullmatch(line)
            version = found.group(1).strip("[]") if found else ""
            if (
                found
                and _LOG_VERSION.fullmatch(version)
                and version not in named
                and len(releases) < CHANGES_MAX_VERSIONS
            ):
                date = _LOG_DATE.search(found.group(2))
                day = date.group(0) if date and date_words(date.group(0)) else ""
                current = [version, day, []]
                named.add(version)
        elif current is None or not line:
            goes_on = False
        elif line[0] in "-*" and line[1:2] in ("", " ", "\t"):
            point = plain_words(line[1:], CHANGES_MAX_POINT_CHARS)
            goes_on = bool(point) and len(current[2]) < CHANGES_MAX_POINTS
            if goes_on:
                current[2].append(point)
        elif goes_on and raw[0] in " \t":
            current[2][-1] = plain_words(f"{current[2][-1]} {line}", CHANGES_MAX_POINT_CHARS)
        else:
            goes_on = False
    close()
    return tuple(releases)


def read_changes(folder: Folder) -> tuple[Release, ...]:
    """This folder's update log; empty when the file is missing or cannot be read."""

    try:
        with open(folder.path(CHANGES_FILE), "rb") as file:
            raw = file.read(CHANGES_MAX_BYTES + 1)
    except OSError:
        return ()
    if len(raw) > CHANGES_MAX_BYTES:  # a huge file: its newest part, up to a whole line
        raw = raw[:CHANGES_MAX_BYTES].rpartition(b"\n")[0]
    return parse_changes(raw.decode("utf-8", errors="replace"))


# --------------------------------------------------------------------------------------
# A shortcut on the Desktop (made only when its button is clicked)
# --------------------------------------------------------------------------------------

LAUNCHER_WINDOWS = "AI Trainer.cmd"
LAUNCHER_LINUX = "start.sh"
SHORTCUT_NAME = "AI Trainer"
SHORTCUT_FOLDER_VARIABLE = "AI_TRAINER_FOLDER"
# Fixed text. The folder comes from the environment variable; the Desktop is asked from
# Windows, because it is not always the folder named Desktop in the user's folder.
SHORTCUT_SCRIPT = "; ".join(
    (
        "$ErrorActionPreference = 'Stop'",
        f"$folder = $env:{SHORTCUT_FOLDER_VARIABLE}",
        "$desktop = [Environment]::GetFolderPath('Desktop')",
        f"$link = Join-Path $desktop '{SHORTCUT_NAME}.lnk'",
        "$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($link)",
        f"$shortcut.TargetPath = Join-Path $folder '{LAUNCHER_WINDOWS}'",
        "$shortcut.WorkingDirectory = $folder",
        "$shortcut.IconLocation = Join-Path $folder 'tools\\assets\\trackmania-ai.ico'",
        "$shortcut.WindowStyle = 7",  # the start file's console opens minimized
        f"$shortcut.Description = '{SHORTCUT_NAME}'",
        "$shortcut.Save()",
    )
)
SHORTCUT_BY_HAND = (
    f"The shortcut could not be made. By hand: right-click '{LAUNCHER_WINDOWS}', "
    "then Send to, Desktop."
)


def desktop_entry(folder: Folder) -> str:
    """Linux: the text of the Desktop file that starts the trainer."""

    def quoted(text: str) -> str:
        # The Desktop Entry rules: inside double quotes these four are escaped, and a
        # percent sign is doubled.
        for mark in ("\\", '"', "`", "$"):
            text = text.replace(mark, "\\" + mark)
        return '"' + text.replace("%", "%%") + '"'

    return "\n".join(
        (
            "[Desktop Entry]",
            "Type=Application",
            f"Name={SHORTCUT_NAME}",
            "Comment=Trackmania AI trainer",
            f"Exec=bash {quoted(folder.path(LAUNCHER_LINUX))}",
            f"Path={folder.root}",
            f"Icon={folder.path('tools', 'assets', 'trackmania-ai-256.png')}",
            "Terminal=false",
            "",
        )
    )


def linux_desktop_folder(
    home: Path | None = None,
    run: Callable[[Launch, float], tuple[int | None, str]] = run_quietly,
) -> Path | None:
    """Linux: the user's Desktop folder, if there is one."""

    home = home or Path.home()
    tool = shutil.which("xdg-user-dir")
    named = ""
    if tool:
        code, printed = run(Launch((tool, "DESKTOP"), str(home)), 10.0)
        named = printed.strip() if code == 0 else ""
    for candidate in (Path(named) if named else None, home / "Desktop"):
        # xdg-user-dir answers with the home folder itself when no Desktop is set.
        if candidate is not None and candidate.is_dir() and candidate != home:
            return candidate
    return None


def make_desktop_shortcut(
    folder: Folder, run: Callable[[Launch, float], tuple[int | None, str]] = run_quietly
) -> tuple[bool, str]:
    """Put the shortcut on the Desktop: whether it worked, and what to tell the person."""

    if folder.windows:
        code, _printed = run(folder.shortcut(), 40.0)
        if code == 0:
            return True, f"The shortcut '{SHORTCUT_NAME}' is on the Desktop."
        return False, SHORTCUT_BY_HAND
    desktop = linux_desktop_folder(run=run)
    if desktop is None:
        return False, "No Desktop folder was found, so no shortcut was made."
    file = desktop / "ai-trainer.desktop"
    try:
        file.write_text(desktop_entry(folder), encoding="utf-8")
        file.chmod(0o755)
    except OSError as exc:
        return False, f"The shortcut could not be made: {exc}"
    return True, f"The shortcut '{SHORTCUT_NAME}' is on the Desktop."


# --------------------------------------------------------------------------------------
# One starter at a time
# --------------------------------------------------------------------------------------


class OneAtATime:
    """Holds a lock file while the starter is open, so a second starter does not run a
    second setup in the same folder. The system frees the lock when the starter ends."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: Any = None

    def take(self) -> bool:
        """Whether this starter is the only one. When the lock file cannot be made at all
        the answer is yes: a folder that cannot be written to has other troubles."""

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            file = self.path.open("a+b")
        except OSError:
            return True
        try:
            if WINDOWS:
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            file.close()
            return False
        self._file = file
        return True

    def release(self) -> None:
        if self._file is not None:
            with contextlib.suppress(OSError):
                self._file.close()
            self._file = None


# --------------------------------------------------------------------------------------
# Smooth shapes without any package
# --------------------------------------------------------------------------------------
# The control panel draws its rounded shapes with Pillow. The starter has no packages, so
# it works the same shapes out pixel by pixel: these functions return rows of colours, and
# the window turns them into pictures.

# The control panel's night palette and fonts (tools/forever_control_panel.py).
PAGE = "#0a0e17"
SURFACE = "#121826"
RAISED = "#1a2233"
INK = "#f2f5fa"
INK_2 = "#c3cbd9"
MUTED = "#8490a6"
GRID = "#222c3f"
AXIS = "#303c54"
BLUE = "#4c9aff"
INDIGO = "#6c7bff"
GOOD = "#2fd07a"
WARNING = "#ffc145"
CRITICAL = "#ff5d5d"
FONT = "Segoe UI"
FONT_BOLD = "Segoe UI Semibold"
MONO = "Consolas"  # swapped for a font this PC has when the window is built
CARD_RADIUS = 12
BUTTON_RADIUS = 9

Colour = tuple[int, int, int]


def _rgb(color: str) -> Colour:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def _name(color: Colour) -> str:
    return f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"


def _blend(first: Colour, second: Colour, amount: float) -> Colour:
    if amount <= 0.0:
        return first
    if amount >= 1.0:
        return second
    return (
        round(first[0] + (second[0] - first[0]) * amount),
        round(first[1] + (second[1] - first[1]) * amount),
        round(first[2] + (second[2] - first[2]) * amount),
    )


def mix(color: str, other: str, amount: float) -> str:
    """``color`` moved ``amount`` (0 to 1) of the way to ``other``; both ``#rrggbb``."""

    return _name(_blend(_rgb(color), _rgb(other), amount))


def _cover(x: int, y: int, width: int, height: int, radius: int) -> float:
    """How much of the pixel (x, y) lies inside a rounded rectangle, 0 to 1."""

    if x < 0 or y < 0 or x >= width or y >= height:
        return 0.0
    dx = max(radius - (x + 0.5), (x + 0.5) - (width - radius), 0.0)
    dy = max(radius - (y + 0.5), (y + 0.5) - (height - radius), 0.0)
    if dx <= 0.0 or dy <= 0.0:
        return 1.0
    return max(0.0, min(1.0, radius + 0.5 - math.hypot(dx, dy)))


def rounded_pixels(
    width: int, height: int, radius: int, fill: str, outside: str,
    *, border: str | None = None, fill_to: str | None = None,
) -> list[list[str]]:  # fmt: skip
    """A rounded rectangle on ``outside`` with soft edges, as rows of colours. ``border``
    draws a line one pixel wide around it; ``fill_to`` runs the fill from left to right."""

    radius = max(0, min(radius, width // 2, height // 2))
    out, first = _rgb(outside), _rgb(fill)
    last = _rgb(fill_to) if fill_to else first
    face = [
        first if last == first else _blend(first, last, x / max(1, width - 1)) for x in range(width)
    ]
    face_names = [_name(color) for color in face]
    edge = _rgb(border) if border else None
    zone = radius + 1  # the columns at each end where the corners are

    def pixel(x: int, y: int) -> str:
        cover = _cover(x, y, width, height, radius)
        if edge is None:
            return _name(_blend(out, face[x], cover))
        inner = _cover(x - 1, y - 1, width - 2, height - 2, max(0, radius - 1))
        return _name(_blend(_blend(out, edge, cover), face[x], inner))

    def row(y: int) -> list[str]:
        on_edge = edge is not None and y in (0, height - 1)
        return [
            pixel(x, y)
            if x < zone or x >= width - zone
            else (_name(edge) if on_edge and edge else face_names[x])
            for x in range(width)
        ]

    rows: list[list[str]] = []
    straight: list[str] | None = None  # every row between the corners is the same
    for y in range(height):
        if zone <= y < height - zone:
            straight = straight or row(y)
            rows.append(straight)
        else:
            rows.append(row(y))
    return rows


def bar_pixels(
    length: int, thick: int, filled: int, color: str, color_to: str, track: str, outside: str
) -> list[list[str]]:
    """A progress bar as rows of colours: a rounded track with its first ``filled`` pixels
    in a colour that runs from ``color`` to ``color_to``."""

    radius = thick // 2
    out, groove = _rgb(outside), _rgb(track)
    first, last = _rgb(color), _rgb(color_to)
    run = [_blend(first, last, x / max(1, length - 1)) for x in range(length)]
    rows = []
    for y in range(thick):
        row = []
        for x in range(length):
            shade = _blend(out, groove, _cover(x, y, length, thick, radius))
            if x < filled:
                shade = _blend(shade, run[x], _cover(x, y, filled, thick, radius))
            row.append(_name(shade))
        rows.append(row)
    return rows


def dot_pixels(size: int, color: str, background: str) -> list[list[str]]:
    """A status light as rows of colours: a dot with a soft ring of its own colour."""

    back, core = _rgb(background), _rgb(color)
    ring = _blend(core, back, 0.78)
    middle = size / 2
    outer, inner = middle - 1.0, size * 0.23
    rows = []
    for y in range(size):
        row = []
        for x in range(size):
            away = math.hypot(x + 0.5 - middle, y + 0.5 - middle)
            shade = _blend(back, ring, max(0.0, min(1.0, outer + 0.5 - away)))
            row.append(_name(_blend(shade, core, max(0.0, min(1.0, inner + 0.5 - away)))))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------------------

ASSETS = PROJECT_ROOT / "tools" / "assets"
ICON_FILE = ASSETS / "trackmania-ai.ico"
ERROR_LOG = PROJECT_ROOT / "runs" / "starter-errors.log"
WIDTH = 540  # the window's content, in pixels at normal screen scaling
DETAIL_LINES = 8
TICK_MS = 150  # how often the window looks at its jobs

WELCOME_WORDS = (
    "This PC needs a one-time setup before it can train.\n\n"
    "It downloads what the trainer needs into this folder (0.3 GB to several GB, depending "
    "on the graphics card) and takes a few minutes. Nothing outside this folder is changed."
)
WORKING_NOTE = "This takes a few minutes. You can keep using the PC."
STOPPED_NOTE = "Setup was stopped. You can start it again at any time."
WELCOME_HINT = "The setup needs an internet connection."
NEXT_WORDS = "This PC is set up. Next: start TICK, then open the control panel."

_SCALE = 1.0  # screen scaling: 1.0 at 100 %, 1.5 at 150 %
_PICTURES: dict[tuple[Any, ...], Any] = {}  # Tk forgets a picture nothing refers to


def px(points: float) -> int:
    """A length in pixels at this screen's scaling."""

    return round(points * _SCALE)


def enable_dpi_awareness() -> None:
    if not WINDOWS:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        with contextlib.suppress(AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]


def set_app_identity() -> None:
    """Give the starter its own taskbar button, so Windows shows its icon, not Python's."""

    if WINDOWS:
        with contextlib.suppress(AttributeError, OSError):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)  # type: ignore[attr-defined]


def window_handle(window: tk.Tk | tk.Toplevel) -> int:
    """Windows: the handle of the whole window (Tk's own is the inside of it)."""

    user32 = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
    user32.GetAncestor.restype = ctypes.c_void_p
    user32.GetAncestor.argtypes = (ctypes.c_void_p, ctypes.c_uint)
    return int(user32.GetAncestor(window.winfo_id(), 2) or 0)


def dress_window(window: tk.Tk | tk.Toplevel) -> None:
    """The trainer's icon (given once, to the main window, for all of them) and, on
    Windows, a title bar in the window's own dark colour."""

    main = isinstance(window, tk.Tk)
    if not WINDOWS:
        with contextlib.suppress(tk.TclError):
            if main:
                icon = tk.PhotoImage(master=window, file=str(ASSETS / "trackmania-ai-96.png"))
                window.iconphoto(True, icon)
                _PICTURES[("icon",)] = icon
        return
    if main and ICON_FILE.is_file():
        with contextlib.suppress(tk.TclError):
            window.iconbitmap(default=str(ICON_FILE))
    with contextlib.suppress(AttributeError, OSError, tk.TclError):
        window.update_idletasks()
        set_attribute = ctypes.WinDLL("dwmapi").DwmSetWindowAttribute  # type: ignore[attr-defined]
        set_attribute.argtypes = (
            ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
        )  # fmt: skip
        handle = window_handle(window)
        dark = ctypes.c_int(1)
        set_attribute(handle, 20, ctypes.byref(dark), ctypes.sizeof(dark))  # dark title bar
        red, green, blue = _rgb(PAGE)
        colour = ctypes.c_int(red | green << 8 | blue << 16)
        # The title bar in the page's colour: Windows 11; older versions ignore it.
        set_attribute(handle, 35, ctypes.byref(colour), ctypes.sizeof(colour))


def picture(master: tk.Misc, key: tuple[Any, ...], rows: Callable[[], list[list[str]]]) -> Any:
    """A Tk picture made from rows of colours, made once per ``key`` and kept."""

    kept = _PICTURES.get(key)
    if kept is None:
        made = rows()
        kept = tk.PhotoImage(master=master, width=len(made[0]), height=len(made))
        kept.put(" ".join("{" + " ".join(row) + "}" for row in made))
        _PICTURES[key] = kept
    return kept


def card(master: tk.Misc) -> tk.Frame:
    """A raised panel with a thin border and round corners, like the control panel's."""

    outside = str(master.cget("bg"))
    frame = tk.Frame(master, bg=SURFACE, highlightthickness=1, highlightbackground=GRID)
    radius = px(CARD_RADIUS)
    size = radius * 2 + 4
    far = size - radius
    boxes = ((0, 0), (far, 0), (0, far), (far, far))
    places = ((0.0, 0.0, "nw"), (1.0, 0.0, "ne"), (0.0, 1.0, "sw"), (1.0, 1.0, "se"))
    for (left, top), (relx, rely, anchor) in zip(boxes, places, strict=True):

        def corner(left: int = left, top: int = top) -> list[list[str]]:
            whole = rounded_pixels(size, size, radius, SURFACE, outside, border=GRID)
            return [row[left : left + radius] for row in whole[top : top + radius]]

        piece = tk.Label(
            frame, image=picture(frame, ("corner", radius, outside, left, top), corner),
            bd=0, highlightthickness=0, bg=outside,
        )  # fmt: skip
        piece.place(relx=relx, rely=rely, anchor=anchor, bordermode="outside")
    return frame


class RoundButton(tk.Canvas):
    """A rounded button that lights up under the mouse, like the control panel's. The
    accent (blue) one runs from blue to indigo."""

    def __init__(
        self,
        master: tk.Misc,
        text: str,
        command: Callable[[], None],
        color: str = AXIS,
        *,
        fg: str = INK,
        size: int = 10,
        pad_x: int = 18,
        pad_y: int = 9,
        width: int | None = None,
    ) -> None:
        self._text = text
        self._command = command
        self._face = color
        self._ink = fg
        self._enabled = True
        self._over = False
        self._down = False
        self._fixed = width
        self._pad = (px(pad_x), px(pad_y))
        self._font = tkfont.Font(family=FONT_BOLD, size=size)
        self._outside = str(master.cget("bg"))
        super().__init__(
            master, width=self._wide(), height=self._font.metrics("linespace") + 2 * self._pad[1],
            bg=self._outside, highlightthickness=0, bd=0, takefocus=0, cursor="hand2",
        )  # fmt: skip
        self.bind("<Enter>", lambda _event: self._point(True))
        self.bind("<Leave>", lambda _event: self._point(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self._draw()

    def _wide(self) -> int:
        return self._fixed or self._font.measure(self._text) + 2 * self._pad[0]

    def change(
        self,
        *,
        text: str | None = None,
        enabled: bool | None = None,
        command: Callable[[], None] | None = None,
    ) -> None:
        """Give the button other words, switch it on or off, or give it another job."""

        if text is not None and text != self._text:
            self._text = text
            self.configure(width=self._wide())
        if enabled is not None and enabled != self._enabled:
            self._enabled = enabled
            self.configure(cursor="hand2" if enabled else "")
        if command is not None:
            self._command = command
        self._draw()

    def invoke(self) -> None:
        if self._enabled:
            self._command()

    def _lit(self, color: str) -> str:
        if not self._enabled:
            return mix(color, self._outside, 0.55)
        if self._down:
            return mix(color, PAGE, 0.28)
        return mix(color, INK, 0.12) if self._over else color

    def _draw(self) -> None:
        width, height = int(self.cget("width")), int(self.cget("height"))
        face = self._lit(self._face)
        run = self._lit(INDIGO) if self._enabled and self._face == BLUE else None
        radius = px(BUTTON_RADIUS)
        self.delete("all")
        self.create_image(
            0, 0, anchor="nw",
            image=picture(
                self, ("button", width, height, radius, face, run, self._outside),
                lambda: rounded_pixels(width, height, radius, face, self._outside, fill_to=run),
            ),
        )  # fmt: skip
        self.create_text(
            width / 2, height / 2 - 1, text=self._text, font=self._font,
            fill=self._ink if self._enabled else MUTED,
        )  # fmt: skip

    def _point(self, over: bool) -> None:
        self._over = over
        if not over:
            self._down = False
        self._draw()

    def _press(self, _event: Any) -> None:
        if self._enabled:
            self._down = True
            self._draw()

    def _release(self, event: Any) -> None:
        inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        fire = self._down and inside
        self._down = False
        self._draw()
        if fire:
            self.invoke()


class ProgressBar(tk.Canvas):
    """A rounded bar; the filled part runs from its colour to a lighter one."""

    def __init__(self, master: tk.Misc, *, thick: int = 10) -> None:
        self._outside = str(master.cget("bg"))
        self._thick = px(thick)
        super().__init__(master, height=self._thick, bg=self._outside, highlightthickness=0, bd=0)
        self._fraction = 0.0
        self._drawn: tuple[int, int] | None = None
        self.bind("<Configure>", lambda _event: self._draw())

    def set(self, fraction: float) -> None:
        self._fraction = max(0.0, min(1.0, fraction))
        self._draw()

    def _draw(self) -> None:
        length = self.winfo_width()
        if length < 4 * self._thick:
            return
        filled = max(self._thick, round(length * self._fraction)) if self._fraction > 0 else 0
        if (length, filled) == self._drawn:
            return
        self._drawn = (length, filled)
        thick, light = self._thick, mix(BLUE, INK, 0.38)
        _PICTURES.pop(("bar", str(self)), None)  # the bar keeps only its newest picture
        self.delete("all")
        self.create_image(
            0, 0, anchor="nw",
            image=picture(
                self, ("bar", str(self)),
                lambda: bar_pixels(length, thick, filled, BLUE, light, RAISED, self._outside),
            ),
        )  # fmt: skip


class StatusRow(tk.Frame):
    """One line of the home screen: a light, its words, smaller words below, and room at
    the right for the button that belongs to it."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, bg=SURFACE)
        self.light = tk.Label(self, bg=SURFACE, bd=0)
        self.light.grid(row=0, column=0, rowspan=2, padx=(px(16), px(10)))
        self.title = tk.Label(self, bg=SURFACE, fg=INK, font=(FONT_BOLD, 10), anchor="w")
        self.title.grid(row=0, column=1, sticky="sw", pady=(px(11), 0))
        self.detail = tk.Label(self, bg=SURFACE, fg=MUTED, font=(FONT, 9), anchor="w")
        self.detail.grid(row=1, column=1, sticky="nw", pady=(0, px(11)))
        self.columnconfigure(1, weight=1)
        self.side = tk.Frame(self, bg=SURFACE)
        self.side.grid(row=0, column=2, rowspan=2, sticky="e", padx=(px(8), px(14)))
        # A longer text under the row's words and its button; only there when it is needed.
        self.more_font = tkfont.Font(family=FONT, size=9)
        self.more = tk.Label(
            self, bg=SURFACE, fg=INK_2, font=self.more_font, justify="left", anchor="w"
        )

    def show(self, color: str, title: str, detail: str, more: str = "") -> None:
        size = px(22)
        light = picture(
            self, ("dot", size, color, SURFACE), lambda: dot_pixels(size, color, SURFACE)
        )
        self.light.configure(image=light)
        self.title.configure(text=title)
        self.detail.configure(text=detail)
        self.more.configure(text=more)
        if more:
            self.detail.grid_configure(pady=(0, px(4)))
            self.more.grid(row=2, column=1, columnspan=2, sticky="w", pady=(0, px(12)))
        else:
            self.detail.grid_configure(pady=(0, px(11)))
            self.more.grid_remove()


def link(master: tk.Misc, text: str, command: Callable[[], None]) -> tk.Label:
    """Words that act like a web link."""

    plain = tkfont.Font(family=FONT, size=9)
    lined = tkfont.Font(family=FONT, size=9, underline=True)
    label = tk.Label(
        master, text=text, bg=str(master.cget("bg")), fg=BLUE, font=plain, cursor="hand2"
    )
    label.bind("<Enter>", lambda _event: label.configure(font=lined))
    label.bind("<Leave>", lambda _event: label.configure(font=plain))
    label.bind("<ButtonRelease-1>", lambda _event: command())
    label.fonts = (plain, lined)  # type: ignore[attr-defined]
    return label


class Tip:
    """Words that appear beside the mouse while it rests on a widget (the whole of a text
    that was cut short). With no words there is no tip."""

    def __init__(self, widget: tk.Misc) -> None:
        self.text = ""
        self._widget = widget
        self._window: tk.Toplevel | None = None
        self._timer = ""
        widget.bind("<Enter>", self._wait, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")

    def _wait(self, _event: Any = None) -> None:
        self.hide()
        if self.text:
            self._timer = self._widget.after(450, self._show)

    def _show(self) -> None:
        self._timer = ""
        if not self.text or self._window is not None:
            return
        widget = self._widget
        window = self._window = tk.Toplevel(widget, bg=AXIS)
        window.wm_overrideredirect(True)
        with contextlib.suppress(tk.TclError):
            window.attributes("-topmost", True)
        tk.Label(
            window, text=self.text, bg=RAISED, fg=INK_2, font=(FONT, 9), justify="left",
            wraplength=px(380), padx=px(10), pady=px(7),
        ).pack(padx=1, pady=1)  # fmt: skip
        window.update_idletasks()
        left = widget.winfo_pointerx() + px(12)
        left = max(0, min(left, widget.winfo_screenwidth() - window.winfo_reqwidth() - px(8)))
        window.geometry(f"+{left}+{widget.winfo_pointery() + px(18)}")

    def hide(self, _event: Any = None) -> None:
        if self._timer:
            with contextlib.suppress(tk.TclError):
                self._widget.after_cancel(self._timer)
            self._timer = ""
        if self._window is not None:
            with contextlib.suppress(tk.TclError):
                self._window.destroy()
            self._window = None


class ScrollThumb(tk.Canvas):
    """A thin scroll bar in the window's own colours for a text; while all of the text is
    in view it shows nothing."""

    def __init__(self, master: tk.Misc, text: tk.Text) -> None:
        super().__init__(master, width=px(6), bg=str(master.cget("bg")), highlightthickness=0, bd=0)
        self._text = text
        self._span = (0.0, 1.0)  # the part of the text that is in view, top and bottom
        self._held = 0.0  # where on the thumb the mouse took hold of it
        text.configure(yscrollcommand=self.set)
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)

    def set(self, first: Any, last: Any) -> None:
        self._span = (float(first), float(last))
        self._draw()

    def _thumb(self) -> tuple[float, float]:
        high = self.winfo_height()
        top = self._span[0] * high
        return top, max(top + px(28), self._span[1] * high)

    def _draw(self) -> None:
        self.delete("all")
        if self._span[1] - self._span[0] >= 0.999:
            return
        wide = int(self.cget("width"))
        top, bottom = self._thumb()
        half = wide / 2
        self.create_line(
            half, top + half, half, bottom - half, fill=AXIS, width=wide, capstyle="round"
        )

    def _press(self, event: Any) -> None:
        top, bottom = self._thumb()
        if top <= event.y <= bottom:
            self._held = event.y - top
        else:  # a click beside the thumb brings its middle there
            self._held = (bottom - top) / 2
            self._drag(event)

    def _drag(self, event: Any) -> None:
        self._text.yview_moveto((event.y - self._held) / max(1, self.winfo_height()))


LOG_TITLE = "What's new"
LOG_MAX_HEIGHT = 430  # the list's height at most; a longer log is scrolled


class LogWindow:
    """The "What's new" window: the versions newest first, each with its date and its
    points, and the version this folder has marked. One button: Close."""

    def __init__(
        self,
        root: tk.Tk,
        releases: Sequence[Release],
        installed: str,
        on_close: Callable[[], None],
        *,
        modal: bool = True,
    ) -> None:
        self._on_close = on_close
        self.window = window = tk.Toplevel(root, bg=PAGE)
        window.withdraw()  # shown once it is built, sized and in its place
        window.title(LOG_TITLE)
        window.resizable(False, False)
        window.transient(root)
        dress_window(window)
        outer = tk.Frame(window, bg=PAGE)
        outer.pack(padx=px(22), pady=(px(18), px(18)))
        tk.Frame(outer, bg=PAGE, width=px(WIDTH), height=1).pack()  # holds the width
        tk.Label(outer, text=LOG_TITLE, bg=PAGE, fg=INK, font=(FONT_BOLD, 16)).pack(anchor="w")
        under = f"This PC has version {installed}" if installed else "Version by version"
        tk.Label(outer, text=under, bg=PAGE, fg=MUTED, font=(FONT, 9)).pack(
            anchor="w", pady=(0, px(14))
        )
        box = card(outer)
        box.pack(fill="x")
        self.hold = tk.Frame(box, bg=SURFACE, width=px(WIDTH - 14), height=px(120))
        self.hold.pack(padx=(px(6), px(4)), pady=px(8))
        self.hold.pack_propagate(False)
        self.text = tk.Text(
            self.hold, bg=SURFACE, fg=INK_2, bd=0, relief="flat", highlightthickness=0,
            font=(FONT, 10), wrap="word", padx=px(14), pady=px(8), takefocus=0, cursor="arrow",
            insertwidth=0, selectbackground=AXIS, selectforeground=INK,
            inactiveselectbackground=AXIS,
        )  # fmt: skip
        thumb = ScrollThumb(self.hold, self.text)
        thumb.pack(side="right", fill="y", pady=px(4))
        self.text.pack(side="left", fill="both", expand=True)
        self._fill(releases, installed)
        RoundButton(outer, "Close", self.close, pad_x=28).pack(anchor="e", pady=(px(14), 0))
        window.protocol("WM_DELETE_WINDOW", self.close)
        for key in ("<Escape>", "<Return>"):
            window.bind(key, lambda _event: self.close())
        self._place(root)
        with contextlib.suppress(tk.TclError):
            window.deiconify()
            window.lift()
            window.focus_set()
            if modal:  # the home screen waits behind it
                window.grab_set()

    def _fill(self, releases: Sequence[Release], installed: str) -> None:
        text = self.text
        hang = px(16)  # a point's later lines start under its first word
        text.tag_configure("version", font=(FONT_BOLD, 11), foreground=INK, spacing1=px(4))
        text.tag_configure("date", font=(FONT, 9), foreground=MUTED)
        text.tag_configure("here", font=(FONT_BOLD, 9), foreground=GOOD)
        text.tag_configure(
            "point", lmargin1=px(2), lmargin2=px(2) + hang, spacing1=px(5), tabs=(px(2) + hang,)
        )
        text.tag_configure("gap", font=(FONT, 6), spacing1=px(8))
        for index, release in enumerate(releases):
            if index:
                text.insert("end", "\n", "gap")
            text.insert("end", f"Version {release.version}", "version")
            if date_words(release.date):
                text.insert("end", f"   {date_words(release.date)}", "date")
            if installed and release.version == installed:
                text.insert("end", "   On this PC", "here")
            text.insert("end", "\n")
            for point in release.points:
                text.insert("end", f"•\t{point}\n", "point")
        text.delete("end-2c", "end-1c")  # no empty line after the last point
        text.configure(state="disabled")

    def _place(self, root: tk.Tk) -> None:
        """Give the list the height of its text (up to a limit) and put the window over
        the main one, on the screen."""

        window = self.window
        high = px(LOG_MAX_HEIGHT)
        with contextlib.suppress(tk.TclError, ValueError):
            # Only a window that is shown has its real width, and the text's lines can
            # only be counted at that width. So it is first shown far outside the screen.
            window.geometry("+30000+30000")
            window.deiconify()
            window.update()
            count = ("count", "-update", "-ypixels", "1.0", "end")
            needed = int(self.text.tk.call(self.text, *count))
            if self.text.winfo_width() >= px(WIDTH) // 2:  # else the count means nothing
                high = min(high, needed + 2 * px(8) + px(6))
        self.hold.configure(height=high)
        window.update_idletasks()
        left = root.winfo_x() + (root.winfo_width() - window.winfo_reqwidth()) // 2
        top = root.winfo_y() + px(36)
        room = root.winfo_screenheight() - window.winfo_reqheight() - px(90)
        if 0 <= root.winfo_y() < root.winfo_screenheight():  # the main window's screen
            top = max(0, min(top, room))
        window.geometry(f"+{max(0, left)}+{top}")

    def lift(self) -> None:
        with contextlib.suppress(tk.TclError):
            self.window.lift()
            self.window.focus_set()

    def close(self) -> None:
        with contextlib.suppress(tk.TclError):
            self.window.grab_release()
            self.window.destroy()
        self._on_close()


def alive(process: Any) -> bool:
    return process is not None and process.poll() is None


class Starter:
    """The AI Trainer window.

    With ``live`` off the window only shows what it is told: it starts no program, asks
    nothing of TICK or the website and writes no file (the picture mode uses that).
    """

    def __init__(
        self,
        root: tk.Tk,
        folder: Folder,
        *,
        live: bool = True,
        setup_launch: Launch | None = None,
        tick_check: Callable[[], bool] = tick_answers,
        tick_finder: Callable[[], str] = find_tick_program,
    ) -> None:
        global _SCALE, MONO
        self.root = root
        self.folder = folder
        self.live = live
        self._setup_launch = setup_launch
        self._tick_check = tick_check
        self._tick_finder = tick_finder
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.closing = threading.Event()
        self.memory = starter_file(folder)
        # The setup.
        self.setup: SetupRun | None = None
        self.setup_note = ""
        self.failed_lines: list[str] = []
        # The home screen.
        self.version = version_of(folder)
        self.pc_detail = pc_words(read_json(folder.path("this-pc.json")))
        self.tick_running: bool | None = None
        self.plugins = plugin_state(folder)  # the game plugins (only read, never written here)
        self.update = UpdateLook(ABSENT)
        self.updated = False
        self.changes = read_changes(folder)  # the update log, newest version first
        self.log_window: LogWindow | None = None
        self.check_failed = False
        self.job: Job | None = None
        self.job_kind = ""
        self.panel_process: Any = None
        self.panel_started = 0.0
        self.link_process: Any = None
        self.tick_process: Any = None
        self.tick_started = 0.0
        self._asking = False
        self._making_shortcut = False
        self._watching = False
        self.face = ""
        self.details_open = False
        self._detail_count = 0
        self._timer = ""  # the window's clock
        self._ticks = 0
        self._line_action: Callable[[], None] | None = None  # what a click on the line does
        self._line_held = False  # the line stays until the person does something

        _PICTURES.clear()
        with contextlib.suppress(tk.TclError):
            _SCALE = max(1.0, root.winfo_fpixels("1i") / 96.0)
            families = set(tkfont.families(root))
            MONO = next(
                (name for name in ("Cascadia Mono", "Consolas") if name in families), "Courier"
            )
        self._build()
        self.show("home" if is_set_up(folder) else "welcome")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        if live:
            self._timer = self.root.after(TICK_MS, self._tick)

    # ================================================================ layout

    def _build(self) -> None:
        root = self.root
        root.title(APP_TITLE)
        root.configure(bg=PAGE)
        root.resizable(False, False)
        dress_window(root)
        outer = tk.Frame(root, bg=PAGE)
        outer.pack(padx=px(22), pady=(px(18), px(18)))
        tk.Frame(outer, bg=PAGE, width=px(WIDTH), height=1).pack()  # holds the width
        bar = tk.Frame(outer, bg=PAGE)
        bar.pack(fill="x", pady=(0, px(14)))
        logo = self._logo(bar)
        if logo is not None:
            logo.pack(side="left", padx=(0, px(12)))
        names = tk.Frame(bar, bg=PAGE)
        names.pack(side="left")
        tk.Label(names, text=APP_TITLE, bg=PAGE, fg=INK, font=(FONT_BOLD, 16)).pack(anchor="w")
        tk.Label(names, text="Trackmania AI", bg=PAGE, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
        self.body = tk.Frame(outer, bg=PAGE)
        self.body.pack(fill="x")
        foot = tk.Frame(outer, bg=PAGE)
        foot.pack(fill="x", pady=(px(12), 0))
        self.details_link = link(foot, "Show details", self.toggle_details)
        self._line_fonts = (
            tkfont.Font(family=FONT, size=10),
            tkfont.Font(family=FONT, size=10, underline=True),
        )
        self.message = tk.Label(
            foot, text="", bg=PAGE, fg=INK_2, font=self._line_fonts[0], justify="left",
            anchor="w", wraplength=px(WIDTH - 100),
        )  # fmt: skip
        self.message.pack(side="left", fill="x")
        # The line can be a link (see ``say``): then it is underlined under the mouse.
        self.message.bind("<Enter>", lambda _event: self._line_lit(True))
        self.message.bind("<Leave>", lambda _event: self._line_lit(False))
        self.message.bind("<ButtonRelease-1>", lambda _event: self._line_clicked())
        self.details = tk.Text(
            outer, height=DETAIL_LINES, width=10, bg=SURFACE, fg=INK_2, bd=0, relief="flat",
            highlightthickness=1, highlightbackground=GRID, highlightcolor=GRID,
            font=(MONO, 9), wrap="word", padx=px(12), pady=px(8), takefocus=0, state="disabled",
            insertwidth=0, cursor="arrow",
        )  # fmt: skip

    def _logo(self, master: tk.Misc) -> tk.Label | None:
        """The trainer's icon as a picture; nothing when its file is missing."""

        name = "trackmania-ai-96.png" if _SCALE >= 1.75 else "trackmania-ai-48.png"
        try:
            image = tk.PhotoImage(master=master, file=str(ASSETS / name))
        except tk.TclError:
            return None
        _PICTURES[("logo",)] = image
        return tk.Label(master, image=image, bg=PAGE, bd=0)

    def show(self, face: str) -> None:
        """Put one of the faces in the window: welcome, working, failed or home."""

        self.face = face
        for child in self.body.winfo_children():
            child.destroy()
        if face == "home":
            self._build_home()
            self._refresh_home()
            self._start_watching()
        else:
            self._build_setup(face)
            self.say(WELCOME_HINT if face == "welcome" else "", quiet=True)
        self._keep_on_screen()

    def _keep_on_screen(self) -> None:
        """Move the window up when it has grown past the bottom of the screen (a face
        with more on it, or the details opened)."""

        root = self.root
        with contextlib.suppress(tk.TclError):
            root.update_idletasks()
            if root.state() != "normal":
                return
            left, top = root.winfo_x(), root.winfo_y()
            high = root.winfo_screenheight()
            if not (0 <= left < root.winfo_screenwidth() and 0 <= top < high):
                return  # on another screen: its size is not known here
            # Room for the window's title bar and the taskbar.
            over = top + root.winfo_reqheight() + px(90) - high
            if over > 0 and top > 0:
                root.geometry(f"+{left}+{max(0, top - over)}")

    def _heading(self, master: tk.Misc, text: str, light: str | None = None) -> None:
        row = tk.Frame(master, bg=SURFACE)
        row.pack(fill="x", padx=px(20), pady=(px(18), px(8)))
        if light:
            size = px(22)
            dot = picture(
                row, ("dot", size, light, SURFACE), lambda: dot_pixels(size, light, SURFACE)
            )
            tk.Label(row, image=dot, bg=SURFACE, bd=0).pack(side="left", padx=(0, px(8)))
        tk.Label(row, text=text, bg=SURFACE, fg=INK, font=(FONT_BOLD, 13)).pack(side="left")

    def _build_setup(self, face: str) -> None:
        box = card(self.body)
        box.pack(fill="x")
        wrap = px(WIDTH - 44)
        if face == "working":
            self._heading(box, "Setting up this PC")
            line = tk.Frame(box, bg=SURFACE)
            line.pack(fill="x", padx=px(20))
            self.step_label = tk.Label(
                line, text=STARTING_WORDS, bg=SURFACE, fg=INK, font=(FONT, 10), anchor="w"
            )
            self.step_label.pack(side="left")
            self.time_label = tk.Label(line, text="", bg=SURFACE, fg=MUTED, font=(FONT, 9))
            self.time_label.pack(side="right")
            self.bar = ProgressBar(box)
            self.bar.pack(fill="x", padx=px(20), pady=(px(10), px(12)))
            tk.Label(box, text=WORKING_NOTE, bg=SURFACE, fg=MUTED, font=(FONT, 9), anchor="w").pack(
                fill="x", padx=px(20), pady=(0, px(18))
            )
            under = tk.Frame(self.body, bg=PAGE)
            under.pack(fill="x", pady=(px(12), 0))
            self.stop_button = RoundButton(
                under, "Stop", self.stop_setup, RAISED, fg=INK_2, size=9, pad_x=14, pad_y=6
            )
            self.stop_button.pack(side="right")
            return
        if face == "failed":
            self._heading(box, "Setup did not finish", CRITICAL)
            tk.Label(
                box, text="The last lines it printed:", bg=SURFACE, fg=MUTED, font=(FONT, 9),
                anchor="w",
            ).pack(fill="x", padx=px(20))  # fmt: skip
            tk.Label(
                box, text="\n".join(self.failed_lines) or "(it printed nothing)", bg=RAISED,
                fg=INK_2, font=(MONO, 9), justify="left", anchor="w", wraplength=wrap - px(24),
                padx=px(12), pady=px(10),
            ).pack(fill="x", padx=px(20), pady=(px(8), px(20)))  # fmt: skip
            words = "Try again"
        else:
            self._heading(box, "Welcome")
            tk.Label(
                box, text=WELCOME_WORDS, bg=SURFACE, fg=INK_2, font=(FONT, 10), justify="left",
                anchor="w", wraplength=wrap,
            ).pack(fill="x", padx=px(20), pady=(0, px(8 if self.setup_note else 20)))  # fmt: skip
            if self.setup_note:
                tk.Label(
                    box, text=self.setup_note, bg=SURFACE, fg=WARNING, font=(FONT, 10),
                    justify="left", anchor="w", wraplength=wrap,
                ).pack(fill="x", padx=px(20), pady=(0, px(20)))  # fmt: skip
            words = "Set up this PC"
        self.primary = RoundButton(
            self.body, words, self.start_setup, BLUE, size=11, pad_y=13, width=px(WIDTH)
        )
        self.primary.pack(pady=(px(14), 0))

    def _build_home(self) -> None:
        box = card(self.body)
        box.pack(fill="x")
        small = {"size": 9, "pad_x": 13, "pad_y": 6}
        self.pc_row = StatusRow(box)
        self.pc_row.pack(fill="x", pady=(px(4), 0))
        self.check_button = RoundButton(self.pc_row.side, "Check this PC", self.check_pc, **small)
        self.check_button.pack(side="right")
        tk.Frame(box, bg=GRID, height=1).pack(fill="x", padx=px(16))
        self.tick_row = StatusRow(box)
        self.tick_row.pack(fill="x")
        self.tick_button = RoundButton(self.tick_row.side, "Start TICK", self.start_tick, **small)
        self.tick_button.pack(side="right")
        link(self.tick_row.side, "Get TICK", self.get_tick).pack(side="right", padx=(0, px(12)))
        tk.Frame(box, bg=GRID, height=1).pack(fill="x", padx=px(16))
        self.plugin_row = StatusRow(box)
        self.plugin_row.pack(fill="x")
        self.plugin_button = RoundButton(
            self.plugin_row.side, "Install plugins", self.put_plugins_in_place, **small
        )
        self.openplanet_link = link(self.plugin_row.side, "Get Openplanet", self.get_openplanet)
        self.version_line = tk.Frame(box, bg=GRID, height=1)
        self.version_row = StatusRow(box)
        self.update_button = RoundButton(
            self.version_row.side, "Update", self.update_now, BLUE, **small
        )
        self.news_link = link(self.version_row.side, LOG_TITLE, self.show_log)
        self.notes_tip = Tip(self.version_row.more)  # all of an offer's words, when cut
        tk.Frame(box, bg=SURFACE, height=px(4)).pack(side="bottom")
        self.primary = RoundButton(
            self.body, "Open the control panel", self.open_panel, BLUE, size=11, pad_y=13,
            width=px(WIDTH),
        )  # fmt: skip
        self.primary.pack(pady=(px(14), 0))
        lower = tk.Frame(self.body, bg=PAGE)
        lower.pack(fill="x", pady=(px(10), 0))
        half = (px(WIDTH) - px(10)) // 2
        self.link_button = RoundButton(
            lower, "Link this PC to the website", self.link_pc, width=half
        )
        self.link_button.pack(side="left")
        self.shortcut_button = RoundButton(
            lower, "Put a shortcut on the Desktop", self.make_shortcut, width=half
        )
        self.shortcut_button.pack(side="right")

    def _refresh_home(self) -> None:
        """Bring the home screen's lights and buttons in line with what is known."""

        if self.face != "home":
            return
        self.pc_row.show(GOOD, "This PC is set up", self.pc_detail)
        self.tick_row.show(*tick_words(self.tick_running))
        self.plugin_row.show(*plugin_words(self.plugins))
        self.plugin_button.pack_forget()
        self.openplanet_link.pack_forget()
        if self.plugins in (PLUGINS_MISSING, PLUGINS_OLD):
            words = "Install plugins" if self.plugins == PLUGINS_MISSING else "Update plugins"
            self.plugin_button.change(text=words, enabled=not self.updated)
            self.plugin_button.pack(side="right")
        elif self.plugins == PLUGINS_NO_OPENPLANET:
            self.openplanet_link.pack(side="right")
        shown = bool(self.version) or self.update.state not in (ABSENT, OFF) or self.updated
        if shown and not self.version_row.winfo_manager():
            self.version_line.pack(fill="x", padx=px(16))
            self.version_row.pack(fill="x")
        offer = self.update.state == NEWER and not self.updated
        if shown:
            # What is new in an offered version, on two lines at most (all of it is in the
            # tip under the mouse and in the question before the update).
            row = self.version_row
            notes, cut = fit_lines(
                self.update.notes if offer else "", px(WIDTH - 70), row.more_font.measure
            )
            row.show(*version_words(self.version, self.update, self.updated), notes)
            self.notes_tip.text = self.update.notes if cut else ""
        # From the right: the Update button while a version is on offer, then the link to
        # the update log while there is one.
        self.update_button.pack_forget()
        self.news_link.pack_forget()
        if offer:
            self.update_button.pack(side="right")
        if self.changes:
            self.news_link.pack(side="right", padx=(0, px(12) if offer else 0))
        busy = self.job is not None
        self.check_button.change(
            text="Set up again" if self.check_failed else "Check this PC",
            enabled=not busy and not self.updated,
        )
        self.update_button.change(enabled=not busy)
        for button in (self.tick_button, self.link_button, self.shortcut_button):
            button.change(enabled=not self.updated)
        if self.updated:
            self.primary.change(text="Close", command=self.on_close)

    # ================================================================ words and details

    def say(
        self,
        text: str,
        *,
        quiet: bool = False,
        action: Callable[[], None] | None = None,
        held: bool = False,
    ) -> None:
        """Show one sentence below the buttons: what the last click led to, or (quiet)
        what to do next. With ``action`` the sentence is a link that does that when it is
        clicked. ``held`` keeps it there until the person does something (the hint about
        what to do next does not take its place)."""

        self._line_action = action
        self._line_held = held
        self.message.configure(
            text=text, fg=BLUE if action else MUTED if quiet else INK_2,
            cursor="hand2" if action else "", font=self._line_fonts[0],
        )  # fmt: skip

    def _line_lit(self, under_mouse: bool) -> None:
        lined = under_mouse and self._line_action is not None
        self.message.configure(font=self._line_fonts[1 if lined else 0])

    def _line_clicked(self) -> None:
        if self._line_action is not None:
            self._line_action()

    def hint(self) -> None:
        """Say what to do next on the home screen, unless something is being worked on
        or a line is there that waits for the person."""

        if self.face == "home" and self.job is None and not self.updated and not self._line_held:
            self.say(home_hint(self.tick_running), quiet=True)

    def show_log(self) -> None:
        """Open the "What's new" window; there is only ever one."""

        if self.log_window is not None:
            self.log_window.lift()
            return
        if self.live:
            self.changes = read_changes(self.folder)  # the file as it is now
        if not self.changes:
            return
        self.log_window = LogWindow(
            self.root, self.changes, self.version, self._log_closed, modal=self.live
        )

    def _log_closed(self) -> None:
        self.log_window = None
        if self._line_action == self.show_log:  # the "see what's new" line has done its job
            self._line_held = False
            self.say("")
            self.hint()

    def _note_version(self) -> None:
        """Once per version: remember which version this folder has, and when it is
        another one than last time say so in the line at the bottom (a link to the update
        log). A first start with nothing remembered only remembers."""

        seen = seen_version(self.memory)
        if not self.version or seen == self.version:
            return
        notice = version_notice(self.version, seen, bool(self.changes))
        remember(self.memory, seen_version=self.version)
        if notice:
            wants_log = bool(self.changes) and notice.endswith("See what's new.")
            self.say(notice, action=self.show_log if wants_log else None, held=True)

    def add_details(self, lines: Sequence[str]) -> None:
        """Add printed lines to the details area."""

        if not lines:
            return
        if not self._detail_count:
            self.details_link.pack(side="right", anchor="n")
        self._detail_count += len(lines)
        self.details.configure(state="normal")
        self.details.insert("end", "".join(line + "\n" for line in lines))
        extra = self._detail_count - LINES_KEPT
        if extra > 0:
            self.details.delete("1.0", f"{extra + 1}.0")
            self._detail_count -= extra
        self.details.see("end")
        self.details.configure(state="disabled")

    def toggle_details(self, open_: bool | None = None) -> None:
        """Show or hide the lines the programs printed."""

        wanted = (not self.details_open) if open_ is None else open_
        if wanted == self.details_open:
            return
        self.details_open = wanted
        self.details_link.configure(text="Hide details" if wanted else "Show details")
        if wanted:
            self.details.pack(fill="x", pady=(px(10), 0))
            self.details.see("end")
            self._keep_on_screen()
        else:
            self.details.pack_forget()

    # ================================================================ the setup

    def start_setup(self) -> None:
        """Run the folder's setup out of sight and show how far it is."""

        if self.setup is not None and self.setup.state == WORKING:
            return
        launch = self._setup_launch
        if launch is None:
            if not Path(self.folder.setup_file()).is_file():
                self.say(f"{Path(self.folder.setup_file()).name} is missing from this folder.")
                return
            launch = self.folder.setup()
        self.setup_note = ""
        self.check_failed = False
        self.say("")
        self.setup = SetupRun(launch)
        self.show("working")
        self.setup.start()

    def stop_setup(self) -> None:
        """The Stop button: end the setup after asking."""

        run = self.setup
        if run is None or run.state != WORKING or run.job.stopped:
            return
        if not messagebox.askyesno(
            APP_TITLE, "Stop the setup?\n\nYou can start it again later.", parent=self.root
        ):
            return
        # The question was open for a while: the setup may have ended in the meantime.
        if run.state != WORKING or self.face != "working":
            return
        self.stop_button.change(enabled=False)
        self.step_label.configure(text="Stopping ...")
        threading.Thread(target=run.stop, daemon=True, name="starter-stop").start()

    def _follow_setup(self) -> None:
        run = self.setup
        if run is None or self.face != "working":
            return
        self.add_details(run.job.take_new())
        if not run.job.stopped:
            self.step_label.configure(text=run.progress.words())
        self.time_label.configure(text=minutes_words(run.minutes()))
        self.bar.set(run.progress.fraction())
        state = run.state
        if state == WORKING:
            return
        self.add_details(run.job.take_new())
        if state == DONE and is_set_up(self.folder):
            self.pc_detail = pc_words(read_json(self.folder.path("this-pc.json")))
            self.version = version_of(self.folder)
            self.show("home")
            self.say(NEXT_WORDS)
        elif state == STOPPED:
            self.setup_note = STOPPED_NOTE
            self.show("welcome")
        else:
            self.failed_lines = run.progress.last_lines()
            if state == DONE:
                self.failed_lines.append("The setup ended, but this PC is still not set up.")
            self.show("failed")

    # ================================================================ the home screen's jobs

    def _start_watching(self) -> None:
        """Start the looks that run beside the window: at TICK every few seconds, and
        once for a newer version."""

        if not self.live or self._watching:
            return
        self._watching = True
        self._note_version()
        threading.Thread(target=self._watch_tick, daemon=True, name="starter-tick").start()
        if not has_updater(self.folder):
            self.update = UpdateLook(ABSENT)
        elif not update_look_wanted(self.folder):
            self.update = UpdateLook(OFF)
        else:
            self.update = UpdateLook(LOOKING)
            threading.Thread(
                target=self._look_for_update, daemon=True, name="starter-update"
            ).start()
        self._refresh_home()

    def _watch_tick(self) -> None:
        searched = -TICK_FIND_EVERY_S
        while not self.closing.is_set():
            running = self._tick_check()
            program = ""
            now = time.monotonic()
            if running and now - searched >= TICK_FIND_EVERY_S:
                searched = now
                program = self._tick_finder()
            self.events.put(("tick", (running, program)))
            self.closing.wait(TICK_EVERY_S)

    def _look_for_update(self) -> None:
        self.events.put(("update", look_for_update(self.folder)))

    def start_tick(self) -> None:
        """Start TICK's program. The first time the person shows where it is."""

        if self.tick_running:
            self.say("TICK is already running.")
            return
        if alive(self.tick_process) and time.monotonic() - self.tick_started < TICK_START_GRACE_S:
            self.say("TICK is starting. Give it a moment.")
            return
        if self._asking:
            return
        windows = self.folder.windows
        program = remembered_tick(self.memory)
        problem = tick_program_problem(program, windows=windows)
        if problem:
            program = self._ask_for_tick(problem if program else "")
            if not program:
                return
        try:
            self.tick_process = spawn(self.folder.tick(program), windows=windows)
        except OSError as exc:
            self.say(f"TICK could not be started: {exc}")
            return
        self.tick_started = time.monotonic()
        self.say("Starting TICK ...")

    def _ask_for_tick(self, problem: str) -> str:
        """Let the person choose TICK's program and remember it; "" when they did not."""

        self._asking = True
        try:
            self.say(
                f"{problem} Choose it again." if problem
                else "Choose TICK's program once. It is remembered."
            )  # fmt: skip
            options: dict[str, Any] = {"parent": self.root, "title": "Choose TICK's program"}
            options["filetypes"] = (
                [("Programs", "*.exe")] if self.folder.windows else [("All files", "*")]
            )
            usual = usual_tick_folder(self.folder)
            if usual:
                options["initialdir"] = usual
            chosen = filedialog.askopenfilename(**options)
        finally:
            self._asking = False
        if not chosen:
            self.say("No program was chosen. Not installed yet? 'Get TICK' opens its page.")
            return ""
        chosen = os.path.normpath(chosen)
        problem = tick_program_problem(chosen, windows=self.folder.windows)
        if problem:
            self.say(problem)
            return ""
        remember_tick(self.memory, chosen, FROM_CHOSEN)
        return chosen

    def get_tick(self) -> None:
        """Open TICK's own page in the browser. TICK is never downloaded from here."""

        if self.live:
            webbrowser.open(TICK_PAGE)
            self.say("TICK's page opened in the browser.")

    def get_openplanet(self) -> None:
        """Open Openplanet's download page (on Linux its page on running under Wine).
        Openplanet is never downloaded from here."""

        if not self.live:
            return
        if self.folder.windows:
            webbrowser.open(OPENPLANET_PAGE)
            self.say(
                "Openplanet's page opened. Its installer asks where the game is; start the game "
                "once afterwards, then install the plugins here."
            )
        else:
            webbrowser.open(OPENPLANET_LINUX_PAGE)
            self.say(
                "Openplanet's Linux page opened: it says how to install it into the game's Wine "
                "folder. Start the game once afterwards, then install the plugins here."
            )

    def put_plugins_in_place(self) -> None:
        """Copy the game plugins into Openplanet's Plugins folder, after asking."""

        if not self.live or self.plugins not in (PLUGINS_MISSING, PLUGINS_OLD):
            return
        question = plugin_question(windows=self.folder.windows)
        if not messagebox.askyesno(APP_TITLE, question, parent=self.root):
            return
        try:
            install_plugins(self.folder)
        except OSError as exc:
            self.say(f"The plugins were not installed: {exc}")
            return
        self.plugins = plugin_state(self.folder)
        self._refresh_home()
        self.say(
            "Plugins installed. In the game: F3, Openplanet > Signature Mode > Developer, then "
            "load them from the Developer menu (or restart the game)."
        )

    def open_panel(self) -> None:
        """Open the control panel beside the starter."""

        if alive(self.panel_process):
            self.say("The control panel is already open.")
            return
        try:
            self.panel_process = spawn(self.folder.control_panel(), windows=self.folder.windows)
        except OSError as exc:
            self.say(f"The control panel could not be opened: {exc}")
            return
        self.panel_started = time.monotonic()
        self.say("The control panel is opening ...")

    def link_pc(self) -> None:
        """Open the window that links this PC to the website."""

        if alive(self.link_process):
            self.say("The linking window is already open.")
            return
        launch = self.folder.panel_link(() if self.folder.windows else find_terminal())
        if launch is None:
            self.say("No terminal program was found. In a terminal here, run: bash panel_link.sh")
            return
        try:
            self.link_process = spawn(launch, windows=self.folder.windows)
        except OSError as exc:
            self.say(f"The linking window could not be opened: {exc}")
            return
        self.say("A window opened for linking this PC. Follow what it says there.")

    def check_pc(self) -> None:
        """Look at this PC and at what the setup installed; after a failed look the same
        button offers the setup again."""

        if self.job is not None:
            return
        if self.check_failed:
            if messagebox.askyesno(
                APP_TITLE,
                "Run the setup again?\n\nIt installs the trainer's packages again. Your runs "
                "and maps are not touched.",
                parent=self.root,
            ):
                self.start_setup()
            return
        self._start_job("check", self.folder.check(), "Checking this PC ...")

    def update_now(self) -> None:
        """Put the newer version in place, after asking."""

        if self.job is not None or self.update.state != NEWER or not has_updater(self.folder):
            return
        if alive(self.panel_process) or alive(self.link_process):
            self.say("Close the control panel and the linking window first, then press Update.")
            return
        if not messagebox.askyesno(APP_TITLE, update_question(self.update), parent=self.root):
            return
        words = f"Updating to version {self.update.version} ..."
        self._start_job("update", self.folder.update_apply(), words)

    def _start_job(self, kind: str, launch: Launch, words: str) -> None:
        self.job_kind = kind
        self.job = Job(launch, windows=self.folder.windows)
        self.add_details(["", f"--- {words}"])
        self.say(words)
        self._refresh_home()
        self.job.start()

    def _follow_job(self) -> None:
        job = self.job
        if job is None:
            return
        self.add_details(job.take_new())
        if not job.ended:
            return
        self.add_details(job.take_new())
        self.job = None
        fine = job.exit_code == 0
        if self.job_kind == "check":
            self.check_failed = not fine
            self.say(
                "The check is done: what the trainer needs is installed." if fine
                else "The check found a problem. The details say what; 'Set up again' may fix it."
            )  # fmt: skip
            self.toggle_details(True)
        elif fine:
            self.updated = True
            self.version = version_of(self.folder)
            self.changes = read_changes(self.folder)  # the new version's own log
            self.say("Updated. Close this window and open AI Trainer again.")
        else:
            self.say("Not updated. The details say why.")
            self.toggle_details(True)
        self._refresh_home()

    def make_shortcut(self) -> None:
        """Put a shortcut to the start file on the Desktop. Only this click does that."""

        if self._making_shortcut:
            return
        self._making_shortcut = True
        self.say("Making the shortcut ...")

        def work() -> None:
            self.events.put(("shortcut", make_desktop_shortcut(self.folder)))

        threading.Thread(target=work, daemon=True, name="starter-shortcut").start()

    # ================================================================ the clock and the end

    def _tick(self) -> None:
        """Take in what the threads found and what the jobs printed. Runs several times
        a second; nothing in it waits."""

        if self.closing.is_set():
            return
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            self._take(kind, value)
        self._follow_setup()
        self._follow_job()
        self._ticks += 1
        # The setup can also be run by hand (SETUP.cmd): then the home screen is due.
        waiting = self._ticks % 15 == 0 and self.face in ("welcome", "failed")
        if waiting and is_set_up(self.folder):
            self.pc_detail = pc_words(read_json(self.folder.path("this-pc.json")))
            self.show("home")
        # Openplanet may have been installed, or the plugins copied by hand, meanwhile.
        if self._ticks % 25 == 0 and self.face == "home":
            plugins = plugin_state(self.folder)
            if plugins != self.plugins:
                self.plugins = plugins
                self._refresh_home()
        if self.panel_process is not None and self.panel_process.poll() not in (None, 0):
            if time.monotonic() - self.panel_started < 20.0:
                self.say("The control panel closed right away. 'Check this PC' may say why.")
            self.panel_process = None
        self._timer = self.root.after(TICK_MS, self._tick)

    def _take(self, kind: str, value: Any) -> None:
        if kind == "tick":
            running, program = value
            if program and program != remembered_tick(self.memory):
                # A running TICK shows where its program is: remembered for next time,
                # also in place of an older one (TICK moves when it updates itself).
                remember_tick(self.memory, program, FROM_RUNNING)
            if running != self.tick_running:
                self.tick_running = running
                self._refresh_home()
                self.hint()
        elif kind == "update":
            self.update = value
            self._refresh_home()
        elif kind == "shortcut":
            self._making_shortcut = False
            self.say(value[1])

    def on_close(self) -> None:
        """Close the window. A running setup is ended first, after asking; an update that
        is being put in place is never cut off."""

        if self.job is not None and self.job_kind == "update":
            messagebox.showinfo(
                APP_TITLE,
                "The update is being put in place.\n\nPlease wait until it is done.",
                parent=self.root,
            )
            return
        run = self.setup
        if run is not None and run.state == WORKING:
            if not messagebox.askyesno(
                APP_TITLE,
                "The setup is still running.\n\nStop it and close? You can start it again later.",
                parent=self.root,
            ):
                return
            run.stop()
        if self.job is not None:
            self.job.stop()
        self.closing.set()
        if self._timer:
            with contextlib.suppress(tk.TclError):
                self.root.after_cancel(self._timer)
        self.root.destroy()


# --------------------------------------------------------------------------------------
# Pictures of the window (for looking at its design; needs Pillow, nothing else does)
# --------------------------------------------------------------------------------------

PICTURE_STATES = ("first", "working", "failed", "home", "update", "updated", "whatsnew")
_MADE_UP_NOTES = (
    "The starter window now lists what each version brought (What's new), and shows what "
    "an offered update holds before you take it."
)
# The update log's fixed shape, for a picture taken where the folder has no CHANGES.md.
_MADE_UP_CHANGES = (
    "# What's new\n\n## 0.2 (2026-11-26)\n- A starter window, AI Trainer.\n"
    "- Updates at a click, from this version on.\n\n## 0.1 (2026-11-25)\n"
    "- The first version for other people's PCs.\n"
)
_MADE_UP_LINES = (
    "Making this folder's own Python environment (.venv) ...",
    "AI trainer: looking at this PC",
    "==================================",
    "System       Windows",
    "Python       3.12.16",
    "Processor    16 threads",
    "Memory       32 GB",
    "Graphics     NVIDIA GeForce RTX 4070",
    "",
    "Installing the trainer's packages into .venv (a few minutes) ...",
    "Collecting numpy<3,>=1.26",
    "Collecting tickgym<2,>=1.1",
    "Successfully installed numpy-2.3.4 pillow-12.0.0 psutil-7.1.3 tickgym-1.1.0",
    "Installing PyTorch 2.9.1 (cu128; a download of several GB) ...",
    "Collecting torch==2.9.1",
    "  Downloading torch-2.9.1+cu128-cp312-cp312-win_amd64.whl (3565.2 MB)",
)
_MADE_UP_FAILURE = (
    "ERROR: Could not find a version that satisfies the requirement numpy<3,>=1.26",
    "ERROR: No matching distribution found for numpy<3,>=1.26",
    "Installing the packages failed; the lines above say why (often: no internet).",
)


class _StillClock:
    """A clock for the picture: three minutes into the PyTorch step, and standing still."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


PICTURE_PLUGINS = {
    "found": "", "none": PLUGINS_NO_OPENPLANET, "missing": PLUGINS_MISSING,
    "old": PLUGINS_OLD, "installed": PLUGINS_INSTALLED,
}  # fmt: skip


def take_picture(out: Path, state: str, details: bool, plugins: str = "found") -> int:
    """Draw the window in one state with made-up status, save a picture of it and leave.
    Nothing real is started, asked or written. ``plugins`` shows the game plugins' line as
    found on this PC, or in one of its states."""

    try:
        from PIL import ImageGrab  # only this mode needs Pillow
    except ImportError:
        print("The picture mode needs the package Pillow; this Python does not have it.")
        return 1

    enable_dpi_awareness()
    root = tk.Tk()
    root.geometry("+80+60")
    app = Starter(root, Folder(str(PROJECT_ROOT)), live=False)
    app.pc_detail = "Trains on the graphics card, 10 cars at once"
    app.version = "0.2"
    app.changes = app.changes or parse_changes(_MADE_UP_CHANGES)
    if PICTURE_PLUGINS.get(plugins):
        app.plugins = PICTURE_PLUGINS[plugins]
    shown: tk.Tk | tk.Toplevel = root  # the window the picture is taken of
    if state == "first":
        app.show("welcome")
    elif state == "working":
        clock = _StillClock()
        run = SetupRun(Launch((), ""), clock=clock)
        for line in _MADE_UP_LINES:
            run.progress.feed(line)
        clock.now = 190.0
        app.setup = run
        app.show("working")
        app.step_label.configure(text=run.progress.words())
        app.time_label.configure(text=minutes_words(run.minutes()))
        app.add_details(_MADE_UP_LINES)
        root.update()
        app.bar.set(run.progress.fraction())
    elif state == "failed":
        app.failed_lines = list(_MADE_UP_FAILURE)
        app.add_details([*_MADE_UP_LINES[:11], *_MADE_UP_FAILURE])
        app.show("failed")
    else:
        newer = state == "update"
        app.tick_running = not newer
        app.update = UpdateLook(NEWER, "0.3", _MADE_UP_NOTES) if newer else UpdateLook(NONE_NEWER)
        app.show("home")
        app.hint()
        if state == "updated":  # the line that is said once after an update
            notice = version_notice(app.version, "0.1", bool(app.changes))
            app.say(notice, action=app.show_log, held=True)
        elif state == "whatsnew":
            app.show_log()
            if app.log_window is not None:
                shown = app.log_window.window
    if details:
        if not app._detail_count:
            app.add_details(_MADE_UP_LINES)
        app.toggle_details(True)
    end = time.monotonic() + 1.2
    while time.monotonic() < end:  # until it is drawn
        root.update()
        time.sleep(0.05)
    if WINDOWS:
        image = ImageGrab.grab(window=window_handle(shown))
    else:
        left, top = shown.winfo_rootx(), shown.winfo_rooty()
        image = ImageGrab.grab((left, top, left + shown.winfo_width(), top + shown.winfo_height()))
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print("saved", out, image.size, flush=True)
    root.destroy()
    return 0


# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--picture", metavar="OUT.png", type=Path,
        help="only draw the window with made-up status, save a picture of it and leave",
    )  # fmt: skip
    parser.add_argument("--state", choices=PICTURE_STATES, default="home")
    parser.add_argument("--details", action="store_true", help="picture: with the details open")
    parser.add_argument(
        "--plugins", choices=tuple(PICTURE_PLUGINS), default="found",
        help="picture: the game plugins' line as found on this PC, or in one of its states",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.picture is not None:
        return take_picture(args.picture, args.state, args.details, args.plugins)

    folder = Folder(str(PROJECT_ROOT))
    enable_dpi_awareness()
    set_app_identity()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"The AI Trainer window could not be opened: {exc}")
        return 1
    root.withdraw()  # shown once it is built and in its place
    only_one = OneAtATime(Path(folder.path("runs", "starter.lock")))
    if not only_one.take():
        messagebox.showinfo(APP_TITLE, "AI Trainer is already open.")
        root.destroy()
        return 0

    def report(*exc_info: Any) -> None:
        text = "".join(traceback.format_exception(*exc_info))
        with contextlib.suppress(OSError):
            ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
            with ERROR_LOG.open("a", encoding="utf-8") as handle:
                handle.write(f"--- {datetime.now().isoformat()}\n{text}\n")

    root.report_callback_exception = report  # type: ignore[assignment]
    Starter(root, folder)
    # In the middle of the screen, a little above the centre, and in front once: a window
    # started from a start file does not always come to the front by itself.
    root.update_idletasks()
    left = max(0, (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2)
    top = max(0, (root.winfo_screenheight() - root.winfo_reqheight()) // 3)
    root.geometry(f"+{left}+{top}")
    root.deiconify()

    def settle() -> None:
        with contextlib.suppress(tk.TclError):
            root.attributes("-topmost", False)

    with contextlib.suppress(tk.TclError):
        root.lift()
        root.attributes("-topmost", True)
        root.after(500, settle)
        root.focus_force()
    root.mainloop()
    only_one.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
