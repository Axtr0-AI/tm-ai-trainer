#!/usr/bin/env python3
"""Start, stop, inspect, or play the unattended QR-SAC "forever" trainer.

    train   drive and learn until stopped; every start resumes the latest saved state
    stop    ask a running trainer or play session to stop safely at its next decision
    status  print the latest saved status
    play    drive the current champion deterministically until stopped (no learning)
    set-timebase  change which clock charges an existing run's reward time (no driving)

Before ``train`` or ``play``: Trackmania must be running with the TMRL-TRAIN map loaded in
a local race, the TMRLSpeedrunBridge Openplanet plugin active, and the game window in the
foreground. Keep only one trainer or play session running at a time.

A run created with ``--backend tickgym --map <file.Map.Gbx>`` drives a headless tickgym gym
instead (TICK 3.0 running, ``pip install tickgym``). It needs no game window or gamepad, runs
faster than real time, and every later ``train`` or ``play`` of that run uses the gym again.

Adding ``--league-members N`` creates a league: N headless trainers that run at the same
time, one per CPU core, and share the fastest champion any of them finds. ``train``,
``stop``, ``status`` and ``play`` on the league's run name act on the whole league.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tmrl_speedrun.algorithms.iqn import DEFAULT_CONFIG as IQN_DEFAULT_CONFIG
from tmrl_speedrun.algorithms.iqn import (
    METHOD_IQN,
    METHOD_QRSAC,
    IQNError,
    IQNSettings,
    load_settings_file,
    network_differences,
    recipe_problems,
    settings_in,
    write_settings_file,
)
from tmrl_speedrun.algorithms.iqn import SETTINGS_FILE as IQN_SETTINGS_FILE
from tmrl_speedrun.algorithms.method_names import (
    ACTOR_CRITIC_METHODS,
    LEAGUE_METHODS,
    METHOD_CROSSQ,
    METHOD_PPO,
    METHOD_REDQ,
    TITLES,
)
from tmrl_speedrun.algorithms.method_names import DEFAULT_CONFIGS as METHOD_DEFAULT_CONFIGS
from tmrl_speedrun.algorithms.method_names import SETTINGS_FILES as METHOD_SETTINGS_FILES
from tmrl_speedrun.algorithms.ppo import DEFAULT_CONFIG as PPO_DEFAULT_CONFIG
from tmrl_speedrun.algorithms.ppo import SETTINGS_FILE as PPO_SETTINGS_FILE
from tmrl_speedrun.algorithms.ppo import PPOError, PPOSettings
from tmrl_speedrun.algorithms.ppo import load_settings_file as load_ppo_settings_file
from tmrl_speedrun.algorithms.ppo import recipe_problems as ppo_recipe_problems
from tmrl_speedrun.algorithms.ppo import write_settings_file as write_ppo_settings_file
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.explore_environment import ExploreEnvironment
from tmrl_speedrun.file_lock import try_lock
from tmrl_speedrun.forever_files import replace_file, retry_while_busy
from tmrl_speedrun.forever_league import (
    EXIT_INTERRUPTED,
    HEARTBEAT_FILE,
    RECIPES,
    SESSION_COMPLETED,
    SESSION_EXIT_CODES,
    SESSION_FAILED,
    SESSION_INTERRUPTED,
    SHARED_LEARNER_CONFIG,
    STALL_REASON,
    ControllerWatch,
    FileChampionBoard,
    FileRecordBoard,
    JumpWatch,
    LeagueAggregator,
    LeagueError,
    LeagueMember,
    LeagueSpec,
    LearnerWatch,
    MemberRecord,
    SharedLearnerSpec,
    check_compatible,
    default_members,
    fine_tune_too_long,
    fine_tuned_champion,
    read_champion_file,
    read_league_spec,
    read_member_record,
    record_league_spec,
    record_member,
    set_aside_records,
    touch,
    write_session_end,
)
from tmrl_speedrun.forever_training import (
    CHAMPION_ACTOR_FILE,
    RECORD_PROTOCOL,
    RUN_FILE,
    SESSION_LIMITS_FILE,
    STATE_BACKUP_FILE,
    STATE_FILE,
    STATUS_FILE,
    STOP_FILE,
    ForeverSettings,
    ForeverTrainer,
    LeagueLink,
    SessionLimits,
    StopSignal,
    nonfinish_protocol,
    read_run_config,
    read_run_timebase,
    record_run_timebase,
    sha256_file,
    write_run_config,
)
from tmrl_speedrun.kill_blocks import (
    KillBlockError,
    game_file,
    kill_blocks_from_json,
    line_warnings,
    openplanet_home,
    sync_with_game,
)
from tmrl_speedrun.lap_inputs import lap_recipe, line_laps
from tmrl_speedrun.networks import NETWORKS
from tmrl_speedrun.replay_budget import KILLED_EXIT_CODES, OUT_OF_MEMORY_WORDS
from tmrl_speedrun.safe_load import load_state
from tmrl_speedrun.scout import (
    LOSS_AHEAD_M,
    NO_DETOUR_PRACTICE_SHARE,
    PRACTICE_SHARE,
    SHARED_FOLDER,
    Detour,
    PracticeBook,
    SplitTimes,
    split_marks_for,
)
from tmrl_speedrun.shared_learner import (
    ADDRESS_FILE,
    DEFAULT_CAPACITY,
    LEARNER_STATE_BACKUP_FILE,
    LEARNER_STATE_FILE,
    LEARNER_STATUS_FILE,
    LEARNER_STOP_FILE,
    RemoteLearnerLink,
    race_spool_rows,
    read_learner_status,
)
from tmrl_speedrun.sight import SIGHTS, sight_dimension
from tmrl_speedrun.start_tries import StartTries
from tmrl_speedrun.this_pc import LEARNER_NONE, LEARNER_WSL, ThisPC, launcher
from tmrl_speedrun.tick_service import console_tail, outage_in, tick_answers
from tmrl_speedrun.tickgym_environment import (
    BACKEND_LIVE,
    BACKEND_TICKGYM,
    DEFAULT_STEERING,
    FULL_LOCK_STEERING,
    STEERING_MAPPINGS,
    FullLockSteering,
    TickGymEnvironment,
    TickGymSettings,
    read_run_backend,
    record_run_backend,
)
from tmrl_speedrun.timebase import (
    LEGACY_TIMEBASE,
    RACE_TIME_TIMEBASE,
    REWARD_DT_RACE_TIME_V1,
    REWARD_DT_RECEIVED_MONOTONIC_V1,
    TimebaseConfig,
    parse_timebase,
)
from tmrl_speedrun.tracks import (
    DEFAULT_TRACK_ID,
    TRACK_FILE,
    Track,
    TrackError,
    apply_track,
    list_tracks,
    read_run_track,
    read_track,
    record_run_track,
    write_track,
)
from tmrl_speedrun.trail import is_explore
from tmrl_speedrun.trail import read_state as read_trail_state
from tmrl_speedrun.weight_noise import DEFAULT_SIZES, WeightNoise, parse_sizes, sizes_text
from tmrl_speedrun.wsl_replay_cache import wsl_replay_folder

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "tmrl-train-qrsac-forever-v1.toml"
# New runs charge the reward's time terms with the game clock (docs/HOST_CLOCK_QUANTIZATION.md).
NEW_RUN_TIMEBASE = RACE_TIME_TIMEBASE
REWARD_DT_CHOICES = (REWARD_DT_RECEIVED_MONOTONIC_V1, REWARD_DT_RACE_TIME_V1)
RUNS_ROOT = PROJECT_ROOT / "runs" / "forever"
TRACKS_ROOT = PROJECT_ROOT / "tracks"
# Set (to anything) by a block trial (tools/auto_detour.py): its sessions use the track
# records as they are and neither read nor write the game plugin's kill-block file.
NO_GAME_KILL_BLOCKS_ENV = "TMRL_NO_GAME_KILL_BLOCKS"
# What this PC's setup found (this-pc.json; without it: a card that PyTorch reaches from WSL).
THIS_PC = ThisPC.load(PROJECT_ROOT)
# On a PC whose card PyTorch reaches only from WSL, the GPU learner runs in this one.
WSL_DISTRO = os.environ.get("TMRL_WSL_DISTRO", THIS_PC.wsl_distro)
WSL_GPU_WRAPPER = PROJECT_ROOT / "tools" / "wsl_rocm721_exec.sh"
SHARED_LEARNER_SCRIPT = PROJECT_ROOT / "tools" / "shared_learner.py"
# With a shared learner only a few cars test the driver; the rest never reach this count.
COLLECTOR_EVAL_EVERY = 1_000_000
LEARNER_STOP_WAIT_S = 120.0
# A learner still running when that wait is over is most likely still in its last save,
# whose replay (3.5-4.8 GB) can take minutes on a slow disk; ended there, it would lose the
# replay, and the next start would wait for 200,000 new rows. So it is given more time,
# looked at every LEARNER_SAVE_LOOK_S, for as long as what it writes keeps changing, up to
# LEARNER_SAVE_MAX_S more; only a learner whose files have not changed for
# LEARNER_SAVE_QUIET_S is taken to be stuck and ended. (One the league already found
# frozen while it ran is ended after the first wait.)
LEARNER_SAVE_LOOK_S = 15.0
LEARNER_SAVE_QUIET_S = 120.0
LEARNER_SAVE_MAX_S = 1200.0
# Where a learner that runs on this side keeps its replay between sessions, in the league's
# folder (tools/shared_learner.py, replay_cache_for); a learner in WSL keeps it in its Linux
# home folder, in a folder named after the league's whole folder as WSL sees it
# (wsl_replay_cache.py, from ``wsl_path``).
LEARNER_REPLAY_FOLDER = "learner-replay"
# The recipe whose progress-search settings a new track's reward line is checked with.
TRACK_CHECK_CONFIG = PROJECT_ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
LOCK_FILE = RUNS_ROOT / "driver.lock"
RUN_LOCK_FILE = "run.lock"
CHAMPION_LAP_INPUTS_FILE = "champion-lap-inputs.txt"
WARMUP_SAMPLES = 640_000
# At or above this many laps, play means "until stopped".
PLAY_UNTIL_STOPPED_LAPS = 10_000
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200
AUTO_POLISH_SCRIPT = PROJECT_ROOT / "tools" / "auto_polish.py"
AUTO_DETOUR_SCRIPT = PROJECT_ROOT / "tools" / "auto_detour.py"
LEAGUE_POLL_S = 0.5
# After TICK stops answering in the middle of a league: how long the league waits for it
# before it ends, how long a TICK that answers again is given before the cars restart, and
# how many such restarts one session makes at most.
TICK_WAIT_S = 3 * 3600.0
TICK_SETTLE_S = 5.0
TICK_RECOVERIES_PER_SESSION = 20
# The preserved source397b learner (see docs/AI_PROJECT_HANDOFF_2026-10-18.md).
DEFAULT_SOURCE = Path(
    r"\\wsl.localhost\Ubuntu-24.04\home\user\tmrl-runs"
    r"\qrsac-speed-vnext-independent-pedals-v1-pb-goal-history-window04-20261013"
    r"\checkpoints\learner-000001280477-000001280445-final.pt"
)
DEFAULT_SOURCE_SHA256 = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
CONSOLE_CLOSE_EVENTS = {2, 5, 6}  # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
# Native console callbacks must outlive their registration until the process exits.
_KEEP_ALIVE: list[Any] = []
# SetThreadExecutionState's flags: the PC stays awake, the screen may still turn off.
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
# Free space on the drives a league saves to (its own folder, and on a PC whose learner runs
# in WSL, the drive that holds WSL's disk). Below the first floor the league says so; below
# the second it stops while every car and the learner can still save, and a league is not
# started at all. A league with a shared learner needs the most: the learner's last save
# writes a replay of 3.5-4.8 GB, so its floors are FREE_SPACE_WARN_GB and
# FREE_SPACE_STOP_GB. A league whose cars each learn saves only the cars' own replays of
# 0.2-0.3 GB, each written in full beside the one before it, so its floors are set by its
# cars (``free_space_floors``: about 5 and 10 GB for 10 cars), never above those two.
FREE_SPACE_WARN_GB = 20.0
FREE_SPACE_STOP_GB = 10.0
FREE_SPACE_CAR_GB = 0.3
FREE_SPACE_MARGIN_GB = 2.0
FREE_SPACE_EVERY_S = 300.0
# What WSL's own commands keep about each installed Linux, on Windows.
WSL_REGISTRY_KEY = r"Software\Microsoft\Windows\CurrentVersion\Lxss"
# The keep-awake lock's program is started with the Popen this module was loaded with: tests
# stand in for the cars' and the learner's processes, and the lock is not one of those.
_LOCK_POPEN = subprocess.Popen


class KeepAwake:
    """Keep the PC from going to sleep while training runs, and let it sleep again after.

    Windows sleeps when nobody touches the PC, however busy its processor is, and a laptop
    left to train overnight would lose most of the night. On Windows this holds a
    ``SetThreadExecutionState`` request for the system (not the screen, which may still
    turn off) on the calling thread, cleared by :meth:`stop`; it lapses by itself if the
    process ends. On Linux it holds a ``systemd-inhibit`` lock for sleep and idle, which
    ends when this process does, since the lock's program waits on this process's pipe.
    Where neither works, training goes on and the message says what to set by hand.
    """

    # What holds the lock on Linux: systemd-inhibit, running a program that waits until this
    # process closes its pipe (or ends).
    INHIBIT_ARGUMENTS = (
        "--what=sleep:idle", "--who=TM AI Trainer", "--why=Training the AI", "--mode=block",
        "cat",
    )  # fmt: skip
    # How long a lock that the system refuses takes to end by itself (systemd-inhibit says
    # no at once); still running after this, it holds.
    SETTLE_S = 0.5

    def __init__(
        self,
        *,
        windows: bool | None = None,
        set_state: Callable[[int], int] | None = None,
        inhibit: list[str] | None = None,
    ) -> None:
        """``windows`` (default: this PC's system), ``set_state`` (Windows' call) and
        ``inhibit`` (Linux's whole command) are there to be replaced in tests."""

        self._on_windows = os.name == "nt" if windows is None else windows
        self._set_state = set_state
        self._inhibit = inhibit
        self._windows = False
        self._process: subprocess.Popen[bytes] | None = None

    def _windows_call(self, flags: int) -> int:
        if self._set_state is not None:
            return int(self._set_state(flags))
        import ctypes

        # Its own handle on the library, so the argument types set here touch nothing else.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
        return int(kernel32.SetThreadExecutionState(flags))

    def start(self) -> str:
        """Ask the PC to stay awake; returns a line saying how that went."""

        by_hand = "set the PC's sleep to Never while it trains"
        if self._on_windows:
            try:
                done = self._windows_call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) != 0
            except (AttributeError, OSError):
                done = False
            if not done:
                return f"Windows did not take the request to keep this PC awake; {by_hand}."
            self._windows = True
            return (
                "This PC is kept awake while it trains (the screen may still turn off); it "
                "can sleep again once training stops."
            )
        command = self._inhibit
        if command is None:
            program = shutil.which("systemd-inhibit")
            if program is None:
                return f"systemd-inhibit was not found, so the PC is not kept awake; {by_hand}."
            command = [program, *self.INHIBIT_ARGUMENTS]
        try:
            process = _LOCK_POPEN(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                # Its own session: Ctrl+C in the terminal must not end the lock while the
                # trainer is still saving.
                start_new_session=True,
            )
        except OSError:
            return f"systemd-inhibit could not be started, so the PC is not kept awake; {by_hand}."
        try:
            process.wait(timeout=self.SETTLE_S)
        except subprocess.TimeoutExpired:
            self._process = process  # still holding the lock, as it should
            return (
                "This PC is kept from sleeping while it trains (systemd-inhibit); the screen "
                "may still turn off."
            )
        return f"The system refused to keep the PC awake (systemd-inhibit); {by_hand}."

    def stop(self) -> None:
        """Let the PC sleep again; safe to call more than once."""

        if self._windows:
            self._windows = False
            with contextlib.suppress(AttributeError, OSError):
                self._windows_call(ES_CONTINUOUS)
        process, self._process = self._process, None
        if process is not None:
            with contextlib.suppress(OSError):
                if process.stdin is not None:
                    process.stdin.close()  # the lock's program ends on its own
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)


class Console:
    """Print to the terminal and append the same lines to the run's console log."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: TextIO = path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"{stamp}  {message}"
        print(line, flush=True)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def run_root(name: str) -> Path:
    if not name or any(character in name for character in '\\/:*?"<>|') or name in {".", ".."}:
        raise SystemExit(f"invalid run name {name!r}")
    return RUNS_ROOT / name


def acquire_driver_lock() -> Any:
    """Hold an OS file lock so only one process ever drives the game from this tool."""

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_FILE.open("a+b")
    if not try_lock(handle):
        handle.close()
        raise SystemExit(
            "Another trainer or play session is already running. Stop it first "
            f"({launcher('STOP_FOREVER')}) or wait for it to finish."
        )
    return handle


def acquire_run_lock(root: Path) -> Any:
    """Hold an OS file lock on one run folder. Headless runs never touch the game."""

    root.mkdir(parents=True, exist_ok=True)
    handle = (root / RUN_LOCK_FILE).open("a+b")
    if not try_lock(handle):
        handle.close()
        raise SystemExit(
            f"Run '{root.name}' is already training or playing. Stop it first or wait "
            "for it to finish."
        )
    return handle


def install_stop_handlers(stop: StopSignal, finished: threading.Event) -> Any:
    """Turn Ctrl+C and closing the console window into a safe stop request."""

    def on_signal(_signum: int, _frame: Any) -> None:
        stop.request("Ctrl+C")

    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, on_signal)
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

    def on_console_event(event: int) -> bool:
        if event in CONSOLE_CLOSE_EVENTS:
            stop.request("console closed")
            # Windows ends the process about five seconds after this event; give the
            # trainer time to release the controls and save.
            finished.wait(4.5)
            return True
        return False

    callback = handler_type(on_console_event)
    if not ctypes.windll.kernel32.SetConsoleCtrlHandler(callback, True):
        return None
    return callback  # keep a reference so the callback is not garbage collected


@dataclasses.dataclass
class LiveSession:
    environment: Any
    baseline: Any
    close: Callable[[], None]
    close_support: Callable[[], None]


class StoppedBeforeDriving(Exception):
    """A stop arrived while waiting for the game; no controller was created."""


def wait_for_game_foreground(
    log: Callable[[str], None],
    stop: Callable[[], bool],
    is_foreground: Callable[[], bool],
    *,
    timeout_s: float = 120.0,
    poll_s: float = 0.25,
) -> None:
    """Wait (without ever changing focus) until the user brings Trackmania to the front."""

    if is_foreground():
        return
    log("Click on the Trackmania window to begin (waiting up to 2 minutes) ...")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stop():
            raise StoppedBeforeDriving
        time.sleep(poll_s)
        if is_foreground():
            log("Trackmania is in front; starting.")
            return
    raise RuntimeError("Trackmania never came to the front, so nothing was started")


def open_live_session(
    config: ProjectConfig,
    session_dir: Path,
    log: Callable[[str], None],
    stop: Callable[[], bool],
) -> LiveSession:
    """Build the guarded live environment exactly like the proven on-policy collector."""

    if os.name != "nt":
        raise SystemExit("live training is Windows-only")
    from tmrl_speedrun.bridge.client import SocketTelemetryClient
    from tmrl_speedrun.bridge.pump import TelemetryPump
    from tmrl_speedrun.control.windows import (
        VGamepadActuator,
        VGamepadController,
        is_trackmania_foreground,
    )
    from tmrl_speedrun.environment import RealtimeTrackmaniaEnvironment
    from tmrl_speedrun.evaluation_startup_diagnostics import (
        observe_startup_neutral_settle,
        passive_race_admission_record,
        startup_neutral_baseline_handoff_record,
    )
    from tmrl_speedrun.progress import validate_live_map_binding
    from tmrl_speedrun.windows_session_safety import (
        ForegroundFailureJournal,
        WindowsKeepAwakeGuard,
        attach_to_interactive_desktop,
        capture_foreground_snapshot,
        unattended_preflight,
    )

    session_dir.mkdir(parents=True, exist_ok=True)
    attach_to_interactive_desktop()
    wait_for_game_foreground(log, stop, is_trackmania_foreground)
    client = None
    controller = None
    environment = None
    guard = None

    def close_support() -> None:
        try:
            if client is not None:
                client.close()
        finally:
            if guard is not None:
                guard.close()

    def close() -> None:
        try:
            if environment is not None:
                environment.close()
            elif controller is not None:
                controller.close()
        finally:
            close_support()

    try:
        client = SocketTelemetryClient(
            config.bridge.host,
            config.bridge.port,
            connect_timeout_s=config.bridge.connect_timeout_s,
            read_timeout_s=config.bridge.read_timeout_s,
        )
        pump = TelemetryPump(client, reconnect_delay_s=config.bridge.reconnect_delay_s)
        journal = ForegroundFailureJournal(session_dir / "foreground-failures.jsonl")
        guard = WindowsKeepAwakeGuard(
            session_dir / "runtime-safety.json", preflight=unattended_preflight()
        )
        guard.activate()
        controller = VGamepadController(
            require_trackmania_foreground=True,
            foreground_failure_journal=journal,
            pedal_semantics=config.action.controller_pedal_semantics,
        )
        actuator = VGamepadActuator(
            controller,
            restart_key=config.action.restart_key,
            restart_hold_ms=config.action.restart_hold_ms,
            require_trackmania_foreground=True,
            foreground_failure_journal=journal,
        )
        actuator.neutral()
        neutral_at = time.monotonic_ns()
        actuator.ensure_safe()
        environment = RealtimeTrackmaniaEnvironment(
            config,
            pump,
            actuator,
            reset_audit_path=session_dir / "reset-events.jsonl",
            finish_results_confirmation_s=1.0,
        )
        log("Waiting for steady telemetry from the game ...")
        settle = observe_startup_neutral_settle(
            pump,
            owned_neutral_completed_monotonic_ns=neutral_at,
            expected_map_uid_fingerprint=config.progress.expected_map_uid_fingerprint,
            ensure_foreground_safe=actuator.ensure_safe,
        )
        baseline = environment.reset(perform_restart=False, timeout_s=10.0)
        validate_live_map_binding(
            config.progress, environment.centerline, baseline.frame.map_uid_fingerprint
        )
        admission = passive_race_admission_record(
            baseline.frame,
            observed_at_utc=datetime.now(UTC).isoformat(),
            observed_monotonic_ns=time.monotonic_ns(),
            foreground_diagnostics=dataclasses.asdict(capture_foreground_snapshot()),
        )
        if admission.get("passed") is not True:
            raise RuntimeError(
                "the game is not in an active, unfinished race with neutral inputs; "
                "start a race on TMRL-TRAIN and try again"
            )
        handoff = startup_neutral_baseline_handoff_record(
            baseline.frame,
            settle,
            history_snapshot=pump.startup_history_snapshot(),
            observed_monotonic_ns=time.monotonic_ns(),
        )
        if handoff.get("passed") is not True:
            raise RuntimeError("telemetry was not steady and neutral at startup; try again")
        actuator.ensure_safe()
    except BaseException:
        close()
        raise
    return LiveSession(
        environment=environment, baseline=baseline, close=close, close_support=close_support
    )


def resolve_config(root: Path, requested: str | None) -> Path:
    """Use the config a run was created with; a new run uses --config (or the default)."""

    recorded = read_run_config(root)
    if recorded is None:
        return Path(requested).resolve() if requested else DEFAULT_CONFIG
    recorded_path = (PROJECT_ROOT / recorded).resolve()
    if requested and Path(requested).resolve() != recorded_path:
        raise SystemExit(
            f"run '{root.name}' was created with {recorded}; start a new run "
            f"(--run-name) to use {Path(requested).name}"
        )
    return recorded_path


def resolve_timebase(root: Path, requested_reward_dt: str | None) -> TimebaseConfig:
    """Use the timebase recorded for a run; a new run uses --reward-dt (or race time).

    A run folder with saved state but no run file predates timebases and stays legacy.
    """

    recorded = read_run_timebase(root)
    if recorded is None and ((root / STATE_FILE).exists() or (root / STATE_BACKUP_FILE).exists()):
        recorded = LEGACY_TIMEBASE
    if recorded is None:
        if requested_reward_dt is None:
            return NEW_RUN_TIMEBASE
        return parse_timebase({"reward_dt": requested_reward_dt})
    if requested_reward_dt is not None and requested_reward_dt != recorded.reward_dt:
        raise SystemExit(
            f"run '{root.name}' charges reward time with {recorded.reward_dt}; to change "
            f"it, run: train_forever.py set-timebase --run-name {root.name} "
            f"--reward-dt {requested_reward_dt}"
        )
    return recorded


def load_track(track_id: str) -> Track:
    try:
        return read_track(TRACKS_ROOT, track_id)
    except TrackError as exc:
        raise SystemExit(str(exc)) from exc


def resolve_track(root: Path, args: argparse.Namespace) -> Track | None:
    """The map a run belongs to; only a new run can choose (--track).

    ``None`` is a run from before tracks: it drives TMRL-TRAIN with the values its config
    file carries.
    """

    requested = getattr(args, "track", None)
    if read_run_config(root) is not None or (root / STATE_FILE).exists():
        recorded = read_run_track(root / RUN_FILE)
        if requested and requested != (recorded or DEFAULT_TRACK_ID):
            raise SystemExit(
                f"run '{root.name}' belongs to map '{recorded or DEFAULT_TRACK_ID}'; start a "
                f"new run (--run-name) for '{requested}'"
            )
        track = None if recorded is None else load_track(recorded)
    else:
        track = load_track(requested) if requested else None
    # A league's cars use the record as the league's main process left it.
    if track is not None and not getattr(args, "league", None):
        track = with_game_kill_blocks(track)
    return track


def with_game_kill_blocks(track: Track) -> Track:
    """The track with its kill blocks as they are in the game.

    The player can move the blocks in the game (the TMRLKillBlocks plugin keeps them in a
    file of its own). The control panel copies them into the track's record while it is
    open; this does the same when a session starts, so that training uses the blocks the
    player sees even if the panel was not open, or is an older one. Whichever of the two
    was changed last wins. Any trouble leaves the record as it is.

    Not for a block trial (``TMRL_NO_GAME_KILL_BLOCKS`` is set): the game keeps one file
    per map, so a block on a copy of a track would reach every other track of that map,
    and the player's game.
    """

    if os.environ.get(NO_GAME_KILL_BLOCKS_ENV):
        return track
    record = TRACKS_ROOT / track.id / "track.json"
    try:
        # Without Openplanet on this PC its folder is not made: the file is only read.
        what, blocks = sync_with_game(
            track.kill_blocks, record.stat().st_mtime, game_file(track.map_uid), track.map_uid,
            write=openplanet_home().is_dir(),
        )  # fmt: skip
        if what != "from_game":
            return track
        checked = kill_blocks_from_json([block.to_json() for block in blocks])
        updated = dataclasses.replace(track, kill_blocks=checked)
        write_track(TRACKS_ROOT, updated)
    except (KillBlockError, TrackError, OSError):
        return track
    print(f"Kill blocks of {updated.name} taken from the game: {len(checked)}.", flush=True)
    return updated


def load_run_config(config_path: Path, track: Track | None) -> ProjectConfig:
    """A run's config: the recipe file with its track's map-specific values put in."""

    config = load_config(config_path)
    return config if track is None else apply_track(config, track)


def resolve_backend(
    root: Path, args: argparse.Namespace, track: Track | None = None
) -> TickGymSettings | None:
    """Use the backend a run was created with; a new run uses --backend.

    ``None`` means the live game, the default without a track; a new run on a track drives
    a headless gym on the track's map unless --backend live is given. Only a new run can
    choose, because a run's replay and champion tests belong to the world they were driven
    in.
    """

    requested = getattr(args, "backend", None)
    recorded = read_run_backend(root / RUN_FILE)
    if read_run_config(root) is not None or (root / STATE_FILE).exists():
        recorded_kind = BACKEND_LIVE if recorded is None else BACKEND_TICKGYM
        if requested is not None and requested != recorded_kind:
            raise SystemExit(
                f"run '{root.name}' drives the {recorded_kind} backend; start a new run "
                f"(--run-name) to use {requested}"
            )
        return recorded
    if requested == BACKEND_LIVE or (requested is None and track is None):
        return None
    if args.map:
        map_path = Path(args.map).resolve()
    elif track is not None:
        map_path = track.map_path
    else:
        raise SystemExit("--backend tickgym needs --map <the .Map.Gbx file> or --track <id>")
    if not map_path.is_file():
        raise SystemExit(f"map file not found: {map_path}")
    return TickGymSettings(
        map_path=map_path,
        seed=args.gym_seed,
        steering=args.gym_steering,
        sight=new_run_sight(args, track),
        network=getattr(args, "gym_network", None),
    )


# What a new run on a no-lap map sees with, unless the command says otherwise. Past the end
# of the line its league has grown so far, a driver has nothing else that says where the
# road goes. Measured on Vacanza (2026-11-25, simulator, 10 cars, no lap, the same options
# otherwise): with lidar a first finished lap came after about 2 minutes in every run;
# without it one run of three finished and the others stood still for 12 and 40 minutes.
NO_LAP_SIGHT = "rays-v1"


def new_run_sight(args: argparse.Namespace, track: Track | None) -> str | None:
    """The sight of a new headless run's driver: what was asked for, and lidar on a no-lap
    map when nothing was (``--gym-no-sight`` leaves such a driver without)."""

    asked = getattr(args, "gym_sight", None)
    if asked is not None or getattr(args, "gym_no_sight", False):
        return asked
    return NO_LAP_SIGHT if is_explore(track) else None


def source_run_mismatch(
    source_run: str, backend: TickGymSettings | None, track: Track | None
) -> str | None:
    """Why a new run that sees and is built as ``backend`` says cannot continue the champion
    of ``source_run``; ``None`` when they match (or the source is not there, which is said
    elsewhere). Checked before anything of the new run is made: a mismatch otherwise shows
    only when its learner or cars fail to load the champion, after the run is recorded."""

    source_root = run_root(source_run)
    if not source_root.is_dir():
        return None
    theirs = read_run_backend(source_root / RUN_FILE)  # None: the live game, which has no rays
    their_sight = None if theirs is None else theirs.sight
    their_network = None if theirs is None else theirs.network
    my_sight = None if backend is None else backend.sight
    my_network = None if backend is None else backend.network
    whose = f"the champion of '{source_run}'"
    if my_sight != their_sight:
        by_itself = " (it is on by itself on a map added with no lap)" if is_explore(track) else ""
        match = f"--gym-sight {their_sight}" if their_sight else "--gym-no-sight"
        return (
            f"{whose} {'sees with lidar' if their_sight else 'has no lidar'}, and this new run "
            f"{'would see with lidar' if my_sight else 'would have none'}{by_itself}; a run "
            f"that continues a driver must see the same way. Add {match} to match, or start "
            "from scratch (--fresh)"
        )
    if my_network != their_network:
        match = f"add --gym-network {their_network}" if their_network else "leave out --gym-network"
        return (
            f"{whose} is built as {their_network or 'plain layers'}, and this new run would be "
            f"built as {my_network or 'plain layers'}; a run that continues a driver must be "
            f"built the same way. To match, {match}, or start from scratch (--fresh)"
        )
    return None


# What a new one-learner league learns with, unless the command says otherwise. On a no-lap
# map that is the short look-ahead recipe (gamma 0.995: it weighs about 10 seconds ahead
# instead of 50, with no bonus for checkpoints or the finish) and samples of 1024 per
# update. Measured 2026-11-25/26 (simulator, 10 cars, lidar, no lap, one run each): with the
# standard recipe and samples of 4096, Niflheim and Puzzle Wood Box had no finished lap
# after 30 minutes; with these the first lap came after 5.1 and 5.6 minutes.
LEARNER_BATCH = 4096
NO_LAP_LEAGUE_CONFIG = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
NO_LAP_BATCH = 1024


def new_league_recipe(args: argparse.Namespace, track: Track | None) -> tuple[str, int]:
    """The config (as the league records it) and the samples per update of a new
    one-learner league: what was asked for, else the no-lap ones on a no-lap map, else the
    standard ones."""

    explore = is_explore(track)
    asked_config = getattr(args, "league_config", None)
    if asked_config:
        config = project_relative(Path(asked_config))
    else:
        config = NO_LAP_LEAGUE_CONFIG if explore else SHARED_LEARNER_CONFIG
    asked_batch = getattr(args, "learner_batch", None)
    if asked_batch is not None:
        batch = int(asked_batch)
    else:
        batch = NO_LAP_BATCH if explore else LEARNER_BATCH
    return lap_twin(config, args, track), batch


def lap_twin(config: str, args: argparse.Namespace, track: Track | None) -> str:
    """The recipe a new league's cars get: on a map of several laps its twin with
    lap-relative race inputs (``lap_inputs.py``), where there is one. Only for a league that
    starts from scratch: a driver trained with race-wide inputs reads lap-relative ones
    wrongly. ``--race-inputs race`` keeps the recipe as asked; ``lap`` takes the twin on any
    map, and stops when there is none."""

    wanted = getattr(args, "race_inputs", "auto") or "auto"
    if wanted == "race" or not getattr(args, "fresh", False):
        return config
    twin = lap_recipe(config)
    if twin == config:
        return config
    if not (PROJECT_ROOT / twin).is_file():
        if wanted == "lap":
            raise SystemExit(f"--race-inputs lap: {config} has no lap-relative twin ({twin})")
        return config
    if wanted == "auto":
        line = None if track is None else PROJECT_ROOT / track.centerline
        if line is None or line_laps(line) < 2:
            return config
    return twin


def source_champion_car(
    source_run: str, log: Callable[[str], None]
) -> tuple[LeagueSpec | None, Path]:
    """The league record of ``source_run`` (``None`` when it is a single run) and the folder
    of the run that holds the champion to start from: the run itself, or for a league the
    car that found its fastest champion, which still holds it."""

    source_root = run_root(source_run)
    league = read_league_spec(source_root / RUN_FILE)
    if league is not None:
        record = FileChampionBoard(source_root).read()
        if record is None or not record.get("member"):
            raise SystemExit(f"league '{source_run}' has no champion yet")
        log(f"League '{source_run}': its fastest champion is {record['member']}'s.")
        source_root = run_root(str(record["member"]))
    if not (source_root / STATE_FILE).exists():
        raise SystemExit(f"run '{source_root.name}' has no saved champion to start from")
    return league, source_root


def package_source_run(
    source_run: str,
    log: Callable[[str], None],
    configs: dict[str, ProjectConfig] | None = None,
    *,
    cars_learn: bool = True,
    recipe_option: str = "--config",
) -> tuple[Path, str]:
    """Package another run's champion as a new run's seed; returns (path, SHA-256).

    The file is named after the source run's saved state, so starting several runs from
    the same champion packages it once.

    The cars of a league with one shared learner never learn, so their champion comes with
    untrained critics. A run whose cars learn by themselves (``cars_learn``: a single run,
    or a league without a shared learner) takes the trained critics of that league's
    learner instead (``package_with_learner_critics``): ``configs`` (label: config) are the
    new run's recipes, which those critics must have been trained for, and
    ``recipe_option`` is the option that gives the new run its recipe, named when they were
    not. A new league with a shared learner of its own takes the source's learner-state.pt
    whole where there is one; where there is none it is given the champion as before, and
    its learner fits the critics first (the critic warm-up in tools/shared_learner.py).
    """

    league, car_root = source_champion_car(source_run, log)
    if league is not None and league.shared_learner is not None and cars_learn:
        return package_with_learner_critics(
            source_run, league, car_root, configs, log, recipe_option=recipe_option
        )
    out = (
        RUNS_ROOT
        / "sources"
        / (f"{car_root.name}-champion-{sha256_file(car_root / STATE_FILE)[:12]}.pt")
    )
    if out.exists():
        log(f"Starting from the champion of run '{car_root.name}' (already packaged).")
        return out, sha256_file(out)
    log(f"Packaging the champion of run '{car_root.name}' as this run's starting point ...")
    tools = str(Path(__file__).resolve().parent)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from package_forever_source import package_champion  # imports torch

    return out, str(package_champion(car_root, out)["sha256"])


def check_source_critics(
    source_run: str, configs: dict[str, ProjectConfig], *, recipe_option: str
) -> None:
    """Refuse, in words and before anything of a new league is recorded, a league whose cars
    learn by themselves that is to continue a league with one shared learner whose critics
    cannot be taken (``package_with_learner_critics`` says why). Nothing is written: the
    critics are packaged when the league starts. Otherwise the refusal came only then,
    after the new league's name was taken, and a league of that name could never start.
    Any other source has nothing to check here."""

    league = read_league_spec(run_root(source_run) / RUN_FILE)
    if league is None or league.shared_learner is None:
        return
    _league, car_root = source_champion_car(source_run, lambda _line: None)
    _learner_critics(
        source_run, league, car_root, configs, lambda _line: None,
        recipe_option=recipe_option, package=False,
    )  # fmt: skip


def _load_saved(data: bytes) -> Any:
    """A saved state from its bytes, read so that the file cannot run code (safe_load.py),
    as the learner and the cars read their saved states."""

    return load_state(io.BytesIO(data))


def _shapes(weights: Any) -> dict[str, tuple[int, ...]] | None:
    if not isinstance(weights, dict):
        return None
    return {str(key): tuple(getattr(value, "shape", ())) for key, value in weights.items()}


def _error_words(problem: BaseException | None) -> str:
    return "for no reason given" if problem is None else f"{type(problem).__name__}: {problem}"


def _critics_package(car_root: Path, car_sha: str, learner_sha: str) -> Path:
    """Where a champion packaged with a league learner's critics is kept, named after the
    two saved files it was made from."""

    name = f"{car_root.name}-champion-{car_sha[:12]}-critics-{learner_sha[:12]}.pt"
    return RUNS_ROOT / "sources" / name


def package_with_learner_critics(
    league_name: str,
    league: LeagueSpec,
    car_root: Path,
    configs: dict[str, ProjectConfig] | None,
    log: Callable[[str], None],
    *,
    recipe_option: str = "--config",
) -> tuple[Path, str]:
    """Package the champion of a league with one shared learner for a run whose cars learn
    by themselves (a league without a GPU learner, or a single run).

    Such a league's cars only drive: the champion a car holds has the learner's driver, but
    the car's own critics, which never learned anything, and no replay to fit new ones on.
    A run seeded with those would update a good driver against critics that know nothing,
    and every rollback would bring them back. So the trained critics and temperature are
    taken from the league's learner (its learner-state.pt, or the save before it when that
    one is cut off), next to the champion's own driver, and only where that is sound: a
    QR-SAC learner, critics of the same build and inputs, trained under the same rules as
    the new run's recipe (``configs``). Anything else is refused in words; ``recipe_option``
    is the option that gives the new run its recipe. The league's replay stays with its
    learner (gigabytes, often inside WSL), so the new run starts with an empty one; its
    critics need no fitting first. The source league's folder is only read, never changed,
    also while it trains.
    """

    packaged = _learner_critics(
        league_name, league, car_root, configs, log, recipe_option=recipe_option, package=True
    )
    assert packaged is not None
    return packaged


def _learner_critics(
    league_name: str,
    league: LeagueSpec,
    car_root: Path,
    configs: dict[str, ProjectConfig] | None,
    log: Callable[[str], None],
    *,
    recipe_option: str,
    package: bool,
) -> tuple[Path, str] | None:
    """``package_with_learner_critics``, or with ``package`` false only its checks: the same
    refusals, and nothing written (``check_source_critics``)."""

    method = league_method(league)
    refuse_tail = (
        "Continue it with a league that has one learner (--shared-learner), or start from "
        "scratch (--fresh)"
    )
    if method != METHOD_QRSAC:
        raise SystemExit(
            f"'{league_name}' learns by {TITLES[method]} in one shared learner, and its cars "
            "hold only untrained critics, so a run whose cars learn by QR-SAC themselves "
            f"cannot continue it. {refuse_tail}"
        )
    league_root = run_root(league_name)
    # The newest save first; the save before it when that one is cut off (a power cut or a
    # crash of the PC), as the league's own learner does (read_learner_state), but read
    # only: nothing in the source's folder is moved.
    learner_files = [
        path
        for path in (league_root / LEARNER_STATE_FILE, league_root / LEARNER_STATE_BACKUP_FILE)
        if path.is_file()
    ]
    if not learner_files:
        raise SystemExit(
            f"league '{league_name}' has no saved learner ({LEARNER_STATE_FILE}) to take trained "
            "critics from, and its cars hold only untrained ones, so its champion cannot be "
            "continued yet. Its learner saves every few minutes: train it a little longer, or "
            "start from scratch (--fresh)"
        )
    if configs:
        league_config = league.members[0].config
        config_path = (PROJECT_ROOT / league_config).resolve()
        if not config_path.is_file():
            raise SystemExit(
                f"league '{league_name}' was trained with {league_config}, which is not in "
                "configs/ any more, so it cannot be told whether its learner's critics fit "
                f"this run. {refuse_tail}"
            )
        track_id = read_run_track(league_root / RUN_FILE)
        their_track = None if track_id is None else load_track(track_id)
        theirs = load_run_config(config_path, their_track)
        try:
            check_compatible({f"league '{league_name}' ({league_config})": theirs, **configs})
        except LeagueError as exc:
            # The reward line is the map's: critics trained on another map do not fit either.
            where = " (it trained on another map or line)" if "[progress]" in str(exc) else ""
            raise SystemExit(
                f"the critics of league '{league_name}''s learner were trained under other "
                f"rules than this run's{where}: {exc}. Give this run the league's own recipe "
                f"({recipe_option} {league_config}), continue it with a league that has one "
                "learner (--shared-learner), or start from scratch (--fresh)"
            ) from exc
    state_file = car_root / STATE_FILE
    unreadable = (
        f"run '{car_root.name}''s saved state could not be read, so the champion of league "
        f"'{league_name}' cannot be continued"
    )
    try:
        # Read once and taken from those bytes, so the name, the hash and what is packaged
        # agree even if the source league, still training, saves again meanwhile.
        car_data = retry_while_busy(state_file.read_bytes)
    except OSError as exc:
        raise SystemExit(
            f"{unreadable} ({_error_words(exc)}). If that league is training, try again in a "
            "minute."
        ) from exc
    car_sha = hashlib.sha256(car_data).hexdigest()
    problem: BaseException | None = None
    learner: Any = None
    learner_file = learner_files[0]
    learner_sha = ""
    for learner_file in learner_files:
        try:
            learner_data = retry_while_busy(learner_file.read_bytes)
        except OSError as exc:
            problem = problem or exc
            continue
        learner_sha = hashlib.sha256(learner_data).hexdigest()
        out = _critics_package(car_root, car_sha, learner_sha)
        if out.exists():
            # Packaged from these very files before, and checked then.
            if not package:
                return None
            log(
                f"Starting from the champion of run '{car_root.name}' with the critics of "
                f"league '{league_name}''s learner (already packaged): the champion's driver "
                "comes with the critics and temperature of the learner."
            )
            return out, sha256_file(out)
        try:
            learner = load_state(io.BytesIO(learner_data))
        except Exception as exc:  # a cut-off file: torch raises many kinds for one
            problem = problem or exc
            continue
        if isinstance(learner, dict):
            break
        problem = problem or ValueError(f"{learner_file.name} does not hold a learner's state")
    else:
        raise SystemExit(
            f"the saved learner of league '{league_name}' could not be read "
            f"({_error_words(problem)}), so its trained critics cannot be taken. If that "
            f"league is training, try again in a minute. {refuse_tail}"
        )
    if learner_file.name != LEARNER_STATE_FILE:
        log(
            f"League '{league_name}''s newest learner save ({LEARNER_STATE_FILE}) cannot be "
            f"used ({_error_words(problem)}); its critics are taken from the save before it "
            f"({learner_file.name})."
        )
    try:
        car_state = load_state(io.BytesIO(car_data))
    except Exception as exc:  # as above
        raise SystemExit(f"{unreadable} ({_error_words(exc)}). {refuse_tail}") from exc
    holder = car_state.get("champion") if isinstance(car_state, dict) else None
    champion = holder.get("learner") if isinstance(holder, dict) else None
    if not isinstance(champion, dict):
        raise SystemExit(
            f"run '{car_root.name}''s saved state holds no champion driver, so the champion of "
            f"league '{league_name}' cannot be continued. {refuse_tail}"
        )
    log_alpha = learner.get("log_alpha")
    alpha = (
        float(log_alpha)
        if isinstance(log_alpha, (int, float)) and not isinstance(log_alpha, bool)
        else math.nan
    )
    fits = (
        learner.get("observation_dim") == champion.get("observation_dim")
        and _shapes(learner.get("critic")) is not None
        and _shapes(learner.get("critic")) == _shapes(champion.get("critic"))
        and _shapes(learner.get("target_critic")) == _shapes(champion.get("target_critic"))
        and math.isfinite(alpha)
    )
    if not fits:
        raise SystemExit(
            f"the critics saved by league '{league_name}''s learner do not fit the driver of its "
            f"champion (other inputs or another build), so they cannot be taken. {refuse_tail}"
        )
    if not package:
        return None
    import torch

    own_alpha = champion.get("log_alpha")
    packaged = {
        **champion,
        "critic": learner["critic"],
        "target_critic": learner["target_critic"],
        "log_alpha": (
            torch.full_like(own_alpha, alpha)
            if isinstance(own_alpha, torch.Tensor)
            else torch.tensor(alpha)
        ),
    }
    updates = learner.get("updates")
    payload = {
        "learner": packaged,
        "packaged_from": {
            "run_name": car_root.name,
            "trainer_state_sha256": car_sha,
            "league": league_name,
            "critics_from": learner_file.name,
            "learner_state_sha256": learner_sha,
            "learner_updates": updates,
            "packaged_at_utc": datetime.now(UTC).isoformat(),
        },
    }
    out = _critics_package(car_root, car_sha, learner_sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    torch.save(payload, temporary)
    replace_file(temporary, out)
    log(
        f"League '{league_name}' learns in one shared learner, whose cars hold no trained "
        f"critics: the champion's driver comes with the critics and temperature of the "
        f"learner ({learner_file.name}"
        + (f", {updates:,} updates" if isinstance(updates, int) else "")
        + "). The league's replay stays with its learner, so this run starts with an empty one."
    )
    return out, sha256_file(out)


def open_gym_session(
    config: ProjectConfig,
    backend: TickGymSettings,
    root: Path,
    log: Callable[[str], None],
    track: Track | None = None,
) -> LiveSession:
    if is_explore(track):
        # A map nobody has driven: the reward line is a trail the league's cars grow from
        # their own driving (trail.py), and this car takes part in growing it.
        assert track is not None
        environment: TickGymEnvironment = ExploreEnvironment(
            config,
            backend,
            car=root.name,
            best_lap_dir=root,
            fall_below_m=track.fall_below_m,
            kill_blocks=track.kill_blocks,
            log=log,
        )
        standing = read_trail_state(environment.trail_dir)
        log(
            "No-lap track: no lap defines the route. The line is the league's own trail, now "
            + (
                "the stub at the start"
                if standing is None or standing.version == 0
                else f"version {standing.version}, {standing.key.describe()}"
            )
            + "."
        )
    else:
        environment = TickGymEnvironment(
            config,
            backend,
            best_lap_dir=root,
            fall_below_m=None if track is None else track.fall_below_m,
            kill_blocks=() if track is None else track.kill_blocks,
            log=log,
        )
    if track is not None and track.kill_blocks:
        log(
            f"{len(track.kill_blocks)} kill block(s) on this map: a car that enters one has "
            "its race ended there."
        )
        for warning in line_warnings(track.kill_blocks, environment.centerline.points):
            log("Careful: " + warning)
    return LiveSession(
        environment=environment,
        baseline=None,
        close=environment.close,
        close_support=environment.close,
    )


def describe_timebase(timebase: TimebaseConfig) -> str:
    if timebase.reward_dt == REWARD_DT_RACE_TIME_V1:
        return "game race timer (race_time_v1)"
    return "PC receive clock (legacy received_monotonic_v1)"


def project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def learner_threads(batch_size: int, requested: int | None) -> int | None:
    """CPU threads for the learner; ``None`` keeps PyTorch's default (every core).

    The 64x64 networks are too small to share across cores. Measured on a Ryzen 7800X3D:
    at batch 32 one thread takes 7.3 ms per update and eight take 9.0 ms; at batch 128 and
    256 two threads are fastest; only larger batches gain from every core.
    """

    if requested is not None:
        return requested if requested > 0 else None
    if batch_size <= 64:
        return 1
    if batch_size <= 256:
        return 2
    return None


def default_warmup_updates(batch_size: int) -> int:
    """Critic warm-up for a new run: the same samples as 20,000 updates at batch 32."""

    return max(1, round(WARMUP_SAMPLES / batch_size))


def rollback_enabled(root: Path, args: argparse.Namespace) -> bool:
    """Whether this run rolls back to its champion. Chosen when the run is created."""

    try:
        raw = json.loads((root / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = None
    if isinstance(raw, dict) and "rollback" in raw:
        return raw["rollback"] is not False
    return not getattr(args, "no_rollback", False)


def record_run_choice(root: Path, key: str, value: Any) -> None:
    raw = json.loads((root / RUN_FILE).read_text(encoding="utf-8"))
    raw[key] = value
    temporary = root / (RUN_FILE + ".tmp")
    temporary.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")
    replace_file(temporary, root / RUN_FILE)


def settings_from_args(args: argparse.Namespace) -> ForeverSettings:
    return ForeverSettings(
        run_root=run_root(args.run_name),
        eval_every_episodes=args.eval_every,
        eval_laps_per_side=args.laps_per_side,
        promote_margin_ms=args.promote_margin_ms,
        champion_timing_laps=champion_timing_laps(args),
        promote_noise_factor=float(getattr(args, "promote_noise", 0.0) or 0.0),
        rollback_after_stale_blocks=args.rollback_after,
        # Replaced by the batch-scaled default once the config is known.
        critic_warmup_updates=20_000 if args.warmup_updates is None else args.warmup_updates,
    )


def champion_timing_laps(args: argparse.Namespace) -> int:
    """How many fresh starts time a champion (``--timing-laps``; twice the test's laps)."""

    asked = getattr(args, "timing_laps", None)
    if asked is None:
        return 2 * int(args.laps_per_side)
    return max(0, int(asked))


def board_protocol(settings: ForeverSettings) -> str:
    """How a league's champion times are measured, named on its board. Champions timed on
    fresh starts (since 2026-12-04) are never compared with ones timed the old way, on the
    first test block's starts, which flattered them."""

    laps = settings.eval_laps_per_side
    if settings.champion_timing_laps > 0:
        return f"start_variants_v2x{laps}t{settings.champion_timing_laps}"
    return f"start_variants_v1x{laps}"


def command_train(args: argparse.Namespace) -> int:
    if getattr(args, "handover", False):
        # IQN + SAC: the steps run as processes of their own (tools/handover.py), so this
        # one takes no lock and starts no car itself.
        import handover

        return handover.run_from_trainer(args.run_name, getattr(args, "words", ()))
    settings = settings_from_args(args)
    root = settings.run_root
    league_spec = read_league_spec(root / RUN_FILE)
    if league_spec is not None or args.league_members:
        return command_league(args, league_spec)
    # What only a league with one learner can do is refused for a single run, in words.
    refusal = single_run_refusal(args)
    if refusal is not None:
        raise SystemExit(refusal)
    # A league gives a car at most one of these; asked for both by hand, nothing is driven.
    if args.noise_scout and args.scout:
        raise SystemExit("a car is a detour scout (--scout) or a noise scout, not both")
    try:
        noise_sizes = parse_sizes(args.noise_scout) if args.noise_scout else ()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    iqn = car_iqn_settings(args)
    if iqn is not None and noise_sizes:
        raise SystemExit("an IQN car takes no weight noise (--noise-scout)")
    ppo = car_ppo_settings(args)
    root.mkdir(parents=True, exist_ok=True)
    track = resolve_track(root, args)
    backend = resolve_backend(root, args, track)
    member = read_member_record(root / RUN_FILE)
    if member is None and args.league:
        member = MemberRecord(
            league=args.league,
            seed_offset=args.member_seed_offset,
            alpha_multiplier=args.alpha_multiplier,
        )
    if member is not None and backend is None:
        raise SystemExit("a league member must drive a headless gym (--backend tickgym)")
    made = read_run_config(root) is not None or any(
        (root / name).exists() for name in (STATE_FILE, STATE_BACKUP_FILE)
    )
    if args.source_run and not args.fresh and not made:
        # A new run that would see or be built otherwise than the champion it continues.
        mismatch = source_run_mismatch(args.source_run, backend, track)
        if mismatch is not None:
            raise SystemExit(mismatch)
    log = Console(root / "console.log")
    lock = acquire_driver_lock() if backend is None else acquire_run_lock(root)
    stop = StopSignal(stop_file=root / STOP_FILE)
    finished = threading.Event()
    _KEEP_ALIVE.append(install_stop_handlers(stop, finished))
    (root / STOP_FILE).unlink(missing_ok=True)
    # The limits file is re-read between laps, so the control panel can change it live.
    SessionLimits(
        max_training_laps=args.max_laps,
        max_minutes=args.max_minutes,
        stop_below_ms=(
            None if args.stop_below_seconds is None else round(args.stop_below_seconds * 1000)
        ),
    ).write(root / SESSION_LIMITS_FILE)
    session = None
    # A headless run trains unattended for hours, so the PC is kept awake while it does (a
    # league's controller does that for its cars; the live game has its own guard).
    awake = KeepAwake() if backend is not None and member is None else None
    try:
        if awake is not None:
            log(awake.start())
        config_path = resolve_config(root, args.config)
        config = load_run_config(config_path, track)
        if member is not None:
            # Each member needs its own random stream; equal seeds would drive equal laps.
            config = dataclasses.replace(
                config,
                experiment=dataclasses.replace(
                    config.experiment, seed=config.experiment.seed + member.seed_offset
                ),
            )
        timebase = resolve_timebase(root, args.reward_dt)
        settings = dataclasses.replace(
            settings, timebase=timebase, rollback_enabled=rollback_enabled(root, args)
        )
        if not settings.rollback_enabled:
            log("Free learning: the driver is never rolled back to its champion")
        if args.warmup_updates is None:
            settings = dataclasses.replace(
                settings,
                critic_warmup_updates=default_warmup_updates(config.replay.batch_size),
            )
        log(f"Run '{root.name}' uses {project_relative(config_path)}")
        if track is not None:
            log(f"Map: {track.name} (track '{track.id}', {track.centerline})")
        log(f"Reward time is charged with the {describe_timebase(timebase)}")
        threads = learner_threads(config.replay.batch_size, args.torch_threads)
        if threads is not None:
            import torch

            torch.set_num_threads(threads)
            log(f"Learning on {threads} CPU thread{'s' if threads > 1 else ''}")
        source_path = None if args.source == "" else Path(args.source)
        source_sha256 = args.source_sha256 or None
        is_new_run = not ((root / STATE_FILE).exists() or (root / STATE_BACKUP_FILE).exists())
        if args.fresh and is_new_run:
            source_path, source_sha256 = None, None
        elif args.source_run and is_new_run:
            source_path, source_sha256 = package_source_run(
                args.source_run, log, {project_relative(config_path): config}
            )
        trainer = ForeverTrainer.open(
            config,
            settings,
            source_path=source_path,
            expected_source_sha256=source_sha256,
            alpha_multiplier=1.0 if member is None else member.alpha_multiplier,
            fresh=args.fresh,
            extra_observation_dim=sight_dimension(None if backend is None else backend.sight),
            network=None if backend is None else backend.network,
            iqn=iqn,
            log=log,
            ppo=ppo,
            # A car that learns itself keeps its replay with the map's kill blocks, and never
            # learns again from one driven under other blocks (its own, or a source's).
            kill_blocks=None if track is None else track.kill_blocks,
            track_record=None if track is None else TRACKS_ROOT / track.id / TRACK_FILE,
        )
        if iqn is not None:
            log(
                f"Drives an IQN driver ({trainer.learner.actions.count} key-press actions). It "
                "explores by IQN's own rule: a random action with the learner's epsilon, or the "
                "best one after a little noise on the action values; nothing else is forced."
            )
        if ppo is not None:
            log(
                "Drives a PPO driver (experimental): each decision is drawn from the learner's "
                "driver, and each row says how likely it was and which driver drew it; the "
                f"car sends its rows and takes a newer driver every "
                f"{ppo.refresh_every_decisions} decisions. Nothing is forced."
            )
        if read_run_config(root) is None:
            write_run_config(root, project_relative(config_path), timebase)
            if backend is not None:
                record_run_backend(root / RUN_FILE, backend)
            if track is not None:
                record_run_track(root / RUN_FILE, track.id)
            if member is not None:
                record_member(root / RUN_FILE, member)
            if not settings.rollback_enabled:
                record_run_choice(root, "rollback", False)
        stop_requested: Callable[[], bool] = stop
        if member is not None:
            league_root = run_root(member.league)
            trainer.league = LeagueLink(
                member=root.name,
                board=FileChampionBoard(league_root, log=log),
                adopt_margin_ms=(
                    settings.promote_margin_ms
                    if args.adopt_margin_ms is None
                    else args.adopt_margin_ms
                ),
                # Champion times are averages over this many start variants, with laps that
                # do not finish scored as this run's non-finish score (named where it is not
                # the usual 120 s: a map whose races may last longer).
                protocol=board_protocol(settings) + nonfinish_protocol(trainer.nonfinish_ms),
                # Asked for: also keeps the driver fastest from the standard start (a file).
                record_board=FileRecordBoard(league_root) if args.record_board else None,
                # One finished lap from the standard start, however many laps a test has.
                record_protocol=RECORD_PROTOCOL + nonfinish_protocol(trainer.nonfinish_ms),
            )
            log(f"Member of league '{member.league}' (shares its fastest champion)")
            if args.record_board:
                log(
                    "Record board: after each test the driver fastest from the real start is "
                    "kept in the league's record-actor.pt; training is not changed by it."
                )
            if args.remote_learner:
                trainer.remote = RemoteLearnerLink(
                    league_root,
                    root.name,
                    use_average=args.remote_average_driver,
                    # A whole race's rows: a finished lap reaches the learner in one piece.
                    max_rows=race_spool_rows(
                        config.episode.timeout_s,
                        config.action.frequency_hz,
                        config.algorithm.n_step,
                        trainer.learner.observation_dim,
                    ),
                )
                log("Drives for the league's shared learner; nothing is learned in this car.")
                if args.scout:
                    trainer.detour = Detour(
                        seed=config.experiment.seed + 7919 * (1 + member.seed_offset),
                        period_s=1.0 / config.action.frequency_hz,
                    )
                    log("Scouting: each training lap takes one detour from the driver's line.")
                if args.scout_practice and backend is not None:
                    # A scout practises most races from its saved moments, picked by how new
                    # and fast they are. A car with no detours practises a quarter of its
                    # races, from where its own laps lose the most time; nothing is forced on
                    # it, and its timed laps are whole laps from the start.
                    detours = trainer.detour is not None
                    line_m = track.length_m if track is not None else None
                    splits = SplitTimes(split_marks_for(line_m))
                    ahead = LOSS_AHEAD_M / line_m if line_m else 0.05
                    trainer.splits = splits
                    trainer.practice = PracticeBook(
                        seed=config.experiment.seed + 104729 * (1 + member.seed_offset),
                        shared=league_root / SHARED_FOLDER,
                        name=root.name,
                        share=PRACTICE_SHARE if detours else NO_DETOUR_PRACTICE_SHARE,
                        detours=detours,
                        loss_ahead=None
                        if detours
                        else (lambda progress: splits.loss_ahead_s(progress, ahead)),
                    )
                    log(
                        "It also practises from moments of its own laps that it saves."
                        if detours
                        else f"It practises {NO_DETOUR_PRACTICE_SHARE:.0%} of its races from "
                        "moments of its own laps that it saves, most where its laps lose time; "
                        "its timed laps start from the real start."
                    )
                if args.start_tries > 0:
                    trainer.start_tries = StartTries(
                        seed=config.experiment.seed + 15485863 * (1 + member.seed_offset),
                        share=args.start_tries,
                    )
                    log(
                        f"{args.start_tries:.0%} of its training laps begin with pedals "
                        "picked at random."
                    )
                if noise_sizes:
                    trainer.weight_noise = WeightNoise(
                        seed=config.experiment.seed + 32452843 * (1 + member.seed_offset),
                        sizes=noise_sizes,
                    )
                    log(
                        "Noise scout: each training race is driven by a copy of the driver "
                        f"with slightly changed weights (sizes {sizes_text(noise_sizes)}). "
                        "No input is forced, and the driver itself is left as it is."
                    )
            if args.league_heartbeat:
                stop_requested = ControllerWatch(stop, stop.request, league_root / HEARTBEAT_FILE)
        if stop():
            log("Stop requested before driving; nothing else to do.")
            return 0
        if backend is None:
            log("Connecting to Trackmania (keep the game window in front) ...")
            session_dir = root / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S")
            session = open_live_session(config, session_dir, log, stop)
        else:
            log(f"Opening a headless tickgym gym on {backend.map_path.name} (no game window) ...")
            session = open_gym_session(config, backend, root, log, track)
        stop_hint = (
            f"run {launcher('STOP_FOREVER')}"
            if root.name == "main"
            else f"run train_forever.py stop --run-name {root.name}"
        )
        log(f"Training started. Press Ctrl+C here or {stop_hint} to stop safely.")
        outcome = trainer.run(session.environment, stop_requested=stop_requested)
        log(f"Training {outcome} ({stop.reason or 'no reason recorded'}); state saved in {root}")
        return 0
    except StoppedBeforeDriving:
        log("Stopped while waiting for Trackmania; nothing was driven.")
        return 0
    except SystemExit:
        raise
    except BaseException as exc:
        log(f"Training ended with an error: {type(exc).__name__}: {exc}")
        log("Everything learned up to the last save is kept; fix the issue and start again.")
        return 1
    finally:
        try:
            if session is not None:
                session.close()
        finally:
            if awake is not None:
                awake.stop()
            (root / STOP_FILE).unlink(missing_ok=True)
            finished.set()
            lock.close()
            log.close()


def car_iqn_settings(args: argparse.Namespace) -> IQNSettings | None:
    """A car's IQN settings, given by its league; refused with what IQN cannot do."""

    if not args.iqn_settings:
        return None
    if not args.remote_learner:
        raise SystemExit("an IQN car only drives for its league's shared learner")
    refused = [
        name
        for name, used in (
            ("detours (--scout)", args.scout),
            ("random starts (--start-tries)", args.start_tries > 0),
        )
        if used
    ]
    if refused:
        raise SystemExit(
            "an IQN car explores by its own rule and takes none of: " + ", ".join(refused)
        )
    try:
        return load_settings_file(Path(args.iqn_settings))
    except IQNError as exc:
        raise SystemExit(str(exc)) from exc


def iqn_league_settings(args: argparse.Namespace) -> IQNSettings | None:
    """A new league's IQN settings (``--learner-method iqn``), checked against what an IQN
    league cannot do; ``None`` for a QR-SAC league."""

    if args.learner_method != METHOD_IQN:
        if args.iqn_config:
            raise SystemExit("--iqn-config is for --learner-method iqn")
        return None
    if not args.shared_learner:
        raise SystemExit("IQN learns in one shared learner: add --shared-learner cuda (or cpu)")
    refused = [
        name
        for name, used in (
            ("--learner-scouts", args.learner_scouts > 0),
            ("--learner-practice", args.learner_practice),
            ("--learner-start-tries", args.learner_start_tries > 0),
            ("--learner-critic-warmup", args.learner_critic_warmup > 0),
            ("--gym-network", args.gym_network is not None),
        )
        if used
    ]
    if refused:
        raise SystemExit(
            "these options are for a QR-SAC league, not an IQN one: " + ", ".join(refused)
        )
    # Its learner takes both from its settings, so these were left out without a word.
    own = [
        name
        for name, used in (
            ("--learner-batch", args.learner_batch is not None),
            ("--learner-replay-rows", args.learner_replay_rows > 0),
        )
        if used
    ]
    if own:
        raise SystemExit(
            "an IQN (or Rainbow) league learns with the batch and the replay size in its "
            "settings file (batch_size and memory_capacity: --iqn-config), so these would be "
            "left out: " + ", ".join(own)
        )
    if not args.fresh and not args.source_run:
        raise SystemExit(
            "an IQN league starts --fresh, or from another IQN league's learner (--source-run)"
        )
    path = Path(args.iqn_config) if args.iqn_config else PROJECT_ROOT / IQN_DEFAULT_CONFIG
    try:
        return load_settings_file(path)
    except IQNError as exc:
        raise SystemExit(str(exc)) from exc


def iqn_continuation_refusal(source_run: str, settings: IQNSettings) -> str | None:
    """Why a new IQN league with ``settings`` cannot continue IQN league ``source_run``'s
    learner, in words; ``None`` when it can. Its network has to be built and read the same
    way (``iqn.NETWORK_SETTINGS``: the actions, layer sizes, cosine count, dueling head,
    noisy layers, mini-race clock): Rainbow is IQN with noisy layers, so neither continues
    the other. Asked before anything is recorded: a league recorded with settings its
    learner cannot load could never be started under its name."""

    try:
        theirs = load_settings_file(run_root(source_run) / IQN_SETTINGS_FILE)
    except IQNError as exc:
        return f"league '{source_run}' has no IQN settings this league can compare with: {exc}"
    differences = network_differences(theirs, settings)
    if not differences:
        return None
    return (
        f"the IQN network of league '{source_run}' was made with other settings than this "
        f"league's ({'; '.join(differences)}), so its learner cannot be continued with them. "
        f"Give this league the same ones (--iqn-config, or that league's {IQN_SETTINGS_FILE}), "
        "or start from scratch (--fresh)"
    )


def actor_critic_league_settings(args: argparse.Namespace) -> tuple[str, Any] | None:
    """A new league's CrossQ or REDQ settings (``--learner-method crossq`` or ``redq``,
    algorithms/league_methods.py), checked against what such a league cannot do, with the
    method; ``None`` for a league of another method. Both keep QR-SAC's driver, so the cars,
    the recipe's reward and rows, scouts, practice and start pedals work as for QR-SAC."""

    method = args.learner_method
    if method not in ACTOR_CRITIC_METHODS:
        for name, other in ((METHOD_CROSSQ, args.crossq_config), (METHOD_REDQ, args.redq_config)):
            if other:
                raise SystemExit(f"--{name}-config is for --learner-method {name}")
        return None
    title = TITLES[method]
    other_method = METHOD_REDQ if method == METHOD_CROSSQ else METHOD_CROSSQ
    if getattr(args, f"{other_method}_config"):
        raise SystemExit(f"--{other_method}-config is for --learner-method {other_method}")
    if not args.shared_learner:
        raise SystemExit(
            f"{title} learns in one shared learner: add --shared-learner cuda (or cpu)"
        )
    if args.gym_network is not None:
        raise SystemExit(
            f"{title} builds its driver and critics of plain layers, so --gym-network does "
            "not go with it"
        )
    if not args.fresh and not args.source_run:
        raise SystemExit(
            f"a {title} league starts --fresh, or from another {title} league's learner "
            "(--source-run)"
        )
    from tmrl_speedrun.algorithms.league_methods import MethodError
    from tmrl_speedrun.algorithms.league_methods import load_settings_file as load_method

    asked = getattr(args, f"{method}_config")
    path = Path(asked) if asked else PROJECT_ROOT / METHOD_DEFAULT_CONFIGS[method]
    try:
        settings = load_method(method, path)
    except MethodError as exc:
        raise SystemExit(str(exc)) from exc
    # Its learner waits for this many rows before any update: in a smaller replay it would
    # never learn (the learner refuses it too, but only once the league is recorded).
    asked_rows = int(getattr(args, "learner_replay_rows", 0) or 0)
    rows = asked_rows if asked_rows > 0 else DEFAULT_CAPACITY
    if settings.learning_starts > rows:
        raise SystemExit(
            f"{title} first learns once its replay holds {settings.learning_starts:,} rows "
            f"(learning_starts in {path.name}), but this league's replay holds {rows:,} "
            "(--learner-replay-rows): it would never learn. Give it a larger replay, or the "
            "method a smaller learning_starts"
        )
    return method, settings


def method_record(args: argparse.Namespace, method: str) -> dict[str, str]:
    """What a CrossQ or REDQ league's record says of its method: which, and the settings
    file it was made from (the league keeps its own copy)."""

    asked = getattr(args, f"{method}_config")
    path = Path(asked) if asked else PROJECT_ROOT / METHOD_DEFAULT_CONFIGS[method]
    return {"method": method, "method_config": project_relative(path)}


def car_ppo_settings(args: argparse.Namespace) -> PPOSettings | None:
    """A car's PPO settings, given by its league; refused with what PPO cannot do."""

    if not args.ppo_settings:
        return None
    if not args.remote_learner:
        raise SystemExit("a PPO car only drives for its league's shared learner")
    if args.iqn_settings:
        raise SystemExit("a car drives for IQN or for PPO, not both")
    refused = [
        name
        for name, used in (
            ("detours (--scout)", args.scout),
            ("random starts (--start-tries)", args.start_tries > 0),
            ("an averaged driver (--remote-average-driver)", args.remote_average_driver),
            ("weight noise (--noise-scout)", bool(args.noise_scout)),
        )
        if used
    ]
    if refused:
        raise SystemExit(
            "a PPO car drives only the learner's own driver and takes none of: "
            + ", ".join(refused)
        )
    try:
        return load_ppo_settings_file(Path(args.ppo_settings))
    except PPOError as exc:
        raise SystemExit(str(exc)) from exc


def ppo_league_settings(args: argparse.Namespace) -> PPOSettings | None:
    """A new league's PPO settings (``--learner-method ppo``), checked against what a PPO
    league cannot do; ``None`` for a league of another method."""

    if args.learner_method != METHOD_PPO:
        if args.ppo_config:
            raise SystemExit("--ppo-config is for --learner-method ppo")
        return None
    if not args.shared_learner:
        raise SystemExit("PPO learns in one shared learner: add --shared-learner cuda (or cpu)")
    if args.iqn_config:
        raise SystemExit("--iqn-config is for --learner-method iqn")
    refused = [
        name
        for name, used in (
            ("--learner-scouts", args.learner_scouts > 0),
            ("--learner-noise-scouts", args.learner_noise_scouts > 0),
            ("--learner-practice", args.learner_practice),
            ("--learner-start-tries", args.learner_start_tries > 0),
            ("--learner-critic-warmup", args.learner_critic_warmup > 0),
            ("--gym-network", args.gym_network is not None),
            ("--learner-average", args.learner_average is not None),
            ("--learner-batch", args.learner_batch is not None),
            ("--learner-replay-rows", args.learner_replay_rows > 0),
            ("--learner-replay-on-card", args.learner_replay_on_card),
            ("--learner-lean", args.learner_lean),
            ("--learner-fast", args.learner_fast),
            ("--learner-graph", args.learner_graph),
            ("--blocks-when-stalled", args.blocks_when_stalled is not None),
        )
        if used
    ]
    if refused:
        raise SystemExit(
            "PPO has no replay and learns only from its own driver's fresh rows (a noise "
            "scout's are a changed driver's), with the batch sizes in its settings, and the "
            "block step's trial leagues learn by QR-SAC; these options are for a QR-SAC "
            "league, not a PPO one: " + ", ".join(refused)
        )
    if not args.fresh and not args.source_run:
        raise SystemExit(
            "a PPO league starts --fresh, or from another PPO league's learner (--source-run)"
        )
    path = Path(args.ppo_config) if args.ppo_config else PROJECT_ROOT / PPO_DEFAULT_CONFIG
    try:
        return load_ppo_settings_file(path)
    except PPOError as exc:
        raise SystemExit(str(exc)) from exc


def ppo_record(args: argparse.Namespace) -> dict[str, str]:
    """What a PPO league's record says of its method: which, and the settings file it was
    made from (the league keeps its own copy, ppo.SETTINGS_FILE)."""

    path = Path(args.ppo_config) if args.ppo_config else PROJECT_ROOT / PPO_DEFAULT_CONFIG
    return {"method": METHOD_PPO, "method_config": project_relative(path)}


def league_method(spec: LeagueSpec) -> str:
    """How a league's driver learns."""

    return METHOD_QRSAC if spec.shared_learner is None else spec.shared_learner.method


def wsl_path(path: Path) -> str:
    """A Windows path as WSL sees it: ``C:\\a\\b`` is ``/mnt/c/a/b``."""

    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    if len(drive) != 1:
        raise SystemExit(f"{resolved} is not on a lettered drive, so WSL cannot reach it")
    return f"/mnt/{drive}/" + "/".join(resolved.parts[1:])


def learner_in_wsl(shared: SharedLearnerSpec | None) -> bool:
    """Whether a league's shared learner runs inside WSL on this PC."""

    return shared is not None and shared.device == "cuda" and THIS_PC.gpu_learner == LEARNER_WSL


def ere_escape(text: str) -> str:
    """``text`` as a POSIX extended regular expression that matches only itself (pkill)."""

    # The characters that mean something in such an expression; ']' and '}' alone do not.
    special = ".[()*+?{|^$\\"
    return "".join("\\" + character if character in special else character for character in text)


def end_wsl_learner(root: Path) -> None:
    """End a league's learner process inside WSL. Ending wsl.exe on Windows leaves the Linux
    process running, holding the graphics card's memory; only this league's learner is
    matched (by its exact folder, so a league whose name starts the same is left alone)."""

    try:
        pattern = "shared_learner\\.py --run " + ere_escape(wsl_path(root)) + " "
    except SystemExit:
        return  # not on a lettered drive: the learner could not have run in WSL
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        # --exec: straight to pkill, with no Linux shell in between to read the pattern.
        subprocess.call(
            ["wsl.exe", "-d", WSL_DISTRO, "--exec", "pkill", "-9", "-f", pattern],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
            creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
        )


def learner_files_mark(root: Path) -> tuple[tuple[str, int, int], ...]:
    """What a league learner's own files look like now (name, change time, size): its saved
    state, status and logs in the league's folder, and its replay cache there when it runs
    on this side. The league's other files are left out: the controller writes some of
    them, and only the learner's say whether it is still saving."""

    marks: list[tuple[str, int, int]] = []
    for folder in (root, root / LEARNER_REPLAY_FOLDER):
        try:
            paths = sorted(folder.iterdir())
        except OSError:
            continue
        for path in paths:
            if folder == root and not path.name.startswith("learner"):
                continue
            try:
                info = path.stat()
            except OSError:
                continue  # replaced or removed as it was looked at
            if stat.S_ISREG(info.st_mode):
                marks.append((f"{folder.name}/{path.name}", info.st_mtime_ns, info.st_size))
    return tuple(marks)


def wsl_replay_bytes(root: Path) -> int | None:
    """How many bytes the replay cache of league ``root``'s learner in WSL holds right now
    (in its Linux home folder, named after the league's whole folder as
    tools/shared_learner.py names it), read inside WSL; ``None`` when that cannot be
    read. The number grows while the learner writes its replay there, which nothing on the
    Windows side shows."""

    try:
        folder = wsl_replay_folder(wsl_path(root))
    except SystemExit:
        return None  # not on a lettered drive: no learner in WSL could have it
    try:
        done = subprocess.run(
            [
                "wsl.exe", "-d", WSL_DISTRO, "--cd", "~", "--exec",
                # No Linux shell in between: the league's name is passed as it is.
                "du", "-sb", "--", folder,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
        )  # fmt: skip
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    words = done.stdout.split()
    if done.returncode != 0 or not words:
        return None
    try:
        return int(words[0])
    except ValueError:
        return None


def wait_for_learner_save(
    learner: Any,
    root: Path,
    *,
    in_wsl: bool,
    log: Callable[[str], None],
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Wait on a learner that did not stop within LEARNER_STOP_WAIT_S for as long as it is
    still saving. Returns ``"stopped"`` once it has ended by itself, ``"stuck"`` once nothing
    it writes has changed for LEARNER_SAVE_QUIET_S, ``"unseen"`` in that case for a learner
    in WSL whose replay cache could not be looked at (so it may well still be writing it),
    and ``"too long"`` after LEARNER_SAVE_MAX_S."""

    log(
        f"The shared learner has not stopped after {LEARNER_STOP_WAIT_S / 60:.0f} min; it is "
        "most likely still saving its replay (several GB, which takes a while on a slow disk), "
        "so it is given more time while what it writes keeps changing."
    )

    def look(last_replay: int | None) -> tuple[Any, int | None]:
        replay = wsl_replay_bytes(root) if in_wsl else None
        replay = last_replay if replay is None else replay  # a failed look is no change
        return (learner_files_mark(root), replay), replay

    began = clock()
    mark, replay = look(None)
    seen_replay = replay is not None
    changed_at = began
    while True:
        try:
            learner.wait(timeout=LEARNER_SAVE_LOOK_S)
        except subprocess.TimeoutExpired:
            pass
        else:
            return "stopped"
        now = clock()
        current, replay = look(replay)
        seen_replay = seen_replay or replay is not None
        if current != mark:
            mark, changed_at = current, now
        elif now - changed_at >= LEARNER_SAVE_QUIET_S:
            return "stuck" if seen_replay or not in_wsl else "unseen"
        if now - began >= LEARNER_SAVE_MAX_S:
            return "too long"


def stop_learner(
    learner: Any, root: Path, *, in_wsl: bool, frozen: bool, log: Callable[[str], None]
) -> None:
    """Wait for a league's learner to stop after its stop file was written, and end it only
    when it is stuck.

    A learner the league found frozen while it ran (``frozen``) is ended once
    LEARNER_STOP_WAIT_S is over. Any other is still saving, as a rule: it is waited on while
    what it writes keeps changing (``wait_for_learner_save``), since ending it in the middle
    of its replay would lose the replay. A learner in WSL is then ended inside WSL as well
    (``end_wsl_learner``), as ending wsl.exe on Windows leaves it running on the card;
    except when its replay could not be looked at, when it may still be writing it, and is
    left to finish as before.
    """

    try:
        learner.wait(timeout=LEARNER_STOP_WAIT_S)
        return
    except subprocess.TimeoutExpired:
        pass
    outcome = "stuck" if frozen else wait_for_learner_save(learner, root, in_wsl=in_wsl, log=log)
    if outcome == "stopped":
        log("The shared learner has finished saving and stopped.")
        return
    learner.kill()
    if outcome == "unseen":
        log(
            "The shared learner did not stop in time, and what it writes inside WSL could not "
            "be looked at, so only wsl.exe was ended: inside WSL the learner may still be "
            "finishing its save, and it ends by itself once done. If the graphics card is "
            "still busy long after, run 'wsl --shutdown' in a terminal."
        )
        return
    if in_wsl:
        # Ending wsl.exe leaves the Linux process running, on the card.
        end_wsl_learner(root)
    if outcome == "too long":
        waited = (LEARNER_STOP_WAIT_S + LEARNER_SAVE_MAX_S) / 60
        log(
            f"The shared learner was still writing {waited:.0f} min after it was asked to "
            "stop, and was ended. Its replay may not have been saved, so its next start may "
            "first wait for new rows."
        )
    else:
        log("The shared learner did not stop in time and was ended.")


def wsl_disk_folder(distro: str) -> Path | None:
    """The Windows folder that holds the disk file of WSL's Linux ``distro``, as WSL itself
    records it; ``None`` off Windows or when it is not found. A learner in WSL keeps its
    replay on that disk, which grows on the Windows drive it is on; free space read from
    inside WSL says nothing about that drive."""

    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, WSL_REGISTRY_KEY) as installed:
            index = 0
            while True:
                try:
                    name = winreg.EnumKey(installed, index)
                except OSError:
                    return None
                index += 1
                with winreg.OpenKey(installed, name) as key:
                    try:
                        distribution = winreg.QueryValueEx(key, "DistributionName")[0]
                        base = winreg.QueryValueEx(key, "BasePath")[0]
                    except OSError:
                        continue
                if distribution == distro and isinstance(base, str) and base:
                    return Path(base.removeprefix("\\\\?\\"))
    except OSError:
        return None


def free_space_folders(in_wsl: bool) -> list[Path]:
    """The folders whose drives a league saves to: its runs folder, and the folder of WSL's
    disk when its learner runs there (``in_wsl``)."""

    folders = [RUNS_ROOT]
    if in_wsl:
        disk = wsl_disk_folder(WSL_DISTRO)
        if disk is not None:
            folders.append(disk)
    return folders


def lowest_free_space(folders: list[Path]) -> tuple[Path, float] | None:
    """(folder, free GB) for the folder whose drive has the least room; ``None`` when no
    drive could be read. Read on this side (on Windows, the Windows drives themselves)."""

    lowest: tuple[Path, float] | None = None
    for folder in folders:
        probe = folder
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent  # a league's folder may not be made yet
        try:
            free = shutil.disk_usage(probe).free / 2**30
        except OSError:
            continue
        if lowest is None or free < lowest[1]:
            lowest = (folder, free)
    return lowest


def free_space_words(folder: Path, free_gb: float) -> str:
    return f"only {free_gb:.1f} GB is free on the drive that holds {folder}"


def free_space_floors(shared_learner: bool, cars: int) -> tuple[float, float]:
    """(warn below, stop below), in GB of free space, for a league with a shared learner
    or one of ``cars`` cars that each learn (see FREE_SPACE_WARN_GB)."""

    if shared_learner:
        return FREE_SPACE_WARN_GB, FREE_SPACE_STOP_GB
    stop = round(min(FREE_SPACE_STOP_GB, FREE_SPACE_MARGIN_GB + FREE_SPACE_CAR_GB * cars), 1)
    return min(FREE_SPACE_WARN_GB, 2 * stop), stop


class NoRoomToStart(SystemExit):
    """A league refused for too little disk space: to be started again once there is room,
    so ``train`` ends with EXIT_INTERRUPTED rather than as a failure (``main``)."""


def check_free_space_to_start(
    in_wsl: bool, *, shared_learner: bool = True, cars: int = 0
) -> str | None:
    """Refuse a league with too little room to save (``free_space_floors`` says how much a
    league with a shared learner, or of ``cars`` cars that each learn, needs); returns a
    warning for a little room."""

    lowest = lowest_free_space(free_space_folders(in_wsl))
    if lowest is None:
        return None
    folder, free = lowest
    warn_gb, stop_gb = free_space_floors(shared_learner, cars)
    if free < stop_gb:
        what = (
            "a learner's replay alone is 3.5-4.8 GB"
            if shared_learner
            else "each car saves a replay of 0.2-0.3 GB"
        )
        raise NoRoomToStart(
            f"The league was not started: {free_space_words(folder, free)}, and it needs at "
            f"least {stop_gb:g} GB to save as it trains ({what}). Free some space and start it "
            "again; old leagues' replay caches are often the largest files."
        )
    if free < warn_gb:
        return (
            f"Low on disk space: {free_space_words(folder, free)}. The league stops by itself, "
            f"saving everything, if it falls below {stop_gb:g} GB."
        )
    return None


def check_gpu_learner(shared: Any) -> None:
    """Refuse a league whose GPU learner cannot run on this PC, before any car starts."""

    if shared is None or shared.device != "cuda":
        return
    if THIS_PC.gpu_learner == LEARNER_NONE:
        raise SystemExit(
            "this PC's setup found no graphics card that PyTorch can use, so a league with a "
            "GPU learner cannot start here; choose a league that learns on the processor, or "
            f"run {launcher('SETUP')} again if the PC has changed"
        )
    if THIS_PC.gpu_learner == LEARNER_WSL and not WSL_GPU_WRAPPER.is_file():
        raise SystemExit(f"the GPU learner needs {project_relative(WSL_GPU_WRAPPER)}")


def shared_learner_state(run_name: str) -> Path | None:
    """The saved learner of a shared-learner league, if ``run_name`` is one and has one.

    Its newest save, or the save before it (learner-state.bak.pt) when the newest is missing
    or will not load (cut off by a power cut or a crash of the PC), as the league's own
    learner reads them (``shared_learner.read_learner_state``). Read only: nothing in the
    source's folder is moved. When neither loads, the newest, so that the learner that
    starts from a copy of it says why it cannot; with no backup there is nothing to choose
    between, and the newest is not read here at all."""

    folder = run_root(run_name)
    spec = read_league_spec(folder / RUN_FILE)
    if spec is None or spec.shared_learner is None:
        return None
    newest, backup = folder / LEARNER_STATE_FILE, folder / LEARNER_STATE_BACKUP_FILE
    if newest.is_file() and (not backup.is_file() or learner_file_loads(newest)):
        return newest
    if backup.is_file() and learner_file_loads(backup):
        return backup
    return newest if newest.is_file() else None


def learner_file_loads(path: Path) -> bool:
    """Whether a saved learner's state loads (``shared_learner_state``). An error that says
    nothing about the file (another program still holding it, too little memory here) does
    not count against it: the learner that starts from it reads it again."""

    try:
        return isinstance(retry_while_busy(lambda: load_state(path)), dict)
    except (PermissionError, MemoryError):
        return True
    except Exception:  # a cut-off file: torch raises many kinds for one
        return False


def copy_flushed(source: Path, target: Path) -> None:
    """Copy ``source`` to ``target`` through a temporary file that is flushed to the disk
    before it takes the place of ``target``: a power cut during the copy leaves no cut-off
    ``target``, which would otherwise be taken for a saved state that is there."""

    temporary = target.with_name(target.name + ".tmp")
    try:
        with source.open("rb") as reading, temporary.open("wb") as writing:
            shutil.copyfileobj(reading, writing, 1024 * 1024)
            writing.flush()
            with contextlib.suppress(OSError):  # a folder that does not take it
                os.fsync(writing.fileno())
        replace_file(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def shared_learner_command(
    root: Path, spec: LeagueSpec, track: Track | None, source: Path | None
) -> list[str]:
    """How to start a league's shared learner: right here, or in WSL on a PC whose graphics
    card PyTorch reaches only from there (``this_pc``)."""

    shared = spec.shared_learner
    assert shared is not None
    if shared.device == "cuda" and THIS_PC.gpu_learner == LEARNER_WSL:
        place: Callable[[Path], str] = wsl_path
        command = [
            "wsl.exe", "-d", WSL_DISTRO, "--", "bash", wsl_path(WSL_GPU_WRAPPER),
            "python", "-u", wsl_path(SHARED_LEARNER_SCRIPT),
        ]  # fmt: skip
    else:
        place = str
        command = [sys.executable, "-u", str(SHARED_LEARNER_SCRIPT)]
    command += [
        "--run", place(root), "--config", spec.members[0].config,
        "--device", shared.device, "--batch", str(shared.batch_size),
    ]  # fmt: skip
    if shared.average_decay is not None:
        command += ["--average", repr(shared.average_decay)]
    if shared.explore_until_champion:
        command.append("--explore")
    if shared.lean_update:
        command.append("--lean-update")
    if shared.fast_update:
        command.append("--fast-update")
    if shared.graph_update:
        command.append("--graph-update")
    if shared.critic_warmup_updates:
        command += ["--critic-warmup", str(shared.critic_warmup_updates)]
    if shared.replay_rows:
        command += ["--capacity", str(shared.replay_rows)]
    if shared.replay_on_card:
        command.append("--replay-on-card")
    if track is not None:
        command += ["--track", track.id]
    backend = read_run_backend(root / RUN_FILE)
    if backend is not None and backend.sight is not None:
        # The learner has no gym: it is told how many inputs the cars' sight adds.
        command += ["--sight", backend.sight]
    if backend is not None and backend.network is not None:
        command += ["--network", backend.network]
    if shared.method == METHOD_IQN:
        command += ["--method", METHOD_IQN, "--iqn-settings", place(root / IQN_SETTINGS_FILE)]
    elif shared.method in ACTOR_CRITIC_METHODS:
        settings_file = root / METHOD_SETTINGS_FILES[shared.method]
        command += ["--method", shared.method, "--method-settings", place(settings_file)]
    elif shared.method == METHOD_PPO:
        command += ["--method", METHOD_PPO, "--method-settings", place(root / PPO_SETTINGS_FILE)]
    if source is not None:
        command += ["--source", place(source)]
    return command


def describe_learner(root: Path) -> str | None:
    status = read_learner_status(root)
    if status is None:
        return None
    line = (
        f"[learner] {status.get('updates', 0)} updates "
        f"({status.get('updates_per_s', 0.0):.1f}/s, "
        f"{status.get('samples_per_s', 0.0):,.0f} samples/s), rows in "
        f"{status.get('rows_per_s', 0.0):,.0f}/s, replay {status.get('replay_rows', 0):,}"
    )
    # Said only while they matter: a learner's critic warm-up still under way, and rows the
    # learner left out for looking further ahead than its recipe (older learners write
    # neither).
    warmup_left = status.get("critic_warmup_left")
    if _whole_count(warmup_left) and warmup_left > 0:
        line += f", critic warm-up {warmup_left:,} updates left"
    dropped = status.get("long_rows_dropped")
    if _whole_count(dropped) and dropped > 0:
        line += f", {dropped:,} rows left out for looking too far ahead"
    return line


def _whole_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def noise_scout_arguments(shared: SharedLearnerSpec, index: int, cars: int) -> list[str]:
    """What car ``index`` (from 0) of a league of ``cars`` is started with if it is one of
    the league's noise scouts; nothing for every other car."""

    if not shared.noise_scout(index, cars):
        return []
    return ["--noise-scout", sizes_text(shared.noise_sizes)]


ONE_LEARNER = "a league with one learner for every car (--league-members with --shared-learner)"


def single_run_refusal(args: argparse.Namespace) -> str | None:
    """Why a single run cannot take what only a league with one learner acts on; ``None``
    when it was given none of it. A league's own car is given ``--record-board`` by its
    league (``--league``), which is not refused."""

    if args.learner_noise_scouts > 0:
        return f"noise scouts (--learner-noise-scouts) are cars of {ONE_LEARNER}"
    if args.blocks_when_stalled is not None:
        return f"--blocks-when-stalled is for {ONE_LEARNER}"
    if args.record_board and not args.league:
        return f"--record-board is for {ONE_LEARNER}"
    return None


def one_learner_refusal(
    args: argparse.Namespace, root: Path, spec: LeagueSpec | None
) -> str | None:
    """Why a league cannot take the block step or the record board it was asked for: both
    need one learner for every car, and the block step a reward line from a driven lap to
    judge a box by. Nor can a league made before change its noise scouts. ``spec`` is
    ``None`` for a league about to be made. ``None`` when nothing asked for is impossible."""

    if spec is not None and args.learner_noise_scouts > 0:
        made = 0 if spec.shared_learner is None else spec.shared_learner.noise_scouts
        if made != args.learner_noise_scouts:
            return (
                f"league '{root.name}' was made with {made} noise scout(s), and a league "
                "keeps the cars it was made with; make a new league for "
                f"{args.learner_noise_scouts}"
            )
    blocks = args.blocks_when_stalled is not None
    if blocks and spec is not None and league_method(spec) == METHOD_PPO:
        return (
            "--blocks-when-stalled tries a box in trial leagues that learn by QR-SAC, so it "
            f"does not work with PPO league '{root.name}'"
        )
    if not blocks and not args.record_board:
        return None
    one_learner = bool(args.shared_learner) if spec is None else spec.shared_learner is not None
    if not one_learner:
        asked = [
            name
            for name, wanted in (
                ("--blocks-when-stalled", blocks),
                ("--record-board", bool(args.record_board)),
            )
            if wanted
        ]
        return (
            f"{' and '.join(asked)} {'need' if len(asked) > 1 else 'needs'} {ONE_LEARNER}; "
            "the cars of this league each learn for themselves"
        )
    if blocks and is_explore(resolve_track(root, args)):
        return (
            "--blocks-when-stalled needs a reward line from a driven lap to judge a box by, "
            "and a map added with no lap has none (its line is the league's own trail)"
        )
    return None


def league_replay_rows(
    shared: SharedLearnerSpec,
    config: ProjectConfig,
    sight: str | None,
    cars: int,
    say: Callable[[str], None],
    *,
    total_bytes: int | None = None,
) -> int:
    """The replay rows a new league records: what fits the memory where its learner will
    run (``replay_budget.replay_rows_for``; a learner in WSL has WSL's share of the PC's,
    half of it unless .wslconfig says otherwise), recorded only when that is less than the
    3,000,000 of before (0: those). A size asked for (``--learner-replay-rows``) is kept, with
    a word when it looks too big for this PC. The learner looks again at every start, where
    it runs, with the graphics card's memory too (tools/shared_learner.py)."""

    from tmrl_speedrun.replay_budget import (
        GB,
        HARD_SHARE,
        MOST_ROWS,
        describe_rows,
        replay_row_bytes,
        replay_rows_for,
        total_memory_bytes,
        wsl_memory_bytes,
    )
    from tmrl_speedrun.shared_learner import observation_dim_for

    total = total_memory_bytes() if total_bytes is None else total_bytes
    if total is None:
        return shared.replay_rows
    in_wsl = shared.device == "cuda" and THIS_PC.gpu_learner == LEARNER_WSL
    if in_wsl:
        total = wsl_memory_bytes(total)
    row = replay_row_bytes(observation_dim_for(config, sight), config.replay.storage_dtype)
    where = f"{total / GB:.0f} GB" + (" in WSL" if in_wsl else f", {cars} cars")
    if shared.replay_rows:
        most = replay_rows_for(total, row, cars=cars, in_wsl=in_wsl, share=HARD_SHARE, most=None)
        if shared.replay_rows > most:
            say(
                f"Careful: a replay of {describe_rows(shared.replay_rows, row)} is more than "
                f"this PC's memory ({where}) holds, about {most:,} rows. The learner keeps "
                "what fits at each start; a smaller --learner-replay-rows (or Replay size on "
                "the Advanced tab) avoids that."
            )
        return shared.replay_rows
    rows = replay_rows_for(total, row, cars=cars, in_wsl=in_wsl)
    if rows >= MOST_ROWS:
        return 0  # the 3,000,000 rows of before fit
    say(
        f"The league's replay holds {describe_rows(rows, row)}: what fits this PC's memory "
        f"({where}, rows of {row:,} bytes), not {MOST_ROWS:,} rows."
    )
    return rows


def create_league(
    root: Path, args: argparse.Namespace, say: Callable[[str], None] = print
) -> LeagueSpec:
    """Record a new league: its members, what they drive and where they start from.
    ``say`` is told what is worth a word (the replay's size, where it was fitted to this
    PC's memory)."""

    if read_run_config(root) is not None or (root / STATE_FILE).exists():
        raise SystemExit(
            f"run '{root.name}' already exists as a single run; pick a new --run-name for a league"
        )
    track = resolve_track(root, args)
    backend = resolve_backend(root, args, track)
    if backend is None:
        raise SystemExit("a league drives headless gyms: add --track <id>")
    iqn = iqn_league_settings(args)
    # CrossQ or REDQ (experimental): (method, its settings), else None.
    chosen = actor_critic_league_settings(args)
    # PPO (experimental): its settings, else None.
    ppo = ppo_league_settings(args)
    if ppo is not None and args.source_run:
        ppo_source = read_league_spec(run_root(args.source_run) / RUN_FILE)
        if ppo_source is None or league_method(ppo_source) != METHOD_PPO:
            raise SystemExit(
                f"'{args.source_run}' is not a PPO league; a PPO league continues only "
                "another PPO league's learner"
            )
    elif args.source_run:
        ppo_source = read_league_spec(run_root(args.source_run) / RUN_FILE)
        if ppo_source is not None and league_method(ppo_source) == METHOD_PPO:
            raise SystemExit(
                f"'{args.source_run}' is a PPO league; a league of another method cannot "
                "continue it"
            )
    if iqn is not None and args.source_run:
        source_spec = read_league_spec(run_root(args.source_run) / RUN_FILE)
        if source_spec is None or league_method(source_spec) != METHOD_IQN:
            raise SystemExit(
                f"'{args.source_run}' is not an IQN league; an IQN league continues only "
                "another IQN league's learner"
            )
    elif chosen is not None and args.source_run:
        title = TITLES[chosen[0]]
        source_spec = read_league_spec(run_root(args.source_run) / RUN_FILE)
        if source_spec is None or league_method(source_spec) != chosen[0]:
            raise SystemExit(
                f"'{args.source_run}' is not a {title} league; a {title} league continues "
                f"only another {title} league's learner"
            )
    elif iqn is None and args.source_run:
        source_spec = read_league_spec(run_root(args.source_run) / RUN_FILE)
        if source_spec is not None and league_method(source_spec) == METHOD_IQN:
            raise SystemExit(
                f"'{args.source_run}' is an IQN league; a QR-SAC league cannot continue it"
            )
        if source_spec is not None and league_method(source_spec) in ACTOR_CRITIC_METHODS:
            title = TITLES[league_method(source_spec)]
            raise SystemExit(
                f"'{args.source_run}' is a {title} league; a QR-SAC league cannot continue it"
            )
    if args.source_run and not args.fresh:
        # The sight and network the cars will really get (with nothing asked for, lidar on
        # a map added with no lap), against the champion's, for every method: otherwise the
        # league is recorded and its learner or cars fail to load the champion.
        mismatch = source_run_mismatch(args.source_run, backend, track)
        if mismatch is not None:
            raise SystemExit(mismatch)
    shared: SharedLearnerSpec | None = None
    if args.learner_noise_scouts > 0 and not args.shared_learner:
        # Asked for and silently left out, a test of them would be a test of nothing.
        raise SystemExit("noise scouts need a league with one shared learner (--shared-learner)")
    if args.shared_learner:
        testers = min(args.learner_testers, args.league_members)
        # The noise scouts are other cars than the ones that test or take detours. Fewer
        # than asked for would be another test than the one asked for, so that is refused.
        noise_scouts = max(0, args.learner_noise_scouts)
        detour_scouts = max(0, min(args.learner_scouts, args.league_members - testers))
        room = args.league_members - testers - detour_scouts
        if noise_scouts > room:
            raise SystemExit(
                f"a league of {args.league_members} cars of which {testers} test and "
                f"{detour_scouts} take detours has room for {max(room, 0)} noise scout(s), "
                f"not {noise_scouts}"
            )
        # A no-lap map gets the recipe and batch it was found to train with.
        config_name, batch_size = new_league_recipe(args, track)
        if chosen is not None and args.learner_batch is None:
            batch_size = chosen[1].batch_size  # CrossQ's or REDQ's own (the papers' 256)
        if ppo is not None:
            batch_size = ppo.minibatch_rows  # PPO's rows per step are in its settings
        try:
            shared = SharedLearnerSpec(
                device=args.shared_learner,
                # IQN's batch is in its settings (Linesight's 512).
                batch_size=batch_size if iqn is None else iqn.batch_size,
                testers=testers,
                average_decay=args.learner_average,
                # An untrained driver first has to find the finish at all. (An IQN driver
                # explores by its own schedule instead.)
                explore_until_champion=(
                    bool(args.fresh) and not args.no_learner_explore and iqn is None and ppo is None
                ),
                scouts=max(0, min(args.learner_scouts, args.league_members - testers)),
                # With scouts, they practise; with none, every car that does not test.
                practice=bool(args.learner_practice),
                lean_update=bool(args.learner_lean),
                fast_update=bool(args.learner_fast),
                graph_update=bool(args.learner_graph),
                critic_warmup_updates=max(0, int(args.learner_critic_warmup)),
                start_tries=float(args.learner_start_tries),
                replay_rows=int(args.learner_replay_rows),
                replay_on_card=bool(args.learner_replay_on_card),
                **(
                    {}
                    if iqn is None
                    else {
                        "method": METHOD_IQN,
                        "iqn_config": project_relative(
                            Path(args.iqn_config)
                            if args.iqn_config
                            else PROJECT_ROOT / IQN_DEFAULT_CONFIG
                        ),
                    }
                ),
                **({} if chosen is None else method_record(args, chosen[0])),
                **({} if ppo is None else ppo_record(args)),
                noise_scouts=noise_scouts,
                noise_sizes=parse_sizes(args.learner_noise_sizes) if noise_scouts else (),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        # One learner means one recipe for every car.
        members = default_members(root.name, args.league_members, recipe=((config_name, 1.0),))
    else:
        members = cpu_league_members(root.name, args, track)
    spec = LeagueSpec(
        members=members,
        source_run=None if args.fresh else (args.source_run or None),
        fresh=args.fresh,
        # The learner is elsewhere, so a car has nothing of its own to roll back.
        rollback=not args.no_rollback and shared is None,
        adopt_margin_ms=args.adopt_margin_ms,
        shared_learner=shared,
    )
    configs = load_league_configs(spec, track)
    # Cars of an earlier league of the same name (its folder deleted by hand, its cars'
    # not) would be resumed as they were, with their old map and recipe.
    left = [
        member.name
        for member in members
        if read_run_config(run_root(member.name)) is not None
        or any((run_root(member.name) / name).exists() for name in (STATE_FILE, STATE_BACKUP_FILE))
    ]
    if left:
        raise SystemExit(
            f"cars of an earlier league named '{root.name}' are still in runs/forever "
            f"({', '.join(left[:3])}{', ...' if len(left) > 3 else ''}), and this league's "
            "cars would carry on from them. Pick a new --run-name, or move those folders away"
        )
    if iqn is not None:
        problems = recipe_problems(configs[members[0].config], iqn)
        if problems:
            raise SystemExit(
                f"the recipe {members[0].config} cannot drive for IQN: " + "; ".join(problems)
            )
    if chosen is not None:
        from tmrl_speedrun.algorithms.league_methods import recipe_problems as method_problems

        problems = method_problems(chosen[0], configs[members[0].config])
        if problems:
            raise SystemExit(
                f"{TITLES[chosen[0]]} cannot learn from the recipe {members[0].config}: "
                + "; ".join(problems)
            )
    if ppo is not None:
        problems = ppo_recipe_problems(configs[members[0].config])
        if problems:
            raise SystemExit(
                f"the recipe {members[0].config} cannot drive for PPO: " + "; ".join(problems)
            )
    source_spec = (
        read_league_spec(run_root(args.source_run) / RUN_FILE)
        if args.source_run and not args.fresh
        else None
    )
    if source_spec is not None and source_spec.shared_learner is not None:
        # What would stop this league from continuing a league with one learner is said now,
        # before the league is recorded under its name: once recorded, a league keeps its
        # cars and recipe, and one that cannot start could never be started under it.
        if shared is None:
            # Cars that learn by themselves take the trained critics of the source's
            # learner, which must be there, readable, and trained under these cars' rules.
            check_source_critics(args.source_run, configs, recipe_option="--league-config")
        elif league_method(spec) != METHOD_QRSAC and shared_learner_state(args.source_run) is None:
            # Only a QR-SAC learner can start from a car's champion instead (fitting its
            # critics first); every other method continues the source's learner itself.
            raise SystemExit(
                f"league '{args.source_run}' has no saved learner ({LEARNER_STATE_FILE}) for "
                f"this {TITLES[league_method(spec)]} league to continue from. Its learner saves "
                "every few minutes: train it a little longer, or start from scratch (--fresh)"
            )
    if iqn is not None and source_spec is not None:
        # An IQN learner continues the source's network only as it was built and read.
        refusal = iqn_continuation_refusal(str(args.source_run), iqn)
        if refusal is not None:
            raise SystemExit(refusal)
    if shared is not None and iqn is None and ppo is None:
        # A replay that fits this PC's memory (``replay_budget``), unless one was asked for.
        rows = league_replay_rows(
            shared, configs[members[0].config], backend.sight, len(members), say
        )
        if rows != shared.replay_rows:
            shared = dataclasses.replace(shared, replay_rows=rows)
            spec = dataclasses.replace(spec, shared_learner=shared)
    root.mkdir(parents=True, exist_ok=True)
    if iqn is not None:
        # Frozen with the league: its learner and cars read this copy at every start.
        write_settings_file(root / IQN_SETTINGS_FILE, iqn)
    if chosen is not None:
        from tmrl_speedrun.algorithms.league_methods import write_settings_file as write_method

        # Frozen with the league: its learner reads this copy at every start.
        write_method(root / METHOD_SETTINGS_FILES[chosen[0]], chosen[1])
    if ppo is not None:
        write_ppo_settings_file(root / PPO_SETTINGS_FILE, ppo)  # frozen, as IQN's
    write_run_config(root, members[0].config, resolve_timebase(root, args.reward_dt))
    record_run_backend(root / RUN_FILE, backend)
    if track is not None:
        record_run_track(root / RUN_FILE, track.id)
    record_league_spec(root / RUN_FILE, spec)
    return spec


def cpu_league_members(
    name: str, args: argparse.Namespace, track: Track | None
) -> tuple[LeagueMember, ...]:
    """The cars of a new league whose cars each learn (no shared learner): the mix of
    recipes asked for, or one recipe for every car with --league-config.

    On a map added with no lap, every car gets the short look-ahead recipe that a GPU league
    there gets (``new_league_recipe``) unless --league-config names another: with the
    standard mix (gamma 0.999) GPU leagues found no lap in 30 minutes on such maps. The
    car's own recipe sets its samples per update (256 there). That is for a league that
    starts from scratch (--fresh), or continues a run trained with that recipe: a league
    that continues a driver trained under other rules (another reward or gamma, or the
    64x64 driver --source gives) keeps the mix asked for, as before, since that driver's
    critics and replay belong to those rules."""

    mix = RECIPES[args.league_recipe]
    if args.league_config:
        config = lap_twin(project_relative(Path(args.league_config)), args, track)
        return tuple(
            dataclasses.replace(member, config=config)
            for member in default_members(name, args.league_members, recipe=mix)
        )
    if is_explore(track) and (
        args.fresh or source_trained_with(args.source_run, NO_LAP_LEAGUE_CONFIG, track)
    ):
        mix = ((NO_LAP_LEAGUE_CONFIG, 1.0),)
    return default_members(name, args.league_members, recipe=mix)


def source_trained_with(source_run: str | None, config_name: str, track: Track | None) -> bool:
    """Whether the run or league ``source_run`` was trained under the same rules as the
    recipe ``config_name`` (``check_compatible``, both read for ``track``, so that only the
    recipes count); ``False`` when there is no such run or it cannot be told."""

    if not source_run:
        return False
    recorded = read_run_config(run_root(source_run))  # a league records its first car's
    if recorded is None:
        return False
    theirs, ours = (PROJECT_ROOT / recorded).resolve(), (PROJECT_ROOT / config_name).resolve()
    if not theirs.is_file() or not ours.is_file():
        return False
    try:
        check_compatible(
            {"source": load_run_config(theirs, track), "recipe": load_run_config(ours, track)}
        )
    except (RuntimeError, ValueError, OSError, KeyError, TypeError):
        return False
    return True


def load_league_configs(spec: LeagueSpec, track: Track | None = None) -> dict[str, ProjectConfig]:
    configs = {}
    for name in sorted({member.config for member in spec.members}):
        config_path = (PROJECT_ROOT / name).resolve()
        if not config_path.is_file():
            raise SystemExit(f"league config not found: {name}")
        configs[name] = load_run_config(config_path, track)
    try:
        check_compatible(configs)
    except RuntimeError as exc:
        raise SystemExit(f"these configs cannot share a league: {exc}") from exc
    return configs


def champion_polished(root: Path) -> bool:
    """Whether the league's champion as it stands has already been fine-tuned."""

    tools = str(PROJECT_ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    try:
        from auto_polish import already_polished
    except ImportError:
        return False
    return bool(already_polished(root.name, root))


def fine_tune_champion(root: Path) -> int:
    """Fine-tune a stalled league's champion on lap time (``tools/auto_polish.py``).

    Part of the same session as far as anyone watching can tell: its lines go to the run's
    log, the run stays locked, and the usual stop request ends it after the round it is
    driving. Stopped part-way, it goes on from there the next time the league stalls.
    """

    log = Console(root / "console.log")
    lock = acquire_run_lock(root)
    stop_file = root / STOP_FILE
    stop_file.unlink(missing_ok=True)

    def on_signal(_signum: int, _frame: Any) -> None:
        stop_file.write_text("Ctrl+C\n", encoding="utf-8")

    signals = [signal.SIGINT] + ([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])
    earlier = [signal.signal(number, on_signal) for number in signals]
    command = [
        sys.executable, "-u", str(AUTO_POLISH_SCRIPT), "run",
        "--run", root.name, "--stop-file", str(stop_file),
    ]  # fmt: skip
    try:
        log(
            "Training has stopped finding faster champions, so the champion is now "
            "fine-tuned on lap time (the cars and the learner are saved and closed). "
            "Stop as usual to end it."
        )
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1"
            ),
            # Its own group: Ctrl+C here becomes a stop request, not a break in mid-round.
            creationflags=(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        assert process.stdout is not None
        for raw in iter(process.stdout.readline, b""):
            text = raw.decode("utf-8", errors="replace").rstrip()
            if text:
                log(text)
            touch(root / HEARTBEAT_FILE)
        code = process.wait()
        if code != 0:
            log(
                f"The fine-tuning ended with an error (exit code {code}); its own log is "
                f"under runs/polish/auto/{root.name}/"
            )
        return 0 if code == 0 else 1
    finally:
        for number, handler in zip(signals, earlier, strict=True):
            signal.signal(number, handler)
        stop_file.unlink(missing_ok=True)
        lock.close()
        log.close()


def blocks_tried(root: Path) -> bool:
    """Whether the league's champion as it stands has already had its block step."""

    tools = str(PROJECT_ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    try:
        from auto_detour import already_tried
    except ImportError:
        return True  # without the tool there is nothing to try
    return bool(already_tried(root.name, root))


def run_between_sessions(
    root: Path, script: Path, opening: str, failed: str, extra: list[str] | None = None
) -> tuple[int, bool]:
    """Run one of a stalled league's own tools on it while its cars and learner are closed
    (as ``fine_tune_champion`` runs the fine-tuner).

    Part of the same session as far as anyone watching can tell: the tool's lines go to the
    run's log, the run stays locked, and the usual stop request reaches the tool as its
    stop file. ``extra`` goes on the tool's command line. Returns the tool's exit code, and
    whether it was asked to stop.
    """

    log = Console(root / "console.log")
    lock = acquire_run_lock(root)
    stop_file = root / STOP_FILE
    stop_file.unlink(missing_ok=True)

    def on_signal(_signum: int, _frame: Any) -> None:
        stop_file.write_text("Ctrl+C\n", encoding="utf-8")

    signals = [signal.SIGINT] + ([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])
    earlier = [signal.signal(number, on_signal) for number in signals]
    command = [
        sys.executable, "-u", str(script), "run",
        "--run", root.name, "--stop-file", str(stop_file), *(extra or []),
    ]  # fmt: skip
    try:
        log(opening)
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1"
            ),
            # Its own group: Ctrl+C here becomes a stop request, not a break in mid-round.
            creationflags=(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        assert process.stdout is not None
        for raw in iter(process.stdout.readline, b""):
            text = raw.decode("utf-8", errors="replace").rstrip()
            if text:
                log(text)
            touch(root / HEARTBEAT_FILE)
        code = process.wait()
        if code != 0:
            log(failed.format(code=code))
        return code, stop_file.exists()
    finally:
        for number, handler in zip(signals, earlier, strict=True):
            signal.signal(number, handler)
        stop_file.unlink(missing_ok=True)
        lock.close()
        log.close()


def try_blocks(root: Path, minutes_left: float | None = None) -> str:
    """Try a kill block on a stalled league's slowest corners (``tools/auto_detour.py``).

    A copy of the league trains with the block; the league itself changes only if the
    copy's driver is the faster one on the league's own track, and then it gets that
    driver. With ``minutes_left`` (what is left of the league's time limit) the step keeps
    within it. Returns ``"kept"``, ``"not kept"``, ``"out of time"`` (no room for a trial;
    nothing was tried), ``"stopped"`` or ``"error"``.
    """

    code, stopped = run_between_sessions(
        root,
        AUTO_DETOUR_SCRIPT,
        "Training has stopped finding faster champions, so a kill block is tried on the "
        "driver's own approach to its slowest corner (the cars and the learner are saved "
        "and closed; a copy of the league does the trying). Stop as usual to end it.",
        "The block step ended with an error (exit code {code}); its own log is under "
        f"runs/detour/auto/{root.name}/",
        None if minutes_left is None else ["--max-minutes", f"{max(0.0, minutes_left):.1f}"],
    )
    if stopped:
        return "stopped"
    if code != 0:
        return "error"
    tools = str(PROJECT_ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    try:
        from auto_detour import OUT_OF_TIME, RESULT_FILE, STATUS_FILE, champion_number, folder_for

        folder = folder_for(root.name, champion_number(root))
        if not (folder / RESULT_FILE).is_file():
            status = json.loads((folder / STATUS_FILE).read_text(encoding="utf-8"))
            if isinstance(status, dict) and status.get("state") == OUT_OF_TIME:
                return "out of time"
        record = json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))
    except (ImportError, OSError, ValueError):
        return "error"
    return "kept" if isinstance(record, dict) and record.get("kept") is True else "not kept"


def command_league(args: argparse.Namespace, spec: LeagueSpec | None) -> int:
    """Run a league. If it stalled and was asked to, a kill block is tried and the league
    trains on, or its champion is fine-tuned."""

    began = time.monotonic()
    budget = args.max_minutes
    # The PC stays awake for the whole run: the sessions, and any block step or fine-tuning
    # between them (they run from this thread).
    awake = KeepAwake()
    # Said once, in the first session's log (league_session reads it from ``args``, as the
    # sessions after a block step read what is left of the time limit).
    args.keep_awake_note = awake.start()
    try:
        while True:
            after: dict[str, Any] = {}
            code = league_session(args, spec, after)
            args.keep_awake_note = None
            # Time the PC slept is not the run's either.
            began += float(after.get("slept_s", 0.0))
            if code != 0:
                return code
            root = run_root(args.run_name)
            if after.get("blocks"):
                # The step's time is the run's: it gets what is left of the time limit.
                left = None if budget is None else budget - (time.monotonic() - began) / 60
                outcome = try_blocks(root, minutes_left=left)
                if outcome == "stopped":
                    return 0
                if outcome != "kept" and after.get("polish"):
                    return fine_tune_champion(root)
                # Train on: from the kept driver, or as it was until there is a new champion.
                spec = read_league_spec(root / RUN_FILE)
                if budget is not None:
                    args.max_minutes = budget - (time.monotonic() - began) / 60
                    if args.max_minutes < 1:
                        return 0
                continue
            if after.get("polish"):
                return fine_tune_champion(root)
            return code
    finally:
        awake.stop()


def league_session(args: argparse.Namespace, spec: LeagueSpec | None, after: dict[str, Any]) -> int:
    """Run every member of a league at once and merge their progress into one run folder.

    ``after["polish"]`` is set when the session stopped because the league stalled and its
    champion is to be fine-tuned, and ``after["slept_s"]`` is the time the PC slept through
    in it. ``args.keep_awake_note``, when there, says whether the PC is kept awake
    (``KeepAwake``), for the log.
    """

    awake_note: str | None = getattr(args, "keep_awake_note", None)
    root = run_root(args.run_name)
    # Asked for what this league cannot do: refused before anything is made or started.
    refusal = one_learner_refusal(args, root, spec)
    if refusal is not None:
        raise SystemExit(refusal)
    # Too little room to save: refused before anything is made or started too. What is
    # enough depends on what the league saves: a shared learner's replay, or its cars'.
    in_wsl = (
        learner_in_wsl(spec.shared_learner)
        if spec is not None
        else args.shared_learner == "cuda" and THIS_PC.gpu_learner == LEARNER_WSL
    )
    saves_learner, saving_cars = (
        (spec.shared_learner is not None, len(spec.members))
        if spec is not None
        else (bool(args.shared_learner), int(args.league_members or 0))
    )
    space_floors = free_space_floors(saves_learner, saving_cars)
    space_warning = check_free_space_to_start(
        in_wsl, shared_learner=saves_learner, cars=saving_cars
    )
    made_notes: list[str] = []  # what making the league had to say, for its log
    if spec is None:
        spec = create_league(root, args, say=made_notes.append)
    track = resolve_track(root, args)
    configs = load_league_configs(spec, track)
    backend = read_run_backend(root / RUN_FILE)
    if backend is None:
        raise SystemExit(f"league '{root.name}' has no headless backend recorded")
    iqn_league = league_method(spec) == METHOD_IQN
    if iqn_league and not (root / IQN_SETTINGS_FILE).is_file():
        raise SystemExit(f"IQN league '{root.name}' has lost its {IQN_SETTINGS_FILE}")
    # CrossQ or REDQ (experimental): its learner reads the league's frozen settings; its
    # cars are QR-SAC cars, so nothing changes for them.
    actor_critic = league_method(spec) if league_method(spec) in ACTOR_CRITIC_METHODS else None
    if actor_critic is not None:
        frozen = METHOD_SETTINGS_FILES[actor_critic]
        if not (root / frozen).is_file():
            raise SystemExit(f"{TITLES[actor_critic]} league '{root.name}' has lost its {frozen}")
    # PPO (experimental): its learner and its cars read the league's frozen settings.
    ppo_league = league_method(spec) == METHOD_PPO
    if ppo_league and not (root / PPO_SETTINGS_FILE).is_file():
        raise SystemExit(f"PPO league '{root.name}' has lost its {PPO_SETTINGS_FILE}")
    log = Console(root / "console.log")
    if awake_note is not None:
        log(awake_note)
    if space_warning is not None:
        log(space_warning)
    for note in made_notes:
        log(note)
    polish_after = args.polish_when_stalled
    if iqn_league and polish_after is not None:
        # The fine-tuning (auto_polish.py) changes a QR-SAC driver's weights only.
        log(
            "--polish-when-stalled is left out: an IQN champion is not fine-tuned "
            "(polish_driver.py tunes QR-SAC drivers only)."
        )
        polish_after = None
    lock = acquire_run_lock(root)
    stop = StopSignal(stop_file=root / STOP_FILE)
    finished = threading.Event()
    _KEEP_ALIVE.append(install_stop_handlers(stop, finished))
    (root / STOP_FILE).unlink(missing_ok=True)
    SessionLimits(
        max_training_laps=args.max_laps,
        max_minutes=args.max_minutes,
        stop_below_ms=(
            None if args.stop_below_seconds is None else round(args.stop_below_seconds * 1000)
        ),
        polish_after_stall_minutes=polish_after,
        blocks_after_stall_minutes=args.blocks_when_stalled,
    ).write(root / SESSION_LIMITS_FILE)
    processes: dict[str, subprocess.Popen[bytes]] = {}
    learner: subprocess.Popen[bytes] | None = None
    learner_watch: LearnerWatch | None = None
    learner_frozen = False  # found frozen while the league ran (LearnerWatch)
    shared = spec.shared_learner
    # The limits file can be changed while the league runs (the control panel does): the
    # block step is only ever taken where it can be (see ``one_learner_refusal``); its trial
    # leagues learn by QR-SAC, so only in a QR-SAC league (not IQN, CrossQ or REDQ).
    blocks_possible = (
        shared is not None and not is_explore(track) and league_method(spec) == "qrsac"
    )
    # Where an earlier learner listened says nothing about the one about to start: the
    # cars wait for the new learner's own address instead of calling an old port.
    (root / ADDRESS_FILE).unlink(missing_ok=True)
    # Before the league's view reads its champion: one a new kill block rules out is put away.
    set_aside_records(root, RUNS_ROOT, spec, () if track is None else track.kill_blocks, log)
    aggregator = LeagueAggregator(
        root, RUNS_ROOT, spec, eval_every_episodes=args.eval_every, log=log
    )
    outcome = "error"
    # How the session ended (forever_league.SESSION_EXIT_CODES): failed unless it gets to
    # its end the ordinary way. ``failure`` is set when its learner ended by itself, and
    # ``to_carry_on`` when it stops to be started again (too little space, a frozen learner).
    ending = SESSION_FAILED
    failure: str | None = None
    to_carry_on = False
    try:
        new_members = [
            member for member in spec.members if not (run_root(member.name) / STATE_FILE).exists()
        ]
        source: tuple[Path, str] | None = None
        check_gpu_learner(shared)
        if new_members and not spec.fresh:
            learner_state = (
                shared_learner_state(spec.source_run)
                if spec.source_run and shared is not None
                else None
            )
            if learner_state is not None:
                # Another league's shared learner: its networks are in that learner's own
                # saved state, not in any car. This league's learner carries on from a copy.
                if not (root / LEARNER_STATE_FILE).exists():
                    copy_flushed(learner_state, root / LEARNER_STATE_FILE)
                    log(
                        f"The learner continues from league '{spec.source_run}''s learner"
                        + (
                            "."
                            if learner_state.name == LEARNER_STATE_FILE
                            else f" as of its save before the newest ({learner_state.name}): "
                            f"its newest ({LEARNER_STATE_FILE}) is missing or will not load."
                        )
                    )
            elif iqn_league or actor_critic is not None:
                # A car's packaged champion would be a QR-SAC driver's state, with critics
                # that are not this method's.
                kind = "IQN" if iqn_league else TITLES[league_method(spec)]
                raise SystemExit(
                    f"league '{spec.source_run}' has no saved learner for this {kind} league "
                    "to continue from"
                )
            elif ppo_league:
                # PPO needs its value network too, which only a PPO learner's save holds.
                raise SystemExit(
                    f"league '{spec.source_run}' has no saved learner for this PPO league to "
                    "continue from"
                )
            elif spec.source_run:
                # From a league with one learner, cars that learn by themselves take its
                # learner's critics, which must fit their recipes (checked again here, as
                # when the league was made: ``package_with_learner_critics``). A learner of
                # this league's own fits a car's champion's critics first instead.
                source = package_source_run(
                    spec.source_run, log, configs,
                    cars_learn=shared is None, recipe_option="--league-config",
                )  # fmt: skip
            elif args.source:
                source_path = Path(args.source)
                source = (source_path, args.source_sha256 or sha256_file(source_path))
            else:
                raise SystemExit("a new league needs --source-run or --source to start from")
        log(
            f"League '{root.name}': {len(spec.members)} cars on {backend.map_path.name} "
            "(headless, one CPU core each)"
        )
        aggregator.start_session()
        touch(root / HEARTBEAT_FILE)
        # Each car's command to carry on from its own saved state, for a restart after TICK
        # stopped answering (``tick_service``).
        resume_commands: dict[str, list[str]] = {}

        def launch_car(name: str, command: list[str]) -> None:
            member_root = run_root(name)
            member_root.mkdir(parents=True, exist_ok=True)
            (member_root / STOP_FILE).unlink(missing_ok=True)
            with (member_root / "stderr.log").open("ab") as errors:
                processes[name] = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=errors,
                    env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
                    creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                )

        for index, member in enumerate(spec.members):
            tests = shared is None or index < shared.testers
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()), "train",
                "--run-name", member.name,
                "--league", root.name, "--league-heartbeat",
                "--torch-threads", "1",
                "--eval-every", str(args.eval_every if tests else COLLECTOR_EVAL_EVERY),
                "--laps-per-side", str(args.laps_per_side),
                "--promote-margin-ms", str(args.promote_margin_ms),
                "--rollback-after", str(args.rollback_after),
            ]  # fmt: skip
            if not spec.rollback:
                command.append("--no-rollback")
            if spec.adopt_margin_ms is not None:
                command += ["--adopt-margin-ms", repr(spec.adopt_margin_ms)]
            if shared is not None:
                command.append("--remote-learner")
                if tests and shared.average_decay is not None:
                    command.append("--remote-average-driver")
                # The last cars scout; the first ones test, and a testing car's training
                # laps are the driver's own.
                scout = not tests and index >= len(spec.members) - shared.scouts
                if scout:
                    command.append("--scout")
                # Practice: the scouts, or with none every car that neither tests nor
                # drives changed weights (a noise scout).
                if shared.practice and (
                    scout
                    or (
                        not tests
                        and shared.scouts == 0
                        and not shared.noise_scout(index, len(spec.members))
                    )
                ):
                    command.append("--scout-practice")
                if not tests and shared.start_tries > 0:
                    command += ["--start-tries", repr(shared.start_tries)]
                if iqn_league:
                    command += ["--iqn-settings", str(root / IQN_SETTINGS_FILE)]
                if ppo_league:
                    command += ["--ppo-settings", str(root / PPO_SETTINGS_FILE)]
                command += noise_scout_arguments(shared, index, len(spec.members))
                # Only a car that tests drives laps from the real start to keep (a QR-SAC
                # driver's: the record board keeps actor weights the fine-tune can use; a PPO
                # driver is QR-SAC's driver network, so its weights are kept too).
                if tests and args.record_board and not iqn_league:
                    command.append("--record-board")
            resume_commands[member.name] = list(command)
            if member in new_members:
                command += [
                    "--config", str(PROJECT_ROOT / member.config),
                    "--backend", BACKEND_TICKGYM, "--map", str(backend.map_path),
                    "--gym-steering", backend.steering, "--gym-seed", str(backend.seed),
                    # A car never picks its own sight: it takes the league's, or none.
                    *(
                        ["--gym-no-sight"]
                        if backend.sight is None
                        else ["--gym-sight", backend.sight]
                    ),
                    *(
                        []
                        if backend.network is None
                        else ["--gym-network", backend.network]
                    ),
                    "--member-seed-offset", str(member.seed_offset),
                    "--alpha-multiplier", repr(member.alpha_multiplier),
                ]  # fmt: skip
                if track is not None:
                    command += ["--track", track.id]
                if spec.fresh or shared is not None:
                    # With a shared learner a car's own driver is only a place to put the
                    # learner's; where the league starts from is the learner's business.
                    command.append("--fresh")
                else:
                    assert source is not None
                    command += ["--source", str(source[0]), "--source-sha256", source[1]]
            launch_car(member.name, command)
        if shared is not None:
            (root / LEARNER_STOP_FILE).unlink(missing_ok=True)
            command = shared_learner_command(
                root, spec, track, None if source is None else source[0]
            )
            # Taken before the learner starts, so a status left by an earlier one is not
            # mistaken for this one's first write.
            learner_watch = LearnerWatch(root / LEARNER_STATUS_FILE)
            with (root / "learner-stderr.log").open("ab") as errors:
                learner = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=errors,
                    creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            log(
                f"One learner for every car, on the {'GPU' if shared.device == 'cuda' else 'CPU'}"
                f" (batch {shared.batch_size}); {shared.testers} car(s) also test the driver"
                + (f", {shared.scouts} scout." if shared.scouts else ".")
            )
            if iqn_league:
                log(
                    "Learning method: IQN set up the way Linesight uses it (algorithms/iqn.py; "
                    f"settings {IQN_SETTINGS_FILE}, made from {shared.iqn_config}). The cars "
                    "choose among key presses and explore by IQN's own rule."
                )
            if actor_critic is not None:
                title = TITLES[actor_critic]
                log(
                    f"Learning method: {title}, experimental (one 15-minute trial so far) "
                    f"(algorithms/league_methods.py; settings {METHOD_SETTINGS_FILES[actor_critic]}"
                    f", made from {shared.method_config}). The cars drive the learner's driver "
                    f"as a QR-SAC driver; only the critics that judge it are {title}'s."
                )
            if ppo_league:
                log(
                    "Learning method: PPO (experimental, algorithms/ppo.py; settings "
                    f"{PPO_SETTINGS_FILE}, made from {shared.method_config}). The cars drive the "
                    "learner's newest driver; it learns from each batch of their fresh rows "
                    "in a few passes, then drops it. Rows from an older driver are dropped."
                )
            if shared.start_tries > 0:
                log(
                    f"The cars that do not test begin {shared.start_tries:.0%} of their "
                    "training laps with pedals picked at random (start_tries.py)."
                )
            if shared.noise_scouts:
                log(
                    f"{shared.noise_scouts} of the cars that do not test are noise scouts: "
                    "each of their training races is driven with slightly changed weights "
                    f"(sizes {sizes_text(shared.noise_sizes)}; weight_noise.py)."
                )
            if args.record_board:
                log(
                    "Record board: the driver fastest from the real start is kept in "
                    f"runs/forever/{root.name}/record-actor.pt (record.json says its time)."
                )
        elif new_members and not spec.fresh:
            log(
                f"{len(new_members)} new car(s) are getting ready (re-fitting critics); "
                "this takes a minute or two."
            )
        elif new_members:
            log(f"{len(new_members)} new car(s) start from an untrained driver.")
        log(
            "League started. Press Ctrl+C here or run "
            f"train_forever.py stop --run-name {root.name} to stop every car safely."
        )
        reported: set[str] = set()
        # Cars that stopped because TICK stopped answering, waiting for it to come back.
        waiting_for_tick: set[str] = set()
        tick_lost_at: float | None = None
        tick_recoveries = 0
        stopping = False
        said_polished = False
        said_tried = False
        next_learner_line = time.monotonic() + 60.0
        # A PC that slept: what the league's timers leave out (JumpWatch).
        jumps = JumpWatch(clock=aggregator.clock)
        # The drives the league saves to, looked at every few minutes.
        space_folders = free_space_folders(learner_in_wsl(shared))
        next_space_check = time.monotonic() + FREE_SPACE_EVERY_S
        space_warned_at: float | None = None
        while True:
            time.sleep(LEAGUE_POLL_S)
            touch(root / HEARTBEAT_FILE)
            slept = jumps()
            if slept:
                aggregator.skip_time(slept)
                if learner_watch is not None:
                    learner_watch.skip_time(slept)
                after["slept_s"] = float(after.get("slept_s", 0.0)) + slept
                log(
                    f"The league was held up for {slept / 60:.0f} min, most likely while the PC "
                    "slept; that time does not count towards its time limit or stall rule."
                )
            if learner is not None and time.monotonic() >= next_learner_line:
                next_learner_line = time.monotonic() + 60.0
                line = describe_learner(root)
                if line is not None:
                    log(line)
            active = {name for name, process in processes.items() if process.poll() is None}
            aggregator.poll(active=active)
            for name, process in processes.items():
                if name not in active and name not in reported:
                    reported.add(name)
                    if not stopping or process.returncode != 0:
                        log(
                            f"{name} stopped (exit code {process.returncode}); see "
                            f"runs/forever/{name}/console.log"
                        )
                    if (
                        not stopping
                        and process.returncode != 0
                        and name in resume_commands
                        and tick_recoveries < TICK_RECOVERIES_PER_SESSION
                        and outage_in(console_tail(run_root(name) / "console.log"))
                    ):
                        if not waiting_for_tick:
                            tick_lost_at = time.monotonic()
                            log(
                                "TICK stopped answering. The league waits for it and restarts "
                                "its cars when it answers again (open TICK and press Start "
                                "Services if it is closed); the learner waits meanwhile."
                            )
                        waiting_for_tick.add(name)
            if waiting_for_tick and not stopping:
                if tick_answers():
                    # Give a TICK that has just started a moment to take sessions.
                    time.sleep(TICK_SETTLE_S)
                    for name in sorted(waiting_for_tick):
                        launch_car(name, resume_commands[name])
                        reported.discard(name)
                    tick_recoveries += 1
                    log(
                        f"TICK answers again: restarted {len(waiting_for_tick)} car(s) from "
                        "their saved state."
                    )
                    waiting_for_tick.clear()
                    tick_lost_at = None
                    continue
                if tick_lost_at is not None and time.monotonic() - tick_lost_at > TICK_WAIT_S:
                    log(
                        f"TICK did not answer for {TICK_WAIT_S / 3600:.0f} h; the league stops. "
                        "Start TICK, then start training again to carry on."
                    )
                    waiting_for_tick.clear()
            if not active and waiting_for_tick and not stopping:
                continue  # every car is waiting for TICK; the league is not over
            if not active:
                said = aggregator.stop_reason or stop.reason or "stop requested"
                if not stopping:
                    outcome, ending = "error: every car stopped by itself", SESSION_FAILED
                elif failure is not None:
                    outcome, ending = f"error: {failure}", SESSION_FAILED
                elif to_carry_on:
                    outcome = f"interrupted ({said}); start it again to carry on"
                    ending = SESSION_INTERRUPTED
                else:
                    outcome, ending = f"stopped ({said})", SESSION_COMPLETED
                break
            if stopping:
                continue
            reason = (stop.reason or "stop requested") if stop() else None
            if reason is None and learner is not None and learner.poll() is not None:
                # Cars without a learner would drive the same driver for ever. A failure:
                # nothing asked the learner to end.
                reason = f"the shared learner stopped (exit code {learner.returncode})"
                if learner.returncode in KILLED_EXIT_CODES:
                    # SIGKILL: on Linux and in WSL the system's own way of freeing memory.
                    reason += (
                        f": the system ended it, {OUT_OF_MEMORY_WORDS}. Its replay is sized "
                        "to fit this PC's memory from its next start; start the league again"
                    )
                failure = reason
                aggregator.stop_reason = reason
                log(f"Stopping: {reason}; see runs/forever/{root.name}/learner-console.log")
            if reason is None and learner_watch is not None:
                # A learner that hangs is not noticed by its exit: the cars would drive its
                # last driver for ever.
                quiet = learner_watch.quiet_minutes()
                if quiet is not None:
                    learner_frozen = True  # ended after the stop wait, not waited on longer
                    to_carry_on = True  # it goes on from its last save when started again
                    reason = (
                        f"the shared learner has written nothing for {quiet:.0f} min, so it "
                        "seems frozen"
                    )
                    aggregator.stop_reason = reason
                    log(
                        f"Stopping: {reason}. The cars stop and save; the learner is ended if "
                        "it does not stop by itself. Start the league again to go on from its "
                        f"last save; see runs/forever/{root.name}/learner-console.log."
                    )
            if reason is None and time.monotonic() >= next_space_check:
                next_space_check = time.monotonic() + FREE_SPACE_EVERY_S
                lowest = lowest_free_space(space_folders)
                warn_gb, stop_gb = space_floors
                if lowest is not None and lowest[1] < stop_gb:
                    savers = "every car and the learner" if shared is not None else "every car"
                    reason = (
                        f"{free_space_words(*lowest)}, so the league stops while {savers} can "
                        "still save; free some space and start it again"
                    )
                    to_carry_on = True
                    aggregator.stop_reason = reason
                    log(f"Stopping automatically: {reason}.")
                elif lowest is not None and lowest[1] < warn_gb:
                    now = time.monotonic()
                    if space_warned_at is None or now - space_warned_at >= 3600.0:
                        space_warned_at = now  # said again each hour it stays low
                        log(
                            f"Low on disk space: {free_space_words(*lowest)}. The league stops "
                            f"by itself, saving everything, if it falls below {stop_gb:g} GB."
                        )
            if reason is None:
                reason = aggregator.limit_reached(root / SESSION_LIMITS_FILE)
                if reason is not None and reason.startswith(STALL_REASON):
                    limits = aggregator.limits
                    stalled = aggregator.stalled_minutes() or 0.0
                    blocks_due = (
                        blocks_possible
                        and limits.blocks_after_stall_minutes is not None
                        and stalled >= limits.blocks_after_stall_minutes
                    )
                    # An IQN champion is not fine-tuned (polish_driver.py tunes QR-SAC
                    # drivers only), and an IQN league takes no block step either.
                    long_race = fine_tune_too_long(aggregator.best_time_ms)
                    polish_due = (
                        not iqn_league
                        and not long_race
                        and limits.polish_after_stall_minutes is not None
                        and stalled >= limits.polish_after_stall_minutes
                    )
                    if iqn_league and not said_polished:
                        said_polished = True
                        log(
                            f"{reason[0].upper()}{reason[1:]}; an IQN champion is not "
                            "fine-tuned, so training goes on."
                        )
                    elif long_race and not said_polished:
                        said_polished = True
                        log(
                            f"{reason[0].upper()}{reason[1:]}; races here take "
                            f"{aggregator.best_time_ms / 60000:.1f} min, too long for the "
                            "fine-tune to measure its small changes, so training goes on."
                        )
                    if blocks_due and not blocks_tried(root):
                        # The block comes first: a new way round a corner is worth more
                        # than fine-tuning the old one, and is fine-tuned afterwards.
                        after["blocks"] = True
                        after["polish"] = polish_due and not champion_polished(root)
                    elif polish_due and not champion_polished(root):
                        after["polish"] = True
                    else:
                        # Nothing new to try or to fine-tune: train on until there is a
                        # new champion.
                        if polish_due and not said_polished:
                            said_polished = True
                            log(
                                f"{reason[0].upper()}{reason[1:]}, and this champion is "
                                "already fine-tuned: training goes on."
                            )
                        elif blocks_due and not polish_due and not said_tried:
                            said_tried = True
                            log(
                                f"{reason[0].upper()}{reason[1:]}, and this champion has "
                                "had its block step: training goes on."
                            )
                        reason = None
                if reason is not None:
                    aggregator.stop_reason = reason
                    log(f"Stopping automatically: {reason}.")
            if reason is not None:
                stopping = True
                aggregator.note = "stopping"
                log(f"Stopping {len(active)} car(s) and saving ...")
                for name in active:
                    (run_root(name) / STOP_FILE).write_text(
                        datetime.now(UTC).isoformat() + "\n", encoding="utf-8"
                    )
        aggregator.poll(active=set())
        log(f"League {outcome}; every car's state is saved under runs/forever/")
        return SESSION_EXIT_CODES[ending]
    except SystemExit:
        raise
    except BaseException as exc:
        outcome = f"error: {type(exc).__name__}: {exc}"
        ending = SESSION_FAILED
        log(f"The league controller ended with an error: {type(exc).__name__}: {exc}")
        return SESSION_EXIT_CODES[ending]
    finally:
        try:
            # Never leave cars running without a controller.
            for name, process in processes.items():
                if process.poll() is None:
                    (run_root(name) / STOP_FILE).write_text("controller exit\n", encoding="utf-8")
            for process in processes.values():
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=120)
            if learner is not None:
                # After the cars, so their last rows are in before it saves.
                (root / LEARNER_STOP_FILE).write_text("controller exit\n", encoding="utf-8")
                stop_learner(
                    learner, root, in_wsl=learner_in_wsl(shared), frozen=learner_frozen, log=log
                )
                line = describe_learner(root)
                if line is not None:
                    log(line)
            aggregator.end_session(outcome)
            # For whoever started it (the block step, a person): how it ended, beside its
            # exit code. Never in the way of the rest of the clean-up.
            with contextlib.suppress(OSError, ValueError):
                write_session_end(root, ending, outcome, aggregator.session_seconds())
        finally:
            (root / STOP_FILE).unlink(missing_ok=True)
            finished.set()
            lock.close()
            log.close()


# Play's lap of a fine-tuned champion, kept in that fine-tune's folder: the champion's own
# lap file (champion-lap-inputs.txt) stays the champion's.
FINE_TUNED_LAP_INPUTS_FILE = "play-lap-inputs.txt"


def command_play(args: argparse.Namespace) -> int:

    from tmrl_speedrun.evaluation import (
        DeterministicEvaluationStopped,
        FrozenDeterministicSACPolicy,
        run_live_deterministic_evaluation,
    )

    root = run_root(args.run_name)
    champion_path = root / CHAMPION_ACTOR_FILE
    if not champion_path.exists():
        raise SystemExit(f"no champion found at {champion_path}; train first")
    # A league's champion file keeps the one before it, read when the newest will not load
    # (read_champion_file); a single run's has none, and its error is raised as before.
    champion_path, champion = read_champion_file(champion_path)
    if settings_in(champion) is not None:
        raise SystemExit(
            "Play drives QR-SAC champions only, and this run's champion is an IQN driver. "
            f"Time it with tools/compare_drivers.py --run {args.run_name} instead."
        )
    backend = resolve_backend(root, args)
    if backend is not None and backend.network is not None:
        raise SystemExit(
            f"Play builds plain layers only, and this run's driver is a {backend.network} "
            "network. Export its lap instead: tools/polish_driver.py lap --run "
            f"{args.run_name} --driver {champion_path} --out <folder>"
        )
    log = Console(root / "console.log")
    # A finished fine-tune of this very champion that its own check timed faster is driven
    # instead (tools/auto_polish.py keeps it apart; the league never writes it in).
    tuned = fine_tuned_champion(root, champion["actor"])
    driver_path = champion_path if tuned is None else tuned.path
    lap_inputs = root / CHAMPION_LAP_INPUTS_FILE
    if tuned is not None:
        lap_inputs = tuned.path.parent / FINE_TUNED_LAP_INPUTS_FILE
        log(
            f"Driving the fine-tuned champion: {tuned.usual_ms / 1000:.3f} s against the "
            f"champion's {tuned.champion_ms / 1000:.3f} s on the fine-tune's held-out real "
            f"laps ({tuned.path})."
        )
    lock = acquire_driver_lock() if backend is None else acquire_run_lock(root)
    stop = StopSignal(stop_file=root / STOP_FILE)
    finished = threading.Event()
    _KEEP_ALIVE.append(install_stop_handlers(stop, finished))
    (root / STOP_FILE).unlink(missing_ok=True)
    session = None
    runner_owns_environment = False
    game_lock = None
    demo = False
    try:
        track = resolve_track(root, args)
        config = load_run_config(resolve_config(root, args.config), track)
        policy = FrozenDeterministicSACPolicy(
            observation_dim=int(champion["observation_dim"]),
            hidden_sizes=tuple(int(width) for width in champion["hidden_sizes"]),
            actor_state=champion["actor"] if tuned is None else tuned.actor,
            source_checkpoint_sha256=sha256_file(driver_path),
            algorithm_name="qrsac",
            pedal_modes=int(champion["pedal_modes"]),
            hybrid_mode_distribution=str(champion["hybrid_mode_distribution"]),
        )
        times: list[int] = []

        def on_lap(attempt: Any) -> None:
            if attempt.finish_time_ms is not None:
                times.append(int(attempt.finish_time_ms))
                log(
                    f"[play {attempt.attempt}] {attempt.finish_time_ms / 1000:.3f}s  "
                    f"(best {min(times) / 1000:.3f}s)"
                )
            else:
                log(f"[play {attempt.attempt}] no finish ({attempt.reason})")

        laps = args.laps
        if backend is not None:
            session = open_gym_session(config, backend, root, log, track)
            play_gym_champion(session.environment, policy, lap_inputs, log, stop)
            session.close()
            session = None
            if args.no_demo or stop():
                return 0
            if backend.sight is not None:
                log(
                    "This driver sees through the simulator's rays, which the game does not have, "
                    "so it is not driven there. Load its lap's inputs in TICK to watch it."
                )
                return 0
            if not bridge_answers(config.bridge.host, config.bridge.port):
                # Without the game plugin the lap would wait for the game for ever.
                log(
                    "The lap is not shown in the game: the game's TMRLSpeedrunBridge plugin "
                    "is not answering. That needs Trackmania running with Openplanet (Club "
                    "access) and the plugin loaded; the AI Trainer window installs the "
                    "plugins. The lap's inputs above can be watched in TICK."
                )
                return 0
            # Then let the same driver be watched: one lap in the real game unless a
            # number of laps was asked for.
            demo = True
            laps = args.laps if args.laps < PLAY_UNTIL_STOPPED_LAPS else 1
            try:
                game_lock = acquire_driver_lock()
            except SystemExit:
                log("Something else is driving the game, so the lap is not shown there.")
                return 0
            log(
                f"Showing {laps} lap{'s' if laps != 1 else ''} in the game. Trackmania must "
                "be on this map with the bridge plugin running."
            )
        finish_zone = None
        if demo and backend is not None:
            # TICK can keep a race going past the line; the lap then ends on the finish
            # trigger's shape, so the driver stops there and the lap gets a time.
            from tmrl_speedrun.lap_recorder import read_finish_zone

            with contextlib.suppress(TrackError, OSError):
                _uid, finish_zone = read_finish_zone(backend.map_path)
        session_dir = root / "sessions" / ("play-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        session = open_live_session(config, session_dir, log, stop)
        who = "champion" if tuned is None else "fine-tuned champion"
        log(f"Driving the {who}. Press Ctrl+C here or run {launcher('STOP_FOREVER')} to stop.")
        runner_owns_environment = True  # the runner closes (and neutralizes) the environment
        live_environment = session.environment
        if finish_zone is not None:
            from tmrl_speedrun.lap_recorder import FinishAtLine

            live_environment = FinishAtLine(live_environment, finish_zone)
        if demo and backend is not None and backend.steering == FULL_LOCK_STEERING:
            # Full lock as the simulator gives it (tickgym_environment.FULL_LOCK_FROM).
            live_environment = FullLockSteering(live_environment)
        with contextlib.suppress(DeterministicEvaluationStopped):
            run_live_deterministic_evaluation(
                environment=live_environment,
                policy=policy,
                attempts=laps,
                reset_timeout_s=10.0,
                attempt_sink=on_lap,
                stop_requested=stop,
                initial_baseline=session.baseline,
                control_interruption_threshold_s=config.action.hold_watchdog_timeout_s,
            )
        if times:
            log(
                f"Champion laps: {len(times)} finished, best {min(times) / 1000:.3f}s "
                "(diagnostic timer, not an official PB)."
            )
        return 0
    except StoppedBeforeDriving:
        log("Stopped while waiting for Trackmania; nothing was driven.")
        return 0
    except SystemExit:
        raise
    except BaseException as exc:
        if demo:
            # The headless lap and its inputs are done; only the showing failed.
            log(f"Could not show the lap in the game: {type(exc).__name__}: {exc}")
            for line in explain_live_start_failure(exc):
                log(line)
            log("The lap's inputs are saved, so it can still be watched through TICK.")
            return 0
        log(f"Play ended with an error: {type(exc).__name__}: {exc}")
        for line in explain_live_start_failure(exc):
            log(line)
        return 1
    finally:
        try:
            if session is not None:
                if runner_owns_environment:
                    session.close_support()
                else:
                    session.close()
        finally:
            (root / STOP_FILE).unlink(missing_ok=True)
            finished.set()
            if game_lock is not None:
                game_lock.close()
            lock.close()
            log.close()


def bridge_answers(host: str, port: int, timeout_s: float = 1.0) -> bool:
    """Whether the game's telemetry plugin (TMRLSpeedrunBridge) takes a connection now. A
    PC without Openplanet, or a game without the plugin loaded, has nothing listening."""

    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def explain_live_start_failure(exc: BaseException) -> list[str]:
    """What to change in the game when a live lap could not start, if that is known.

    The startup check only reports that telemetry "did not settle"; what it saw says why.
    """

    evidence = getattr(exc, "evidence", None)
    if not isinstance(evidence, dict) or evidence.get("failure_type") != "TimeoutError":
        return []
    if not evidence.get("received_frame_count"):
        return [
            "The game sent no telemetry, so the TMRLSpeedrunBridge plugin is not running.",
            "In the game press F3, choose Openplanet > Signature Mode > Developer, load "
            "TMRLSpeedrunBridge from the Developer menu, start a race on the map and "
            "press Play again.",
        ]
    if evidence.get("nonneutral_prefix_or_interruption_frames"):
        return ["The car's controls were not at rest. Let go of every key and stick, then retry."]
    return ["Telemetry arrived too slowly to start. Be in a race on the map and try again."]


def play_gym_champion(
    environment: TickGymEnvironment,
    policy: Any,
    inputs_path: Path,
    log: Callable[[str], None],
    stop: Callable[[], bool],
) -> None:
    """Drive the champion (or its fine-tuned driver) once in the gym, from the standard
    start, and save the lap as a TICK input file at ``inputs_path``. The lap is exactly
    repeatable; a champion's test time is its average over several starts, so it usually
    differs from this one lap."""

    environment.start()
    observation = environment.reset().observation
    steps = 0
    while True:
        if stop():
            log("Stopped before the lap finished.")
            return
        result = environment.step(policy.act(observation))
        observation = result.observation
        steps += 1
        if result.terminated or result.truncated:
            break
    if result.reason != "finish":
        log(f"[play 1] no finish ({result.reason}) after {steps} decisions")
        return
    environment.export_lap(inputs_path)
    log(f"[play 1] {result.frame.race_time_ms / 1000:.3f}s  ({steps} decisions, headless)")
    log(f"Lap inputs saved to {inputs_path}")
    log("That exact lap can be replayed by loading the file in TICK's input editor.")


def command_stop(args: argparse.Namespace) -> int:
    root = run_root(args.run_name)
    root.mkdir(parents=True, exist_ok=True)
    (root / STOP_FILE).write_text(datetime.now(UTC).isoformat() + "\n", encoding="utf-8")
    print(
        "Stop requested. The trainer releases the controls at its next decision, saves, "
        "and exits (saving can take a few seconds)."
    )
    return 0


def command_set_timebase(args: argparse.Namespace) -> int:
    """Record a new timebase for an existing run; the trainer applies it at its next start."""

    root = run_root(args.run_name)
    if read_run_config(root) is None:
        raise SystemExit(f"run '{args.run_name}' has no run.json yet; start it once first")
    requested = parse_timebase({"reward_dt": args.reward_dt})
    lock = acquire_driver_lock()  # refuses while a trainer or play session is running
    try:
        previous = record_run_timebase(root, requested)
    finally:
        lock.close()
    if previous == requested:
        print(
            f"Run '{args.run_name}' already charges reward time with the "
            f"{describe_timebase(requested)}."
        )
    else:
        print(
            f"Run '{args.run_name}': reward time will be charged with the "
            f"{describe_timebase(requested)} from its next start "
            f"(was the {describe_timebase(previous)})."
        )
    return 0


def command_status(args: argparse.Namespace) -> int:
    path = run_root(args.run_name) / STATUS_FILE
    if not path.exists():
        print("No run status yet. Start training first.")
        return 0
    status = json.loads(path.read_text(encoding="utf-8"))
    counters = status["counters"]
    champion = status.get("champion") or {}
    last_eval = status.get("last_evaluation") or {}

    def seconds(value: float | None) -> str:
        return "-" if value is None else f"{value / 1000:.3f}s"

    state = "running" if status["running"] else "stopped"
    print(f"Updated:           {status['updated_at_utc']}  ({state}: {status['note']})")
    print(
        f"Training episodes: {counters['training_episodes']}  "
        f"finishes: {counters['training_finishes']}"
    )
    print(f"Updates:           {counters['online_updates']}   replay rows: {status['replay_rows']}")
    print(
        f"Recent train mean: {seconds(status.get('recent_training_mean_ms'))}  "
        f"best training lap: {seconds(counters.get('best_training_finish_ms'))}"
    )
    print(
        f"Tests:             {counters['eval_blocks']} blocks, "
        f"{counters['promotions']} promotions, {counters['rollbacks']} rollbacks"
    )
    print(
        f"Champion:          {champion.get('origin')} at training episode "
        f"{champion.get('promoted_at_training_episode')}"
    )
    if last_eval:
        print(
            f"Last test:         candidate {seconds(last_eval.get('candidate_mean_ms'))} vs "
            f"champion {seconds(last_eval.get('champion_mean_ms'))} "
            f"-> {last_eval.get('decision')}"
        )
    timebase = read_run_timebase(run_root(args.run_name))
    if timebase is not None:
        print(f"Reward time:       {describe_timebase(timebase)}")
    backend = read_run_backend(run_root(args.run_name) / RUN_FILE)
    if backend is not None:
        print(f"Drives:            headless tickgym gym on {backend.map_path.name}")
    print(
        "Map:               "
        + (read_run_track(run_root(args.run_name) / RUN_FILE) or DEFAULT_TRACK_ID)
    )
    learner_line = describe_learner(run_root(args.run_name))
    if learner_line is not None:
        print("Shared learner:    " + learner_line.removeprefix("[learner] "))
    league = status.get("league") if isinstance(status.get("league"), dict) else None
    if league:
        speed = league.get("combined_speed")
        print(
            f"League:            {league.get('running_members', 0)} of "
            f"{len(league.get('members', []))} cars running"
            + ("" if speed is None else f", {speed:.0f}x real time combined")
        )
        for row in league.get("members", []):
            row_speed = row.get("speed")
            print(
                f"  {row['name']:24s} {seconds(row.get('champion_ms')):>9s}  "
                f"laps {row.get('laps', 0):5d}  "
                + ("     -" if row_speed is None else f"{row_speed:5.1f}x")
                + f"  promoted {row.get('promotions', 0)}  adopted {row.get('adoptions', 0)}  "
                f"{row.get('config', '')}  temp x{row.get('alpha_multiplier', 1):g}"
            )
    print("Times use the project's diagnostic race timer, not official PB evidence.")
    return 0


def runs_on_track(track_id: str) -> list[str]:
    """Runs created for a track, league cars left out (their league stands for them)."""

    runs = []
    if RUNS_ROOT.is_dir():
        for folder in sorted(RUNS_ROOT.iterdir()):
            run_file = folder / RUN_FILE
            if not run_file.is_file() or read_member_record(run_file) is not None:
                continue
            if (read_run_track(run_file) or DEFAULT_TRACK_ID) == track_id:
                runs.append(folder.name)
    return runs


def command_tracks(_args: argparse.Namespace) -> int:
    tracks = list_tracks(TRACKS_ROOT)
    if not tracks:
        print("No tracks yet. Add one with: train_forever.py track-add --map <file> --lap <file>")
        return 0
    for track in tracks:
        length = "-" if track.length_m is None else f"{track.length_m:.0f} m"
        pb = "-" if track.pb_seconds is None else f"{track.pb_seconds:.3f} s"
        ready = "" if track.map_path.is_file() else "  (map file missing)"
        print(f"{track.id:24s} {track.name:24s} {length:>8s}  PB {pb:>10s}{ready}")
        runs = runs_on_track(track.id)
        print(f"  runs: {', '.join(runs) if runs else 'none yet'}")
    return 0


def command_track_explore(args: argparse.Namespace) -> int:
    """Add a map with no lap at all: only its file. A league on the track grows the reward
    line from its own driving (trail.py). It may settle on a slower route than a line made
    from a driven lap would give."""

    from tmrl_speedrun.explore_environment import read_start
    from tmrl_speedrun.tickgym_environment import TickGymError
    from tmrl_speedrun.track_builder import sha256_of
    from tmrl_speedrun.tracks import track_id_from_name
    from tmrl_speedrun.trail import add_explore_track

    map_path = Path(args.map).expanduser().resolve()
    if not map_path.is_file():
        print(f"Track not added: map file not found: {map_path}", file=sys.stderr)
        return 1
    try:
        track_id = args.id or track_id_from_name(map_path.name)
        map_uid, start, forward = read_start(map_path)
        track = add_explore_track(
            tracks_root=TRACKS_ROOT,
            project_root=PROJECT_ROOT,
            map_path=map_path,
            map_uid=map_uid,
            map_sha256=sha256_of(map_path),
            start=start,
            forward=forward,
            track_id=track_id,
            name=args.name,
            downloaded=bool(getattr(args, "downloaded", False)),
        )
    except (TrackError, TickGymError) as exc:
        print(f"Track not added: {exc}", file=sys.stderr)
        return 1
    # The order the road takes the checkpoints in, from a scan of the map's ground
    # (map_line.py). Without it a league can commit to a checkpoint the others cannot be
    # reached from (trail.Compass). A help only: a map the scan cannot read gets no order.
    if not os.environ.get("TMRL_NO_ORDER_SCAN"):
        try:
            from map_line import write_order_for

            write_order_for(map_path, TRACKS_ROOT / track.id, print)
        except Exception as exc:  # never a reason not to add the map
            print(f"The checkpoints' order was not read from the map ({exc}).")
    print(
        f"Added '{track.id}' with no lap: a {track.length_m:.0f} m stub ahead of the start. A "
        "league on it grows the line from its own driving. Train on it with: train_forever.py "
        f"train --run-name <name> --track {track.id}"
    )
    return 0


def command_track_add(args: argparse.Namespace) -> int:
    from tmrl_speedrun.track_builder import add_track

    my_pb = getattr(args, "my_pb", False)
    if sum(bool(choice) for choice in (args.lap, my_pb, getattr(args, "no_lap", False))) > 1:
        print("Track not added: give one of --lap, --my-pb and --no-lap.", file=sys.stderr)
        return 1
    if getattr(args, "no_lap", False):
        return command_track_explore(args)
    if my_pb:
        from tmrl_speedrun.game_map import map_identity
        from tmrl_speedrun.replay_file import autosaves_folder, find_pb_replay

        identity = map_identity(Path(args.map))
        found = find_pb_replay(identity[0]) if identity else None
        if found is None:
            where = autosaves_folder()
            print(
                "Track not added: no replay of your personal best on this map is in "
                + (
                    f"{where} (the game saves one there when you set a PB)"
                    if where is not None
                    else "the game's folders, which were not found on this PC (on Linux, "
                    "name the game's Wine folder with TM_AI_WINE_PREFIX)"
                )
                + ". Give a lap with --lap, or --no-lap.",
                file=sys.stderr,
            )
            return 1
        args.lap = str(found[0])
        print(f"Using your PB replay: {found[0].name}", flush=True)
    if not args.lap:
        print(
            "Track not added: give one lap of yours with --lap <a game replay or a TICK input "
            "file>, --my-pb to use the game's replay of your personal best, or --no-lap to let "
            "the AI find its own way (it may settle on a slower route).",
            file=sys.stderr,
        )
        return 1
    try:
        track = add_track(
            tracks_root=TRACKS_ROOT,
            project_root=PROJECT_ROOT,
            map_path=Path(args.map),
            lap_inputs_path=Path(args.lap),
            progress=load_config(TRACK_CHECK_CONFIG).progress,
            track_id=args.id,
            name=args.name,
            pb_seconds=args.pb,
        )
    except TrackError as exc:
        print(f"Track not added: {exc}", file=sys.stderr)
        return 1
    print(f"Added. Train on it with: train_forever.py train --run-name <name> --track {track.id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run-name", default="main", help="folder under runs/forever")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser(
        "train", help="train until stopped (resumes automatically)", parents=[common]
    )
    train.add_argument(
        "--config",
        default=None,
        help="config for a NEW run (an existing run always uses the config it was created with)",
    )
    train.add_argument(
        "--source", default=str(DEFAULT_SOURCE), help="learner checkpoint for a new run"
    )
    train.add_argument(
        "--source-sha256",
        default=DEFAULT_SOURCE_SHA256,
        help="expected SHA-256 of --source (empty string skips the check)",
    )
    train.add_argument(
        "--source-run",
        default=None,
        help="start a NEW run from the champion of this forever run instead of --source",
    )
    train.add_argument(
        "--eval-every", type=int, default=10, help="training episodes between champion tests"
    )
    train.add_argument(
        "--laps-per-side", type=int, default=3, help="deterministic laps per driver per test"
    )
    train.add_argument("--promote-margin-ms", type=float, default=100.0)
    train.add_argument(
        "--timing-laps",
        type=int,
        default=None,
        help=(
            "where laps repeat exactly (a gym): time each champion on this many fresh starts "
            "no test chose it on (default: twice --laps-per-side; 0 = the old way, the first "
            "test block's average)"
        ),
    )
    train.add_argument(
        "--promote-noise",
        type=float,
        default=1.0,
        help=(
            "a re-test promotes only when the candidate is faster by the margin plus this "
            "many standard errors of the start-by-start difference (0 = the margin alone)"
        ),
    )
    train.add_argument(
        "--rollback-after",
        type=int,
        default=3,
        help="test blocks without a promotion before rolling back",
    )
    train.add_argument(
        "--warmup-updates",
        type=int,
        default=None,
        help=(
            "offline critic updates when a new run is created (default: 640,000 samples' "
            "worth, which is 20,000 at batch 32)"
        ),
    )
    train.add_argument(
        "--league-members",
        type=int,
        default=None,
        help=(
            "create a NEW league of this many headless trainers that share their fastest "
            "champion (needs --backend tickgym --map, and --source-run or --source)"
        ),
    )
    train.add_argument(
        "--league-config",
        default=None,
        help="give every member of a new league this config instead of the default mix",
    )
    train.add_argument(
        "--league-recipe",
        choices=sorted(RECIPES),
        default="default",
        help=(
            "which mix of configs a new league's members get: 'default' fine-tunes the "
            "64x64 driver; 'big' is the larger driver from --fresh; 'calm' adds the low-"
            "randomness recipes beside two big-a cars; 'calm-only' is every car calm. On a "
            "map added with no lap every car of a --fresh league (or of one that continues "
            "a run trained with it) gets big-calm2-short instead, as in a GPU league, "
            "unless --league-config names a recipe"
        ),
    )
    train.add_argument(
        "--fresh",
        action="store_true",
        help="start a NEW run (or league) from an untrained driver instead of a source",
    )
    train.add_argument(
        "--no-rollback",
        action="store_true",
        help=(
            "a NEW run (or league) never rolls back to its champion; needed with --fresh. "
            "The champion is then the best driver tested so far"
        ),
    )
    train.add_argument(
        "--adopt-margin-ms",
        type=float,
        default=None,
        help=(
            "how far behind the league's champion a member must be to continue from it "
            "(default: the promotion margin)"
        ),
    )
    train.add_argument(
        "--shared-learner",
        choices=("cuda", "cpu"),
        default=None,
        help=(
            "a NEW league learns in one process for every car instead of one per car: "
            "'cuda' on the GPU (in WSL), 'cpu' next to the cars. Every car then has the "
            "same recipe (--league-config, default big-calm2; big-calm2-short on a map "
            "added with no lap)"
        ),
    )
    train.add_argument(
        "--learner-batch",
        type=int,
        default=None,
        help=(
            f"samples per update of a shared learner (default {LEARNER_BATCH}; "
            f"{NO_LAP_BATCH} on a map added with no lap)"
        ),
    )
    train.add_argument(
        "--learner-testers",
        type=int,
        default=2,
        help="cars of a shared-learner league that also test the driver against the champion",
    )
    train.add_argument(
        "--learner-average",
        type=float,
        default=None,
        help=(
            "a shared learner also keeps a running average of its driver with this decay "
            "(for example 0.995), and the testing cars drive that steadier copy"
        ),
    )
    train.add_argument(
        "--learner-critic-warmup",
        type=int,
        default=0,
        help=(
            "a shared learner continuing a trained driver under a changed reward or "
            "discount: this many first updates teach only the critics"
        ),
    )
    train.add_argument(
        "--learner-fast",
        action="store_true",
        help=(
            "a shared learner also groups the guard on the driver's step and its metrics "
            "(five waits for the graphics card an update instead of about fifty): the "
            "same learning, with still more updates a second"
        ),
    )
    train.add_argument(
        "--learner-graph",
        action="store_true",
        help=(
            "a shared learner records its update on the graphics card once and replays "
            "it (graph_learner.py): the same learning to rounding, with more updates a "
            "second; check it first with tools/check_graph_learner.py"
        ),
    )
    train.add_argument(
        "--learner-lean",
        action="store_true",
        help=(
            "a shared learner reads its safety checks back from the graphics card in "
            "groups: the same learning, with more updates a second"
        ),
    )
    train.add_argument(
        "--learner-replay-on-card",
        action="store_true",
        help=(
            "a shared learner keeps its replay on the graphics card instead of in RAM: the "
            "same learning, with about 5 GB of RAM freed"
        ),
    )
    train.add_argument(
        "--race-inputs",
        choices=("auto", "race", "lap"),
        default="auto",
        help=(
            "what a new league's race inputs say: 'auto' gives a map of several laps "
            "lap-relative ones (where the car is in its lap; the race clock stays, for "
            "moving obstacles), 'race' keeps them race-wide, 'lap' takes lap-relative ones "
            "on any map"
        ),
    )
    train.add_argument(
        "--no-learner-explore",
        action="store_true",
        help=(
            "a shared-learner league that starts from an untrained driver keeps the driver "
            "more random until its first champion; this turns that off"
        ),
    )
    train.add_argument(
        "--learner-scouts",
        type=int,
        default=0,
        help=(
            "cars of a shared-learner league whose training laps each take one detour from "
            "the driver's line, so the league keeps trying other ways round (0: none)"
        ),
    )
    train.add_argument(
        "--learner-method",
        choices=LEAGUE_METHODS,
        default=METHOD_QRSAC,
        help=(
            "how a NEW shared-learner league's driver learns: 'qrsac' (the default, as "
            "always) or 'iqn', a Q-network over a set of key presses set up the way "
            "Linesight uses it (algorithms/iqn.py). The recipe still sets the cars' inputs, "
            "reward and rows. Experimental, one 15-minute trial each so far: 'crossq' (CrossQ's "
            "critics, no target networks) and 'redq' (REDQ's ensemble of ten critics), "
            "both with QR-SAC's driver (algorithms/league_methods.py), and 'ppo' (the "
            "recipe's driver learns by PPO from fresh rows only, algorithms/ppo.py)"
        ),
    )
    train.add_argument(
        "--crossq-config",
        default=None,
        help=(
            "with --learner-method crossq: the CrossQ settings file (default "
            f"{METHOD_DEFAULT_CONFIGS[METHOD_CROSSQ]}); the league keeps a copy made when it "
            "is created"
        ),
    )
    train.add_argument(
        "--redq-config",
        default=None,
        help=(
            "with --learner-method redq: the REDQ settings file (default "
            f"{METHOD_DEFAULT_CONFIGS[METHOD_REDQ]}); the league keeps a copy made when it is "
            "created"
        ),
    )
    train.add_argument(
        "--ppo-config",
        default=None,
        help=(
            f"with --learner-method ppo: the PPO settings file (default {PPO_DEFAULT_CONFIG}); "
            "the league keeps a copy made when it is created"
        ),
    )
    # A car of a PPO league is given its league's frozen PPO settings.
    train.add_argument("--ppo-settings", default=None, help=argparse.SUPPRESS)
    train.add_argument(
        "--iqn-config",
        default=None,
        help=(
            f"with --learner-method iqn: the IQN settings file (default {IQN_DEFAULT_CONFIG}); "
            "the league keeps a copy made when it is created"
        ),
    )
    # A car of an IQN league is given its league's frozen IQN settings.
    train.add_argument("--iqn-settings", default=None, help=argparse.SUPPRESS)
    train.add_argument("--remote-learner", action="store_true", help=argparse.SUPPRESS)
    train.add_argument("--remote-average-driver", action="store_true", help=argparse.SUPPRESS)
    train.add_argument(
        "--learner-practice",
        action="store_true",
        help=(
            "cars save moments of their own laps and take races up from them: scouts (with "
            "--learner-scouts) most of their races; with no scouts, every car that does not "
            "test a quarter of its races, from where its laps lose the most time. Timed laps "
            "always start from the real start"
        ),
    )
    train.add_argument(
        "--learner-start-tries",
        type=float,
        default=0.0,
        help=(
            "share (0 to 1) of the training laps of a NEW shared-learner league's cars that "
            "begin with pedals picked at random, so habits at the start stay open to "
            "change (0: none; the cars that test are left alone)"
        ),
    )
    train.add_argument("--start-tries", type=float, default=0.0, help=argparse.SUPPRESS)
    train.add_argument(
        "--learner-replay-rows",
        type=int,
        default=0,
        help=(
            "rows a NEW shared-learner league's replay holds (0: the learner's 3,000,000); "
            "less when several leagues learn at once"
        ),
    )
    train.add_argument("--scout", action="store_true", help=argparse.SUPPRESS)
    train.add_argument("--scout-practice", action="store_true", help=argparse.SUPPRESS)
    train.add_argument(
        "--learner-noise-scouts",
        type=int,
        default=0,
        help=(
            "experimental: cars of a NEW shared-learner league that drive each training race "
            "with a copy of the driver whose weights were changed a little (weight_noise.py): "
            "the last cars that neither test nor take detours. No input is forced (0: none)"
        ),
    )
    train.add_argument(
        "--learner-noise-sizes",
        default=sizes_text(DEFAULT_SIZES),
        help=(
            "with --learner-noise-scouts: the sizes a race's change is drawn from, each a "
            "share of a layer's typical weight (default: %(default)s)"
        ),
    )
    # A noise scout's sizes; given to a car by its league.
    train.add_argument("--noise-scout", default="", help=argparse.SUPPRESS)
    train.add_argument(
        "--record-board",
        action="store_true",
        help=(
            "experimental, for a league with one learner, each time it starts: also keep the "
            "driver whose test lap from the real start was the fastest seen (record-actor.pt "
            "and record.json in the league's folder); training is not changed by it"
        ),
    )
    train.add_argument("--league", default=None, help=argparse.SUPPRESS)
    train.add_argument("--league-heartbeat", action="store_true", help=argparse.SUPPRESS)
    train.add_argument("--member-seed-offset", type=int, default=0, help=argparse.SUPPRESS)
    train.add_argument("--alpha-multiplier", type=float, default=1.0, help=argparse.SUPPRESS)
    train.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="CPU threads for the learner (default: chosen from the batch size; 0 = all cores)",
    )
    train.add_argument(
        "--max-laps", type=int, default=None, help="stop after this many training laps"
    )
    train.add_argument(
        "--max-minutes", type=float, default=None, help="stop after this many minutes"
    )
    train.add_argument(
        "--stop-below-seconds",
        type=float,
        default=None,
        help="stop once the champion's test average reaches this lap time",
    )
    train.add_argument(
        "--polish-when-stalled",
        type=float,
        default=None,
        metavar="MINUTES",
        help=(
            "for a league: after this many minutes of the session without a faster champion, "
            "stop training and fine-tune the champion on lap time (tools/auto_polish.py)"
        ),
    )
    train.add_argument(
        "--blocks-when-stalled",
        type=float,
        default=None,
        metavar="MINUTES",
        help=(
            "experimental, for a league with one learner: after this many minutes of the "
            "session without a faster champion, try a kill block on the driver's own approach "
            "to its slowest corner on a copy of the league, keep the copy's driver if it is "
            "faster on the league's own track, and train on (tools/auto_detour.py); off "
            "unless given"
        ),
    )
    train.add_argument(
        "--handover",
        action="store_true",
        help=(
            "IQN + SAC (experimental), for a NEW GPU league from scratch: a QR-SAC league "
            "<run>-sac, then an IQN league <run>-iqn, then IQN's driving copied into QR-SAC, "
            "then the league <run> from that copy (tools/handover.py); the limits apply to "
            "the last step only"
        ),
    )
    train.add_argument("--handover-sac-minutes", type=float, default=None, help=argparse.SUPPRESS)
    train.add_argument("--handover-iqn-minutes", type=float, default=None, help=argparse.SUPPRESS)
    train.add_argument("--handover-iqn-config", default=None, help=argparse.SUPPRESS)
    train.add_argument("--handover-iqn-cars", default=None, help=argparse.SUPPRESS)
    train.add_argument("--handover-copy-rounds", type=int, default=None, help=argparse.SUPPRESS)
    train.add_argument(
        "--reward-dt",
        choices=REWARD_DT_CHOICES,
        default=None,
        help=(
            "clock charging the reward's time terms for a NEW run (default: race_time_v1, "
            "the game's race timer); use set-timebase to change an existing run"
        ),
    )
    train.add_argument(
        "--backend",
        choices=(BACKEND_LIVE, BACKEND_TICKGYM),
        default=None,
        help="what a NEW run drives: the live game (default) or a headless tickgym gym",
    )
    train.add_argument("--map", default=None, help="the .Map.Gbx file for --backend tickgym")
    train.add_argument(
        "--track",
        default=None,
        help=(
            "the map a NEW run is for (a folder under tracks/, see the tracks command); the "
            "run then drives a headless gym on that map with that map's reward line"
        ),
    )
    train.add_argument(
        "--gym-steering",
        choices=STEERING_MAPPINGS,
        default=DEFAULT_STEERING,
        help="how policy steering maps to gym steering levels (new tickgym run)",
    )
    train.add_argument("--gym-seed", type=int, default=1, help="race seed (new tickgym run)")
    train.add_argument(
        "--gym-sight",
        choices=sorted(SIGHTS),
        default=None,
        help=(
            "a NEW tickgym run's driver also sees the road around it through the simulator's "
            "rays (sight.py): walls to each side and where the road surface ends. Such a "
            "driver cannot be driven in the live game; its laps are replayed from inputs"
        ),
    )
    train.add_argument(
        "--gym-no-sight",
        action="store_true",
        help=(
            "a NEW run on a map added with no lap gets the rays by itself (without them such "
            "a league often stands still); this leaves its driver without"
        ),
    )
    train.add_argument(
        "--gym-network",
        choices=sorted(NETWORKS),
        default=None,
        help=(
            "a NEW tickgym run's driver and critics are built as this network instead of "
            "plain layers (networks.py). A run keeps the network it was created with"
        ),
    )
    train.set_defaults(function=command_train)

    timebase = sub.add_parser(
        "set-timebase",
        help="change an existing run's reward time clock from its next start (does not drive)",
        parents=[common],
    )
    timebase.add_argument("--reward-dt", choices=REWARD_DT_CHOICES, required=True)
    timebase.set_defaults(function=command_set_timebase)

    play = sub.add_parser("play", help="drive the champion until stopped", parents=[common])
    play.add_argument("--config", default=None, help="defaults to the run's own config")
    play.add_argument("--laps", type=int, default=PLAY_UNTIL_STOPPED_LAPS)
    play.add_argument(
        "--no-demo",
        action="store_true",
        help="for a headless run: only drive the headless lap, do not show it in the game",
    )
    play.set_defaults(function=command_play)

    stop = sub.add_parser("stop", help="ask a running session to stop safely", parents=[common])
    stop.set_defaults(function=command_stop)

    status = sub.add_parser("status", help="show the latest saved status", parents=[common])
    status.set_defaults(function=command_status)

    tracks = sub.add_parser("tracks", help="list the maps that can be trained on, and their runs")
    tracks.set_defaults(function=command_tracks)

    track_add = sub.add_parser(
        "track-add",
        help="add a map: its reward line is made from one lap driven down the middle of the road",
    )
    track_add.add_argument("--map", required=True, help="the map's .Map.Gbx file")
    track_add.add_argument(
        "--lap",
        default=None,
        help="one finished lap on that map: a game replay (.Replay.Gbx) or a TICK input file "
        "(only the car's positions are used)",
    )
    track_add.add_argument(
        "--my-pb",
        action="store_true",
        help="use the game's saved replay of your personal best on that map as the lap "
        "(Documents/Trackmania/Replays/Autosaves)",
    )
    track_add.add_argument(
        "--no-lap",
        action="store_true",
        help="no lap at all: a league on the track grows the reward line from its own "
        "driving. Easier, but it may settle on a slower route than with a driven lap",
    )
    track_add.add_argument(
        "--id", default=None, help="short name for the track (default: from the map)"
    )
    track_add.add_argument("--name", default=None, help="display name (default: the map file's)")
    track_add.add_argument(
        "--pb", type=float, default=None, help="your best time in seconds (default: the lap's time)"
    )
    track_add.set_defaults(function=command_track_add)

    track_explore = sub.add_parser(
        "track-explore",
        help="add a map with no lap at all (the same as track-add --no-lap): a league on it "
        "grows the reward line from its own driving",
    )
    track_explore.add_argument("--map", required=True, help="the map's .Map.Gbx file")
    track_explore.add_argument(
        "--id", default=None, help="short name for the track (default: from the map)"
    )
    track_explore.add_argument("--name", default=None, help="display name (default: the map's)")
    track_explore.add_argument(
        "--downloaded", action="store_true", help="the map came from the game's download cache"
    )
    track_explore.set_defaults(function=command_track_explore)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Exit codes of ``train`` for a league (forever_league.SESSION_EXIT_CODES): 0 when it
    completed, EXIT_INTERRUPTED (75) when it stopped or would not start for a reason meant
    to be carried on, 1 (or any other) when it failed."""

    os.chdir(PROJECT_ROOT)
    words = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(words)
    args.words = words  # as given: what IQN + SAC builds its steps' commands from
    # On a PC with more than one NVIDIA card: the card its setup chose and tested, for this
    # process and everything it starts (the learner, the cars). ``this_pc.ThisPC.use_card``.
    THIS_PC.use_card()
    try:
        return int(args.function(args))
    except NoRoomToStart as refused:
        print(refused, file=sys.stderr, flush=True)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
