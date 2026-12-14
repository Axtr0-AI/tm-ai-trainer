#!/usr/bin/env python3
"""Trackmania AI Control Panel: live training dashboard, settings, start/stop and hotkeys.

Launch with FOREVER_CONTROL_PANEL.cmd. The hotkeys work from anywhere, including while
Trackmania is the active window (defaults; change them on the Settings tab):

    Ctrl+Alt+F9    start training, or stop it if it is running
    Ctrl+Alt+F10   stop whatever is running (training or champion play)

The panel never takes focus away from the game. Stopping always goes through the trainer's
safe stop file: controls are released at the next decision and everything is saved.

A run that drives a headless tickgym gym (see docs/TICKGYM_TRAINING.md) starts, stops and
plots the same way; it just needs TICK running instead of the game window in front. A
league (several headless cars that share their fastest champion) is one run here: Start and
Stop act on every car, and the charts show all of their laps and tests together.
"""

# ruff: noqa: E402

from __future__ import annotations

import contextlib
import ctypes
import ctypes.wintypes
import dataclasses
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import tomllib
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from tkinter import messagebox
from typing import Any, ClassVar

import numpy as np

try:  # smooth rounded shapes; without Pillow the panel falls back to plainer ones
    from PIL import Image, ImageDraw, ImageTk
except ImportError:  # pragma: no cover - depends on what is installed
    Image = ImageDraw = ImageTk = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tmrl_speedrun import updates as trainer_updates
from tmrl_speedrun.algorithms.iqn import SETTINGS_FILE as IQN_LEAGUE_SETTINGS_FILE
from tmrl_speedrun.algorithms.method_names import SETTINGS_FILES as METHOD_SETTINGS_FILES
from tmrl_speedrun.algorithms.ppo import SETTINGS_FILE as PPO_LEAGUE_SETTINGS_FILE
from tmrl_speedrun.detour import DetourError, path_enters
from tmrl_speedrun.detour import line_departures as lap_departures
from tmrl_speedrun.forever_files import replace_file
from tmrl_speedrun.forever_league import BOARD_RECORD_FILE as LEAGUE_BEST_FILE
from tmrl_speedrun.forever_league import (
    EXIT_INTERRUPTED,
    SHARED_LEARNER_CONFIG,
    fine_tune_too_long,
    read_league_spec,
    read_member_record,
    read_session_end,
)
from tmrl_speedrun.forever_monitor import PB_MS, RunMonitor, nice_ticks
from tmrl_speedrun.forever_training import (
    CHAMPION_ACTOR_FILE,
    RUN_FILE,
    SESSION_LIMITS_FILE,
    STATE_FILE,
    STATUS_FILE,
    STOP_FILE,
    SessionLimits,
    read_run_config,
)
from tmrl_speedrun.game_folders import game_folders
from tmrl_speedrun.game_map import (
    GameMapWatcher,
    find_cached_map,
    find_map_file,
    keep_cached_map,
    map_identity,
)
from tmrl_speedrun.kill_blocks import (
    FORM_FIELDS,
    MAX_KILL_BLOCKS,
    CarPose,
    CarPoseError,
    KillBlock,
    KillBlockError,
    PlanView,
    block_at_car,
    block_corners,
    block_from_form,
    block_on_map,
    form_values,
    game_file,
    kill_blocks_from_json,
    line_warnings,
    next_block_name,
    openplanet_home,
    read_car_pose,
    read_line_points,
    sync_with_game,
)
from tmrl_speedrun.networks import NETWORKS
from tmrl_speedrun.panel_lap import (
    SPEED_STEPS,
    Departure,
    LapPicture,
    coloured_stretches,
    line_departures,
    line_distances,
    race_time,
    ramp_colour,
    read_lap,
)
from tmrl_speedrun.panel_queues import QueueView, scan_queues
from tmrl_speedrun.panel_records import (
    BRUTE_LABEL,
    LapFile,
    MapRecord,
    StepTracker,
    ago_words,
    champion_trend,
    fastest_lap_from_start_s,
    fastest_single_lap_s,
    furthest_tile,
    league_nonfinish_score_ms,
    map_records,
    read_furthest_record,
    scan_runs,
)
from tmrl_speedrun.replay_budget import OUT_OF_MEMORY_WORDS
from tmrl_speedrun.replay_file import (
    ReplayError,
    ReplayHeader,
    clean_name,
    find_pb_replay,
    lap_for_map,
    recent_pb_replays,
)
from tmrl_speedrun.this_pc import ThisPC, launcher
from tmrl_speedrun.tick_push import Sent, push_available, send_lap
from tmrl_speedrun.tick_service import start_tick, tick_answers
from tmrl_speedrun.tickgym_environment import (
    BACKEND_LIVE,
    BACKEND_TICKGYM,
    BEST_LAP_PATH_FILE,
    DEFAULT_STEERING,
    FULL_LOCK_STEERING,
    LIVE_GAMEPAD_STEERING,
    STEERING_MAPPINGS,
    TickGymSettings,
    read_run_backend,
)
from tmrl_speedrun.tracks import (
    DEFAULT_TRACK_ID,
    MAX_TRACK_ID_LENGTH,
    Track,
    TrackError,
    list_tracks,
    read_run_track,
    track_id_from_name,
    valid_track_id,
    write_track,
)
from tmrl_speedrun.trail import is_explore
from tmrl_speedrun.weight_noise import DEFAULT_SIZES, parse_sizes, sizes_text

RUNS_ROOT = PROJECT_ROOT / "runs" / "forever"
SETTINGS_FILE = RUNS_ROOT / "control-panel.json"
ERROR_LOG = RUNS_ROOT / "control-panel-errors.log"
TRAINER_SCRIPT = PROJECT_ROOT / "tools" / "train_forever.py"
# Brute force (tools/brute_force.py): a search over the inputs of the map's best lap in
# TICK, only while no training runs. Its records are kept apart from the AI's runs, and a
# stop file in its folder ends whichever brute force is running.
BRUTE_SCRIPT = PROJECT_ROOT / "tools" / "brute_force.py"
BRUTE_ROOT = PROJECT_ROOT / "runs" / "brute"
BRUTE_STOP_FILE = "stop"
# Its exit codes for "TICK is in use" and "nothing to start from": it says why itself.
BRUTE_NOT_STARTED = (3, 4)
CONFIGS_DIR = PROJECT_ROOT / "configs"
# Runs created before per-run configs were recorded used v1.
LEGACY_CONFIG = "tmrl-train-qrsac-forever-v1.toml"
DEFAULT_NEW_RUN_CONFIG = "tmrl-train-qrsac-forever-v2.toml"
BACKEND_LEAGUE = "league"
# A league whose cars only drive; one process on the GPU learns for all of them.
BACKEND_GPU_LEAGUE = "league_gpu"
# What this PC's setup found (this-pc.json): whether a learner can use the graphics card,
# and how many cars a league is proposed with.
THIS_PC = ThisPC.load(PROJECT_ROOT)


def first_league_backend() -> str:
    """What a first run on a map drives: the league with a GPU learner got there fastest
    when the two were compared, and a PC without a card PyTorch can use learns on the
    processor."""

    return BACKEND_GPU_LEAGUE if THIS_PC.has_gpu_learner else BACKEND_LEAGUE

LEAGUE_BACKENDS = (BACKEND_LEAGUE, BACKEND_GPU_LEAGUE)
BACKEND_LABELS = {
    BACKEND_LIVE: "Live game",
    BACKEND_TICKGYM: "Headless (tickgym)",
    BACKEND_LEAGUE: "Headless league (several cars)",
    BACKEND_GPU_LEAGUE: "Headless league, one GPU learner",
}
# What a new GPU league's cars are paid for. Such a league has one recipe for every car,
# chosen here and not by "New runs use config".
REWARD_STANDARD = "standard"
REWARD_SHORT = "short"
REWARD_LABELS = {
    REWARD_STANDARD: "Standard",
    # It has run on Vacanza, Fall, City Hopping, Niflheim and Bathroom Plunge.
    REWARD_SHORT: "Short look-ahead",
}
GPU_LEAGUE_CONFIGS = {
    REWARD_STANDARD: Path(SHARED_LEARNER_CONFIG).name,
    REWARD_SHORT: "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml",
}
# What a one-car headless run from scratch learns with while the Config box holds its
# shipped default. That default (forever-v2) was made for fine-tuning the source397b driver
# in the live game: a small network tied to its starting driver, frozen for its first
# updates, tiny steps and a fixed temperature; it was never run from scratch. Such a run
# takes the GPU leagues' recipe instead (big-calm2), and on a map added with no lap the
# short look-ahead one a no-lap league gets (tools/train_forever.py, NO_LAP_LEAGUE_CONFIG).
# Any other config chosen in the box, or a recipe chosen on the Advanced tab, is used as it is.
FRESH_HEADLESS_CONFIG = GPU_LEAGUE_CONFIGS[REWARD_STANDARD]
FRESH_NO_LAP_CONFIG = GPU_LEAGUE_CONFIGS[REWARD_SHORT]
ORIGINAL_SOURCE_LABEL = "original (source397b)"
FRESH_SOURCE_LABEL = "nothing (learn from scratch)"
NO_RUNS_LABEL = "(no runs on this map yet)"
TRACKS_ROOT = PROJECT_ROOT / "tracks"
# Copies of maps the game downloaded, kept because the game may empty its own cache.
KEPT_MAPS_ROOT = PROJECT_ROOT / "runs" / "maps"
# What the last attempt to record a driven lap saw, to explain a lap that was not accepted.
CAPTURE_TRACE_FILE = PROJECT_ROOT / "runs" / "lap-capture-trace.csv"
# Everything the panel's log has shown, so it can be read after the window is gone.
PANEL_LOG_FILE = PROJECT_ROOT / "runs" / "control-panel.log"
PANEL_LOG_MAX_BYTES = 2_000_000
DEFAULT_TRACK_NAME = "TMRL-TRAIN"
# Configs of the larger driver; a league continuing from one needs the matching recipe.
BIG_CONFIG_MARK = "tickgym-big"
# The recipe whose progress-search settings a new map's reward line is checked with.
TRACK_CHECK_CONFIG = "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
TMRL_TRAIN_MAP_NAME = "tmrl-train.Map.Gbx"
APP_TITLE = "Trackmania AI Control Panel"

ASSETS_DIR = PROJECT_ROOT / "tools" / "assets"  # drawn by tools/make_panel_icon.py
ICON_FILE = ASSETS_DIR / "trackmania-ai.ico"
LOGO_FILE = ASSETS_DIR / "trackmania-ai-48.png"
APP_ID = "TrackmaniaAI.ControlPanel"  # gives the panel its own taskbar button and icon

# Night palette, matching the icon. The two series colours are a blue and an orange, a pair
# that stays apart with the common colour-vision deficiencies; status colours are reserved
# for state and always appear with a text label.
PAGE = "#0a0e17"
SURFACE = "#121826"
RAISED = "#1a2233"
INK = "#f2f5fa"
INK_2 = "#c3cbd9"
MUTED = "#8490a6"
GRID = "#222c3f"
AXIS = "#303c54"
BLUE = "#4c9aff"  # the current (training) driver and the app accent
BLUE_DEEP = "#2f74dd"  # individual training laps, same entity as BLUE
ORANGE = "#ff8b3d"  # the champion
GOOD = "#2fd07a"
WARNING = "#ffc145"
CRITICAL = "#ff5d5d"
CYAN = "#40e8ff"  # accents only, never a data series
VIOLET = "#8f6bff"
INDIGO = "#6c7bff"  # the far end of the accent button's colour run
FONT = "Segoe UI"
FONT_BOLD = "Segoe UI Semibold"
# The two fonts below are swapped for ones this PC has when the window is built.
NUMBER_FONT = "Bahnschrift SemiBold"  # the large figures
MONO = "Consolas"
STOP_RED = "#b8454b"  # the Stop button while something is running
CARD_RADIUS = 12
BUTTON_RADIUS = 9

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
FUNCTION_KEYS = {f"F{number}": 0x6F + number for number in range(1, 13)}
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
HOTKEY_TOGGLE = 1
HOTKEY_STOP = 2
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_CONSOLE = 0x00000010
# The website link (PANEL_LINK): the footer button turns it on and off.
LINK_SCRIPT_TAIL = "tools/panel_link.py"
LINK_LOOK_EVERY_S = 5.0
LINK_ON_TEXT = "Website link on"
# TICK, the simulator headless runs drive in: how often the panel asks whether it answers,
# and how long a TICK it opened may take to answer before it says so.
TICK_LOOK_EVERY_S = 5.0
TICK_START_GRACE_S = 90.0
TICK_ON_TEXT = "TICK is running"
TICK_OFF_TEXT = "TICK is off: start it"
TICK_STARTING_TEXT = "TICK is starting ..."
LINK_OFF_TEXT = "Turn on website link"
LINK_STARTING_TEXT = "Website link starting ..."
SETUP_COLUMNS = 3
TESTS_SHOWN = 8  # finished tests listed on the Tests page, the newest first
LAP_TEXT_MAX_BYTES = 2_000_000  # a lap's TICK input text is some tens of kB
PROMOTED_GLYPH = "↑"
ROLLBACK_GLYPH = "↺"

# The Advanced tab. Its defaults are the tested setup, and the trainer is told about a
# setting only when it differs from its default ("Auto" leaves the trainer's own choice).
SIGHT_AUTO, SIGHT_ON, SIGHT_OFF = "auto", "on", "off"
SIGHT_LABELS = {
    SIGHT_AUTO: "Auto (only on maps added with no lap)",
    SIGHT_ON: "On",
    SIGHT_OFF: "Off",
}
LIDAR = "rays-v1"  # the simulator's rays (sight.py)
PLAIN_NETWORK = "plain"
_NETWORK_NAMES = {"simba-v1": "SimBa (simba-v1)", "simba-v2": "SimBaV2's network (simba-v2)"}
NETWORK_LABELS = {
    PLAIN_NETWORK: "Plain layers (tested)",
    **{name: _NETWORK_NAMES.get(name, name) for name in NETWORKS},
}
STEERING_LABELS = {
    name: f"{name} (as the game, full lock reachable)"
    if name == FULL_LOCK_STEERING
    else f"{name} (as the game, older)"
    if name == LIVE_GAMEPAD_STEERING
    else name
    for name in STEERING_MAPPINGS
}
# Saved settings older than this kept live_gamepad_v1 as the default steering, not as a
# choice: read, they take the new default (live_gamepad_v2).
SETTINGS_FORMAT = 2
DEFAULT_GYM_SEED = 1  # the trainer's own --gym-seed default
DEFAULT_TESTERS = 2  # the trainer's own --learner-testers default


def noise_sizes_words(sizes: Sequence[float]) -> str:
    """Noise sizes as the Advanced tab writes them: the trainer's own digits, with spaces."""

    return sizes_text(sizes).replace(",", ", ")


DEFAULT_NOISE_SIZES = noise_sizes_words(DEFAULT_SIZES)
RECIPE_AUTO_LABEL = "Auto (as the Settings tab says)"
CUSTOM_RECIPE_PREFIX = "custom-"
AUTO_WORDS = ("", "auto", "off")  # what an "Auto" or "Off" box may hold
# Where a setting applies, as the kinds of new run it is passed for.
APPLIES = {
    "gpu": ("GPU league", frozenset({BACKEND_GPU_LEAGUE})),
    "cpu": ("league without a GPU learner", frozenset({BACKEND_LEAGUE})),
    "single": ("single run", frozenset({BACKEND_LIVE, BACKEND_TICKGYM})),
    "headless": ("headless runs", frozenset({BACKEND_TICKGYM, *LEAGUE_BACKENDS})),
    "any": ("every run", frozenset({BACKEND_LIVE, BACKEND_TICKGYM, *LEAGUE_BACKENDS})),
}


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


PB_RANGE_S = (1.0, 36_000.0)

# The champion test rule: laps each driver drives in a test, and how much faster the learning
# driver must be to become champion. New settings get 8 laps and 10 ms, the rule the tested
# headless leagues use; with 3 laps and 100 ms, replaying their test logs kept champions about
# 0.07 s slower, almost all of it from the 100 ms. A league's champion is timed under its
# rule, and a champion timed under another rule is replaced at the next test whatever its
# time, so a PC whose saved settings hold no rule but that already has runs keeps the rule
# those runs were made with (the old defaults, 3 laps and 100 ms). On a PC with no runs yet,
# the rule is written into the saved settings just before the first run is made, by either
# starter (keep_test_rule, from new_run_arguments), so the runs made then are not tested by
# the old rule later. In the live game every test lap is driven in real time from the same
# start, so a run there takes the old rule while the Settings tab holds the new one
# (champion_test_rule); any other rule is used as it is.
TEST_RULE_FIELDS = ("laps_per_side", "promote_margin_ms")
NEW_TEST_RULE = {"laps_per_side": 8, "promote_margin_ms": 10}
OLD_TEST_RULE = {"laps_per_side": 3, "promote_margin_ms": 100}
# What Reset to defaults leaves as it is: the map, the run on it, the map's PB and the choices
# for a new run belong to what is being trained, not to the panel's defaults.
RESET_KEEPS = (
    "run_name", "track", "pb_seconds", "new_run_config", "new_run_backend", "new_run_source",
    "new_run_fresh", "new_run_reward", "league_cars",
)  # fmt: skip


@dataclass
class PanelSettings:
    """Everything the user can change on the Settings tab (saved in control-panel.json)."""

    run_name: str = "main"
    track: str = DEFAULT_TRACK_ID  # the map; only its runs are offered
    stop_mode: str = "never"  # "never", "laps" or "minutes"
    stop_laps: int = 100
    stop_minutes: int = 60
    stop_at_pb: bool = False
    # Leagues: after this many minutes without a faster champion, training stops and the
    # champion is fine-tuned on lap time (tools/auto_polish.py).
    polish_when_stalled: bool = True
    polish_stall_minutes: int = 120
    pb_seconds: float = PB_MS / 1000
    eval_every: int = 10
    laps_per_side: int = NEW_TEST_RULE["laps_per_side"]
    promote_margin_ms: int = NEW_TEST_RULE["promote_margin_ms"]
    rollback_after: int = 3
    play_laps: int = 0  # 0 means until stopped
    hotkeys_enabled: bool = True
    toggle_key: str = "F9"
    stop_key: str = "F10"
    sounds: bool = True
    follow_game_map: bool = True  # switch to the map the game is on; set up new ones
    new_run_config: str = DEFAULT_NEW_RUN_CONFIG
    new_run_backend: str = BACKEND_LIVE  # what a new run drives
    new_run_source: str = ""  # run whose champion seeds a new run; "" is source397b
    new_run_fresh: bool = False  # a new run starts from an untrained driver
    new_run_reward: str = REWARD_STANDARD  # what a new GPU league's cars are paid for
    league_cars: int = 10  # trainers in a new league, one CPU core each
    # Ask the trainer's website which version it offers: when the panel opens, then daily.
    check_updates: bool = True
    # ---- The Advanced tab (ADVANCED_FIELDS). Every default is the tested setup that the
    # panel started new runs with before the tab existed; None is "Auto" (or "Off").
    learner_batch: int | None = None  # samples per update of a GPU league's learner
    learner_testers: int = DEFAULT_TESTERS  # cars of a GPU league that also test
    learner_replay_rows: int | None = None  # a GPU league's replay (None: 3,000,000 rows)
    learner_replay_on_card: bool = True
    learner_fast: bool = True
    learner_lean: bool = True
    learner_average: float | None = None  # decay of a running average of the driver
    learner_explore: bool = True  # more random until the first champion (from scratch)
    learner_critic_warmup: int = 0  # first updates that teach only the critics
    adopt_margin_ms: int | None = None  # a league without a GPU learner: take-over margin
    torch_threads: int | None = None  # CPU threads of a single run's learner
    gym_sight: str = SIGHT_AUTO
    gym_network: str = PLAIN_NETWORK
    gym_steering: str = DEFAULT_STEERING
    # Which panel wrote the settings (SETTINGS_FORMAT): older ones are read as such.
    settings_format: int = SETTINGS_FORMAT
    gym_seed: int = DEFAULT_GYM_SEED
    learner_scouts: int = 0
    learner_practice: bool = False
    # Share of training laps that begin with random pedals. It forces inputs on the AI,
    # which is not wanted in the tested setup, so it is 0 unless someone sets it.
    learner_start_tries: float = 0.0
    stop_below_seconds: float | None = None  # stop once the champion is under this
    new_run_recipe: str = ""  # "" is Auto: the Settings tab's choices decide
    # "" follows the recipe (QR-SAC, or TQC for a recipe that drops quantiles). "iqn" is IQN
    # (experimental, GPU league only), which is not a recipe: it brings its own settings and
    # its cars' recipe (IQN_SETTINGS_CONFIG and IQN_CARS_CONFIG). "rainbow" is Rainbow
    # (experimental, GPU league only): IQN with Rainbow's settings (RAINBOW_SETTINGS_CONFIG)
    # and the same cars' recipe; the trainer makes it an IQN league. "crossq" and "redq" are
    # CrossQ and REDQ (experimental, GPU league only): their own settings
    # (OWN_SETTINGS_CONFIGS), with the recipe chosen as usual for the cars. "ppo" is PPO
    # (experimental, GPU league only): its own settings (PPO_SETTINGS_CONFIG), with the
    # recipe chosen as usual for the cars and the size of the driver it teaches.
    new_run_method: str = ""
    # Experimental, GPU leagues only, all off in the tested setup: cars that drive their
    # training races with slightly changed weights (a new league), the block step after
    # this many minutes without a faster champion, and the record board (each session).
    learner_noise_scouts: int = 0
    learner_noise_sizes: str = DEFAULT_NOISE_SIZES
    kill_blocks_when_stalled: int | None = None
    record_board: bool = False

    LIMITS: ClassVar[dict[str, tuple[int, int]]] = {
        "stop_laps": (1, 100_000),
        "stop_minutes": (1, 100_000),
        "polish_stall_minutes": (10, 100_000),
        "eval_every": (2, 500),
        "laps_per_side": (1, 10),
        "promote_margin_ms": (0, 5_000),
        "rollback_after": (1, 50),
        "play_laps": (0, 100_000),
        "league_cars": (2, 16),
        "learner_testers": (1, 16),
        "learner_critic_warmup": (0, 10_000_000),
        "gym_seed": (0, 2_000_000_000),
        "learner_scouts": (0, 16),
        "learner_noise_scouts": (0, 16),
    }
    # Numbers that may also be "Auto" (None): (type, lowest, highest).
    OPTIONAL: ClassVar[dict[str, tuple[type, float, float]]] = {
        "learner_batch": (int, 32, 1_000_000),
        "learner_replay_rows": (int, 50_000, 20_000_000),
        "learner_average": (float, 0.5, 0.9999),
        "adopt_margin_ms": (int, 0, 60_000),
        "torch_threads": (int, 1, 256),
        "stop_below_seconds": (float, PB_RANGE_S[0], PB_RANGE_S[1]),
        # As few as the fine-tuning's: a block step needs a settled driver to work on.
        "kill_blocks_when_stalled": (int, 10, 100_000),
    }
    FLOAT_LIMITS: ClassVar[dict[str, tuple[float, float]]] = {"learner_start_tries": (0.0, 1.0)}

    @classmethod
    def from_json(cls, raw: Any) -> PanelSettings:
        settings = cls()
        if THIS_PC.found:
            # A PC that ran its setup trains in the simulator from the first day, with as
            # many cars as the setup found room for; saved settings come after.
            settings.new_run_backend = first_league_backend()
            settings.new_run_fresh = True
            if THIS_PC.cars is not None:
                settings.league_cars = THIS_PC.cars
        # Saved settings with no test rule on a PC that has runs: the rule those runs were
        # made with (TEST_RULE_FIELDS).
        saved = raw.keys() if isinstance(raw, dict) else ()
        if any(name not in saved for name in TEST_RULE_FIELDS) and runs_made_here():
            for name in TEST_RULE_FIELDS:
                if name not in saved:
                    setattr(settings, name, OLD_TEST_RULE[name])
        if not isinstance(raw, dict):
            return settings
        for item in dataclasses.fields(cls):
            if item.name not in raw:
                continue
            value = raw[item.name]
            default = getattr(settings, item.name)
            if item.name in cls.OPTIONAL:
                kind, low, high = cls.OPTIONAL[item.name]
                if value is None:
                    setattr(settings, item.name, None)
                elif (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and low <= value <= high
                    and (kind is float or float(value).is_integer())
                ):
                    setattr(settings, item.name, kind(value))
            elif isinstance(default, bool):
                if isinstance(value, bool):
                    setattr(settings, item.name, value)
            elif isinstance(default, int):
                low, high = cls.LIMITS.get(item.name, (-(2**31), 2**31))
                if isinstance(value, int) and not isinstance(value, bool) and low <= value <= high:
                    setattr(settings, item.name, value)
            elif isinstance(default, float):
                low, high = cls.FLOAT_LIMITS.get(item.name, PB_RANGE_S)
                number = isinstance(value, (int, float)) and not isinstance(value, bool)
                if number and low <= value <= high:
                    setattr(settings, item.name, float(value))
            elif isinstance(value, str):
                setattr(settings, item.name, value)
        if settings.stop_mode not in {"never", "laps", "minutes"}:
            settings.stop_mode = "never"
        for key_name in ("toggle_key", "stop_key"):
            if getattr(settings, key_name) not in FUNCTION_KEYS:
                setattr(settings, key_name, getattr(cls(), key_name))
        available = forever_configs()
        if settings.new_run_config not in available:
            settings.new_run_config = (
                DEFAULT_NEW_RUN_CONFIG
                if DEFAULT_NEW_RUN_CONFIG in available or not available
                else available[-1]
            )
        if not valid_run_name(settings.run_name):
            settings.run_name = "main"
        if settings.new_run_backend not in BACKEND_LABELS:
            settings.new_run_backend = BACKEND_LIVE
        if settings.new_run_reward not in REWARD_LABELS:
            settings.new_run_reward = REWARD_STANDARD
        if settings.new_run_source and not valid_run_name(settings.new_run_source):
            settings.new_run_source = ""
        if settings.gym_sight not in SIGHT_LABELS:
            settings.gym_sight = SIGHT_AUTO
        if settings.gym_network not in NETWORK_LABELS:
            settings.gym_network = PLAIN_NETWORK
        if settings.gym_steering not in STEERING_LABELS:
            settings.gym_steering = DEFAULT_STEERING
        old_format = raw.get("settings_format")
        if (not isinstance(old_format, int) or old_format < 2) and (
            settings.gym_steering == LIVE_GAMEPAD_STEERING
        ):
            # Saved when live_gamepad_v1 was the default, not chosen: the new default.
            settings.gym_steering = DEFAULT_STEERING
        settings.settings_format = SETTINGS_FORMAT
        if settings.new_run_recipe not in ("", *available):
            settings.new_run_recipe = ""
        if settings.new_run_method not in ("", *OWN_METHODS):
            settings.new_run_method = ""
        if noise_sizes_refusal(settings.learner_noise_sizes) is not None:
            settings.learner_noise_sizes = DEFAULT_NOISE_SIZES
        # The run decides: a saved run belongs to one map for good.
        if (RUNS_ROOT / settings.run_name / RUN_FILE).is_file():
            settings.track = run_track(settings.run_name)
        elif find_track(settings.track) is None:
            settings.track = DEFAULT_TRACK_ID
        return settings

    def limits(self) -> SessionLimits:
        # Strictly faster than the PB, or than the Advanced tab's time: one millisecond
        # under it. With both, the first one reached (the slower time) stops training.
        below = [
            round(seconds * 1000) - 1
            for seconds, wanted in (
                (self.pb_seconds, self.stop_at_pb),
                (self.stop_below_seconds, self.stop_below_seconds is not None),
            )
            if wanted and seconds is not None
        ]
        return SessionLimits(
            max_training_laps=self.stop_laps if self.stop_mode == "laps" else None,
            max_minutes=float(self.stop_minutes) if self.stop_mode == "minutes" else None,
            stop_below_ms=max(below) if below else None,
            polish_after_stall_minutes=(
                float(self.polish_stall_minutes) if self.polish_when_stalled else None
            ),
            # Only a league with one learner acts on it (train_forever.py checks).
            blocks_after_stall_minutes=(
                None
                if self.kill_blocks_when_stalled is None
                else float(self.kill_blocks_when_stalled)
            ),
        )

    def hotkey_names(self) -> tuple[str, str]:
        return f"Ctrl+Alt+{self.toggle_key}", f"Ctrl+Alt+{self.stop_key}"


# The settings of the Advanced tab: saved by its own Save button and kept as they are by
# the Settings tab's, and the other way round.
ADVANCED_FIELDS = (
    "learner_batch", "learner_testers", "learner_replay_rows", "learner_replay_on_card",
    "learner_fast", "learner_lean", "learner_average", "learner_explore",
    "learner_critic_warmup", "adopt_margin_ms", "torch_threads", "gym_sight", "gym_network",
    "gym_steering", "gym_seed", "learner_scouts", "learner_practice", "learner_start_tries",
    "stop_below_seconds", "new_run_recipe", "new_run_method",
    "learner_noise_scouts", "learner_noise_sizes", "kill_blocks_when_stalled", "record_board",
)  # fmt: skip
# How the Advanced tab names each of them in a message.
ADVANCED_NAMES = {
    "learner_batch": "Samples per update",
    "learner_testers": "Cars that also test the driver",
    "learner_replay_rows": "Replay size",
    "learner_average": "Running average of the driver",
    "learner_critic_warmup": "Critic warm-up updates",
    "adopt_margin_ms": "Take over the champion when behind by",
    "torch_threads": "CPU threads for learning",
    "gym_seed": "Race seed",
    "learner_scouts": "Detour scouts",
    "learner_start_tries": "Forced random start pedals",
    "stop_below_seconds": "Stop under",
    "new_run_method": "Learning method",
    "learner_noise_scouts": "Noise scout cars",
    "learner_noise_sizes": "Noise sizes",
    "kill_blocks_when_stalled": "Kill blocks when training stalls",
}
# The boxes that hold "Off" (not "Auto") when they are not set.
OFF_WHEN_UNSET = ("learner_average", "stop_below_seconds", "kill_blocks_when_stalled")


def noise_sizes_refusal(text: str) -> str | None:
    """Why a noise sizes box cannot be used as it is, in words; ``None`` when it can."""

    try:
        parse_sizes(text)
    except ValueError as exc:
        return f"Noise sizes: {exc} (for example {DEFAULT_NOISE_SIZES})"
    return None


def advanced_values(settings: PanelSettings) -> dict[str, Any]:
    return {name: getattr(settings, name) for name in ADVANCED_FIELDS}


def plain_number(value: float) -> str:
    """A limit as people write it: 3,000,000 or 0.9999."""

    return f"{int(value):,}" if float(value).is_integer() else f"{value:g}"


def advanced_text(name: str, value: Any) -> str:
    """How the Advanced tab's box shows a number: "Auto" or "Off" for None."""

    if value is None:
        return "Off" if name in OFF_WHEN_UNSET else "Auto"
    if isinstance(value, float):
        return f"{value:g}" if name != "stop_below_seconds" else f"{value:.3f}"
    return str(value)


# How the Advanced tab lays its settings out: folded sections, each setting with its name,
# one plain sentence and, behind a "?", the details. A setting that does not apply to the
# kind of run new runs drive is not shown at all.
@dataclass(frozen=True)
class AdvancedSetting:
    name: str  # the PanelSettings field
    where: str  # a key of APPLIES
    label: str
    short: str  # always shown under the name
    more: str = ""  # shown when the "?" is clicked
    control: str = "entry"  # "entry", "spin", "menu" or "check"
    width: int = 10  # an entry's width in characters
    warn: bool = False  # the sentence is a warning


@dataclass(frozen=True)
class AdvancedSection:
    key: str
    title: str
    summary: str  # what is inside, shown while the section is folded
    settings: tuple[AdvancedSetting, ...]


ADVANCED_SECTIONS: tuple[AdvancedSection, ...] = (
    AdvancedSection(
        "sight",
        "What the driver sees",
        "Lidar, how steering is turned into the game's, and the race seed.",
        (
            AdvancedSetting(
                "gym_sight", "headless", "Lidar",
                "Lets the driver see walls and road edges, not only the line ahead.",
                "Auto turns it on only for maps added with no lap. A driver with lidar cannot "
                "drive in the live game: its laps are replayed in TICK instead. A run keeps "
                "this for good, and a run that continues a champion must match it.",
                control="menu",
            ),
            AdvancedSetting(
                "gym_steering", "headless", "Steering mapping",
                "How the driver's steering becomes the game's 127 steering levels.",
                "live_gamepad_v2 does what the game does with a gamepad, so laps match the "
                "game, and lets the driver reach full lock (level 127), which under "
                "live_gamepad_v1 it never did. direct_v1 rounds to the nearest level. A run "
                "keeps the mapping it was made with.",
                control="menu",
            ),
            AdvancedSetting(
                "gym_seed", "headless", "Race seed",
                "Another number checks that a result is not luck. Default 1.",
                "The simulator's random seed for the new run.",
                control="spin",
            ),
        ),
    ),
    AdvancedSection(
        "learning",
        "How a league learns",
        "How much it studies at a time, how much driving it remembers, which cars test.",
        (
            AdvancedSetting(
                "learner_batch", "gpu", "Samples per update",
                "How many saved moments the learner studies at once.",
                "Auto: 4096, or 1024 on a map added with no lap (both tested). Bigger is "
                "steadier, but each update takes longer.",
            ),
            AdvancedSetting(
                "learner_replay_rows", "gpu", "Replay size",
                "How many moments of past driving the learner keeps to learn from.",
                "Auto: 3,000,000. Use fewer (at least 50,000) if the PC runs short of memory, "
                "or when several leagues learn at once.",
                width=12,
            ),
            AdvancedSetting(
                "learner_testers", "gpu", "Cars that also test the driver",
                "These race the driver against the champion; the others only collect laps. "
                "Default 2.",
                control="spin",
            ),
            AdvancedSetting(
                "learner_explore", "gpu", "Extra randomness until the first champion",
                "On: a league learning from scratch first has to find the finish at all.",
                control="check",
            ),
            AdvancedSetting(
                "learner_average", "gpu", "Running average of the driver",
                "Off. A number such as 0.995 makes the testing cars drive a steadier, "
                "averaged copy of the driver.",
                "From 0.5 to 0.9999. The learner keeps the average alongside the driver.",
            ),
            AdvancedSetting(
                "learner_critic_warmup", "gpu", "Critic warm-up updates",
                "0. Only for continuing a champion under another reward.",
                "This many first updates teach only the critics (the part that judges laps), "
                "so the driver is not spoiled while they catch up with a new reward or "
                "discount.",
                control="spin",
            ),
            AdvancedSetting(
                "adopt_margin_ms", "cpu", "Take over the champion when behind by (ms)",
                "A car this much slower than the champion carries on from the champion.",
                "Auto: 1000 from scratch, 300 from a big-driver champion, else the promote "
                "margin on the Settings tab.",
            ),
            AdvancedSetting(
                "record_board", "gpu",
                "Keep the fastest driver from the real start (record board, experimental)",
                "Off. Also keeps the driver whose test lap from the real start was the "
                "fastest seen. Training is not changed by it.",
                "The champion is chosen on its average over all its test starts, so a driver "
                "that is faster from the real start can be replaced and lost. In old logs the "
                "league kept a driver up to 0.013 to 0.022 s slower from the real start than "
                "one it had seen (3 of 3 leagues). The driver is saved as record-actor.pt, "
                "its time in record.json, in the league's folder. Not yet tried as part of a "
                "real run in this trainer. Applies each time training starts.",
                control="check",
            ),
        ),
    ),
    AdvancedSection(
        "explore",
        "Trying other lines",
        "Extra ways to make a league try other ways round. All off in the tested setup.",
        (
            AdvancedSetting(
                "learner_scouts", "gpu", "Detour scouts (cars)",
                "Cars whose every lap takes one detour from the driver's line, so the league "
                "keeps trying other ways round.",
                "Taken from the cars that do not test. 0 (off) in the tested setup.",
                control="spin",
            ),
            AdvancedSetting(
                "learner_practice", "gpu", "Practise from saved moments",
                "Cars start some races from a saved moment of their own laps, most where their "
                "laps lose time.",
                "With detour scouts, the scouts start most of their races so. With none, every "
                "car that does not test starts a quarter of its races so. Nothing is forced on "
                "the AI, and test laps still start from the real start.",
                control="check",
            ),
            AdvancedSetting(
                "learner_start_tries", "gpu", "Forced random start pedals (0 to 1)",
                "This forces inputs on the AI. 0 (off) in the tested setup.",
                "That share of the training laps of the cars that do not test begins with "
                "pedals picked at random.",
                width=6, warn=True,
            ),
            AdvancedSetting(
                "learner_noise_scouts", "gpu", "Noise scout cars (experimental)",
                "Cars that drive their training races with slightly changed copies of the "
                "driver's weights. 0 (off) in the tested setup.",
                "Taken from the cars that neither test nor take detours. No input is forced: "
                "a changed copy decides every input of its race, and test laps always use "
                "the driver itself. One run each so far: Niflheim 16.741 s against 16.852 s "
                "without them, Bathroom Plunge 13.194 s against 13.348 s, both on the same "
                "route; on Vacanza 2 of 5 runs fell into a slow braking style (23.4 s "
                "against 16.2 s). A comparison on a new seed is running. Applies when a new "
                "league is made.",
                control="spin",
            ),
            AdvancedSetting(
                "learner_noise_sizes", "gpu", "Noise sizes",
                f"How much the noise scouts change the weights. Default {DEFAULT_NOISE_SIZES}.",
                "Each is a share of a layer's typical weight, from 0 to 1, with commas between "
                "them; one is drawn for each race. Used only with noise scout cars.",
                width=16,
            ),
            AdvancedSetting(
                "kill_blocks_when_stalled", "gpu",
                "Kill blocks when training stalls (minutes, experimental)",
                "Off. After this many minutes without a faster champion, a box is tried on the "
                "driver's own approach to its slowest corner.",
                "A copy of the league trains with the box, and its driver is kept only if it "
                "is faster on the real track (timed on the same 100 starts); the league then "
                "trains on without the box. Boxes that would close the reward line are not "
                "placed. One real run so far: on City Hopping it kept one box and the league "
                "went from 18.4 s to 17.828 s. Not for maps added with no lap. It comes "
                "before the fine-tuning when both are due. At least 10 minutes. Applies each "
                "time training starts, and at once to a league that is training.",
            ),
        ),
    ),
    AdvancedSection(
        "speed",
        "Speed and memory",
        "These change how fast the learner runs, never what it learns. Leave them on.",
        (
            AdvancedSetting(
                "learner_replay_on_card", "gpu", "Keep the replay on the graphics card",
                "Faster, and about 5 GB less RAM. Uses RAM by itself if the card is full.",
                control="check",
            ),
            AdvancedSetting(
                "learner_fast", "gpu", "Fast learner",
                "Waits for the graphics card 5 times an update instead of about 50: about "
                "7 % more updates.",
                control="check",
            ),
            AdvancedSetting(
                "learner_lean", "gpu", "Lean learner",
                "Reads its safety checks back from the graphics card in groups: more updates "
                "a second.",
                control="check",
            ),
            AdvancedSetting(
                "torch_threads", "single", "CPU threads for learning",
                "Auto picks from the batch size.",
                "Applies each time the run starts. A league's cars always use one thread each.",
            ),
        ),
    ),
    AdvancedSection(
        "stopping",
        "When to stop",
        "One more stop rule. The others are on the Settings tab.",
        (
            AdvancedSetting(
                "stop_below_seconds", "any", "Stop once the champion's test average is under (s)",
                "Off. Applies each time training starts.",
                "Like the Settings tab's stop rules it also applies to the session that is "
                "running when you save.",
            ),
        ),
    ),
)
# The settings of the last section, "Learning method and recipe", besides its method and
# recipe menus and the recipe maker (built on their own).
RECIPE_SECTION_SETTINGS = (
    AdvancedSetting(
        "gym_network", "headless", "Network",
        "How the driver's brain is built. Plain layers are the tested choice.",
        "SimBa (blocks that keep a shortcut past each layer) was 0.9 s faster on one test map "
        "and a little slower on another. SimBaV2's network (layers kept at length 1) was "
        "slower than plain on both maps it was tried on. Both do fewer updates a second. A "
        "run keeps its network for good, and a run that continues a champion must match it.",
        control="menu",
    ),
)
ADVANCED_MENUS = {"gym_sight": SIGHT_LABELS, "gym_network": NETWORK_LABELS,
                  "gym_steering": STEERING_LABELS}  # fmt: skip
ADVANCED_WIDTH_PX = 920  # the Advanced and Settings tabs' column, at 96 dots an inch


# The Settings tab's boxes (ControlPanel.form): each name and whether it is a check box.
SETTINGS_FORM_KEYS: dict[str, bool] = {
    "stop_mode": False, "stop_laps": False, "stop_minutes": False, "stop_at_pb": True,
    "polish_when_stalled": True, "polish_stall_minutes": False, "pb_seconds": False,
    "eval_every": False, "laps_per_side": False, "promote_margin_ms": False,
    "rollback_after": False, "play_laps": False, "hotkeys_enabled": True, "toggle_key": False,
    "stop_key": False, "sounds": True, "follow_game_map": True, "track": False,
    "run_name": False, "new_run": False, "new_run_config": False, "new_run_backend": False,
    "new_run_source": False, "new_run_reward": False, "league_cars": False,
    "check_updates": True,
}  # fmt: skip


@dataclass(frozen=True)
class SettingsSection:
    """A folding section of the Settings tab and the boxes in it (``fields``)."""

    key: str
    title: str
    summary: str
    fields: tuple[str, ...]
    opened: bool = False  # open when the panel starts


# The Settings tab, laid out as the Advanced tab: the sections used most come first and open.
SETTINGS_SECTIONS: tuple[SettingsSection, ...] = (
    SettingsSection(
        "map", "Map and run",
        "Which map to train on and which of its runs. Each run keeps its own driver, champion "
        "and history.",
        ("track", "follow_game_map", "run_name", "new_run"), opened=True,
    ),
    SettingsSection(
        "stop", "When to stop",
        "Train until you stop it, or for a number of laps or minutes. Applies at once, even "
        "while training.",
        ("stop_mode", "stop_laps", "stop_minutes", "pb_seconds", "stop_at_pb",
         "polish_when_stalled", "polish_stall_minutes"), opened=True,
    ),
    SettingsSection(
        "new", "How a new run is made",
        "What drives it, how many cars, what it is paid for and what it starts from. A run "
        "keeps what it was made with.",
        ("new_run_backend", "league_cars", "new_run_reward", "new_run_config",
         "new_run_source"),
    ),
    SettingsSection(
        "setup", "This run's learning setup",
        "The numbers the run chosen above learns with. They are fixed when a run is made.",
        (),
    ),
    SettingsSection(
        "tests", "Champion tests",
        "How often the learning driver races the champion, and by how much it must win. "
        "Applies the next time training starts.",
        ("eval_every", "laps_per_side", "promote_margin_ms", "rollback_after"),
    ),
    SettingsSection(
        "panel", "Play, hotkeys and updates",
        "The Play champion button, keyboard shortcuts in the game, and new versions.",
        ("play_laps", "hotkeys_enabled", "toggle_key", "stop_key", "sounds", "check_updates"),
    ),
)  # fmt: skip
# The new-run boxes that mean something for some kinds of run only; the tab hides them for
# the others.
NEW_RUN_APPLIES: dict[str, tuple[str, ...]] = {
    "league_cars": LEAGUE_BACKENDS,
    "new_run_reward": (BACKEND_GPU_LEAGUE,),
    "new_run_config": (BACKEND_LIVE, BACKEND_TICKGYM, BACKEND_LEAGUE),
}


def same_form_value(shown: Any, saved: Any) -> bool:
    """Whether a Settings box still holds what was saved: exactly the same words, or the same
    number written another way (49.31 and 49.310)."""

    if isinstance(shown, bool) or isinstance(saved, bool):
        return bool(shown) == bool(saved)
    first, second = str(shown).strip(), str(saved).strip()
    if first == second:
        return True
    try:
        return math.isclose(float(first), float(second), rel_tol=0.0, abs_tol=1e-9)
    except ValueError:
        return False


def settings_fold_state(key: str, values: Mapping[str, Any]) -> str:
    """What a Settings section's title line says about its boxes (``values``, as the boxes
    hold them), so a folded section still shows how it is set."""

    def number(name: str) -> str:
        return str(values.get(name, "")).strip()

    if key == "map":
        return f"{values.get('track', '')} · run {number('new_run') or number('run_name')}"
    if key == "stop":
        rule = {
            "laps": f"After {number('stop_laps')} training laps",
            "minutes": f"After {number('stop_minutes')} minutes",
        }.get(str(values.get("stop_mode")), "Until you stop it")
        return rule + (", or at your PB" if values.get("stop_at_pb") else "")
    if key == "new":
        return str(values.get("new_run_backend", ""))
    if key == "tests":
        summary = f"Every {number('eval_every')} laps, {number('laps_per_side')} laps per driver"
        # At the headless default a run in the live game is tested by the old rule
        # (champion_test_rule).
        rule = (number("laps_per_side"), number("promote_margin_ms"))
        if rule == tuple(str(NEW_TEST_RULE[name]) for name in TEST_RULE_FIELDS):
            summary += f" ({OLD_TEST_RULE['laps_per_side']} in the live game)"
        return summary
    if key == "panel":
        if not values.get("hotkeys_enabled"):
            return "Shortcuts off"
        keys = (f"Ctrl+Alt+{values.get(name)}" for name in ("toggle_key", "stop_key"))
        return "Shortcuts " + " and ".join(keys)
    return ""


def shown_advanced(name: str, value: Any) -> Any:
    """What the Advanced tab's box, menu or check box shows for a setting's value."""

    if name in ADVANCED_MENUS:
        return ADVANCED_MENUS[name][value]
    if name == "new_run_recipe":
        return value or RECIPE_AUTO_LABEL
    if isinstance(value, bool):
        return value
    return advanced_text(name, value)


def same_shown(shown: Any, other: Any) -> bool:
    """Whether two things a box may show are the same setting: "Auto" and "auto",
    "3,000,000" and "3000000", "2" and "2.0" are."""

    if isinstance(shown, bool) or isinstance(other, bool):
        return bool(shown) == bool(other)
    first, second = (
        str(text).strip().lower().replace(",", "").replace("_", "") for text in (shown, other)
    )
    if first == second or (first in AUTO_WORDS and second in AUTO_WORDS):
        return True
    try:
        return float(first) == float(second)
    except ValueError:
        return False


def read_advanced(base: PanelSettings, texts: Mapping[str, Any]) -> PanelSettings:
    """``base`` with the Advanced tab's boxes as ``texts`` (what each box holds: words for
    the boxes and menus, True or False for the check boxes). A box left out keeps its value.
    Raises ValueError, in words, for a box that holds something it cannot."""

    values: dict[str, Any] = {}
    for name, text in texts.items():
        if name not in ADVANCED_FIELDS:
            continue
        words = str(text).strip().replace(",", "").replace("_", "")
        label = ADVANCED_NAMES.get(name, name.replace("_", " "))
        if name in PanelSettings.OPTIONAL:
            kind, low, high = PanelSettings.OPTIONAL[name]
            if words.lower() in AUTO_WORDS:
                values[name] = None
                continue
            try:
                number = float(words) if kind is float else int(words)
            except ValueError:
                raise ValueError(
                    f"{label}: '{text}' is not "
                    + ("a number" if kind is float else "a whole number")
                    + " (or leave it at Auto)"
                ) from None
            if not low <= number <= high:
                lowest, highest = plain_number(low), plain_number(high)
                raise ValueError(f"{label} must be from {lowest} to {highest}")
            values[name] = number
        elif name in PanelSettings.LIMITS:
            low, high = PanelSettings.LIMITS[name]
            try:
                number = int(words)
            except ValueError:
                raise ValueError(f"{label}: '{text}' is not a whole number") from None
            if not low <= number <= high:
                raise ValueError(f"{label} must be from {low} to {high}")
            values[name] = number
        elif name in PanelSettings.FLOAT_LIMITS:
            low_share, high_share = PanelSettings.FLOAT_LIMITS[name]
            try:
                share = float(words)
            except ValueError:
                raise ValueError(f"{label}: '{text}' is not a number from 0 to 1") from None
            if not low_share <= share <= high_share:
                raise ValueError(f"{label} must be from 0 to 1 (0 is off)")
            values[name] = share
        elif isinstance(text, bool):
            values[name] = text
        else:
            values[name] = str(text)
    if values.get("gym_sight", SIGHT_AUTO) not in SIGHT_LABELS:
        raise ValueError("lidar is Auto, On or Off")
    if values.get("gym_network", PLAIN_NETWORK) not in NETWORK_LABELS:
        raise ValueError(f"the network is one of {', '.join(NETWORK_LABELS)}")
    if values.get("gym_steering", DEFAULT_STEERING) not in STEERING_LABELS:
        raise ValueError(f"the steering mapping is one of {', '.join(STEERING_LABELS)}")
    recipe = values.get("new_run_recipe", "")
    if recipe and recipe not in forever_configs():
        raise ValueError(f"the recipe {recipe} is not in configs/")
    if values.get("new_run_method", "") not in ("", *OWN_METHODS):
        raise ValueError(
            "the learning method is QR-SAC, TQC or IQN, or the experimental CrossQ, REDQ or "
            "PPO, or the experimental Rainbow or IQN + SAC"
        )
    if "learner_noise_sizes" in values:
        sizes = values["learner_noise_sizes"]
        refusal = noise_sizes_refusal(sizes)
        if refusal is not None:
            raise ValueError(refusal)
        # Kept as the tab writes them, so "0.01,0.02" and "0.01, 0.02" are one setting.
        values["learner_noise_sizes"] = noise_sizes_words(parse_sizes(sizes))
    return dataclasses.replace(base, **values)


def tracks() -> list[Track]:
    """Maps with a reward line (tracks/<id>/track.json)."""

    try:
        return list_tracks(TRACKS_ROOT)
    except OSError:
        return []


def find_track(track_id: str) -> Track | None:
    return next((track for track in tracks() if track.id == track_id), None)


def track_labels() -> dict[str, str]:
    """Menu label by track id. TMRL-TRAIN is always there, with or without a record."""

    found = tracks()
    names = [track.name for track in found]
    labels = {
        track.id: track.name if names.count(track.name) == 1 else f"{track.name} ({track.id})"
        for track in found
    }
    labels.setdefault(DEFAULT_TRACK_ID, DEFAULT_TRACK_NAME)
    return labels


def run_track(run_name: str) -> str:
    """The map a run belongs to; a run from before maps were recorded is TMRL-TRAIN's."""

    return read_run_track(RUNS_ROOT / run_name / RUN_FILE) or DEFAULT_TRACK_ID


def track_for_map(map_uid: str, preferred: str = "") -> Track | None:
    """The track of a map. Several tracks can share one map (another reward line for it):
    the one in use wins, then TMRL-TRAIN, then the first by id."""

    matching = [track for track in tracks() if track.map_uid == map_uid]
    for wanted in (preferred, DEFAULT_TRACK_ID):
        for track in matching:
            if track.id == wanted:
                return track
    return matching[0] if matching else None


def game_is_running() -> bool:
    """Whether a Trackmania window exists (always true where that cannot be asked)."""

    if os.name != "nt":
        return True
    try:
        return bool(ctypes.windll.user32.FindWindowW(None, "Trackmania"))
    except (AttributeError, OSError):
        return True


def first_run_name(track_id: str) -> str:
    """A name for a map's first run that no run has yet."""

    base = track_id[:34]
    return next(
        name
        for name in (f"{base}-{number}" for number in range(1, 1000))
        if not (RUNS_ROOT / name).exists()
    )


def valid_run_name(name: str) -> bool:
    return (
        bool(name)
        and len(name) <= 40
        and all(character.isalnum() or character in "-_." for character in name)
        and name not in {".", ".."}
    )


def load_panel_file() -> dict[str, Any]:
    try:
        raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def save_panel_file(**updates: Any) -> None:
    data = load_panel_file()
    data.update(updates)
    write_panel_file(data)


def write_panel_file(data: dict[str, Any]) -> None:
    """Replace the saved panel file with ``data`` in one step (no half-written file)."""

    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    # The panel and PANEL_LINK both save this file: each writes its own temporary file, so
    # one never moves the other's half-written one into place.
    temporary = SETTINGS_FILE.with_name(f"{SETTINGS_FILE.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    replace_file(temporary, SETTINGS_FILE)


def panel_file_to_change() -> dict[str, Any] | None:
    """The saved panel file, read to change a part of it: ``{}`` when there is none yet, and
    ``None`` when it is there but cannot be read or understood now (PANEL_LINK may be
    replacing it at this moment, or it is damaged), so that nothing in it is written over."""

    try:
        text = SETTINGS_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):  # ValueError: not UTF-8 text
        return None
    try:
        raw = json.loads(text)
    except ValueError:
        return None
    return raw if isinstance(raw, dict) else None


def runs_made_here() -> bool:
    """Whether this folder already has a run (a run record, a saved driver or a status)."""

    try:
        folders = [path for path in RUNS_ROOT.iterdir() if path.is_dir()]
    except OSError:
        return False
    return any(
        (folder / name).is_file()
        for folder in folders
        for name in (RUN_FILE, STATE_FILE, STATUS_FILE)
    )


def keep_test_rule(settings: PanelSettings) -> None:
    """Write ``settings``' champion test rule into the saved settings when they hold none yet
    and this folder has no runs: called just before a new run is made (new_run_arguments),
    by this panel and by PANEL_LINK alike.

    Until the rule is saved it is worked out each time the settings are read: the old rule
    once runs exist here, else the new one (TEST_RULE_FIELDS). So the first run made with the
    new rule would be tested by the old rule from its next start on. Once runs exist,
    nothing is written: the reading then always gives the old rule, the one those runs were
    made with. Only the missing names are added, to the file as it is read at this moment,
    and a file that is there but cannot be read now is left alone. The rule protects the
    runs in RUNS_ROOT and is kept next to them; a settings file kept anywhere else (a test
    that moved one of them) is not written."""

    if SETTINGS_FILE.parent != RUNS_ROOT or runs_made_here():
        return
    data = panel_file_to_change()
    if data is None:
        return
    saved = data.get("settings", {})
    if not isinstance(saved, dict):
        return  # not settings this panel wrote: left as it is
    missing = {name: getattr(settings, name) for name in TEST_RULE_FIELDS if name not in saved}
    if missing:
        write_panel_file({**data, "settings": {**saved, **missing}})


def forever_configs() -> list[str]:
    """Config files made for the forever trainer (configs/tmrl-train-qrsac-forever-*.toml),
    then the recipes saved on the Advanced tab (configs/custom-*.toml)."""

    shipped = sorted(path.name for path in CONFIGS_DIR.glob("tmrl-train-qrsac-forever-*.toml"))
    return shipped + custom_recipes()


def custom_recipes() -> list[str]:
    """Recipes saved from the Advanced tab's recipe editor."""

    return sorted(path.name for path in CONFIGS_DIR.glob(f"{CUSTOM_RECIPE_PREFIX}*.toml"))


def read_recipe(name: str) -> dict[str, Any] | None:
    """A recipe's TOML as it is written, or None when it cannot be read."""

    if not name:
        return None
    try:
        with (CONFIGS_DIR / name).open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return data if isinstance(data, dict) else None


def recipe_base(name: str) -> str:
    """The recipe a saved one was made from (its first line says so), else ``name``."""

    if not name.startswith(CUSTOM_RECIPE_PREFIX):
        return name
    try:
        with (CONFIGS_DIR / name).open(encoding="utf-8") as handle:
            first = handle.readline()
    except (OSError, UnicodeDecodeError):
        return name
    found = re.search(r"saved by the control panel from (\S+\.toml)", first)
    return found.group(1) if found else name


def is_big_recipe(name: str) -> bool:
    """A recipe of the larger driver (tickgym-big), or one saved from such a recipe."""

    return BIG_CONFIG_MARK in recipe_base(name)


def driver_shape(name: str) -> tuple[Any, ...] | None:
    """What a recipe's driver is built from: its layers and what it is shown. A run can
    continue a champion only with a recipe whose driver has the same shape."""

    data = read_recipe(name)
    algorithm = None if data is None else data.get("algorithm")
    observation = None if data is None else data.get("observation")
    if not isinstance(algorithm, dict) or not isinstance(observation, dict):
        return None

    def frozen(value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    inputs = tuple(sorted((key, frozen(value)) for key, value in observation.items()))
    return frozen(algorithm.get("hidden_sizes")), inputs


# Learning methods of map training, as the Advanced tab groups its recipes. Every
# map-training recipe is QR-SAC; one whose critics drop their top quantiles is TQC. IQN is
# not a recipe: it learns with its own settings (configs/iqn/), and only in a GPU league.
# CrossQ and REDQ (experimental, GPU league only) are not recipes either: each keeps
# QR-SAC's driver and learns with its own critics and settings (configs/crossq/,
# configs/redq/), and takes the QR-SAC recipe chosen as usual for the cars' reward and rows.
METHOD_QRSAC, METHOD_TQC, METHOD_IQN = "qrsac", "tqc", "iqn"
# Rainbow (experimental, GPU league only) is IQN with the parts of Rainbow DQN it lacks
# (prioritized replay, noisy nets, double DQN), all set in its own IQN settings file
# (RAINBOW_SETTINGS_CONFIG). The trainer knows no such method: a Rainbow league is an IQN
# league made from that file, and the panel tells one by its frozen IQN settings
# (``is_rainbow_league``).
METHOD_RAINBOW = "rainbow"
IQN_METHODS = (METHOD_IQN, METHOD_RAINBOW)  # both learn as an IQN league
METHOD_CROSSQ, METHOD_REDQ = "crossq", "redq"
METHOD_PPO = "ppo"
# IQN + SAC (experimental, GPU league from scratch only): not a learner of its own but four
# steps, a QR-SAC league, an IQN league, IQN's driving copied into QR-SAC, and the league
# itself from that copy (tools/handover.py; the trainer's --handover). The run it makes is a
# QR-SAC league.
METHOD_HANDOVER = "handover"
ACTOR_CRITIC_METHODS = (METHOD_CROSSQ, METHOD_REDQ)
# Kept by themselves as the setting new_run_method (the others follow the recipe).
OWN_METHODS = (*IQN_METHODS, *ACTOR_CRITIC_METHODS, METHOD_PPO, METHOD_HANDOVER)
# Each experimental method's label says how it did in its 15-minute trials (2026-11-27,
# Vacanza from scratch, one run each; TRIAL_RESULTS below has the numbers). Rainbow's says
# only what it is: it is there for people to test for themselves. The menu lists the
# methods in this order.
METHOD_LABELS = {
    METHOD_QRSAC: "QR-SAC (tested)",
    METHOD_TQC: "TQC",
    METHOD_IQN: "IQN (Linesight's method, experimental; won on one test map, lost on another)",
    METHOD_RAINBOW: (
        "Rainbow (experimental; IQN with prioritized replay, noisy nets and double DQN)"
    ),
    METHOD_CROSSQ: "CrossQ (experimental; no lap in a 15-minute trial)",
    METHOD_REDQ: "REDQ (experimental; behind QR-SAC in a 15-minute trial)",
}
METHOD_NAMES = {
    METHOD_QRSAC: "QR-SAC", METHOD_TQC: "TQC", METHOD_IQN: "IQN", METHOD_RAINBOW: "Rainbow",
    METHOD_CROSSQ: "CrossQ", METHOD_REDQ: "REDQ",
}  # fmt: skip
# What a new CrossQ or REDQ league learns with (under configs/).
OWN_SETTINGS_CONFIGS = {METHOD_CROSSQ: "crossq/league.toml", METHOD_REDQ: "redq/league.toml"}
# How each did in its one 15-minute trial (shown in its note under the method menu).
OWN_METHOD_TRIALS = {
    METHOD_CROSSQ: "in its one 15-minute trial (Vacanza, from scratch) it finished no lap.",
    METHOD_REDQ: (
        "in its one 15-minute trial (Vacanza, from scratch) it was behind QR-SAC (fastest lap "
        "at minute 15: 19.87 s against 18.76 s)."
    ),
}
# PPO (algorithms/ppo.py, experimental, GPU league only) is not a recipe either: it teaches
# QR-SAC's driver network with its own settings, and takes the QR-SAC recipe chosen as usual
# for the cars' reward and inputs and the driver's size, as CrossQ and REDQ do.
METHOD_LABELS[METHOD_PPO] = "PPO (experimental; fast first laps, not faster in longer runs)"
METHOD_NAMES[METHOD_PPO] = "PPO"
METHOD_LABELS[METHOD_HANDOVER] = (
    "IQN + SAC (experimental; IQN learns first, its driving is copied into QR-SAC)"
)
METHOD_NAMES[METHOD_HANDOVER] = "IQN + SAC"
# How long IQN + SAC's first two steps learn. Step 1 only trains the critics the last step
# starts from: on Vacanza (2026-11-29, one run each, same IQN teacher, 100 real laps) a
# league from critics of an 8-minute QR-SAC league was 0.059 s FASTER than one from critics
# of a 105-minute one (15.839 against 15.897 s), so it is short. IQN's is the tested length.
HANDOVER_SAC_MINUTES = 10
HANDOVER_IQN_MINUTES = 105
DRIVER_METHODS = (*ACTOR_CRITIC_METHODS, METHOD_PPO)  # QR-SAC's driver and recipes
# What a new PPO league learns with (under configs/).
PPO_SETTINGS_CONFIG = "ppo/ppo.toml"
# Advanced settings that mean nothing to PPO and are on in the tested setup: hidden while PPO
# is chosen (PPO has no replay, and keeps its randomness by its own entropy bonus).
PPO_HIDDEN_SETTINGS = (
    "learner_replay_on_card", "learner_fast", "learner_lean", "learner_explore",
)  # fmt: skip
# What a new IQN league starts with (under configs/): version 2 of IQN's settings with gamma
# 0.995 and no mini race, and the recipe every car drives with (what it sees, how it is
# paid, rows of 3 steps, packed at the same 0.995). In the 2026-11-27 trials on Vacanza
# (15 minutes from scratch, one run each) only this version finished a lap.
IQN_SETTINGS_CONFIG = "iqn/linesight-v2-g995.toml"
IQN_CARS_CONFIG = "iqn/cars-short-g995.toml"
# What a new Rainbow league starts with: the same settings with Rainbow's parts turned on
# (prioritized replay, noisy nets in place of random key presses, double DQN). Its cars
# drive with the same recipe, IQN_CARS_CONFIG.
RAINBOW_SETTINGS_CONFIG = "iqn/rainbow-g995.toml"
IQN_SETTINGS_CONFIGS = {METHOD_IQN: IQN_SETTINGS_CONFIG, METHOD_RAINBOW: RAINBOW_SETTINGS_CONFIG}
# The settings of an IQN league's frozen copy (iqn-settings.json) that make it a Rainbow
# league: either one on. The trainer writes them only when they are on.
RAINBOW_ONLY_SETTINGS = ("noisy_nets", "prioritized_replay")
# The six methods' 15-minute trial (2026-11-27): one run each from scratch on Vacanza, each
# with what this panel gives a new fresh GPU league of that method (10 cars, every other
# setting at its default).
TRIAL_RESULTS = (
    "The 15-minute trial of 2026-11-27 (Vacanza, from scratch, 10 cars, each method with this "
    "panel's defaults, one run each; first finished lap, then fastest lap at minute 15): "
    "QR-SAC 6.2 min, 18.76 s; QR-SAC with noise scouts and the record board 4.0 min, 16.91 s; "
    "IQN 7.3 min, 16.59 s; REDQ 5.8 min, 19.87 s; PPO 1.7 min, 15.97 s; CrossQ no lap. One run "
    "each on one short map: a longer run, another map or another seed can come out differently."
)
# The details behind the "?" next to Learning method.
METHOD_HELP = (
    "QR-SAC: two critics that each learn a spread of possible outcomes (quantiles), not one "
    "number. Every tested default uses it. TQC: the same, but the highest quantiles of the two "
    "critics are left out of its targets, so it is less over-hopeful. It was the best on one "
    "test map so far, and has fewer recipes. IQN (experimental, for a league with one GPU "
    "learner only): the method the Linesight project used for Trackmania. One network judges "
    "12 key presses (3 steerings times 4 pedal choices) and learns a spread of outcomes for "
    "each; a car takes the best one, or now and then tries another by IQN's own rule. Its "
    "settings here are version 2 (its schedules follow the learning done, not the rows driven; "
    "its memory holds the newest 200,000 rows; the driver goes out to the cars every 50 "
    "updates) with QR-SAC's look-ahead (gamma 0.995) in place of Linesight's 7-second mini "
    "race. In 15-minute trials on Vacanza from scratch (one run each) Linesight's own settings "
    "and three other versions finished no lap; this one did, and its fastest lap at minute 15 "
    "(16.87 s) beat QR-SAC's at the same minute with lidar and the short look-ahead (17.25 s). "
    "In 105-minute runs from scratch (one run per map, lidar), raced against QR-SAC's "
    "champion on the same 116 starts, it was 0.22 s faster on Vacanza (16.00 s against "
    "16.22 s) but lost on Niflheim (QR-SAC 0.04 s faster on the starts both finished), and its "
    "champions missed the finish on 1 to 11 % of starts where QR-SAC's finished them all; "
    "its learning was also very unsteady between champions. "
    "QR-SAC stays the tested method. IQN takes no detour scouts, practice from "
    "saved moments, forced start pedals or SimBa network, and it starts from scratch or from "
    "another IQN league. "
    "Rainbow (experimental, for a league with one GPU learner only): IQN with the three parts "
    "of Rainbow DQN (Hessel et al., 2018) that this IQN does not use. Prioritized replay: the "
    "rows the network got most wrong are drawn more often, and each one counts for less, so "
    "the learning stays fair. Noisy nets: the last layers carry random noise whose size they "
    "learn, and the cars explore by that noise instead of by random key presses. Double DQN: "
    "the newest network chooses the next key press and the target network, a lagging copy of "
    "it, says what it is worth, which keeps the values from running too high. Everything else "
    f"is the IQN settings above (configs/{RAINBOW_SETTINGS_CONFIG}, the same cars' recipe). It "
    "takes and refuses the same options as IQN, and starts from scratch or from another "
    "Rainbow league. "
    "CrossQ (experimental, for a league with one GPU learner only; Bhatt et al., 2024): SAC "
    "without target critics. Its two wide critics (2 x 2048) normalise every layer by the "
    "batch and judge each state and the next one in the same pass, and it learns at one update "
    "per row with a higher learning rate (0.001); the project's CrossQ for the old live-game "
    "trainer is the same method. "
    "REDQ (experimental, for a league with one GPU learner only; Chen et al., 2021, and what "
    "the TMRL project uses): ten critics, each target the smaller of two of them drawn at "
    "random, up to 20 critic updates per row, and the driver learning once every 20 updates "
    "from the mean of all ten. "
    "In a first 15-minute trial on Vacanza from scratch (one run each) CrossQ finished no lap, "
    "and REDQ's fastest lap at minute 15 (19.87 s) was behind QR-SAC's (18.76 s); neither has "
    "had a longer run. Both keep QR-SAC's driver: the cars drive it as always, "
    "detour scouts, practice and Play champion work as with QR-SAC, and the recipe chosen "
    "below still sets the cars' reward, inputs and rows. Of its learning numbers they use only "
    "the driver's size, gamma, the steps per row and the randomness target; the critics, "
    "learning rates and update numbers are their own (configs/crossq/league.toml, "
    "configs/redq/league.toml). They take plain layers only, and start from scratch or from "
    "another league of the same method. "
    "PPO (experimental, for a league with one GPU learner only): Proximal Policy "
    "Optimization, a widely used method that learns only from the driving of the driver it "
    "has now. The cars drive the learner's newest driver; the learner gathers a batch of their "
    "driving (8,192 decisions), learns from it in a few passes (10) with every step kept small "
    "(its clip), then throws the batch away and sends the new driver out. Driving by an older "
    "driver is dropped, and it keeps no memory of past laps. In two 15-minute trials on "
    "Vacanza from scratch it found the finish soonest (after 1.7 and 2.8 minutes; QR-SAC: "
    "6.2), and its fastest lap at minute 15 was 15.97 and 16.52 s against QR-SAC's 18.76 s. "
    "But in 105-minute runs from scratch (one run per map, with lidar and the short look-ahead "
    "reward) it stopped improving after about 45 minutes and did not end faster: raced on the "
    "same 116 starts, its champion was level with QR-SAC's on Vacanza (16.23 s each, with 8 of "
    "PPO's laps unfinished) and 0.17 s slower on Niflheim. Its steering randomness grows to "
    "near the network's limit, which seems to stop it refining a line. "
    "It teaches QR-SAC's driver network (so champion tests, Play and "
    "the record board work as usual), with a value network of its own in place of the "
    "critics; the recipe chosen below sets the cars' reward and inputs and the driver's size, "
    "and its learning numbers are PPO's own (configs/ppo/ppo.toml). PPO takes no detour or "
    "noise scouts, practice from saved moments, forced start pedals, running average, kill "
    "blocks when training stalls, SimBa network, set samples per update or replay size, and "
    "it starts from scratch or from another PPO league. "
    "IQN + SAC (experimental, for a new league with one GPU learner from scratch): four steps "
    f"in a row. 1: a QR-SAC league '<run>-sac' learns the map for {HANDOVER_SAC_MINUTES} "
    f"minutes. 2: an IQN league '<run>-iqn' learns it for {HANDOVER_IQN_MINUTES} minutes. 3: "
    "IQN's driving is copied into a QR-SAC driver (about half an hour; the copy drives its own "
    "laps and learns the IQN driver's choices for what it sees; only the AI's own driving is "
    "used). 4: the league itself starts from that copy, with step 1's critics, and trains on "
    "as a QR-SAC league with the temperature held. The stop rule applies to step 4 only. If "
    "IQN finds no lap, step 4 starts as plain QR-SAC instead. Stop and Start carry on "
    "with the step that was running. In tests (Vacanza, Niflheim, Bathroom Plunge; 100 real "
    "laps each) the league after the copy was 0.07 to 0.21 s faster than the same QR-SAC "
    "league given the same 60 minutes from its own champion; that is not the same total time, "
    "since the IQN league and the copying come on top. "
    f"{TRIAL_RESULTS}"
)
# Shown in place of the recipe and network menus while IQN is chosen.
IQN_NOTE = (
    "With IQN the recipe and network menus do not apply, so they are hidden: IQN learns with "
    f"its own settings (configs/{IQN_SETTINGS_CONFIG}) on plain layers, and every car drives "
    f"with the recipe configs/{IQN_CARS_CONFIG} (the short look-ahead reward, rows of 3 steps)."
)
# Shown in place of the recipe and network menus while Rainbow is chosen.
RAINBOW_NOTE = (
    "Rainbow is experimental: IQN with prioritized replay, noisy nets and double DQN. The "
    "recipe and network menus do not apply, so they are hidden: it learns with its own "
    f"settings (configs/{RAINBOW_SETTINGS_CONFIG}), and every car drives with the recipe "
    f"configs/{IQN_CARS_CONFIG} (the short look-ahead reward, rows of 3 steps), as with IQN."
)
# Shown in place of the network menu while PPO is chosen.
PPO_NOTE = (
    "PPO is experimental: in 15-minute trials it found the finish soonest of the six methods, "
    "but in 105-minute runs it was not faster than QR-SAC (level on Vacanza, 0.17 s slower on "
    "Niflheim; see the ?). It teaches "
    "QR-SAC's driver network on plain layers, so the network menu is hidden. The recipe below "
    "sets the cars' reward and inputs and the driver's size; none of its learning numbers is "
    f"used: PPO learns with its own settings (configs/{PPO_SETTINGS_CONFIG}). It keeps no "
    "replay, so the replay and speed switches and the extra randomness until the first "
    "champion are hidden too, and samples per update, replay size, a running average, detour "
    "and noise scouts, practice and kill blocks when training stalls cannot be set."
)
# Shown in place of the recipe and network menus while IQN + SAC is chosen.
HANDOVER_NOTE = (
    f"IQN + SAC is experimental: a QR-SAC league learns the map ({HANDOVER_SAC_MINUTES} min), "
    f"then an IQN league ({HANDOVER_IQN_MINUTES} min), then IQN's driving is copied into "
    "QR-SAC (about half an hour), then this league trains on from the copy. The recipe and "
    "network menus do not apply, so they are hidden: the QR-SAC steps take the reward chosen "
    "on the Settings tab on plain layers, the IQN step IQN's own settings. It starts from "
    "scratch only."
)


def own_method_note(method: str) -> str:
    """The sentence shown in place of the network menu (and for IQN the recipe menus) while
    a method with its own settings is chosen."""

    if method == METHOD_PPO:
        return PPO_NOTE
    if method == METHOD_RAINBOW:
        return RAINBOW_NOTE
    if method == METHOD_HANDOVER:
        return HANDOVER_NOTE
    if method not in ACTOR_CRITIC_METHODS:
        return IQN_NOTE
    name = METHOD_NAMES[method]
    return (
        f"{name} is experimental: {OWN_METHOD_TRIALS[method]} It keeps "
        "QR-SAC's driver on plain layers, so the network menu is hidden. The recipe below sets "
        "the cars' reward, inputs and rows, and of its learning numbers only the driver's size, "
        f"gamma, the steps per row and the randomness target; {name}'s critics, learning rates "
        f"and update numbers are its own (configs/{OWN_SETTINGS_CONFIGS[method]})."
    )


def recipe_method(name: str) -> str:
    """A recipe's learning method: TQC when it drops top quantiles, else QR-SAC."""

    data = read_recipe(name)
    algorithm = data.get("algorithm") if isinstance(data, dict) else None
    drop = algorithm.get("drop_top_quantiles", 0) if isinstance(algorithm, dict) else 0
    return METHOD_TQC if isinstance(drop, int) and drop > 0 else METHOD_QRSAC


def chosen_method(settings: PanelSettings) -> str:
    """The learning method a new run would get: IQN, Rainbow, CrossQ, REDQ or PPO when one
    is chosen, else its recipe's."""

    if settings.new_run_method in OWN_METHODS:
        return settings.new_run_method
    return recipe_method(settings.new_run_recipe) if settings.new_run_recipe else METHOD_QRSAC


def methods_for(backend: str) -> list[str]:
    """The learning methods offered for a new run of ``backend``: IQN, Rainbow, CrossQ, REDQ
    and PPO only for a GPU league, since they learn in one learner for every car."""

    return [
        method
        for method in METHOD_LABELS
        if method not in OWN_METHODS or backend == BACKEND_GPU_LEAGUE
    ]


def run_method(run_name: str) -> str:
    """How a run's driver learns: METHOD_IQN, METHOD_RAINBOW, METHOD_CROSSQ, METHOD_REDQ or
    METHOD_PPO for a league of that method, else METHOD_QRSAC."""

    try:
        spec = read_league_spec(RUNS_ROOT / run_name / RUN_FILE)
    except Exception:  # an unreadable record must not break the panel
        return METHOD_QRSAC
    shared = None if spec is None else spec.shared_learner
    method = shared.method if shared is not None and shared.method in OWN_METHODS else METHOD_QRSAC
    if method == METHOD_IQN and is_rainbow_league(run_name):
        return METHOD_RAINBOW
    return method


def is_rainbow_league(run_name: str) -> bool:
    """Whether an IQN league is a Rainbow one: its frozen IQN settings (iqn-settings.json)
    have prioritized replay or noisy nets on. The trainer records both kinds as IQN."""

    try:
        path = RUNS_ROOT / run_name / IQN_LEAGUE_SETTINGS_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # an unreadable file must not break the panel
        return False
    return isinstance(data, dict) and any(data.get(name) is True for name in RAINBOW_ONLY_SETTINGS)


def recipes_for(method: str, backend: str) -> list[str]:
    """The recipes of one learning method that a new run of ``backend`` can use: for a GPU
    league only the big ones. CrossQ and REDQ take QR-SAC's recipes (for the cars' reward,
    inputs and rows); IQN brings its own and has none here."""

    if method in DRIVER_METHODS:
        return recipes_for(METHOD_QRSAC, backend)
    return [
        name
        for name in forever_configs()
        if recipe_method(name) == method
        and (backend != BACKEND_GPU_LEAGUE or is_big_recipe(name))
    ]


def first_recipe(names: Sequence[str]) -> str:
    """The recipe to offer first: a tested one, else one for a first stage (not "-slow")."""

    for name in (*GPU_LEAGUE_CONFIGS.values(), *names):
        if name in names and "-slow" not in name:
            return name
    return names[0] if names else ""


def recipe_words(name: str) -> str:
    """A recipe in a line: its method, network, how far ahead it looks, how random it stays
    and its bonuses."""

    from tmrl_speedrun.config import load_config

    try:
        config = load_config(CONFIGS_DIR / name)
    except Exception:  # the line says so; the panel carries on
        return f"{name} cannot be read"
    algorithm, reward = config.algorithm, config.reward
    parts = [METHOD_NAMES[recipe_method(name)]]
    parts.append("network " + " x ".join(str(width) for width in algorithm.hidden_sizes))
    rate = float(getattr(config.action, "frequency_hz", 20.0) or 20.0)
    if 0.0 < algorithm.gamma < 1.0:
        ahead = 1.0 / (1.0 - algorithm.gamma) / rate
        parts.append(f"looks about {ahead:.0f} s ahead (gamma {algorithm.gamma:g})")
    entropy = next(field for field in RECIPE_FIELDS if field.key == "target_entropy")
    parts.append(f"randomness target {recipe_text(entropy, recipe_value(config, entropy))}")
    if reward.finish or reward.checkpoint:
        parts.append(f"finish bonus {reward.finish:g}, checkpoint bonus {reward.checkpoint:g}")
    else:
        parts.append("no finish or checkpoint bonus")
    if algorithm.drop_top_quantiles:
        parts.append(f"drops the top {algorithm.drop_top_quantiles} quantiles")
    if name.startswith(CUSTOM_RECIPE_PREFIX):
        parts.append(f"made from {recipe_base(name)}")
    return ", ".join(parts)


def shape_words(shape: tuple[Any, ...]) -> str:
    layers, inputs = shape
    ahead = dict(inputs).get("lookahead_m", ())
    size = " x ".join(str(width) for width in layers) if isinstance(layers, tuple) else "?"
    count = len(ahead) if isinstance(ahead, tuple) else "?"
    return f"a {size} network that looks at {count} points ahead"


# ---- The recipe editor: a copy of a recipe with some of its numbers changed.


@dataclass(frozen=True)
class RecipeField:
    section: str
    key: str
    kind: str  # "int", "float", "entropy" (a number or "auto"), "ints" or "floats" (lists)
    label: str
    help: str = ""  # what the recipe maker says when the number is pointed at
    basic: bool = False  # shown without "Show every number"


RECIPE_GROUPS: tuple[tuple[str, tuple[RecipeField, ...]], ...] = (
    (
        "Learning",
        (
            RecipeField("algorithm", "gamma", "float", "How far ahead it cares (gamma)",
                        "0.999 weighs about the next 50 seconds, 0.995 about the next 10 (the "
                        "short recipe, for maps added with no lap).", True),
            RecipeField("algorithm", "actor_lr", "float", "Driver learning rate",
                        "How big a step the driver takes each update. Smaller is slower but "
                        "steadier.", True),
            RecipeField("algorithm", "critic_lr", "float", "Critic learning rate",
                        "How big a step the critics (the part that judges laps) take each "
                        "update.", True),
            RecipeField("algorithm", "target_entropy", "entropy", "Randomness target",
                        "How random the driver stays while it trains. Lower is calmer: the "
                        "tested 'calm' recipes use -2. auto lets the learner pick.", True),
            RecipeField("algorithm", "hidden_sizes", "ints", "Network size",
                        "The width of each layer, such as 256, 256. Bigger can learn more but is "
                        "slower. A run that continues a champion needs the champion's size.",
                        True),
            # Above 0 the learner is TQC rather than plain QR-SAC.
            RecipeField("algorithm", "drop_top_quantiles", "int", "Top quantiles dropped (TQC)",
                        "Above 0 the learning method is TQC instead of plain QR-SAC: the most "
                        "hopeful guesses of the two critics are left out. 5 is the paper's "
                        "choice; ...-short-tqc.toml is that recipe.", True),
            RecipeField("experiment", "seed", "int", "Random seed",
                        "The learner's random seed. Another number checks that a result is not "
                        "luck.", True),
            RecipeField("algorithm", "entropy_lr", "float", "Randomness learning rate",
                        "How fast the randomness moves towards its target."),
            RecipeField("algorithm", "tau", "float", "Target critic speed (tau)",
                        "How fast the slow copy of the critics, used to make targets, follows "
                        "the real ones."),
            RecipeField("algorithm", "n_step", "int", "Steps per return (1, 3, 5, 10)",
                        "How many decisions of real reward are added up before the critics' "
                        "own guess takes over. 5 is tested; 10 was a little slower."),
            RecipeField("algorithm", "num_quantiles", "int", "Quantiles per critic",
                        "How many points each critic uses to describe the spread of outcomes."),
            RecipeField("algorithm", "quantile_huber_kappa", "float", "Quantile loss kappa",
                        "Where the critics' loss turns from curved to straight. Rarely changed."),
            RecipeField("algorithm", "updates_per_env_step", "float", "Updates per decision",
                        "Learning updates for each decision driven. A league with a GPU learner "
                        "does not use it: its learner runs as fast as it can."),
            RecipeField("algorithm", "warmup_steps", "int", "Decisions before learning",
                        "How many moments are collected before learning starts."),
            RecipeField("algorithm", "gradient_clip_norm", "float", "Gradient clip",
                        "A cap on how much one update can change, against sudden jumps."),
        ),
    ),
    (
        "Reward",
        (
            RecipeField("reward", "progress_per_m", "float", "Pay per metre forward",
                        "Paid for each metre along the map's line.", True),
            RecipeField("reward", "time_per_s", "float", "Cost per second (0 or less)",
                        "Charged every second, so that a sooner finish pays more.", True),
            RecipeField("reward", "finish", "float", "Bonus at the finish",
                        "Paid once for finishing. The short recipe uses 0.", True),
            RecipeField("reward", "checkpoint", "float", "Bonus per checkpoint",
                        "Paid at each checkpoint. The short recipe uses 0.", True),
            RecipeField("reward", "new_max_progress_per_m", "float", "Bonus per new metre",
                        "Extra pay for each metre further than the race had got before. The "
                        "short recipe uses 0."),
            RecipeField("reward", "backward_per_m", "float", "Cost per metre back (0 or less)",
                        "Charged for each metre driven back along the line."),
            RecipeField("reward", "off_track_per_s", "float", "Cost per second off the road",
                        "Charged for each second with the car off the road."),
            RecipeField("reward", "stuck", "float", "Cost when stuck",
                        "Charged once when a race ends because the car got no further."),
            RecipeField("reward", "control_jerk", "float", "Cost of jerky inputs",
                        "Charged for sudden changes of steering and pedals."),
        ),
    ),
    (
        "Races and what it sees",
        (
            RecipeField("episode", "timeout_s", "float", "Longest race (seconds)",
                        "The longest a training race may last.", True),
            RecipeField("episode", "no_progress_timeout_s", "float", "End when stuck for (s)",
                        "A race ends when the car gets no further for this long.", True),
            RecipeField("observation", "lookahead_m", "floats", "Look-ahead points (m)",
                        "The points ahead on the line the driver is shown. A run that "
                        "continues a champion needs the champion's points."),
            RecipeField("replay", "capacity", "int", "Replay rows (single runs)",
                        "How many moments a single run keeps. A GPU league uses 'Replay size' "
                        "under How a league learns."),
            RecipeField("replay", "batch_size", "int", "Samples per update (single runs)",
                        "A GPU league uses 'Samples per update' under How a league learns."),
        ),
    ),
)
RECIPE_FIELDS = tuple(field for _group, fields in RECIPE_GROUPS for field in fields)
CUSTOM_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,29}")


def recipe_value(config: Any, field: RecipeField) -> Any:
    """A field's value in a loaded recipe (the loader's own default when the file has none)."""

    return getattr(getattr(config, field.section), field.key)


def recipe_text(field: RecipeField, value: Any) -> str:
    """A value as the editor's box shows it."""

    def number(item: Any) -> str:
        if isinstance(item, float) and item.is_integer() and abs(item) < 1e15:
            return str(int(item))
        return repr(item)

    if isinstance(value, (tuple, list)):
        return ", ".join(number(item) for item in value)
    return value if isinstance(value, str) else number(value)


def parse_recipe_value(field: RecipeField, text: str) -> Any:
    """What a box holds, as the recipe's value; ValueError, in words, if it cannot be one."""

    words = str(text).strip()

    def one(item: str, kind: str) -> Any:
        item = item.strip().replace("_", "")
        try:
            value: Any = int(item.replace(",", "")) if kind == "int" else float(item)
        except ValueError:
            wanted = "a whole number" if kind == "int" else "a number"
            raise ValueError(f"{field.label}: '{text}' is not {wanted}") from None
        if kind == "float" and not math.isfinite(value):
            raise ValueError(f"{field.label}: '{text}' is not a finite number")
        return value

    if field.kind == "entropy":
        return "auto" if words.lower().strip("\"'") == "auto" else one(words, "float")
    if field.kind in ("ints", "floats"):
        items = [item for item in re.split(r"[,\s]+", words.strip("[]")) if item]
        if not items:
            raise ValueError(f"{field.label}: write one or more numbers, like 256, 256")
        return tuple(one(item, field.kind[:-1]) for item in items)
    return one(words, field.kind)


def same_recipe_text(field: RecipeField, text: str, other: str) -> bool:
    """Whether two things the recipe maker's box may hold are the same number (or list)."""

    try:
        return bool(parse_recipe_value(field, text) == parse_recipe_value(field, other))
    except ValueError:
        return str(text).strip() == str(other).strip()


def toml_text(field: RecipeField, value: Any) -> str:
    """A value as it is written in a recipe file."""

    if field.kind == "entropy" and value == "auto":
        return '"auto"'
    if field.kind == "ints":
        return "[" + ", ".join(str(int(item)) for item in value) + "]"
    if field.kind == "floats":
        return "[" + ", ".join(repr(float(item)) for item in value) + "]"
    return str(int(value)) if field.kind == "int" else repr(float(value))


def same_value(field: RecipeField, new: Any, old: Any) -> bool:
    if field.kind in ("ints", "floats"):
        return tuple(new) == tuple(old)
    if isinstance(new, str) or isinstance(old, str):
        return new == old
    return float(new) == float(old)


def replace_recipe_lines(lines: list[str], changes: Mapping[tuple[str, str], str]) -> list[str]:
    """``lines`` of a recipe with the ``key = value`` line of each changed (section, key)
    given its new value; a key the section does not have is added after its last key. The
    rest, comments included, is left as it is."""

    header = re.compile(r"^\s*\[([A-Za-z0-9_.-]+)\]\s*(#.*)?$")
    assignment = re.compile(r"^(\s*)([A-Za-z0-9_-]+)(\s*=\s*)([^#]*?)(\s*#.*)?$")
    section = ""
    out: list[str] = []
    last_key: dict[str, int] = {}  # where in ``out`` each section's last key line is
    done: set[tuple[str, str]] = set()
    for line in lines:
        found = header.match(line)
        if found:
            section = found.group(1)
            out.append(line)
            continue
        found = assignment.match(line)
        if found and (section, found.group(2)) in changes:
            indent, key, equals, old, comment = found.groups()
            if old.startswith("[") and "]" not in old:
                raise ValueError(f"[{section}] {key} is written over several lines in the base")
            out.append(f"{indent}{key}{equals}{changes[(section, key)]}{comment or ''}")
            done.add((section, key))
        else:
            out.append(line)
        if found:
            last_key[section] = len(out) - 1
    added: dict[int, list[str]] = {}
    for (section, key), value in changes.items():
        if (section, key) in done:
            continue
        if section not in last_key:
            raise ValueError(f"the base recipe has no [{section}] part")
        added.setdefault(last_key[section], []).append(f"{key} = {value}")
    if not added:
        return out
    joined: list[str] = []
    for index, line in enumerate(out):
        joined += [line, *added.get(index, [])]
    return joined


def write_custom_recipe(base: str, name: str, edits: Mapping[tuple[str, str], str]) -> Path:
    """Save a copy of recipe ``base`` as configs/custom-<name>.toml with the numbers in
    ``edits`` ((section, key) -> what its box holds). Only the lines of values that differ
    from ``base`` change, and [experiment] name becomes custom-<name>; a first comment line
    says what it was made from and what changed. The project's config loader must accept
    the result before it is kept. Raises ValueError, in words, for a bad name or value, a
    name in use or a recipe the loader refuses; then nothing is written."""

    from tmrl_speedrun.config import load_config

    name = name.strip().lower().removeprefix(CUSTOM_RECIPE_PREFIX).removesuffix(".toml")
    if not CUSTOM_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            "a recipe's name may use small letters, digits and -, up to 30 characters "
            "(for example gamma-0990)"
        )
    target = CONFIGS_DIR / f"{CUSTOM_RECIPE_PREFIX}{name}.toml"
    if target.exists():
        raise ValueError(f"configs/{target.name} already exists; choose another name")
    source = CONFIGS_DIR / base
    if not base or not source.is_file():
        raise ValueError(f"the recipe to start from ({base or 'none'}) is not in configs/")
    try:
        current = load_config(source)
    except Exception as exc:  # any recipe the loader cannot take is refused in words
        raise ValueError(f"{base} cannot be read: {exc}") from None
    changes: dict[tuple[str, str], str] = {}
    changed: list[str] = []
    for field in RECIPE_FIELDS:
        if (field.section, field.key) not in edits:
            continue
        value = parse_recipe_value(field, edits[(field.section, field.key)])
        old = recipe_value(current, field)
        if not same_value(field, value, old):
            changes[(field.section, field.key)] = toml_text(field, value)
            changed.append(
                f"#   [{field.section}] {field.key} {recipe_text(field, old)} -> "
                f"{recipe_text(field, value)}"
            )
    custom = f"{CUSTOM_RECIPE_PREFIX}{name}"
    changes[("experiment", "name")] = f'"{custom}"'
    lines = replace_recipe_lines(source.read_text(encoding="utf-8").splitlines(), changes)
    top = [
        f"# {custom}: saved by the control panel from {base}.",
        *(["# Changed:", *changed] if changed else ["# Changed: nothing but its name."]),
    ]
    content = "\n".join([*top, *lines]) + "\n"
    check = CONFIGS_DIR / f".{custom}.check"  # not a recipe until the loader takes it
    try:
        check.write_text(content, encoding="utf-8")
        load_config(check)
    except Exception as exc:  # the loader's own words say what is wrong
        raise ValueError(f"the recipe would not load: {exc}") from None
    finally:
        check.unlink(missing_ok=True)
    try:
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError:
        raise ValueError(f"configs/{target.name} already exists; choose another name") from None
    return target


def run_config(run_name: str, new_run_config: str) -> tuple[str, str]:
    """(config file name, origin) for a run: "recorded", "assumed" (older run) or "new"."""

    root = RUNS_ROOT / run_name
    recorded = read_run_config(root)
    if recorded is not None:
        parts = Path(recorded).parts
        if len(parts) == 3 and parts[0] == "configs":
            # A recipe kept in a folder of its own, such as an IQN league's cars' recipe
            # (configs/iqn/): named from configs/, so that it can be read again.
            return "/".join(parts[1:]), "recorded"
        return Path(recorded).name, "recorded"
    if (root / STATE_FILE).exists():
        return LEGACY_CONFIG, "assumed"
    return new_run_config, "new"


def new_run_config_name(settings: PanelSettings) -> str:
    """The config a run not yet created will get: the Advanced tab's recipe when one is
    chosen there; a GPU league's comes with its reward, an IQN or Rainbow league's with IQN."""

    if settings.new_run_method in IQN_METHODS and settings.new_run_backend == BACKEND_GPU_LEAGUE:
        return IQN_CARS_CONFIG
    if settings.new_run_recipe:
        return settings.new_run_recipe
    if settings.new_run_backend == BACKEND_GPU_LEAGUE:
        return GPU_LEAGUE_CONFIGS[settings.new_run_reward]
    return fresh_headless_config(settings) or settings.new_run_config


def no_lap_map(track_id: str) -> bool:
    """Whether a new run on ``track_id`` drives a map added with no lap (the explore stage);
    TMRL-TRAIN, the map a run with no track drives, is one added from a lap."""

    return track_id != DEFAULT_TRACK_ID and is_explore(find_track(track_id))


def fresh_headless_config(settings: PanelSettings) -> str | None:
    """The config a new one-car headless run from scratch takes in place of the Config box's
    live-game default (FRESH_HEADLESS_CONFIG); ``None`` for any other run, and when the box
    or the Advanced tab names another config."""

    if (
        settings.new_run_backend == BACKEND_TICKGYM
        and settings.new_run_fresh
        and not settings.new_run_recipe
        and settings.new_run_config == DEFAULT_NEW_RUN_CONFIG
    ):
        return FRESH_NO_LAP_CONFIG if no_lap_map(settings.track) else FRESH_HEADLESS_CONFIG
    return None


def existing_runs() -> list[str]:
    if not RUNS_ROOT.exists():
        return []
    return sorted(
        path.name
        for path in RUNS_ROOT.iterdir()
        if path.is_dir() and ((path / STATE_FILE).exists() or (path / STATUS_FILE).exists())
    )


def run_backend(run_name: str) -> TickGymSettings | None:
    """The headless gym a run drives; ``None`` for the live game or a run not created yet."""

    try:
        return read_run_backend(RUNS_ROOT / run_name / RUN_FILE)
    except Exception:  # an unreadable record must not break the panel
        return None


def champion_runs() -> list[str]:
    """Runs whose champion can seed a new run: single runs, and leagues by their best car.

    A league's cars are left out; the league itself stands for its fastest champion.
    """

    runs = []
    for run in existing_runs():
        is_league = (RUNS_ROOT / run / LEAGUE_BEST_FILE).exists()
        is_single = (RUNS_ROOT / run / STATE_FILE).exists() and not is_league_member(run)
        if is_league or is_single:
            runs.append(run)
    return runs


def selectable_runs(current: str, track_id: str | None = None) -> list[str]:
    """Runs offered under *Use run*: with ``track_id``, only that map's. A league's cars are
    left out: choosing the league trains all of them, and choosing one car would train only
    that car."""

    runs = [
        run
        for run in existing_runs()
        if not is_league_member(run) and (track_id is None or run_track(run) == track_id)
    ]
    # The run in use stays offered, unless it is a saved run of another map.
    current_is_saved = (RUNS_ROOT / current / RUN_FILE).is_file()
    if current not in runs and (
        track_id is None or not current_is_saved or run_track(current) == track_id
    ):
        runs.append(current)
    return sorted(runs)


def is_league_member(run_name: str) -> bool:
    try:
        return read_member_record(RUNS_ROOT / run_name / RUN_FILE) is not None
    except Exception:  # an unreadable record must not break the panel
        return False


def league_size(run_name: str) -> int:
    """How many cars a league run has; 0 for an ordinary run or one not created yet."""

    try:
        spec = read_league_spec(RUNS_ROOT / run_name / RUN_FILE)
    except Exception:  # an unreadable record must not break the panel
        return 0
    return 0 if spec is None else len(spec.members)


AUTO_POLISH_ROOT = PROJECT_ROOT / "runs" / "polish" / "auto"
FINE_TUNING_STATES = frozenset(
    {"starting", "scanning", "polishing", "judging", "checking", "exporting"}
)


def fine_tuning_state(run_name: str, league_updated: datetime | None) -> dict[str, Any] | None:
    """The status of a league's latest automatic fine-tuning (tools/auto_polish.py), if it
    is from after the league last wrote its own status; None otherwise.

    A league that stalls stops, writes its status one last time, and only then is its
    champion fine-tuned; a league that starts again writes a newer status of its own.
    """

    folder = AUTO_POLISH_ROOT / run_name
    try:
        pointer = json.loads((folder / "latest.json").read_text(encoding="utf-8"))
        state = json.loads(
            (folder / str(pointer["folder"]) / "status.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(state, dict):
        return None
    updated = parse_utc(state.get("updated_at_utc"))
    if updated is None or (league_updated is not None and updated < league_updated):
        return None
    return state


def trainer_python() -> Path:
    """The console interpreter next to the one running the panel (which may be pythonw)."""

    python = Path(sys.executable).with_name("python.exe")
    return python if python.exists() else Path(sys.executable)


# Adding a map: with one lap of the person's, or with none.
PB_TITLE = "Add a map: use your PB?"
NO_LAP_TITLE = "Add a map: do you have a lap?"
NO_LAP_QUESTION = (
    "Do you have one lap of yours on this map: a replay the game saved (in "
    "Documents\\Trackmania\\Replays) or a TICK input file?\n\n"
    "Yes: choose that file next. The AI is shown the road your lap took (only the car's "
    "positions are used, never your speed or inputs). A replay must be driven in one go, "
    "with no respawn.\n\n"
    "No: no lap is needed. The AI finds its own way to the finish from its own driving, "
    "and its driver gets lidar for that (it sees the walls and the road's edges) and the "
    "short look-ahead reward, which found the finish where the standard one did not. This is "
    "easier, but it may settle on a slower route than with a driven lap, and a driver "
    "with lidar cannot be driven in the live game: you watch its lap in TICK from the "
    "saved inputs."
)


def pb_question(header: ReplayHeader) -> str:
    """What is asked when the game has saved a replay of the player's PB on the map."""

    time_words = "" if header.time_ms is None else f" ({race_time(header.time_ms / 1000)})"
    return (
        f"The game saved a replay of your personal best on this map{time_words}.\n\n"
        "Use it to show the AI the way round? Only the car's positions are kept: the AI is "
        "paid for going along the way your lap went, never shown your speed or your inputs. "
        "A shortcut in your lap becomes part of that way.\n\n"
        "No: choose another lap, or none."
    )


def recorded_lap_checkpoints(
    map_file: Path,
    positions: Any,
    say: Callable[[str], None],
    read: Callable[[Path], Any] | None = None,
) -> Any:
    """How many of the map's checkpoints a lap recorded in the game had taken at each of its
    positions. The game's telemetry has no count, so it is found from the checkpoints'
    triggers in a gym on the map (``read``: lap_recorder.read_checkpoints). All zero, and
    said why, when they cannot be read or the lap's path does not go through every one: the
    line then carries no marks, as lines from a recorded lap did before 2026-11-30."""

    import numpy as np

    from tmrl_speedrun.lap_recorder import read_checkpoints
    from tmrl_speedrun.track_builder import checkpoint_counts

    unmarked = np.zeros(len(positions), dtype=np.int64)
    try:
        checkpoints = (read or read_checkpoints)(map_file)
    except Exception as exc:  # no TICK, or a map it cannot open: the line as before
        say(f"The map's checkpoints could not be read ({exc}), so the line has no marks.")
        return unmarked
    if not checkpoints:
        return unmarked
    counts = checkpoint_counts(positions, checkpoints)
    if counts is None:
        say(
            "Your lap's path does not go through every checkpoint of the map as TICK reads "
            "them, so the line has no checkpoint marks: the AI may then be paid for going "
            "round one."
        )
        return unmarked
    many = len(checkpoints)
    say(
        f"Your lap went through the map's {many} checkpoint{'' if many == 1 else 's'}: the "
        "line marks each one, so the AI is not paid for going round one."
    )
    return counts


def recorded_race(
    map_file: Path,
    lap: Any,
    say: Callable[[str], None],
    read: Callable[[Path], Any] | None = None,
) -> tuple[Any, Any]:
    """The positions and checkpoint counts of the race a lap recorded in the game stands
    for: the lap itself, or on a multi-lap map the whole race made from its lap 1 and the
    start of lap 2 (track_builder.whole_race_from_one_lap; the owner, 2026-12-03: "i dont
    really want to drive the entire thing")."""

    from tmrl_speedrun.lap_recorder import read_checkpoints
    from tmrl_speedrun.track_builder import whole_race_from_one_lap

    laps = int(getattr(lap, "race_laps", 1) or 1)
    lap_end, rejoin = getattr(lap, "lap_end", None), getattr(lap, "rejoin", None)
    if laps <= 1 or lap_end is None or rejoin is None:
        return lap.positions, recorded_lap_checkpoints(map_file, lap.positions, say, read)
    try:
        checkpoints = list((read or read_checkpoints)(map_file))
    except Exception as exc:  # no TICK, or a map it cannot open: the line has no marks
        say(f"The map's checkpoints could not be read ({exc}), so the line has no marks.")
        checkpoints = []
    positions, counts = whole_race_from_one_lap(
        lap.positions, lap_end=lap_end, rejoin=rejoin, laps=laps, checkpoints=checkpoints
    )
    say(
        f"This map has {laps} laps. The line is your lap 1, then for each further lap the "
        "way you drove from the lap line back onto your lap, and your lap on from there."
    )
    many = len(checkpoints)
    if many and not counts.any():
        say(
            "Your lap's path does not go through every checkpoint of the map as TICK reads "
            "them, so the line has no checkpoint marks: the AI may then be paid for going "
            "round one."
        )
    elif many:
        say(
            f"Your lap went through the map's {many} checkpoint{'' if many == 1 else 's'}: "
            "the line marks each one on every lap, so the AI is not paid for going round one."
        )
    return positions, counts


def usable_pb_replay(map_file: Path) -> tuple[Path, ReplayHeader] | None:
    """The game's replay of the player's PB on this map, when there is one that can make the
    reward line (driven in one go); None otherwise."""

    identity = map_identity(map_file)
    if identity is None:
        return None
    found = find_pb_replay(identity[0])
    if found is None:
        return None
    try:
        lap_for_map(found[0], identity[0])
    except ReplayError:
        return None
    return found


# "Add a map" without the game plugin: the map of the player's newest PB, when it was set
# this lately (a first finish on a map is a PB too, and the game saves its replay at once).
NEWEST_PB_HOURS = 24
NEWEST_PB_TITLE = "Add a map: the map of your newest PB?"


@dataclass(frozen=True)
class PbOffer:
    """The map of the player's newest PB, offered with that PB as its lap."""

    uid: str
    name: str
    replay: Path
    header: ReplayHeader
    age_s: float


def newest_pb_offer(now: float | None = None) -> tuple[PbOffer | None, str]:
    """The map of the player's newest PB of the last NEWEST_PB_HOURS that is not set up yet,
    with that PB as its lap. Maps already set up are passed over; the newest one that is not
    is the one offered, or, when it cannot be used, None and the reason in words."""

    now = time.time() if now is None else now
    for replay, header, saved in recent_pb_replays(NEWEST_PB_HOURS * 3600, now=now):
        if track_for_map(header.map_uid) is not None:
            continue  # set up already: not what "add a map" is for
        name = clean_name(header.map_name) or header.map_uid
        if find_map_file(header.map_uid) is None and find_cached_map(header.map_uid) is None:
            return None, (
                f"Your newest PB is on {name}, but its map file is not on this PC (not in "
                "Documents/Trackmania/Maps nor among the maps the game downloaded)."
            )
        try:
            lap_for_map(replay, header.map_uid)
        except ReplayError as exc:
            return None, f"Your newest PB, on {name}, cannot show the way round: {exc}."
        return PbOffer(header.map_uid, name, replay, header, max(0.0, now - saved)), ""
    return None, ""


def newest_pb_question(offer: PbOffer) -> str:
    """What is asked before the map of the newest PB is added with that PB."""

    time_ms = offer.header.time_ms
    time_words = "" if time_ms is None else f" ({race_time(time_ms / 1000)})"
    return (
        f"Your newest personal best is on {offer.name}{time_words}, set "
        f"{ago_words(offer.age_s)} ago, and that map is not set up yet.\n\n"
        "Add that map, with this lap showing the AI the way round? Only the car's positions "
        "are kept, never your speed or inputs. This needs no game plugin.\n\n"
        "No: choose a map file instead."
    )


def track_add_command(
    map_file: str, lap_file: str | None, name: str | None = None, track_id: str | None = None
) -> list[str]:
    """The trainer command that adds a map: from a lap (a game replay or a TICK input
    file), or with no lap; ``name`` names the map when its file's name does not, and
    ``track_id`` gives the new track its own id (another line for a map set up already)."""

    command = [str(trainer_python()), "-u", str(TRAINER_SCRIPT), "track-add", "--map", map_file]
    command += ["--lap", lap_file] if lap_file else ["--no-lap"]
    if name:
        command += ["--name", name]
    return [*command, "--id", track_id] if track_id else command


# "New line from my PB": another reward line for a map that is set up already. The map's own
# line is never replaced (its runs were trained on it); a new version of the map is added.
LINE_TITLE = "New line for this map: use your PB?"


def line_from_pb_question(map_name: str, header: ReplayHeader) -> str:
    """What is asked when the chosen map has a replay of the player's PB to make a line from."""

    time_words = "" if header.time_ms is None else f" ({race_time(header.time_ms / 1000)})"
    return (
        f"The game saved a replay of your personal best on {map_name}{time_words}.\n\n"
        "Make the reward line from it? The map's current line stays as it is for the runs "
        "trained on it: a new version of the map is added with this line, and you start a "
        "new run on it. Only the car's positions are kept, never your speed or inputs.\n\n"
        "No: choose another lap instead (a replay or a TICK input file)."
    )


def free_track_id(base: str, tracks_root: Path | None = None) -> str:
    """A track id like ``base`` that no track has yet: base, base-2, base-3 ..."""

    root = TRACKS_ROOT if tracks_root is None else tracks_root
    base = base[: MAX_TRACK_ID_LENGTH - 4].strip("-") or "line"
    number = 1
    while True:
        candidate = base if number == 1 else f"{base}-{number}"
        if valid_track_id(candidate) and not (root / candidate / "track.json").exists():
            return candidate
        number += 1


def default_gym_map() -> Path | None:
    """The TMRL-TRAIN map file for a new headless run: an earlier gym run's, else the game's."""

    for run in existing_runs():
        backend = run_backend(run)
        if backend is not None and backend.map_path.is_file():
            return backend.map_path
    maps = game_folders().maps
    if maps is None or not maps.is_dir():
        return None
    return next(iter(sorted(maps.rglob(TMRL_TRAIN_MAP_NAME))), None)


def check_advanced_choices(settings: PanelSettings) -> None:
    """Refuse, in words, Advanced tab choices that cannot work for the new run the panel
    would start: only those that apply to that kind of run are looked at."""

    backend = settings.new_run_backend
    gpu = backend == BACKEND_GPU_LEAGUE
    league = backend in LEAGUE_BACKENDS
    iqn = settings.new_run_method in IQN_METHODS  # IQN, or Rainbow (IQN with more parts)
    if iqn:
        check_iqn_choices(settings)
    if settings.new_run_method in ACTOR_CRITIC_METHODS:
        check_actor_critic_choices(settings, settings.new_run_method)
    if settings.new_run_method == METHOD_PPO:
        check_ppo_choices(settings)
    if settings.new_run_method == METHOD_HANDOVER:
        check_handover_choices(settings)
    if backend == BACKEND_LIVE:
        if settings.gym_sight == SIGHT_ON:
            raise ValueError(
                "lidar works only in the simulator, so a run in the live game cannot have "
                "it; set Lidar to Auto or Off on the Advanced tab, or choose a headless run"
            )
        if settings.gym_network != PLAIN_NETWORK:
            raise ValueError(
                f"the {settings.gym_network} network is for headless runs only; set the "
                "network to plain layers on the Advanced tab, or choose a headless run"
            )
    if gpu:
        cars, testers = settings.league_cars, settings.learner_testers
        if testers > cars:
            raise ValueError(
                f"a league of {cars} cars cannot have {testers} cars that test the driver; "
                "lower 'Cars that also test the driver' on the Advanced tab"
            )
        if settings.learner_scouts > cars - testers:
            raise ValueError(
                f"with {cars} cars of which {testers} test, at most {cars - testers} can be "
                "detour scouts; lower 'Detour scouts' on the Advanced tab"
            )
        # The experimental settings (GPU leagues only).
        room = max(0, cars - testers - settings.learner_scouts)
        if settings.learner_noise_scouts > room:
            raise ValueError(
                f"with {cars} cars of which {testers} test and {settings.learner_scouts} take "
                f"detours, at most {room} can be noise scouts; lower 'Noise scout cars' on "
                "the Advanced tab"
            )
        if settings.learner_noise_scouts:
            refusal = noise_sizes_refusal(settings.learner_noise_sizes)
            if refusal is not None:
                raise ValueError(f"{refusal}; correct it on the Advanced tab")
        if settings.kill_blocks_when_stalled is not None:
            refusal = kill_blocks_refusal(find_track(settings.track))
            if refusal is not None:
                raise ValueError(refusal)
    if iqn:
        # IQN has no recipe here, and its start was checked with the rest of it, all but
        # what its driver sees, which must match the IQN league it continues.
        check_source_sight(settings)
        return
    source = settings.new_run_source
    if source and not settings.new_run_fresh and run_method(source) in IQN_METHODS:
        name = METHOD_NAMES[run_method(source)]
        raise ValueError(
            f"'{source}' is {'an' if name == 'IQN' else 'a'} {name} league, and a run that "
            "learns by QR-SAC or TQC cannot continue its driver; set Learning method to "
            f"{name} on the Advanced tab, or start from another run or from scratch"
        )
    theirs = run_method(source) if source and not settings.new_run_fresh else METHOD_QRSAC
    if league and theirs in ACTOR_CRITIC_METHODS and settings.new_run_method != theirs:
        # Its learner's critics are not QR-SAC's. A single run is let through, but it does
        # not fit new critics: it takes the champion as one car of that league saved it,
        # and the cars of a league with one learner never learn themselves, so the critics
        # and replay that come with it are untrained.
        raise ValueError(
            f"'{source}' is a {METHOD_NAMES[theirs]} league, and a league that learns by "
            "QR-SAC or TQC cannot continue its learner; set Learning method to "
            f"{METHOD_LABELS[theirs]} on the Advanced tab, or start from another run or from "
            "scratch"
        )
    if theirs == METHOD_PPO and settings.new_run_method != METHOD_PPO:
        # Not even a single run: its champion comes with a value network, not critics.
        raise ValueError(
            f"'{source}' is a PPO league, and a run that learns by QR-SAC or TQC cannot "
            "continue its driver (it has a value network, not critics); set Learning method "
            "to PPO on the Advanced tab, or start from another run or from scratch"
        )
    recipe = settings.new_run_recipe
    if recipe:
        if not (CONFIGS_DIR / recipe).is_file():
            raise ValueError(
                f"the recipe {recipe} is not in configs/ any more; choose another one on "
                "the Advanced tab"
            )
        if gpu and not is_big_recipe(recipe):
            raise ValueError(
                f"a GPU league learns the larger driver of the 'big' recipes (tickgym-big), "
                f"and {recipe} is not one of them or saved from one"
            )
    source = settings.new_run_source
    if settings.new_run_fresh or (league and not source):
        return  # nothing to match; a league with no champion is refused later on
    if recipe and source:
        mine, theirs = driver_shape(recipe), driver_shape(run_config(source, "")[0])
        if mine is not None and theirs is not None and mine != theirs:
            mine_words, their_words = shape_words(mine), shape_words(theirs)
            how = (
                f"{mine_words}, the champion {their_words}"
                if mine_words != their_words
                else "they differ in [observation], what the driver is shown"
            )
            raise ValueError(
                f"the recipe {recipe} builds another driver than the champion of '{source}' "
                f"({how}). A run that continues a champion needs the same network size and "
                "look-ahead points; choose another recipe or start from scratch"
            )
    check_source_sight(settings)


def new_run_sight(settings: PanelSettings) -> str | None:
    """The sight a new run's driver will really have, worked out as the trainer does
    (tools/train_forever.py, new_run_sight): lidar when Lidar is On, none when it is Off,
    and on Auto lidar only on a map added with no lap. The live game has none."""

    if settings.new_run_backend == BACKEND_LIVE or settings.gym_sight == SIGHT_OFF:
        return None
    if settings.gym_sight == SIGHT_ON:
        return LIDAR
    return LIDAR if no_lap_map(settings.track) else None


def new_run_network(settings: PanelSettings) -> str | None:
    """The network a new run's driver will really be built as; ``None`` is plain layers, the
    only one in the live game."""

    if settings.new_run_backend == BACKEND_LIVE or settings.gym_network == PLAIN_NETWORK:
        return None
    return settings.gym_network


def check_source_sight(settings: PanelSettings) -> None:
    """Refuse, in words, a new run that would not see or be built like the champion it
    continues. What it will really get is compared, "Auto" and "Plain" included: a driver
    that sees another way has another number of inputs, and one of another network other
    layers, so the trainer would make the run and its learner or cars would then fail at
    every start. Nothing to compare for a run from scratch, or a league with no champion
    named (refused later on)."""

    source = settings.new_run_source
    if settings.new_run_fresh or (settings.new_run_backend in LEAGUE_BACKENDS and not source):
        return
    live = settings.new_run_backend == BACKEND_LIVE
    had = run_backend(source) if source else None
    whose = f"the champion of '{source}'" if source else "the source397b driver"
    sight, their_sight = new_run_sight(settings), (None if had is None else had.sight)
    if sight != their_sight:
        if live:
            why, fix = "the live game has none", "choose a headless run"
        else:
            if settings.gym_sight == SIGHT_AUTO:
                map_name = track_labels().get(settings.track, settings.track)
                why = (
                    "Lidar is on Auto, which gives lidar only on a map added with no lap, and "
                    f"{map_name} was added {'with no lap' if sight else 'from a lap'}"
                )
            else:
                why = f"Lidar is {SIGHT_LABELS[settings.gym_sight]} on the Advanced tab"
            fix = f"set Lidar on the Advanced tab to {'On' if their_sight else 'Off'}"
        raise ValueError(
            f"{whose} {'sees with' if their_sight else 'has no'} lidar, but this new run "
            f"would {'see with lidar' if sight else 'have none'} ({why}). A run that "
            f"continues a champion must see the same way: {fix}, or start from another run "
            "or from scratch"
        )
    network, their_network = new_run_network(settings), (None if had is None else had.network)
    if network != their_network:
        fix = (
            "a run in the live game is built of plain layers only, so choose a headless run"
            if live
            else "set the network on the Advanced tab to "
            f"{NETWORK_LABELS.get(their_network or PLAIN_NETWORK, their_network)}"
        )
        raise ValueError(
            f"{whose} is built as {their_network or 'plain layers'}, but this new run would "
            f"be built as {network or 'plain layers'}. A run that continues a champion must "
            f"have the same network: {fix}, or start from another run or from scratch"
        )


def check_iqn_choices(settings: PanelSettings) -> None:
    """Refuse, in words, what a new IQN or Rainbow league cannot do. IQN learns in one
    learner for every car, explores by its own rule (nothing is forced on its cars), learns
    with its own settings on IQN's own network, and continues only another league of the
    same method: Rainbow's network has noisy layers that IQN's has not, so neither takes the
    other's driver. The trainer refuses the same (tools/train_forever.py, and the IQN
    learner for a driver made with noisy nets on or off)."""

    method = settings.new_run_method
    name = METHOD_NAMES[method]
    if settings.new_run_backend != BACKEND_GPU_LEAGUE:
        kind = {
            BACKEND_LIVE: "a run in the live game",
            BACKEND_TICKGYM: "a single headless run",
            BACKEND_LEAGUE: "a league without a GPU learner",
        }.get(settings.new_run_backend, "this kind of run")
        raise ValueError(
            f"{name} learns only in a headless league with one GPU learner, not in {kind}; "
            f"choose '{BACKEND_LABELS[BACKEND_GPU_LEAGUE]}' on the Settings tab, or set "
            "Learning method to QR-SAC on the Advanced tab"
        )
    driver = (
        "an IQN driver is plain layers"
        if method == METHOD_IQN
        else "a Rainbow driver is IQN's network with noisy layers"
    )
    refused = [
        words
        for words, used in (
            ("detour scouts", settings.learner_scouts > 0),
            ("practice from saved moments", settings.learner_practice),
            ("forced random start pedals", settings.learner_start_tries > 0),
            (
                f"the {settings.gym_network} network ({driver})",
                settings.gym_network != PLAIN_NETWORK,
            ),
            (
                f"critic warm-up updates ({name} has no separate critic)",
                bool(settings.learner_critic_warmup) and not settings.new_run_fresh,
            ),
            (
                f"a set number of samples per update ({name}'s is in its settings)",
                settings.learner_batch is not None,
            ),
            (
                f"a set replay size ({name}'s is in its settings)",
                settings.learner_replay_rows is not None,
            ),
            ("noise scout cars", settings.learner_noise_scouts > 0),
            (
                "kill blocks when training stalls (its trial leagues learn by QR-SAC)",
                settings.kill_blocks_when_stalled is not None,
            ),
            (
                "the record board (it keeps drivers for the QR-SAC fine-tune)",
                settings.record_board,
            ),
        )
        if used
    ]
    if refused:
        rule = "its own rule" if method == METHOD_IQN else "its noisy nets"
        raise ValueError(
            f"{name} explores by {rule} and learns with its own settings (configs/"
            f"{IQN_SETTINGS_CONFIGS[method]}), so these do not work with it: "
            f"{', '.join(refused)}; set them back on the Advanced tab, or set Learning method "
            "to QR-SAC"
        )
    source = settings.new_run_source
    theirs = run_method(source) if source and not settings.new_run_fresh else method
    if theirs != method:
        league = "an IQN league" if method == METHOD_IQN else "a Rainbow league"
        # IQN and Rainbow drivers differ in shape: one goes on only as its own method.
        other = METHOD_NAMES[theirs] if theirs in IQN_METHODS else "QR-SAC"
        raise ValueError(
            f"{league} starts from scratch or continues another {name} league, and "
            f"'{source}' learns by {METHOD_NAMES[theirs]}; choose "
            f"'{FRESH_SOURCE_LABEL}' to start from on the Settings tab, or set Learning method "
            f"to {other}"
        )
    if source and not settings.new_run_fresh:
        # The same method, but a network made otherwise (another action set or size, from a
        # settings file of its own): the trainer refuses it too (iqn_continuation_refusal).
        differences = iqn_network_differences(source, CONFIGS_DIR / IQN_SETTINGS_CONFIGS[method])
        if differences:
            raise ValueError(
                f"the {name} network of '{source}' was made with other settings than a new "
                f"{name} league gets ({'; '.join(differences)}), so it cannot be continued; "
                f"choose '{FRESH_SOURCE_LABEL}' to start from on the Settings tab"
            )


def check_handover_choices(settings: PanelSettings) -> None:
    """Refuse, in words, what IQN + SAC cannot do: it is a new GPU league from scratch, its
    QR-SAC steps learn with the reward's own recipe (the last one with a fixed-temperature
    version of it, which exists for the two rewards only) on plain layers, and nothing is
    forced on its cars. Choices IQN does not take (samples per update, replay size, scouts)
    are left out of its IQN step by tools/handover.py and kept for the QR-SAC steps."""

    name = METHOD_NAMES[METHOD_HANDOVER]
    if settings.new_run_backend != BACKEND_GPU_LEAGUE:
        raise ValueError(
            f"{name} learns only in a headless league with one GPU learner; choose "
            f"'{BACKEND_LABELS[BACKEND_GPU_LEAGUE]}' on the Settings tab, or set Learning "
            "method to QR-SAC on the Advanced tab"
        )
    if not settings.new_run_fresh:
        raise ValueError(
            f"{name} learns the map from scratch; choose '{FRESH_SOURCE_LABEL}' to start from "
            "on the Settings tab"
        )
    refused = [
        words
        for words, used in (
            ("a recipe of your own (the reward on the Settings tab picks it)", bool(
                settings.new_run_recipe)),
            (f"the {settings.gym_network} network", settings.gym_network != PLAIN_NETWORK),
            ("forced random start pedals", settings.learner_start_tries > 0),
        )
        if used
    ]  # fmt: skip
    if refused:
        raise ValueError(
            f"{name} does not work with {', '.join(refused)}; set them back on the Advanced "
            "tab, or set Learning method to QR-SAC"
        )


def iqn_network_differences(source: str, config: Path) -> list[str]:
    """How a new IQN league made from ``config`` would build or read league ``source``'s
    network otherwise (``iqn.network_differences``); empty when it can continue it, and when
    either file cannot be read (the trainer then says why)."""

    try:
        from tmrl_speedrun.algorithms.iqn import load_settings_file, network_differences

        theirs = load_settings_file(RUNS_ROOT / source / IQN_LEAGUE_SETTINGS_FILE)
        return network_differences(theirs, load_settings_file(config))
    except Exception:  # an unreadable file must not break the panel
        return []


def check_actor_critic_choices(settings: PanelSettings, method: str) -> None:
    """Refuse, in words, what a new CrossQ or REDQ league cannot do. Both learn in one learner
    for every car, keep QR-SAC's driver on plain layers, take a QR-SAC recipe (not TQC), and
    continue only a league of the same method; the trainer refuses the same
    (tools/train_forever.py). Everything that works on QR-SAC's driver (scouts, practice,
    start pedals, the league's learner settings) works with them."""

    name = METHOD_NAMES[method]
    if settings.new_run_backend != BACKEND_GPU_LEAGUE:
        kind = {
            BACKEND_LIVE: "a run in the live game",
            BACKEND_TICKGYM: "a single headless run",
            BACKEND_LEAGUE: "a league without a GPU learner",
        }.get(settings.new_run_backend, "this kind of run")
        raise ValueError(
            f"{name} learns only in a headless league with one GPU learner, not in {kind}; "
            f"choose '{BACKEND_LABELS[BACKEND_GPU_LEAGUE]}' on the Settings tab, or set Learning "
            "method to QR-SAC on the Advanced tab"
        )
    if settings.gym_network != PLAIN_NETWORK:
        raise ValueError(
            f"{name} builds its driver and critics of plain layers, so the "
            f"{settings.gym_network} network does not work with it; set the network back to "
            "plain layers on the Advanced tab, or set Learning method to QR-SAC"
        )
    recipe = settings.new_run_recipe
    if recipe and (CONFIGS_DIR / recipe).is_file() and recipe_method(recipe) == METHOD_TQC:
        raise ValueError(
            f"the recipe {recipe} is a TQC recipe, and {name}'s critics learn one value each, "
            "not quantiles to drop; choose a QR-SAC recipe (or Auto) on the Advanced tab"
        )
    if settings.kill_blocks_when_stalled is not None:
        raise ValueError(
            f"kill blocks when training stalls try a box in trial leagues that learn by "
            f"QR-SAC, so they do not work with {name}; set them Off on the Advanced tab, or set "
            "Learning method to QR-SAC"
        )
    source = settings.new_run_source
    if not settings.new_run_fresh and source and run_method(source) != method:
        raise ValueError(
            f"a {name} league starts from scratch or continues another {name} league, and "
            f"'{source}' learns by {METHOD_NAMES[run_method(source)]}; choose "
            f"'{FRESH_SOURCE_LABEL}' to start from on the Settings tab, or set Learning method "
            "to QR-SAC"
        )


def check_ppo_choices(settings: PanelSettings) -> None:
    """Refuse, in words, what a new PPO league cannot do. PPO learns in one learner for every
    car, only from the fresh rows of the driver the cars drive (no replay, nothing forced on
    the cars, no averaged or noise-changed driver), with the batch sizes of its own settings,
    on plain layers, and continues only another PPO league; the trainer refuses the same
    (tools/train_forever.py). The record board works: a PPO driver is QR-SAC's driver
    network."""

    if settings.new_run_backend != BACKEND_GPU_LEAGUE:
        kind = {
            BACKEND_LIVE: "a run in the live game",
            BACKEND_TICKGYM: "a single headless run",
            BACKEND_LEAGUE: "a league without a GPU learner",
        }.get(settings.new_run_backend, "this kind of run")
        raise ValueError(
            f"PPO learns only in a headless league with one GPU learner, not in {kind}; choose "
            f"'{BACKEND_LABELS[BACKEND_GPU_LEAGUE]}' on the Settings tab, or set Learning "
            "method to QR-SAC on the Advanced tab"
        )
    refused = [
        words
        for words, used in (
            ("detour scouts", settings.learner_scouts > 0),
            ("practice from saved moments", settings.learner_practice),
            ("forced random start pedals", settings.learner_start_tries > 0),
            (
                "noise scout cars (a noise race's rows come from a changed driver)",
                settings.learner_noise_scouts > 0,
            ),
            (
                "kill blocks when training stalls (its trial leagues learn by QR-SAC)",
                settings.kill_blocks_when_stalled is not None,
            ),
            (
                f"the {settings.gym_network} network (a PPO driver is plain layers)",
                settings.gym_network != PLAIN_NETWORK,
            ),
            (
                "critic warm-up updates (PPO has a value network, not critics)",
                bool(settings.learner_critic_warmup) and not settings.new_run_fresh,
            ),
            (
                "a set number of samples per update (PPO's is in its settings)",
                settings.learner_batch is not None,
            ),
            ("a set replay size (PPO keeps no replay)", settings.learner_replay_rows is not None),
            (
                "a running average of the driver (PPO learns only from the driver the cars drive)",
                settings.learner_average is not None,
            ),
        )
        if used
    ]
    if refused:
        raise ValueError(
            "PPO learns only from the fresh driving of its own driver, with its own settings "
            f"(configs/{PPO_SETTINGS_CONFIG}), so these do not work with it: "
            f"{', '.join(refused)}; set them back on the Advanced tab, or set Learning method "
            "to QR-SAC"
        )
    source = settings.new_run_source
    if not settings.new_run_fresh and source and run_method(source) != METHOD_PPO:
        raise ValueError(
            f"a PPO league starts from scratch or continues another PPO league, and "
            f"'{source}' learns by {METHOD_NAMES[run_method(source)]}; choose "
            f"'{FRESH_SOURCE_LABEL}' to start from on the Settings tab, or set Learning method "
            "to QR-SAC"
        )


def gym_arguments(settings: PanelSettings) -> list[str]:
    """A new headless run's Advanced choices about its driver and its simulator."""

    arguments = []
    if settings.gym_sight == SIGHT_ON:
        arguments += ["--gym-sight", LIDAR]
    elif settings.gym_sight == SIGHT_OFF:
        arguments.append("--gym-no-sight")
    if settings.gym_network != PLAIN_NETWORK:
        arguments += ["--gym-network", settings.gym_network]
    if settings.gym_steering != DEFAULT_STEERING:
        arguments += ["--gym-steering", settings.gym_steering]
    if settings.gym_seed != DEFAULT_GYM_SEED:
        arguments += ["--gym-seed", str(settings.gym_seed)]
    return arguments


def gpu_learner_arguments(settings: PanelSettings) -> list[str]:
    """A new GPU league's Advanced choices about its learner and its cars (the three
    learner switches excepted: they are part of the tested command)."""

    arguments = []
    if settings.learner_batch is not None:
        arguments += ["--learner-batch", str(settings.learner_batch)]
    if settings.learner_testers != DEFAULT_TESTERS:
        arguments += ["--learner-testers", str(settings.learner_testers)]
    if settings.learner_replay_rows is not None:
        arguments += ["--learner-replay-rows", str(settings.learner_replay_rows)]
    if settings.learner_average is not None:
        arguments += ["--learner-average", repr(float(settings.learner_average))]
    # The extra randomness is for a driver from scratch, the critics' warm-up for one that
    # goes on under another reward: each is passed only where it does something.
    if settings.new_run_fresh and not settings.learner_explore:
        arguments.append("--no-learner-explore")
    if not settings.new_run_fresh and settings.learner_critic_warmup:
        arguments += ["--learner-critic-warmup", str(settings.learner_critic_warmup)]
    if settings.learner_scouts:
        arguments += ["--learner-scouts", str(settings.learner_scouts)]
    if settings.learner_practice:
        # With scouts, they practise; with none, every car that does not test.
        arguments.append("--learner-practice")
    if settings.learner_start_tries > 0:
        arguments += ["--learner-start-tries", repr(float(settings.learner_start_tries))]
    if settings.learner_noise_scouts:
        arguments += [
            "--learner-noise-scouts", str(settings.learner_noise_scouts),
            "--learner-noise-sizes", sizes_text(parse_sizes(settings.learner_noise_sizes)),
        ]  # fmt: skip
    return arguments


def live_game_run(settings: PanelSettings, run_name: str) -> bool:
    """Whether ``run_name`` drives the live game, or, not made yet, would: a run with no
    headless gym recorded that is not a league or one of a league's cars (a run from before
    the gyms, which has no record, drove the game)."""

    if run_config(run_name, settings.new_run_config)[1] == "new":
        return settings.new_run_backend == BACKEND_LIVE
    return (
        run_backend(run_name) is None
        and league_size(run_name) == 0
        and not is_league_member(run_name)
    )


def champion_test_rule(settings: PanelSettings, run_name: str) -> tuple[int, int]:
    """(laps a side, winning margin in ms) that ``run_name`` is tested with: the Settings
    tab's, except that a run in the live game takes the old rule, 3 laps and 100 ms, while
    the tab holds the headless default of 8 laps and 10 ms (NEW_TEST_RULE). Each test lap
    there is driven in real time from the same start: 8 laps a side would make a test of 16
    such laps, cut the training laps an hour by about 39 % with a test every 10 laps, and
    tell little more than 3 from one start, and 10 ms is within the timing noise of real-time
    laps. Any other rule on the tab is the person's own and is used for every run."""

    chosen = (settings.laps_per_side, settings.promote_margin_ms)
    headless_default = (NEW_TEST_RULE["laps_per_side"], NEW_TEST_RULE["promote_margin_ms"])
    if chosen == headless_default and live_game_run(settings, run_name):
        return OLD_TEST_RULE["laps_per_side"], OLD_TEST_RULE["promote_margin_ms"]
    return chosen


def session_arguments(settings: PanelSettings, run_name: str) -> list[str]:
    """Choices that apply each time training starts rather than when a run is made: the
    champion test rule when the run takes another one than the Settings tab's
    (champion_test_rule), and a single run's learner threads (a league's cars use one thread
    each). The stop rule is in ``PanelSettings.limits``."""

    arguments: list[str] = []
    laps, margin = champion_test_rule(settings, run_name)
    if (laps, margin) != (settings.laps_per_side, settings.promote_margin_ms):
        # Both starters, this panel and PANEL_LINK, put the Settings tab's rule before these
        # options, and the trainer takes the last of an option that is given twice.
        arguments += ["--laps-per-side", str(laps), "--promote-margin-ms", str(margin)]
    if settings.torch_threads is None:
        return arguments
    if run_config(run_name, settings.new_run_config)[1] == "new":
        league = settings.new_run_backend in LEAGUE_BACKENDS
    else:
        league = league_size(run_name) > 0 or is_league_member(run_name)
    return arguments if league else [*arguments, "--torch-threads", str(settings.torch_threads)]


def kill_blocks_refusal(track: Track | None) -> str | None:
    """Why the block step cannot work on ``track``'s map, in words; ``None`` when it can."""

    if not is_explore(track):
        return None
    return (
        "kill blocks when training stalls need a reward line from a driven lap to place a "
        "box by, and a map added with no lap has none; set 'Kill blocks when training "
        "stalls' to Off on the Advanced tab to train on this map"
    )


def one_learner_league(settings: PanelSettings, run_name: str) -> bool:
    """Whether ``run_name`` is (or, not made yet, would be) a league with one learner for
    every car: the kind of run the experimental session settings are for."""

    if run_config(run_name, settings.new_run_config)[1] == "new":
        return settings.new_run_backend == BACKEND_GPU_LEAGUE
    try:
        spec = read_league_spec(RUNS_ROOT / run_name / RUN_FILE)
    except Exception:  # an unreadable record must not break the panel
        return False
    return spec is not None and spec.shared_learner is not None


def one_learner_arguments(settings: PanelSettings, run_name: str) -> list[str]:
    """The Advanced tab's experimental choices that apply each time a GPU league starts:
    the block step and the record board. Nothing for any other run, and nothing at all
    when both are off, so the command is then as it always was. Raises ValueError, in
    words, for a league the block step cannot work for."""

    if not one_learner_league(settings, run_name):
        return []
    arguments: list[str] = []
    if settings.kill_blocks_when_stalled is not None and run_method(run_name) == METHOD_PPO:
        # (A new PPO league is refused with the rest of its choices, check_ppo_choices.)
        raise ValueError(
            "kill blocks when training stalls try a box in trial leagues that learn by QR-SAC, "
            f"so they do not work with PPO league '{run_name}'; set them Off on the Advanced tab"
        )
    if settings.kill_blocks_when_stalled is not None:
        is_new = run_config(run_name, settings.new_run_config)[1] == "new"
        track = find_track(settings.track if is_new else run_track(run_name))
        refusal = kill_blocks_refusal(track)
        if refusal is not None:
            raise ValueError(refusal)
        arguments += ["--blocks-when-stalled", str(settings.kill_blocks_when_stalled)]
    if settings.record_board:
        arguments.append("--record-board")
    return arguments


def new_run_arguments(settings: PanelSettings, config_name: str) -> list[str]:
    """Trainer options only a brand-new run takes: its config, what it drives and its seed,
    and the Advanced tab's choices that apply to it and differ from their defaults. Raises
    ValueError, in words, for a run that cannot be made.

    Both starters, this panel and PANEL_LINK, call this just before they make a new run, so
    it also writes the champion test rule into the saved settings if they hold none yet
    (keep_test_rule): the run is then tested by the rule it was made with from then on."""

    arguments = new_run_options(settings, config_name)
    with contextlib.suppress(OSError):  # the run is still made; the rule is worked out again
        keep_test_rule(settings)
    return arguments


def player_pbs() -> dict[str, float]:
    """The player's personal best on each map from the game's PB replays (by map id); empty
    when they cannot be read. Only the replays' headers are read."""

    try:
        from tmrl_speedrun.replay_file import pb_times

        return pb_times()
    except Exception:  # the Maps page then shows the reward lines' laps, as before
        return {}


def pb_words(record: MapRecord) -> str:
    """A map's PB as the Maps page shows it: from the player's PB replay, or the lap its
    reward line was made from, said so (that lap need not be a PB)."""

    if record.pb_s is None:
        return "-"
    text = race_time(record.pb_s)
    return text if record.pb_source != "line" else f"{text} (line's lap)"


# The first words of IQN + SAC's own lines (tools/handover.py), which come on its stderr.
HANDOVER_LINE_MARKS = ("IQN + SAC", "[step ")
# The brute force's own lines (tools/brute_force.py) are its news, not errors, except these.
BRUTE_LINE_MARK = "Brute force"
BRUTE_ERROR_MARKS = ("Brute force not started", "Brute force ended")


def is_error_line(text: str) -> bool:
    """Whether a line on a session's stderr is shown as an error in the log."""

    if text.startswith(HANDOVER_LINE_MARKS):
        return False
    return not text.startswith(BRUTE_LINE_MARK) or text.startswith(BRUTE_ERROR_MARKS)


def handover_step_to_show(run_name: str) -> str | None:
    """The league to show while IQN + SAC runs a step before its last: ``<run>-sac`` in
    step 1, ``<run>-iqn`` in steps 2 and 3 (the copy has no league of its own); None once the
    last step has started, for a run that is no IQN + SAC run, or before the step's league
    has a folder."""

    try:
        from handover import COPY, FINAL, IQN, SAC, read_state, step_record

        state = read_state(run_name)
        if not state["steps"] or step_record(state, FINAL).get("started"):
            return None
        if not step_record(state, SAC)["done"]:
            league = f"{run_name}-sac"
        elif not step_record(state, IQN)["done"] or not step_record(state, COPY)["done"]:
            league = f"{run_name}-iqn"
        else:
            return None
    except Exception:  # a record that cannot be read must not break the panel
        return None
    return league if (RUNS_ROOT / league).is_dir() else None


def handover_in_progress(run_name: str) -> bool:
    """Whether ``run_name`` is an IQN + SAC run stopped before its last step (its steps'
    record, runs/handover/<run>/handover.json, says so)."""

    try:
        from handover import in_progress

        return in_progress(run_name)
    except Exception:  # a record that cannot be read must not break the panel
        return False


def handover_arguments() -> list[str]:
    """What tells the trainer to make a new league by IQN + SAC (tools/handover.py)."""

    return [
        "--handover",
        "--handover-sac-minutes", str(HANDOVER_SAC_MINUTES),
        "--handover-iqn-minutes", str(HANDOVER_IQN_MINUTES),
        "--handover-iqn-config", str(CONFIGS_DIR / IQN_SETTINGS_CONFIG),
        "--handover-iqn-cars", str(CONFIGS_DIR / IQN_CARS_CONFIG),
    ]  # fmt: skip


def new_run_options(settings: PanelSettings, config_name: str) -> list[str]:
    """What new_run_arguments hands the trainer, worked out without writing anything."""

    league = settings.new_run_backend in LEAGUE_BACKENDS
    gpu = settings.new_run_backend == BACKEND_GPU_LEAGUE
    headless = settings.new_run_backend in (BACKEND_TICKGYM, *LEAGUE_BACKENDS)
    check_advanced_choices(settings)
    recipe = settings.new_run_recipe  # the Advanced tab's; "" leaves the choice as it was
    # A league brings its own mix of configs for its members. A one-car headless run from
    # scratch does not take the live-game default (fresh_headless_config).
    single_config = recipe or fresh_headless_config(settings) or config_name
    arguments = [] if league else ["--config", str(CONFIGS_DIR / single_config)]
    if settings.track != DEFAULT_TRACK_ID:
        track = find_track(settings.track)
        if track is None:
            raise ValueError(f"map '{settings.track}' has no reward line yet; add the map first")
        if headless and not track.map_path.is_file():
            raise ValueError(f"the map file is missing: {track.map_path}")
        arguments += ["--track", track.id]
        if not headless:
            arguments += ["--backend", BACKEND_LIVE]
    elif headless:
        map_path = default_gym_map()
        if map_path is None:
            raise ValueError(f"could not find {TMRL_TRAIN_MAP_NAME} in Documents/Trackmania/Maps")
        arguments += ["--backend", BACKEND_TICKGYM, "--map", str(map_path)]
    if headless:
        arguments += gym_arguments(settings)
    # The Advanced tab's recipe for every car of a new league, in place of its usual mix.
    league_config = ["--league-config", str(CONFIGS_DIR / recipe)] if recipe else []
    if gpu:
        # One recipe for every car (the trainer's own unless another reward is chosen); such
        # a league is never rolled back.
        arguments += [
            "--league-members", str(settings.league_cars), "--shared-learner", "cuda",
        ]  # fmt: skip
        # The same learning with more updates a second (lean_learner.py), and the replay
        # kept on the graphics card next to the networks (card_replay.py): the same rows
        # drawn, about 30 % more updates in a 10-car league and about 4.5 GB less RAM. If
        # the card has no room the learner keeps the replay in RAM. The fast learner
        # (fast_learner.py) waits for the card 5 times an update instead of about 50: on
        # the card the same weights to the last bit, and about 7 % more updates in a
        # 10-car league on top. All three are on unless turned off on the Advanced tab.
        arguments += [
            flag
            for flag, wanted in (
                ("--learner-lean", settings.learner_lean),
                ("--learner-replay-on-card", settings.learner_replay_on_card),
                ("--learner-fast", settings.learner_fast),
            )
            if wanted
        ]
        ppo = settings.new_run_method == METHOD_PPO
        if ppo:
            # PPO keeps no replay, and the lean and fast updates are QR-SAC's: left out.
            switches = ("--learner-lean", "--learner-replay-on-card", "--learner-fast")
            arguments = [word for word in arguments if word not in switches]
        iqn = settings.new_run_method in IQN_METHODS
        if iqn:
            # IQN is not a recipe: it comes with its own settings and its cars' recipe, and
            # the Advanced tab's recipe and the reward on the Settings tab are not used.
            # Rainbow is an IQN league made from Rainbow's settings, with the same cars.
            arguments += [
                "--league-config", str(CONFIGS_DIR / IQN_CARS_CONFIG),
                "--learner-method", METHOD_IQN,
                "--iqn-config", str(CONFIGS_DIR / IQN_SETTINGS_CONFIGS[settings.new_run_method]),
            ]  # fmt: skip
        elif recipe:
            arguments += league_config
        elif settings.new_run_reward != REWARD_STANDARD:
            config = CONFIGS_DIR / GPU_LEAGUE_CONFIGS[settings.new_run_reward]
            arguments += ["--league-config", str(config)]
        method = settings.new_run_method
        if method in ACTOR_CRITIC_METHODS:
            # CrossQ or REDQ (experimental): the recipe above still sets the cars' reward,
            # inputs and rows; the method's own settings set how the critics learn.
            arguments += [
                "--learner-method", method,
                f"--{method}-config", str(CONFIGS_DIR / OWN_SETTINGS_CONFIGS[method]),
            ]  # fmt: skip
        if ppo:
            # PPO (experimental): the recipe above still sets the cars' reward and inputs and
            # the driver's size; PPO's own settings set how it learns.
            arguments += [
                "--learner-method", METHOD_PPO,
                "--ppo-config", str(CONFIGS_DIR / PPO_SETTINGS_CONFIG),
            ]  # fmt: skip
        arguments += gpu_learner_arguments(settings)
        if ppo:
            # PPO keeps its randomness by its own entropy bonus (algorithms/ppo.py).
            arguments = [word for word in arguments if word != "--no-learner-explore"]
        if method == METHOD_HANDOVER:
            # IQN + SAC: the trainer builds its steps from these (tools/handover.py); a new
            # league from scratch only (check_handover_choices).
            return [*arguments, "--fresh", *handover_arguments()]
        if settings.new_run_fresh:
            return [*arguments, "--fresh"]
        source = settings.new_run_source
        if not source:
            raise ValueError(
                "a GPU league needs an existing run's champion to start from, or "
                f"'{FRESH_SOURCE_LABEL}'"
            )
        if source not in champion_runs():
            raise ValueError(f"run '{source}' has no saved champion to start from")
        if iqn:
            # Another league of the same method, IQN or Rainbow (checked above).
            return [*arguments, "--source-run", source]
        if ppo:
            return [*arguments, "--source-run", source]  # another PPO league (checked above)
        if not is_big_recipe(run_config(source, "")[0]):
            raise ValueError(
                f"the GPU learner continues the larger driver only, and '{source}' is not one"
            )
        return [*arguments, "--source-run", source]
    # A league whose cars each learn: how far behind the champion a car takes it over.
    margin = settings.adopt_margin_ms
    if settings.new_run_fresh:
        # An untrained driver has no champion worth returning to.
        arguments += ["--fresh", "--no-rollback"]
        if league:
            arguments += [
                "--league-members", str(settings.league_cars),
                "--league-recipe", "calm",
                "--adopt-margin-ms", str(1000 if margin is None else margin),
            ]  # fmt: skip
            arguments += league_config
        return arguments
    if league:
        if not settings.new_run_source:
            raise ValueError(
                "a league needs an existing run's champion to start from, or "
                f"'{FRESH_SOURCE_LABEL}'"
            )
        arguments += ["--league-members", str(settings.league_cars)]
        if is_big_recipe(run_config(settings.new_run_source, "")[0]):
            arguments += [
                "--league-recipe", "calm-only", "--no-rollback",
                "--adopt-margin-ms", str(300 if margin is None else margin),
            ]  # fmt: skip
        elif margin is not None:
            arguments += ["--adopt-margin-ms", str(margin)]
        arguments += league_config
    if settings.new_run_source:
        if settings.new_run_source not in champion_runs():
            raise ValueError(f"run '{settings.new_run_source}' has no saved champion to start from")
        arguments += ["--source-run", settings.new_run_source]
    return arguments


def advanced_changes(settings: PanelSettings) -> list[str]:
    """Short words for the Advanced tab's choices that differ from their defaults and apply
    to the new run the panel would start (the stop rule is not about a new run)."""

    backend = settings.new_run_backend
    gpu = backend == BACKEND_GPU_LEAGUE
    if settings.new_run_method in IQN_METHODS:
        # IQN (and Rainbow) has no recipe here: what it learns with comes with it.
        said = [
            f"learning method {METHOD_LABELS[settings.new_run_method]}, with its settings "
            f"{IQN_SETTINGS_CONFIGS[settings.new_run_method]} and its cars' recipe "
            f"{IQN_CARS_CONFIG}"
        ]
    else:
        said = [f"recipe {settings.new_run_recipe}"] if settings.new_run_recipe else []
        method = settings.new_run_method
        if method in ACTOR_CRITIC_METHODS:
            said.insert(
                0,
                f"learning method {METHOD_LABELS[method]}, with its settings "
                f"{OWN_SETTINGS_CONFIGS[method]}",
            )
        elif method == METHOD_PPO:
            said.insert(
                0,
                f"learning method {METHOD_LABELS[METHOD_PPO]}, with its settings "
                f"{PPO_SETTINGS_CONFIG}",
            )
        elif method == METHOD_HANDOVER:
            said.insert(
                0,
                f"learning method {METHOD_LABELS[METHOD_HANDOVER]}: QR-SAC "
                f"{HANDOVER_SAC_MINUTES} min, IQN {HANDOVER_IQN_MINUTES} min (settings "
                f"{IQN_SETTINGS_CONFIG}), the copy, then this league",
            )
    if gpu and settings.new_run_method == METHOD_PPO:
        # The replay and speed switches and the extra randomness do not apply to PPO.
        settings = dataclasses.replace(
            settings,
            learner_replay_on_card=True,
            learner_fast=True,
            learner_lean=True,
            learner_explore=True,
        )
    if gpu:
        fresh = settings.new_run_fresh
        said += [
            words
            for words, wanted in (
                (f"{settings.learner_batch} samples per update", settings.learner_batch),
                (
                    f"{settings.learner_testers} testing cars",
                    settings.learner_testers != DEFAULT_TESTERS,
                ),
                (
                    f"a replay of {settings.learner_replay_rows or 0:,} rows",
                    settings.learner_replay_rows,
                ),
                ("the replay in RAM", not settings.learner_replay_on_card),
                ("the fast learner off", not settings.learner_fast),
                ("the lean learner off", not settings.learner_lean),
                (
                    f"a running average ({settings.learner_average})",
                    settings.learner_average is not None,
                ),
                ("no extra randomness at first", fresh and not settings.learner_explore),
                (
                    f"{settings.learner_critic_warmup} critic warm-up updates",
                    not fresh and settings.learner_critic_warmup,
                ),
                (
                    f"{settings.learner_scouts} detour scout"
                    + ("" if settings.learner_scouts == 1 else "s")
                    + (" that practise from saved moments" if settings.learner_practice else ""),
                    settings.learner_scouts,
                ),
                (
                    "practice from saved moments of the AI's own laps",
                    settings.learner_practice and not settings.learner_scouts,
                ),
                (
                    f"random start pedals on {settings.learner_start_tries:.0%} of laps",
                    settings.learner_start_tries > 0,
                ),
                (
                    f"{settings.learner_noise_scouts} noise scout"
                    + ("" if settings.learner_noise_scouts == 1 else "s")
                    + f" (sizes {settings.learner_noise_sizes})",
                    settings.learner_noise_scouts,
                ),
                (
                    f"a kill block tried after {settings.kill_blocks_when_stalled} minutes "
                    "without a faster champion",
                    settings.kill_blocks_when_stalled is not None,
                ),
                ("the record board", settings.record_board),
            )
            if wanted
        ]
    if backend == BACKEND_LEAGUE and settings.adopt_margin_ms is not None:
        said.append(f"take-over margin {settings.adopt_margin_ms} ms")
    if backend in APPLIES["single"][1] and settings.torch_threads is not None:
        said.append(f"{settings.torch_threads} CPU threads")
    if backend != BACKEND_LIVE:
        said += [
            words
            for words, wanted in (
                (f"lidar {settings.gym_sight}", settings.gym_sight != SIGHT_AUTO),
                (f"the {settings.gym_network} network", settings.gym_network != PLAIN_NETWORK),
                (
                    f"steering {settings.gym_steering}",
                    settings.gym_steering != DEFAULT_STEERING,
                ),
                (f"race seed {settings.gym_seed}", settings.gym_seed != DEFAULT_GYM_SEED),
            )
            if wanted
        ]
    return said


def describe_new_run(settings: PanelSettings) -> str:
    # On a map added with no lap the trainer picks the short look-ahead reward by itself.
    no_lap = settings.track != DEFAULT_TRACK_ID and is_explore(find_track(settings.track))
    drives = {
        BACKEND_TICKGYM: "a headless tickgym gym",
        BACKEND_LEAGUE: f"a headless league of {settings.league_cars} cars",
        BACKEND_GPU_LEAGUE: (
            f"a headless league of {settings.league_cars} cars with one GPU learner"
            + (
                ""  # the Advanced tab's recipe, or IQN (Rainbow) with its own, says it all
                if settings.new_run_recipe or settings.new_run_method in IQN_METHODS
                else " and the short look-ahead reward"
                if settings.new_run_reward == REWARD_SHORT
                else " and the short look-ahead reward (the no-lap recipe)"
                if no_lap
                else ""
            )
        ),
    }.get(settings.new_run_backend, "the live game")
    seed = (
        "an untrained driver"
        if settings.new_run_fresh
        else f"the champion of '{settings.new_run_source}'"
        if settings.new_run_source
        else "the source397b driver"
    )
    where = (
        ""
        if settings.track == DEFAULT_TRACK_ID
        else f" on {track_labels().get(settings.track, settings.track)}"
    )
    changes = advanced_changes(settings)
    advanced = f"; Advanced: {', '.join(changes)}" if changes else ""
    return f"driving {drives}{where}, starting from {seed}{advanced}"


# --------------------------------------------------------------------------------------
# Windows helpers
# --------------------------------------------------------------------------------------


def enable_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor aware: crisp on both
    except (AttributeError, OSError):
        with contextlib.suppress(AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()


def set_app_identity() -> None:
    """Give the panel its own taskbar button, so Windows shows its icon and not Python's."""

    if os.name == "nt":
        with contextlib.suppress(AttributeError, OSError):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)


def dress_window(window: tk.Tk | tk.Toplevel) -> None:
    """The panel's icon and, on Windows, a title bar in the panel's own dark colour."""

    if isinstance(window, tk.Tk) and ICON_FILE.is_file():
        with contextlib.suppress(tk.TclError):
            window.iconbitmap(default=str(ICON_FILE))
    if os.name != "nt":
        return
    with contextlib.suppress(AttributeError, OSError, tk.TclError):
        window.update_idletasks()
        user32 = ctypes.windll.user32
        user32.GetParent.restype = ctypes.wintypes.HWND
        user32.GetParent.argtypes = [ctypes.wintypes.HWND]
        handle = user32.GetParent(window.winfo_id())
        set_attribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
        set_attribute.argtypes = [
            ctypes.wintypes.HWND, ctypes.wintypes.DWORD, ctypes.c_void_p, ctypes.wintypes.DWORD
        ]  # fmt: skip
        dark = ctypes.c_int(1)
        set_attribute(handle, 20, ctypes.byref(dark), ctypes.sizeof(dark))  # dark title bar
        red, green, blue = (int(PAGE[index : index + 2], 16) for index in (1, 3, 5))
        colour = ctypes.c_int(red | green << 8 | blue << 16)
        # The title bar in the page's colour: Windows 11; older versions ignore it.
        set_attribute(handle, 35, ctypes.byref(colour), ctypes.sizeof(colour))


def choose_fonts(root: tk.Misc) -> None:
    """Use the better fonts this PC has for the large figures and for the log."""

    global NUMBER_FONT, MONO
    try:
        families = set(tkfont.families(root))
    except tk.TclError:
        return
    NUMBER_FONT = next(
        (name for name in ("Bahnschrift SemiBold", "Bahnschrift") if name in families), FONT_BOLD
    )
    MONO = next((name for name in ("Cascadia Mono", "Consolas") if name in families), "Courier New")


def monitor_work_areas() -> list[tuple[int, int, int, int]]:
    """Work areas (left, top, right, bottom) of every monitor, in physical pixels."""

    if os.name != "nt":
        return []
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    areas: list[tuple[int, int, int, int]] = []
    callback_type = ctypes.WINFUNCTYPE(
        ctypes.c_int,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def collect(monitor: Any, _hdc: Any, _rect: Any, _data: Any) -> int:
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if ctypes.windll.user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            work = info.rcWork
            areas.append((work.left, work.top, work.right, work.bottom))
        return 1

    ctypes.windll.user32.EnumDisplayMonitors(None, None, callback_type(collect), 0)
    return areas


class GlobalHotkeys(threading.Thread):
    """Register system-wide hotkeys on a private message loop (works while the game has focus)."""

    def __init__(
        self, bindings: dict[int, tuple[int, str]], on_hotkey: Callable[[int], None]
    ) -> None:
        super().__init__(name="global-hotkeys", daemon=True)
        self.bindings = bindings
        self.on_hotkey = on_hotkey
        self.failed: list[str] = []
        self.ready = threading.Event()
        self._thread_id: int | None = None

    def run(self) -> None:
        if os.name != "nt":
            self.ready.set()
            return
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        registered = []
        for hotkey_id, (key, name) in self.bindings.items():
            modifiers = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
            if user32.RegisterHotKey(None, hotkey_id, modifiers, key):
                registered.append(hotkey_id)
            else:
                self.failed.append(name)
        self.ready.set()
        message = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            if message.message == WM_HOTKEY:
                self.on_hotkey(int(message.wParam))
        for hotkey_id in registered:
            user32.UnregisterHotKey(None, hotkey_id)

    def stop(self) -> None:
        if os.name == "nt" and self._thread_id is not None:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            self.join(2.0)


def beep(kind: str) -> None:
    """Short system sound so a hotkey press is confirmed without looking away from the game."""

    if os.name != "nt":
        return
    import winsound

    with contextlib.suppress(RuntimeError):
        winsound.MessageBeep(winsound.MB_OK if kind == "start" else winsound.MB_ICONASTERISK)


def trainer_script(
    words: Sequence[str], folder: Callable[[], str], name: str = "train_forever.py"
) -> Path | None:
    """The train_forever.py (or other program ``name``) a process runs, as a full path: as
    its command line names it, from the folder it was started in (``folder``) when that is
    not a full path. ``None`` when that folder cannot be read."""

    named = next((word for word in words if word.endswith(name)), None)
    if named is None:
        return None
    path = Path(named)
    if path.is_absolute():
        return path
    try:
        return Path(folder()) / path
    except Exception:  # psutil's AccessDenied and others: the folder is not known
        return None


def is_this_trainer(script: Path | None, mine: Path = TRAINER_SCRIPT) -> bool:
    """Whether ``script`` is this folder's tools/train_forever.py (TRAINER_SCRIPT, or the
    program ``mine``), and not the one of another copy of the project on the same PC."""

    if script is None:
        return False
    try:
        return os.path.samefile(script, mine)
    except OSError:  # one of them is gone or cannot be read: compare the paths
        try:
            ours, theirs = mine.resolve(), script.resolve()
        except (OSError, RuntimeError):
            ours, theirs = mine.absolute(), script.absolute()
        return os.path.normcase(str(ours)) == os.path.normcase(str(theirs))


@dataclass(frozen=True)
class TrainerProcess:
    """A train_forever.py train or play session running on this PC, or a brute force."""

    pid: int
    kind: str  # "train", "play" or "brute" (tools/brute_force.py)
    run: str
    script: Path | None  # the program it runs; None when that cannot be told
    own: bool  # this folder's trainer (is_this_trainer)
    map_uid: str = ""  # a brute force's map

    def copy_words(self) -> str:
        """Where the other copy is, for a message."""

        if self.script is None:
            return "a folder this panel cannot read"
        return str(self.script.parent.parent)


def doing_words(kind: str | None) -> str:
    """What a session of ``kind`` is doing, for a message."""

    return {"train": "training", "brute": "brute forcing"}.get(kind or "", "playing the champion")


def _flag(words: Sequence[str], flag: str) -> str:
    if flag in words and words.index(flag) + 1 < len(words):
        return words[words.index(flag) + 1]
    return ""


def find_trainer_processes() -> list[TrainerProcess]:
    """Every train_forever.py train/play session and every brute force (tools/
    brute_force.py run) on this PC, from any launcher and any copy of the project; each
    says whether it is this folder's (``own``). The cars of a league are left out: the
    league's controller is the session."""

    try:
        import psutil
    except ImportError:
        return []
    found = []
    own = os.getpid()
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = str(process.info["name"] or "").lower()
            if process.info["pid"] == own or not name.startswith("python"):
                continue
            words = [str(word) for word in process.info["cmdline"] or []]
            if any(word.endswith("brute_force.py") for word in words) and "run" in words:
                script = trainer_script(words, process.cwd, "brute_force.py")
                found.append(
                    TrainerProcess(
                        int(process.info["pid"]), "brute", _flag(words, "--run-name") or "main",
                        script, is_this_trainer(script, BRUTE_SCRIPT), _flag(words, "--map-uid"),
                    )
                )  # fmt: skip
                continue
            if not any(word.endswith("train_forever.py") for word in words):
                continue
            if "--league" in words:
                continue  # a league's car; its controller is the session
            run = _flag(words, "--run-name") or "main"
            for kind in ("train", "play"):
                if kind in words:
                    script = trainer_script(words, process.cwd)
                    found.append(
                        TrainerProcess(
                            int(process.info["pid"]), kind, run, script, is_this_trainer(script)
                        )
                    )
                    break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def find_driver_processes() -> list[tuple[int, str, str]]:
    """(pid, kind, run name) of any train_forever.py train/play process, from any launcher
    and any copy of the project (PANEL_LINK's view; the panel itself tells this folder's
    sessions from other copies' with find_trainer_processes)."""

    return [(found.pid, found.kind, found.run) for found in find_trainer_processes()]


def is_link_helper(name: str, words: Sequence[str]) -> bool:
    """Whether a program is the website link: PANEL_LINK's tools/panel_link.py, from any
    copy of the trainer."""

    return str(name).lower().startswith("python") and any(
        str(word).replace("\\", "/").endswith(LINK_SCRIPT_TAIL) for word in words
    )


def find_link_helpers() -> list[int]:
    """The process ids of the website link on this PC: each tools/panel_link.py helper and
    the PANEL_LINK window that runs it (left alone, that window waits for a key once the
    helper ends). Empty when there is none, or without psutil."""

    try:
        import psutil
    except ImportError:
        return []
    found: set[int] = set()
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if not is_link_helper(process.info["name"] or "", process.info["cmdline"] or []):
                continue
            found.add(int(process.info["pid"]))
            parent = process.parent()
            if parent is not None and "panel_link" in " ".join(parent.cmdline()).lower():
                found.add(int(parent.pid))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return sorted(found)


def end_link_helpers(pids: Sequence[int]) -> None:
    """End the website link's programs (``find_link_helpers``, looked up just before)."""

    try:
        import psutil
    except ImportError:
        return
    for pid in pids:
        with contextlib.suppress(psutil.Error):
            psutil.Process(pid).kill()


def start_link_helper(root: Path = PROJECT_ROOT) -> str | None:
    """Open the website link's window: PANEL_LINK.cmd on Windows, panel_link.sh in a
    terminal on Linux (as the starter's "Link this PC to the website" does). What went
    wrong, in words, or ``None`` when the window opened."""

    if os.name == "nt":
        if not (root / "PANEL_LINK.cmd").is_file():
            return f"PANEL_LINK.cmd is not in {root}."
        cmd = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "cmd.exe"
        subprocess.Popen(
            [str(cmd), "/d", "/c", r".\PANEL_LINK.cmd"], cwd=root,
            creationflags=CREATE_NEW_CONSOLE,
        )  # fmt: skip
        return None
    if not (root / "panel_link.sh").is_file():
        return f"panel_link.sh is not in {root}."
    for name, option in (
        ("x-terminal-emulator", "-e"),
        ("gnome-terminal", "--"),
        ("konsole", "-e"),
        ("xfce4-terminal", "-x"),
        ("xterm", "-e"),
    ):
        terminal = shutil.which(name)
        if terminal:
            # Fixed words: the window stays until a key is pressed, so an error can be read.
            script = 'bash panel_link.sh; echo; read -r -n 1 -s -p "Press a key to close."'
            subprocess.Popen(
                [terminal, option, "bash", "-c", script], cwd=root, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
            )  # fmt: skip
            return None
    return "no terminal program was found. In a terminal in this folder, run: bash panel_link.sh"


def other_copy_words(process: TrainerProcess) -> str:
    """What the panel says about a session of another copy of the trainer."""

    doing = {"train": "training", "brute": "brute forcing a lap of"}.get(
        process.kind, "playing the champion of"
    )
    return (
        f"another copy of the trainer is {doing} run '{process.run}' on this PC (from "
        f"{process.copy_words()}). It is not this panel's: Stop here does not reach it, so "
        "stop it from that copy"
    )


def member_nonfinish_ms(run_root: Path, status: dict[str, Any]) -> int | None:
    """What a test lap that does not finish scores in a league, from its cars' own
    status.json (``nonfinish_score_ms``); None when no car says. The cars are the ones the
    league's status lists, else the folders named ``<league>-m<n>``."""

    return league_nonfinish_score_ms(run_root, status)


class LeagueRunMonitor(RunMonitor):
    """The panel's RunMonitor. A league's status.json does not say what a test lap that
    does not finish scores; its cars' status files do (990 s on G - Sanded Scree's ten
    laps). Read without it, every champion slower than the usual 120 s looked as if it
    never finished, and the panel said "no champion test yet" over a 7:23 champion
    (2026-12-04). The cars' score fills the gap before the tests are read."""

    def _poll_status(self) -> bool:
        changed = super()._poll_status()
        status = self.status
        if changed and isinstance(status, dict) and "nonfinish_score_ms" not in status:
            score = member_nonfinish_ms(self.run_root, status)
            if score is not None:
                status["nonfinish_score_ms"] = score
        return changed


def read_run_monitor(run_root: Path) -> RunMonitor:
    """A run's monitor with everything its files hold read, and the series the dashboard
    draws worked out: the slow part of opening a run, done off the window's thread
    (ControlPanel._load_monitor). Nothing here touches the window."""

    monitor = LeagueRunMonitor(run_root)
    monitor.poll()
    monitor.rolling_mean(20)  # also the finished laps and the critics' series
    return monitor


# How long a run that was started outside the panel stays on screen after it has ended: a
# queue of leagues pauses for some minutes between two leagues to time a champion.
OUTSIDE_GRACE_S = 600.0


def outside_run_to_show(external: list[tuple[int, str, str]], shown: str) -> str | None:
    """The training run to put on screen in place of ``shown``: one that was started
    outside the panel (a queue of leagues, a command) while the run on screen is not
    training. None when the run on screen is itself training, or nothing else is.

    An IQN + SAC run trains its first steps in leagues of their own and its own folder is
    empty until the last one, so it stands for the league of the step it is at."""

    training = list(dict.fromkeys(run for _pid, kind, run in external if kind == "train"))
    steps = {run: handover_step_to_show(run) for run in training}
    if shown in steps.values() or (shown in steps and steps[shown] is None):
        return None
    for run in [shown, *training] if shown in steps else training:
        league = steps[run] or run
        if valid_run_name(league) and (RUNS_ROOT / league / RUN_FILE).is_file():
            return league
    return None  # not created yet: the next look finds it


def whole_run_of(external: list[tuple[int, str, str]], shown: str) -> str | None:
    """The IQN + SAC run in training, started outside the panel, whose step's league is the
    one on screen (``shown``); None when there is none."""

    for run in dict.fromkeys(run for _pid, kind, run in external if kind == "train"):
        if run != shown and handover_step_to_show(run) == shown:
            return run
    return None


def iqn_settings_file(run_name: str, origin: str, settings: PanelSettings) -> Path | None:
    """The IQN settings a run learns with: an IQN (or Rainbow) league's own frozen copy, or
    for a new run with IQN or Rainbow chosen the file it would be made from; None for a run
    that learns by QR-SAC."""

    if origin == "new":
        method = settings.new_run_method
        if method in IQN_METHODS and settings.new_run_backend == BACKEND_GPU_LEAGUE:
            return CONFIGS_DIR / IQN_SETTINGS_CONFIGS[method]
        return None
    if run_method(run_name) in IQN_METHODS:
        return RUNS_ROOT / run_name / IQN_LEAGUE_SETTINGS_FILE
    return None


def iqn_learning_setup(config_name: str, settings_file: Path) -> list[tuple[str, str]]:
    """The same summary for an IQN league: IQN's settings, and the recipe its cars drive with
    (their inputs, reward and rows; its QR-SAC numbers are not used). Settings with
    prioritized replay or noisy nets on are shown as Rainbow's."""

    try:
        from tmrl_speedrun.algorithms.iqn import ActionSet, load_settings_file

        iqn = load_settings_file(settings_file)
    except Exception:  # informational only
        return [("Config", f"could not read the IQN settings {settings_file.name}")]
    actions = ActionSet(iqn.steering_levels, iqn.both_pedals).count
    epsilon = (iqn.epsilon_schedule[0][1], iqn.epsilon_schedule[-1][1])
    if iqn.mini_race_steps:
        looks = f"the next {iqn.mini_race_steps / 20:g} s (a mini race)"
    else:
        looks = f"gamma {iqn.gamma_schedule[-1][1]:g}"
    rainbow = iqn.prioritized_replay or iqn.noisy_nets
    heads = "two noisy heads" if iqn.noisy_nets else "two heads"
    network = " x ".join(str(width) for width in iqn.torso_sizes) + f" MLP, {heads}"
    exploration = f"random key presses {epsilon[0]:.0%} at first, at last {epsilon[1]:.0%}"
    if iqn.noisy_nets:
        if max(epsilon) == 0.0:
            exploration = f"noisy nets (sigma0 {iqn.noisy_sigma0:g}), no random key presses"
        else:
            exploration = f"noisy nets (sigma0 {iqn.noisy_sigma0:g}) and {exploration}"
    replay = f"newest {iqn.memory_capacity:,} rows"
    if iqn.prioritized_replay:
        replay += f" by priority (alpha {iqn.per_alpha:g})"
    return [
        ("Config", config_name.removesuffix(".toml") + " (the cars' inputs, reward and rows)"),
        ("Algorithm", METHOD_LABELS[METHOD_RAINBOW if rainbow else METHOD_IQN]),
        ("Network", network),
        ("Actions", f"{actions} key presses ({iqn.steering_levels} steerings)"),
        ("Looks ahead", looks),
        ("Returns", f"{iqn.n_steps}-step, {iqn.quantiles_learn} quantile samples"),
        (
            "Learning rate",
            f"{iqn.lr_schedule[0][1]:g}, falling to {iqn.lr_schedule[-1][1]:g}",
        ),
        ("Exploration", exploration),
        ("Replay", f"{replay}, batch {iqn.batch_size}"),
        ("Learning steps", f"each row about {iqn.samples_per_row:g} times"),
    ]


def actor_critic_settings_file(
    run_name: str, origin: str, settings: PanelSettings
) -> tuple[str, Path] | None:
    """(method, settings file) of a run that learns by CrossQ or REDQ: a league's own frozen
    copy, or for a new run with one of them chosen the file it would be made from; None for
    a run of another method."""

    if origin == "new":
        method = settings.new_run_method
        if method in ACTOR_CRITIC_METHODS and settings.new_run_backend == BACKEND_GPU_LEAGUE:
            return method, CONFIGS_DIR / OWN_SETTINGS_CONFIGS[method]
        return None
    method = run_method(run_name)
    if method in ACTOR_CRITIC_METHODS:
        return method, RUNS_ROOT / run_name / METHOD_SETTINGS_FILES[method]
    return None


def actor_critic_learning_setup(
    config_name: str, method: str, settings_file: Path
) -> list[tuple[str, str]]:
    """The summary for a CrossQ or REDQ league: the recipe's numbers it uses (the driver,
    gamma, rows) and its own settings (the critics and how they learn)."""

    from tmrl_speedrun.config import load_config

    name = METHOD_NAMES[method]
    try:
        from tmrl_speedrun.algorithms.league_methods import load_settings_file

        own = load_settings_file(method, settings_file)
        algorithm = load_config(CONFIGS_DIR / config_name).algorithm
    except Exception:  # informational only
        return [("Config", f"could not read the {name} settings {settings_file.name}")]
    critics = " x ".join(str(width) for width in own.critic_hidden)
    if method == METHOD_CROSSQ:
        targets = "none: the critics judge each state and the next in one pass"
        critics += " MLPs, batch renormalised"
    else:
        targets = f"the smaller of {own.target_subset} of {own.critic_count} target critics"
        critics += " MLPs"
    return [
        ("Config", config_name.removeprefix("tmrl-train-qrsac-").removesuffix(".toml")),
        ("Algorithm", METHOD_LABELS[method]),
        ("Network", " x ".join(str(width) for width in algorithm.hidden_sizes) + " MLP driver"),
        ("Critics", f"{own.critic_count} of {critics}"),
        ("Discount (gamma)", f"{algorithm.gamma}"),
        ("Returns", f"{algorithm.n_step}-step, one value per critic"),
        ("Learning rates", f"actor {own.actor_lr:g}, critic {own.critic_lr:g}"),
        ("Targets", targets),
        ("Replay", f"batch {own.batch_size} (unless the league sets its own)"),
        (
            "Learning steps",
            f"driver every {own.actor_every} updates, at most {own.updates_per_row:g} per row",
        ),
    ]


def ppo_settings_file(run_name: str, origin: str, settings: PanelSettings) -> Path | None:
    """The PPO settings a run learns with: a PPO league's own frozen copy, or for a new run
    with PPO chosen the file it would be made from; None for a run of another method."""

    if origin == "new":
        wanted = (
            settings.new_run_method == METHOD_PPO and settings.new_run_backend == BACKEND_GPU_LEAGUE
        )
        return CONFIGS_DIR / PPO_SETTINGS_CONFIG if wanted else None
    if run_method(run_name) == METHOD_PPO:
        return RUNS_ROOT / run_name / PPO_LEAGUE_SETTINGS_FILE
    return None


def ppo_learning_setup(config_name: str, settings_file: Path) -> list[tuple[str, str]]:
    """The same summary for a PPO league: PPO's settings, and the recipe whose driver it
    teaches (its inputs, reward and network size; its QR-SAC numbers are not used)."""

    try:
        from tmrl_speedrun.algorithms.ppo import load_settings_file
        from tmrl_speedrun.config import load_config

        ppo = load_settings_file(settings_file)
        hidden = load_config(CONFIGS_DIR / config_name).algorithm.hidden_sizes
    except Exception:  # informational only
        return [("Config", f"could not read the PPO settings {settings_file.name}")]
    entropy = f"pedals {ppo.entropy_pedals:g}, steering {ppo.entropy_steering:g}"
    return [
        ("Config", config_name.removesuffix(".toml") + " (the cars' inputs, reward, driver)"),
        ("Algorithm", METHOD_LABELS[METHOD_PPO]),
        (
            "Network",
            " x ".join(str(width) for width in hidden)
            + " driver, "
            + " x ".join(str(width) for width in ppo.value_sizes)
            + " value",
        ),
        ("Discount (gamma)", f"{ppo.gamma:g}, GAE lambda {ppo.gae_lambda:g}"),
        ("Batch", f"{ppo.rollout_rows:,} fresh rows, then dropped"),
        ("Passes", f"{ppo.epochs} over each batch, {ppo.minibatch_rows} rows a step"),
        ("Clip", f"{ppo.clip:g}"),
        ("Learning rates", f"driver {ppo.policy_lr:g}, value {ppo.value_lr:g}"),
        ("Entropy bonus", entropy),
        ("Old rows", f"up to {ppo.max_version_lag} driver version(s) behind, else dropped"),
    ]


def learning_setup(
    config_name: str,
    iqn_settings: Path | None = None,
    actor_critic: tuple[str, Path] | None = None,
    ppo_settings: Path | None = None,
) -> list[tuple[str, str]]:
    """Read-only summary of the learning settings fixed by one run's config (with
    ``iqn_settings``: an IQN league's, see ``iqn_learning_setup``; with ``actor_critic``: a
    CrossQ or REDQ league's, see ``actor_critic_learning_setup``; with ``ppo_settings``: a PPO
    league's, see ``ppo_learning_setup``)."""

    if ppo_settings is not None:
        return ppo_learning_setup(config_name, ppo_settings)
    if iqn_settings is not None:
        return iqn_learning_setup(config_name, iqn_settings)
    if actor_critic is not None:
        return actor_critic_learning_setup(config_name, *actor_critic)
    try:
        from tmrl_speedrun.config import load_config

        config = load_config(CONFIGS_DIR / config_name)
    except Exception:  # informational only
        return [("Config", f"could not read {config_name}")]
    algorithm = config.algorithm
    guard = config.policy_guard
    return [
        ("Config", config_name.removeprefix("tmrl-train-qrsac-").removesuffix(".toml")),
        ("Algorithm", "QR-SAC (distributional soft actor-critic)"),
        ("Network", " x ".join(str(width) for width in algorithm.hidden_sizes) + " MLP"),
        ("Discount (gamma)", f"{algorithm.gamma}"),
        ("Returns", f"{algorithm.n_step}-step, {algorithm.num_quantiles} quantiles"),
        ("Learning rates", f"actor {algorithm.actor_lr:g}, critic {algorithm.critic_lr:g}"),
        ("Exploration", "fixed temperature" if config.temperature_control else "auto"),
        ("Tether to champion", "off" if guard is None else f"KL x {guard.kl_coefficient:g}"),
        ("Replay", f"{config.replay.capacity:,} rows, batch {config.replay.batch_size}"),
        ("Learning steps", learning_cadence(algorithm.updates_per_env_step)),
    ]


def learning_cadence(updates_per_decision: float) -> str:
    if updates_per_decision >= 1:
        return (
            "every decision"
            if updates_per_decision == 1
            else (f"{updates_per_decision:g} per decision")
        )
    return f"every {1 / updates_per_decision:g} decisions"


# --------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------


def rounded_rect(
    canvas: tk.Canvas, x0: float, y0: float, x1: float, y1: float, radius: float, **kwargs: Any
) -> int:
    points = [
        x0 + radius, y0, x1 - radius, y0, x1, y0, x1, y0 + radius,
        x1, y1 - radius, x1, y1, x1 - radius, y1, x0 + radius, y1,
        x0, y1, x0, y1 - radius, x0, y0 + radius, x0, y0,
    ]  # fmt: skip
    return int(canvas.create_polygon(points, smooth=True, **kwargs))


def mix(color: str, other: str, amount: float) -> str:
    """``color`` moved ``amount`` (0 to 1) of the way to ``other``; both ``#rrggbb``."""

    first = [int(color[index : index + 2], 16) for index in (1, 3, 5)]
    second = [int(other[index : index + 2], 16) for index in (1, 3, 5)]
    return "#" + "".join(
        f"{round(a + (b - a) * amount):02x}" for a, b in zip(first, second, strict=True)
    )


# Smooth shapes. Tk draws curves with jagged edges, so rounded things are drawn with Pillow
# several times larger and scaled down. Every helper returns None without Pillow; the caller
# then keeps Tk's own plainer drawing. A widget must keep the picture it shows (Tk forgets
# a picture nothing refers to), so the store here can be emptied at any time.
_SMOOTH = 3
_PICTURES: dict[tuple[Any, ...], Any] = {}
_PICTURES_KEPT = 400


def _kept(key: tuple[Any, ...], make: Callable[[], Any]) -> Any:
    picture = _PICTURES.get(key)
    if picture is None:
        if len(_PICTURES) >= _PICTURES_KEPT:
            _PICTURES.clear()
        picture = _PICTURES[key] = make()
    return picture


def _rounded_picture(
    width: int, height: int, radius: int, fill: str, outside: str,
    border: str | None = None, fill_to: str | None = None,
) -> Any:  # fmt: skip
    """A rounded rectangle on ``outside``; ``fill_to`` runs the fill from left to right."""

    s = _SMOOTH
    size = (width * s, height * s)
    picture = Image.new("RGB", size, outside)
    shape = Image.new("L", size, 0)
    ImageDraw.Draw(shape).rounded_rectangle(
        (0, 0, size[0] - 1, size[1] - 1), radius=radius * s, fill=255
    )
    if border:
        picture.paste(Image.new("RGB", size, border), mask=shape)
        shape = Image.new("L", size, 0)
        ImageDraw.Draw(shape).rounded_rectangle(
            (s, s, size[0] - 1 - s, size[1] - 1 - s), radius=max(0, radius * s - s), fill=255
        )
    face = Image.new("RGB", size, fill)
    if fill_to:
        run = Image.linear_gradient("L").rotate(90, expand=True).resize(size)  # dark left
        face = Image.composite(Image.new("RGB", size, fill_to), face, run)
    picture.paste(face, mask=shape)
    return picture.resize((width, height), Image.LANCZOS)


def rounded_image(
    width: int, height: int, radius: int, fill: str, outside: str,
    border: str | None = None, fill_to: str | None = None,
) -> Any | None:  # fmt: skip
    if Image is None or width < 2 or height < 2:
        return None
    radius = min(radius, width // 2, height // 2)
    key = ("rounded", width, height, radius, fill, outside, border, fill_to)
    return _kept(
        key,
        lambda: ImageTk.PhotoImage(
            _rounded_picture(width, height, radius, fill, outside, border, fill_to)
        ),
    )


def round_corners(
    widget: tk.Misc, *, radius: int = CARD_RADIUS, fill: str = SURFACE, outside: str = PAGE,
    border: str | None = GRID,
) -> None:  # fmt: skip
    """Round the corners of a bordered card by laying a small curved piece over each."""

    if Image is None:
        return

    def make() -> tuple[Any, ...]:
        size = radius * 2 + 4
        picture = _rounded_picture(size, size, radius, fill, outside, border)
        far = size - radius
        boxes = (
            (0, 0, radius, radius), (far, 0, size, radius),
            (0, far, radius, size), (far, far, size, size),
        )  # fmt: skip
        return tuple(ImageTk.PhotoImage(picture.crop(box)) for box in boxes)

    pieces = _kept(("corners", radius, fill, outside, border), make)
    places = ((0.0, 0.0, "nw"), (1.0, 0.0, "ne"), (0.0, 1.0, "sw"), (1.0, 1.0, "se"))
    for (relx, rely, anchor), picture in zip(places, pieces, strict=True):
        piece = tk.Label(widget, image=picture, bd=0, highlightthickness=0, bg=outside)
        piece.image = picture  # type: ignore[attr-defined]
        piece.place(relx=relx, rely=rely, anchor=anchor, bordermode="outside")


def toggle_images(kind: str, background: str) -> tuple[Any, Any] | None:
    """The off and on pictures of a check box (``check``) or a radio button (``radio``)."""

    if Image is None:
        return None

    def make() -> tuple[Any, Any]:
        s, box, gap = _SMOOTH + 1, 18, 8
        pictures = []
        for on in (False, True):
            picture = Image.new("RGB", ((box + gap) * s, box * s), background)
            pen = ImageDraw.Draw(picture)
            edge = (s, s, box * s - s - 1, box * s - s - 1)
            inner = (edge[0] + s, edge[1] + s, edge[2] - s, edge[3] - s)
            face, rim = (BLUE, BLUE) if on else (RAISED, AXIS)
            if kind == "radio":
                pen.ellipse(edge, fill=rim)
                pen.ellipse(inner, fill=PAGE if on else face)
                if on:
                    pen.ellipse((5 * s, 5 * s, 13 * s - 1, 13 * s - 1), fill=BLUE)
            else:
                pen.rounded_rectangle(edge, radius=5 * s, fill=rim)
                pen.rounded_rectangle(inner, radius=4 * s, fill=face)
                if on:
                    pen.line(
                        [(5 * s, 9.2 * s), (8 * s, 12.2 * s), (13.2 * s, 6 * s)],
                        fill=PAGE, width=2 * s, joint="curve",
                    )  # fmt: skip
            small = picture.resize((box + gap, box), Image.LANCZOS)
            pictures.append(ImageTk.PhotoImage(small))
        return pictures[0], pictures[1]

    return _kept(("toggle", kind, background), make)


def chevron_image(background: str, color: str = MUTED) -> Any | None:
    """The small down arrow at the right of a menu."""

    if Image is None:
        return None

    def make() -> Any:
        s, width, height = _SMOOTH + 1, 22, 10
        picture = Image.new("RGB", (width * s, height * s), background)
        ImageDraw.Draw(picture).line(
            [(9 * s, 3 * s), (13 * s, 7 * s), (17 * s, 3 * s)], fill=color, width=2 * s,
            joint="curve",
        )  # fmt: skip
        return ImageTk.PhotoImage(picture.resize((width, height), Image.LANCZOS))

    return _kept(("chevron", background, color), make)


def dot_image(color: str, background: str, size: int = 22) -> Any | None:
    """A status light: a dot with a soft ring of its own colour around it."""

    if Image is None:
        return None

    def make() -> Any:
        s = _SMOOTH + 1
        full = size * s
        picture = Image.new("RGB", (full, full), background)
        pen = ImageDraw.Draw(picture)
        pen.ellipse((s, s, full - s - 1, full - s - 1), fill=mix(color, background, 0.78))
        inset = full * 0.27
        pen.ellipse((inset, inset, full - inset - 1, full - inset - 1), fill=color)
        return ImageTk.PhotoImage(picture.resize((size, size), Image.LANCZOS))

    return _kept(("dot", color, background, size), make)


class ProgressBar(tk.Canvas):
    """A rounded progress track; the filled part runs from its colour to a lighter one."""

    def __init__(self, master: tk.Misc, *, height: int = 10, color: str = BLUE) -> None:
        super().__init__(master, height=height + 4, bg=SURFACE, highlightthickness=0, bd=0)
        self.thickness = height
        self.color = color
        self.fraction: float | None = None
        self._drawn: tuple[Any, ...] | None = None
        self._picture: Any = None
        self.bind("<Configure>", lambda _event: self._draw())

    def set(self, fraction: float | None, color: str | None = None) -> None:
        self.fraction = None if fraction is None else max(0.0, min(1.0, fraction))
        if color is not None:
            self.color = color
        self._draw()

    def _draw(self) -> None:
        width = self.winfo_width()
        if width < 20:
            return
        length = width - 2
        filled = 0
        if self.fraction is not None and self.fraction > 0:
            filled = max(self.thickness, round(length * self.fraction))
        state = (width, filled, self.color)
        if state == self._drawn:
            return
        self._drawn = state
        self.delete("all")
        if Image is None:
            half = self.thickness / 2
            y = half + 2
            self.create_line(
                half + 1, y, width - half - 1, y, fill=RAISED, width=self.thickness,
                capstyle="round",
            )  # fmt: skip
            if filled:
                self.create_line(
                    half + 1, y, max(half + 1.5, 1 + filled - half), y, fill=self.color,
                    width=self.thickness, capstyle="round",
                )  # fmt: skip
            return
        s = _SMOOTH
        size = (length * s, self.thickness * s)
        round_end = self.thickness * s // 2
        picture = Image.new("RGB", size, SURFACE)
        ImageDraw.Draw(picture).rounded_rectangle(
            (0, 0, size[0] - 1, size[1] - 1), radius=round_end, fill=RAISED
        )
        if filled:
            shape = Image.new("L", size, 0)
            ImageDraw.Draw(shape).rounded_rectangle(
                (0, 0, filled * s - 1, size[1] - 1), radius=round_end, fill=255
            )
            run = Image.linear_gradient("L").rotate(90, expand=True).resize(size)  # dark left
            face = Image.composite(
                Image.new("RGB", size, mix(self.color, INK, 0.38)),
                Image.new("RGB", size, self.color),
                run,
            )
            picture.paste(face, mask=shape)
        self._picture = ImageTk.PhotoImage(picture.resize((length, self.thickness), Image.LANCZOS))
        self.create_image(1, 2, anchor="nw", image=self._picture)


def logo_widget(master: tk.Misc) -> tk.Widget:
    """The icon's picture for the top bar; the plain drawn tile when its file is missing."""

    try:
        picture = tk.PhotoImage(file=str(LOGO_FILE))
    except tk.TclError:
        canvas = tk.Canvas(master, width=42, height=42, bg=PAGE, highlightthickness=0)
        draw_logo(canvas, 42)
        return canvas
    label = tk.Label(master, image=picture, bg=PAGE, bd=0)
    label.image = picture  # type: ignore[attr-defined]
    return label


def draw_logo(canvas: tk.Canvas, size: int) -> None:
    """A rounded accent tile with a speed chevron and a finish-line stripe."""

    rounded_rect(canvas, 1, 1, size - 1, size - 1, size * 0.28, fill=BLUE, outline="")
    s = size / 40
    for offset in (0, 9):
        canvas.create_polygon(
            (9 + offset) * s, 11 * s, (17 + offset) * s, 20 * s, (9 + offset) * s, 29 * s,
            (13 + offset) * s, 29 * s, (21 + offset) * s, 20 * s, (13 + offset) * s, 11 * s,
            fill=INK, outline="",
        )  # fmt: skip
    for row in range(3):
        for column in range(2):
            if (row + column) % 2 == 0:
                x = 30 * s + column * 3 * s
                y = 13 * s + row * 5 * s
                canvas.create_rectangle(x, y, x + 3 * s, y + 5 * s, fill=INK, outline="")


# --------------------------------------------------------------------------------------
# Chart widget
# --------------------------------------------------------------------------------------


@dataclass
class Series:
    name: str
    color: str
    points: Sequence[tuple[float, float]]
    # "line", "dots", "line+dots"; "step" (a value that holds until it changes, like the
    # champion's time); "spread" (a great many points, drawn as the band most of them fall
    # in with a line through the middle).
    kind: str = "line"
    width: int = 2
    radius: float = 3.0
    label_last: bool = False
    last_text: str | None = None  # what the label at the end says (default: the value)


@dataclass
class RefLine:
    y: float
    color: str
    label: str


def _thin(points: Sequence[tuple[float, float]], limit: int) -> list[tuple[float, float]]:
    if len(points) <= limit:
        return list(points)
    step = len(points) / limit
    thinned = [points[int(index * step)] for index in range(limit)]
    thinned[-1] = points[-1]
    return thinned


def keep_panel_log_line(line: str, path: Path | None = None) -> None:
    """Append a line of the panel's log to its file; a file grown too long loses its older
    half first. Never raises: the log is a help, not something the panel depends on."""

    path = PANEL_LOG_FILE if path is None else path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > PANEL_LOG_MAX_BYTES:
            kept = path.read_bytes()[-PANEL_LOG_MAX_BYTES // 2 :]
            path.write_bytes(kept[kept.find(b"\n") + 1 :])
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def brute_status(root: Path | None = None) -> dict[str, Any]:
    """The status of the brute force that wrote last (tools/brute_force.py's status.json
    in runs/brute/<map uid>/), or {} when there is none."""

    root = BRUTE_ROOT if root is None else root
    found: list[tuple[float, dict[str, Any]]] = []
    try:
        files = list(root.glob("*/status.json"))
    except OSError:
        return {}
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            changed = path.stat().st_mtime
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            found.append((changed, data))
    return max(found, key=lambda pair: pair[0])[1] if found else {}


def brute_status_words(status: dict[str, Any] | None = None) -> str:
    """What the status pill says while a brute force runs: its best so far."""

    status = brute_status() if status is None else status
    best, start = status.get("best_ms"), status.get("start_ms")
    if not status.get("running") or not isinstance(best, int) or not isinstance(start, int):
        return "starting"
    gained = (start - best) / 1000
    if gained <= 0:
        # TICK's own brute force times laps to fractions of a millisecond.
        start_exact, best_exact = status.get("start_score_ms"), status.get("best_score_ms")
        if (
            isinstance(start_exact, int | float)
            and isinstance(best_exact, int | float)
            and start_exact - best_exact >= 0.005
        ):
            return f"{race_time(best / 1000)}, {start_exact - best_exact:.2f} ms found"
        return f"{race_time(best / 1000)}, no gain yet"
    return f"{race_time(best / 1000)}, {gained:.3f} s found"


def auto_status_words(status: dict[str, Any]) -> str:
    """What the status pill says while Auto TAS runs: its step, and the best so far."""

    number, steps = status.get("auto_step_number"), status.get("auto_steps")
    step = f"step {number}/{steps}" if isinstance(number, int) and isinstance(steps, int) else ""
    words = brute_status_words(status)
    return f"{step}, {words}" if step else words


@dataclass(frozen=True, slots=True)
class BoardTiming:
    """A league champion's time as its board keeps it, when it was timed on fresh starts
    (starts no test chose it on): the honest time, which the hero tile shows."""

    seconds: float
    laps: int | None
    spread_s: float | None

    def words(self) -> str:
        laps = f"{self.laps} fresh starts" if self.laps else "fresh starts"
        spread = f" ± {self.spread_s:.2f} s" if self.spread_s is not None else ""
        return f"timed on {laps}{spread}"


_board_cache: dict[Path, tuple[float, BoardTiming | None]] = {}


def board_timing(run_root: Path) -> BoardTiming | None:
    """The league board's champion time when it was timed on fresh starts and finishes
    every lap; ``None`` otherwise (no league, an older board, or a champion that does not
    finish). Read again only when the file changes."""

    path = run_root / LEAGUE_BEST_FILE
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    cached = _board_cache.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    timing: BoardTiming | None = None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    if (
        isinstance(record, dict)
        and record.get("timed_on_fresh_starts")
        and record.get("finished_all", True)
        and isinstance(record.get("time_ms"), (int, float))
    ):
        laps = record.get("timing_laps")
        spread = record.get("timing_spread_ms")
        timing = BoardTiming(
            seconds=float(record["time_ms"]) / 1000,
            laps=int(laps) if isinstance(laps, int) and not isinstance(laps, bool) else None,
            spread_s=float(spread) / 1000 if isinstance(spread, (int, float)) else None,
        )
    _board_cache[path] = (stamp, timing)
    return timing


def no_champion_note(finishes: tuple[int, int] | None) -> str:
    """What to say in place of a champion's time: a champion is timed only once a driver
    finishes every lap of a test. ``finishes`` is (laps finished, laps driven) in the
    newest test, or ``None`` before any test."""

    if finishes is None or finishes[1] <= 0:
        return "no champion test yet"
    finished, laps = finishes
    if finished >= laps:
        return "no champion test yet"
    return f"no time yet: the best driver finishes {finished} of {laps} test laps"


# One band column of a "spread" series is this many pixels wide and is worked out from
# this many of its points at most.
SPREAD_COLUMN_PX = 4
SPREAD_SAMPLES = 24
# More event labels than this above a chart only overprint each other.
MAX_EVENT_GLYPHS = 12
Mark = tuple[float, float, float, float]  # x, low, middle, high in the data's own units


def spread_columns(
    points: Sequence[tuple[float, float]], x0: float, x1: float, columns: int
) -> list[Mark]:
    """A long series summed up for drawing: per stretch of the x-axis that has points, the
    10th percentile, the middle and the 90th percentile of (a sample of) its values."""

    columns = max(1, columns)
    span = (x1 - x0) or 1.0
    groups: dict[int, list[tuple[float, float]]] = {}
    for x, y in _thin(points, columns * SPREAD_SAMPLES):
        index = min(columns - 1, max(0, int((x - x0) / span * columns)))
        groups.setdefault(index, []).append((x, y))
    marks: list[Mark] = []
    for index in sorted(groups):
        ys = sorted(y for _x, y in groups[index])
        last = len(ys) - 1
        marks.append(
            (
                x0 + (index + 0.5) / columns * span,
                ys[round(0.1 * last)],
                ys[last // 2] if last % 2 == 0 else (ys[last // 2] + ys[last // 2 + 1]) / 2,
                ys[round(0.9 * last)],
            )
        )
    return marks


def focus_range(groups: Sequence[Sequence[Mark]], keep: float = 0.9) -> tuple[float, float]:
    """The y-range worth showing: down to the lowest value, up to where all but the highest
    few marks fit, and always wide enough for what every series ends on.

    A run's first laps are several times slower than the rest; scaled to fit them, months
    of progress are one flat line. What is cut off is drawn along the top edge.
    """

    lows = [low for marks in groups for _x, low, _middle, _high in marks]
    if not lows:
        return 0.0, 1.0
    low = min(lows)
    # By the middle values: a band's occasional spike should not set the scale either.
    middles = sorted(middle for marks in groups for _x, _low, middle, _high in marks)
    high = middles[min(len(middles) - 1, int(keep * len(middles)))]
    high = max([high, *(marks[-1][3] for marks in groups if marks)])
    high += 0.25 * (high - low)  # headroom, so most of a band's upper edge still shows
    highest = max(high for marks in groups for _x, _low, _middle, high in marks)
    if highest - low <= 1.25 * (high - low):
        high = highest  # cutting off so little is not worth an edge
    return low, high


CHART_PAUSE_MIN_S = 1.0
CHART_PAUSE_MAX_S = 10.0


def chart_pause_s(draw_cost_s: float) -> float:
    """How long the charts wait before drawing again, given how long the last drawing took:
    25 times as long, so drawing takes at most a twenty-fifth of the window's time."""

    return min(CHART_PAUSE_MAX_S, max(CHART_PAUSE_MIN_S, 25.0 * draw_cost_s))


def drawn_points_limit(kind: str, plot_width: float) -> int:
    """How many points of a series are worth drawing on a plot this many pixels wide.

    More than about one per pixel land on top of each other, and every one is a canvas
    item that has to be made again at each refresh.
    """

    room = max(200, int(plot_width))
    return room // 2 if "dots" in kind else room


class SeriesBounds:
    """The lowest and highest x and y of a series, without reading a long one again.

    A run's series are lists that only grow, so the part already seen keeps its bounds and
    only the new points are read. Any other list is read in full.
    """

    def __init__(self) -> None:
        self._points: Sequence[tuple[float, float]] | None = None
        self._count = 0
        self.bounds: tuple[float, float, float, float] | None = None

    def update(
        self, points: Sequence[tuple[float, float]]
    ) -> tuple[float, float, float, float] | None:
        if points is not self._points or len(points) < self._count:
            self._points, self._count, self.bounds = points, 0, None
        new = points[self._count :]
        if new:
            xs = [x for x, _ in new]
            ys = [y for _, y in new]
            low_x, high_x, low_y, high_y = min(xs), max(xs), min(ys), max(ys)
            if self.bounds is not None:
                low_x, high_x = min(low_x, self.bounds[0]), max(high_x, self.bounds[1])
                low_y, high_y = min(low_y, self.bounds[2]), max(high_y, self.bounds[3])
            self.bounds = (low_x, high_x, low_y, high_y)
            self._count = len(points)
        return self.bounds


class Chart(tk.Canvas):
    """A dark line/dot chart with gridlines, legend, reference lines and a hover tooltip."""

    PAD_LEFT = 60
    PAD_RIGHT = 24
    PAD_TOP = 48
    PAD_BOTTOM = 30

    def __init__(
        self,
        master: tk.Misc,
        *,
        title: str,
        subtitle: str,
        y_format: Callable[[float], str],
        x_label: Callable[[float], str],
        empty_text: str = "Waiting for data ...",
        focus: bool = False,
    ) -> None:
        # A small requested size lets the grid share space; charts grow to fill the window.
        super().__init__(
            master, bg=SURFACE, highlightthickness=1, highlightbackground=GRID, bd=0,
            width=300, height=140,
        )  # fmt: skip
        round_corners(self)
        self.title = title
        self.subtitle = subtitle
        self.y_format = y_format
        self.x_label = x_label
        self.empty_text = empty_text
        # Zoom the y-axis in on where the data now is (``focus_range``) instead of fitting
        # everything: for times that start several times slower than they end up.
        self.focus = focus
        self.series: list[Series] = []
        self.annotations: list[tuple[float, str]] = []
        self.references: list[RefLine] = []
        # Short on-chart glyphs and the words the tooltip shows for them.
        self.annotation_names: dict[str, str] = {}
        self._pixels: list[tuple[Series, list[tuple[float, float, float, float]]]] = []
        self._plot: tuple[float, float, float, float] | None = None
        self._bounds: list[SeriesBounds] = []
        self.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", lambda _event: self.delete("hover"))

    def set_data(
        self,
        series: Sequence[Series],
        annotations: Sequence[tuple[float, str]] = (),
        references: Sequence[RefLine] = (),
    ) -> None:
        self.series = list(series)
        self.annotations = list(annotations)
        self.references = list(references)
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        self._pixels = []
        self._plot = None
        width, height = self.winfo_width(), self.winfo_height()
        if width < 120 or height < 100:
            return
        title = self.create_text(
            18, 15, anchor="nw", text=self.title, fill=INK, font=(FONT_BOLD, 11)
        )
        legend_left = self._draw_legend(width) if len(self.series) >= 2 else width
        subtitle = self.create_text(
            self.bbox(title)[2] + 10, 17, anchor="nw", text=self.subtitle, fill=MUTED,
            font=(FONT, 9),
        )  # fmt: skip
        if self.bbox(subtitle)[2] > legend_left - 12:
            self.delete(subtitle)  # a narrow chart has room for the legend only
        visible = [series for series in self.series if series.points]
        if not visible:
            self.create_text(
                width / 2, height / 2 + 10, text=self.empty_text, fill=MUTED, font=(FONT, 10)
            )
            return
        while len(self._bounds) < len(self.series):
            self._bounds.append(SeriesBounds())
        ranges = [
            bounds
            for series, tracker in zip(self.series, self._bounds, strict=False)
            if series.points and (bounds := tracker.update(series.points)) is not None
        ]
        x0, x1 = min(low for low, _, _, _ in ranges), max(high for _, high, _, _ in ranges)
        if x1 - x0 < 1:
            x0, x1 = x0 - 1, x1 + 1
        left, right = self.PAD_LEFT, width - self.PAD_RIGHT
        # Charts with event labels reserve a strip above the plot so labels never sit on
        # data. Past a dozen the labels only overprint each other and are left out.
        glyphs = self.annotations if len(self.annotations) <= MAX_EVENT_GLYPHS else []
        top = self.PAD_TOP + (18 if glyphs else 0)
        bottom = height - self.PAD_BOTTOM
        self._plot = (left, right, top, bottom)
        # What each series draws, in the data's own units, before any scale is chosen.
        shapes: list[tuple[Series, list[Mark]]] = []
        for series in visible:
            if series.kind == "spread":
                # Ten points or more to a column, so a young run's band is not a zigzag.
                columns = max(
                    20, min(int((right - left) / SPREAD_COLUMN_PX), len(series.points) // 10)
                )
                marks = spread_columns(series.points, x0, x1, columns)
            else:
                limit = drawn_points_limit(series.kind, right - left)
                marks = [(x, y, y, y) for x, y in _thin(series.points, limit)]
            shapes.append((series, marks))
        if self.focus:
            y0, y1 = focus_range([marks for _series, marks in shapes])
        else:
            y0, y1 = min(low for _, _, low, _ in ranges), max(high for _, _, _, high in ranges)
        pad = (y1 - y0) * 0.1 or max(abs(y1) * 0.01, 0.5)
        # A step series is labelled under its end: leave that label room above the axis.
        under = any(series.label_last and series.kind == "step" for series in visible)
        y0, y1 = y0 - pad * (2.6 if under else 1.0), y1 + pad

        def sx(value: float) -> float:
            return left + (value - x0) / (x1 - x0) * (right - left)

        def sy(value: float) -> float:
            # A value off the scale is drawn along the edge it left by.
            return bottom - (min(max(value, y0), y1) - y0) / (y1 - y0) * (bottom - top)

        for tick in nice_ticks(y0, y1, 5):
            if y0 <= tick <= y1:
                self.create_line(left, sy(tick), right, sy(tick), fill=GRID)
                self.create_text(
                    left - 10, sy(tick), anchor="e", text=self.y_format(tick), fill=MUTED,
                    font=(FONT, 8),
                )  # fmt: skip
        self.create_line(left, bottom, right, bottom, fill=AXIS)
        # A narrow chart gets fewer labels along the bottom, so they do not run together.
        for tick in nice_ticks(x0, x1, max(2, min(6, int((right - left) // 80)))):
            if x0 <= tick <= x1 and float(tick).is_integer():
                self.create_text(
                    sx(tick), bottom + 14, text=f"{tick:,.0f}", fill=MUTED, font=(FONT, 8)
                )
        for reference in self.references:
            if y0 <= reference.y <= y1:
                y = sy(reference.y)
                self.create_line(left, y, right, y, fill=reference.color, dash=(6, 4))
        for x_value, text in glyphs:
            if x0 <= x_value <= x1:
                px = sx(x_value)
                self.create_line(px, top, px, bottom, fill=GRID, dash=(1, 3))
                # Keep labels inside the chart at the left and right edges.
                self.create_text(
                    px, top - 16, text=text, fill=INK, font=(FONT_BOLD, 10), anchor="n"
                )
        labels: list[tuple[float, float, str, bool]] = []
        for series, marks in shapes:
            pixels = [(sx(x), sy(middle), x, middle) for x, _low, middle, _high in marks]
            flat = [coordinate for px, py, _, _ in pixels for coordinate in (px, py)]
            if series.kind == "spread":
                upper = [c for x, _low, _m, high in marks for c in (sx(x), sy(high))]
                lower = [c for x, low, _m, _high in reversed(marks) for c in (sx(x), sy(low))]
                if len(marks) >= 2:
                    self.create_polygon(
                        *upper, *lower, fill=mix(series.color, SURFACE, 0.74), outline=""
                    )
                    self.create_line(
                        *flat, fill=series.color, width=series.width, joinstyle="round",
                        capstyle="round",
                    )  # fmt: skip
            elif series.kind == "step" and len(pixels) >= 2:
                stepped = [pixels[0][0], pixels[0][1]]
                for (_px, py, _, _), (next_px, next_py, _, _) in pairwise(pixels):
                    stepped += [next_px, py, next_px, next_py]
                self.create_line(*stepped, fill=series.color, width=series.width)
            elif series.kind in ("line", "line+dots") and len(pixels) >= 2:
                if len(visible) == 1:
                    # A chart of one line gets a faint wash under it, below the gridlines.
                    wash = self.create_polygon(
                        flat[0], bottom, *flat, flat[-2], bottom,
                        fill=mix(series.color, SURFACE, 0.88), outline="",
                    )  # fmt: skip
                    self.tag_lower(wash)
                self.create_line(
                    *flat, fill=series.color, width=series.width, joinstyle="round",
                    capstyle="round",
                )  # fmt: skip
            if series.kind in ("dots", "line+dots"):
                radius = series.radius
                for px, py, _, _ in pixels:
                    self.create_oval(
                        px - radius, py - radius, px + radius, py + radius,
                        fill=series.color, outline=SURFACE, width=1,
                    )  # fmt: skip
            if series.label_last and pixels:
                px, py, _, y = pixels[-1]
                if series.kind in ("step", "spread"):
                    # Where the series stands now: one marker, ringed off from the line.
                    self.create_oval(
                        px - 4, py - 4, px + 4, py + 4, fill=series.color, outline=SURFACE,
                        width=2,
                    )  # fmt: skip
                labels.append((px, py, series.last_text or self.y_format(y), series.kind == "step"))
            self._pixels.append((series, pixels))
        # End labels last, on top of every line. A step series (the champion: the lowest
        # line) is labelled below its end and the others above, so two never share a spot.
        for px, py, label, below in labels:
            at_y = min(bottom - 16, py + 8) if below else max(top + 16, py - 8)
            self.create_text(
                px - 8, at_y, anchor="ne" if below else "se", text=label, fill=INK,
                font=(FONT_BOLD, 9),
            )  # fmt: skip
        # A reference line's name sits on the line at the left, on a patch of the surface
        # colour so it reads over whatever the series draw there.
        for reference in self.references:
            if y0 <= reference.y <= y1:
                name = self.create_text(
                    left + 8, sy(reference.y), anchor="w", text=reference.label, fill=INK_2,
                    font=(FONT, 8),
                )  # fmt: skip
                x_a, y_a, x_b, y_b = self.bbox(name)
                patch = self.create_rectangle(x_a - 4, y_a, x_b + 4, y_b, fill=SURFACE, outline="")
                self.tag_raise(name, patch)

    def _draw_legend(self, width: int) -> float:
        """Draw the legend from the right edge; returns where its left end is."""

        x: float = width - 18
        for series in reversed(self.series):
            text = self.create_text(
                x, 18, anchor="ne", text=series.name, fill=INK_2, font=(FONT, 9)
            )
            x = self.bbox(text)[0] - 6
            if series.kind == "dots":
                self.create_oval(x - 8, 20, x, 28, fill=series.color, outline="")
                x -= 8
            elif series.kind == "spread":
                self.create_rectangle(
                    x - 16, 19, x, 29, fill=mix(series.color, SURFACE, 0.74), outline=""
                )
                self.create_line(x - 16, 24, x, 24, fill=series.color, width=2)
                x -= 16
            else:
                self.create_line(x - 16, 24, x, 24, fill=series.color, width=2)
                x -= 16
            x -= 14
        return x + 14

    def _on_motion(self, event: tk.Event) -> None:
        self.delete("hover")
        if self._plot is None:
            return
        left, right, top, bottom = self._plot
        if not (left <= event.x <= right and top - 10 <= event.y <= bottom + 10):
            return
        nearest: tuple[float, float, float] | None = None
        for _series, pixels in self._pixels:
            for px, _py, x, _y in pixels:
                distance = abs(px - event.x)
                if nearest is None or distance < nearest[0]:
                    nearest = (distance, px, x)
        if nearest is None or nearest[0] > 30:
            return
        _, anchor_px, anchor_x = nearest
        self.create_line(anchor_px, top, anchor_px, bottom, fill=MUTED, dash=(2, 3), tags="hover")
        rows: list[tuple[str, str]] = []
        for series, pixels in self._pixels:
            if not pixels:
                continue
            closest = min(pixels, key=lambda pixel: abs(pixel[0] - anchor_px))
            if abs(closest[0] - anchor_px) > 30:
                continue
            px, py, _, y = closest
            self.create_oval(
                px - 6, py - 6, px + 6, py + 6, outline=series.color, width=2, tags="hover"
            )
            rows.append((series.color, f"{series.name}: {self.y_format(y)}"))
        if not rows:
            return
        notes = [
            self.annotation_names.get(text, text)
            for x_value, text in self.annotations
            if x_value == anchor_x
        ]
        lines = [self.x_label(anchor_x)] + [text for _, text in rows] + notes
        line_height = 17
        box_width = max(len(line) for line in lines) * 7 + 34
        box_height = line_height * len(lines) + 12
        bx = event.x + 16 if event.x + 16 + box_width < right else event.x - 16 - box_width
        by = min(max(top, event.y - box_height / 2), bottom - box_height)
        rounded_rect(
            self, bx, by, bx + box_width, by + box_height, 8, fill=PAGE, outline=AXIS,
            tags="hover",
        )  # fmt: skip
        self.create_text(
            bx + 10, by + 8, anchor="nw", text=lines[0], fill=INK, font=(FONT_BOLD, 9),
            tags="hover",
        )  # fmt: skip
        for index, (color, text) in enumerate(rows, start=1):
            y = by + 8 + index * line_height
            self.create_rectangle(
                bx + 10, y + 4, bx + 18, y + 12, fill=color, outline="", tags="hover"
            )
            self.create_text(
                bx + 24, y, anchor="nw", text=text, fill=INK, font=(FONT, 9), tags="hover"
            )
        for index, text in enumerate(notes, start=len(rows) + 1):
            y = by + 8 + index * line_height
            self.create_text(
                bx + 10, y, anchor="nw", text=text, fill=INK_2, font=(FONT_BOLD, 9),
                tags="hover",
            )  # fmt: skip


# --------------------------------------------------------------------------------------
# The lap from above
# --------------------------------------------------------------------------------------


class LapView(tk.Canvas):
    """The fastest lap of the run on screen, seen from above and coloured by speed, over
    the map's own line and kill blocks. The numbers on the line are its slowest points."""

    PAD_TOP = 44
    PAD_BOTTOM = 36
    TITLE = "Fastest lap from above"
    EMPTY = "The fastest lap is drawn here once the AI finishes a lap."

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(
            master, bg=SURFACE, highlightthickness=1, highlightbackground=GRID, bd=0,
            width=300, height=140,
        )  # fmt: skip
        round_corners(self)
        self.lap: LapPicture | None = None
        self.line: list[tuple[float, float, float]] = []
        self.blocks: tuple[KillBlock, ...] = ()
        self.pb_s: float | None = None  # the PB the run on screen is measured against
        self.off_line: list[float] = []  # each row's distance from the line
        self.departures: list[Departure] = []
        self._placed: list[tuple[float, float]] = []
        self.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", lambda _event: self.delete("hover"))

    def set_data(
        self,
        lap: LapPicture | None,
        line: Sequence[tuple[float, float, float]],
        blocks: Sequence[KillBlock] = (),
        pb_s: float | None = None,
    ) -> None:
        self.lap, self.line, self.blocks = lap, list(line), tuple(blocks)
        self.pb_s = pb_s
        known = lap is not None and len(self.line) >= 2
        self.off_line = line_distances(lap.points, self.line) if known else []  # type: ignore[union-attr]
        self.departures = (
            line_departures(lap, self.line, distances=self.off_line) if known else []  # type: ignore[arg-type]
        )
        self.redraw()

    def departure_note(self) -> str:
        """One line on where the lap leaves the map's line, or "" where it keeps to it."""

        lap = self.lap
        if lap is None or not self.departures:
            return ""
        note = "dashed: off the map's line"
        if self.pb_s is not None and lap.seconds > self.pb_s:
            # Slower than the player on a way of its own: the case a kill block on that way
            # (sparing the line) fixed on Hilly Descent and City Hopping.
            note += f"; slower than your PB ({race_time(self.pb_s)}): a kill block may help"
        return note

    def _label(self, x: float, y: float, text: str, *, bold: bool = False) -> None:
        """Words on the map, on a patch of the background so the lines do not cross them."""

        words = self.create_text(
            x, y, anchor="w", text=text, fill=INK, font=(FONT_BOLD if bold else FONT, 8)
        )
        left, top, right, bottom = self.bbox(words)
        patch = self.create_rectangle(
            left - 3, top - 1, right + 3, bottom + 1, fill=SURFACE, outline=""
        )
        self.tag_raise(words, patch)

    def redraw(self) -> None:
        self.delete("all")
        self._placed = []
        width, height = self.winfo_width(), self.winfo_height()
        if width < 120 or height < 100:
            return
        title = self.create_text(
            18, 15, anchor="nw", text=self.TITLE, fill=INK, font=(FONT_BOLD, 11)
        )
        lap = self.lap
        if lap is None and len(self.line) < 2:
            self.create_text(
                width / 2, height / 2 + 10, text=self.EMPTY, fill=MUTED, font=(FONT, 10)
            )
            return
        subtitle = self.create_text(
            self.bbox(title)[2] + 10, 17, anchor="nw", fill=MUTED, font=(FONT, 9),
            text="colour: speed   numbers: its slowest points, km/h   grey: the map's line"
            if lap is not None
            else "grey: the map's line",
        )  # fmt: skip
        if self.bbox(subtitle)[2] > width - 12:
            self.itemconfigure(subtitle, text="colour: speed" if lap is not None else "")
        points = [(x, z) for x, _y, z in self.line]
        if lap is not None:
            points += [(x, z) for x, _y, z in lap.points]
        for block in self.blocks:
            points.extend(block_corners(block))
        top = self.PAD_TOP
        view = PlanView.fit(points, width, height - top - self.PAD_BOTTOM, margin=20)

        def place(x: float, z: float) -> tuple[float, float]:
            px, py = view.place(x, z)
            return px, py + top

        if len(self.line) > 1:
            flat = [value for x, _y, z in self.line for value in place(x, z)]
            self.create_line(*flat, fill=AXIS, width=2)
        for block in self.blocks:
            flat = [value for x, z in block_corners(block) for value in place(x, z)]
            self.create_polygon(*flat, outline=CRITICAL, width=1, fill=CRITICAL, stipple="gray25")
        if lap is None:
            self.create_text(
                18, height - 18, anchor="w", text=self.EMPTY, fill=MUTED, font=(FONT, 9)
            )
            return
        low, high = lap.slowest_kmh, lap.top_kmh
        placed = [place(x, z) for x, _y, z in lap.points]
        self._placed = placed
        # A dark edge under the coloured line keeps it apart from the map's own line.
        self.create_line(
            *[value for point in placed for value in point], fill=SURFACE, width=8,
            capstyle="round", joinstyle="round",
        )  # fmt: skip
        for first, last, step in coloured_stretches(lap.speeds_kmh, low, high):
            self.create_line(
                *[value for point in placed[first : last + 1] for value in point],
                fill=ramp_colour((step + 0.5) / SPEED_STEPS), width=4, capstyle="round",
                joinstyle="round",
            )  # fmt: skip
        for away in self.departures:
            # Where the lap leaves the map's line: dashed over the coloured line, and when.
            self.create_line(
                *[value for point in placed[away.start : away.end + 1] for value in point],
                fill=INK, width=2, dash=(5, 4),
            )  # fmt: skip
            x, y = placed[away.worst]
            self._label(
                x + 10, y + 12,
                f"off the line {race_time(away.start * lap.period_s, 1)}-"
                f"{race_time(away.end * lap.period_s, 1)}, "
                f"{away.worst_m:.0f} m",
            )  # fmt: skip
        note = self.departure_note()
        if note:
            words = self.create_text(
                18, 36, anchor="nw", text=note, fill=WARNING, font=(FONT, 9), width=width - 36
            )
            _left, upper, _right, lower = self.bbox(words)
            if lower - upper > 20:  # wrapped onto a second line: the short note only
                self.itemconfigure(words, text="dashed: off the map's line")
        start_x, start_y = placed[0]
        end_x, end_y = placed[-1]
        self.create_oval(
            start_x - 5, start_y - 5, start_x + 5, start_y + 5, fill=SURFACE, outline=INK,
            width=2,
        )  # fmt: skip
        self.create_rectangle(
            end_x - 4, end_y - 4, end_x + 4, end_y + 4, fill=INK, outline=SURFACE
        )
        self._label(start_x + 10, start_y - 10, "start")
        self._label(end_x + 10, end_y + 10, "finish")
        for slow in lap.slow_points():
            x, y = placed[slow.index]
            self.create_oval(x - 5, y - 5, x + 5, y + 5, outline=INK, width=2, fill=SURFACE)
            self._label(x + 9, y - 9, f"{slow.speed_kmh:.0f}", bold=True)
        # The scale, and what the lap was.
        bar_left, bar_y, bar_width = 18.0, height - 20.0, 120.0
        slow_text = self.create_text(
            bar_left, bar_y, anchor="w", text=f"{low:.0f}", fill=INK_2, font=(FONT, 9)
        )
        bar_left = self.bbox(slow_text)[2] + 8
        for step in range(SPEED_STEPS):
            self.create_rectangle(
                bar_left + step * bar_width / SPEED_STEPS, bar_y - 4,
                bar_left + (step + 1) * bar_width / SPEED_STEPS + 1, bar_y + 4,
                fill=ramp_colour((step + 0.5) / SPEED_STEPS), outline="",
            )  # fmt: skip
        self.create_text(
            bar_left + bar_width + 8, bar_y, anchor="w", text=f"{high:.0f} km/h", fill=INK_2,
            font=(FONT, 9),
        )  # fmt: skip
        facts = self.create_text(
            width - 18, bar_y, anchor="e", fill=INK_2, font=(FONT, 9),
            text=f"{race_time(lap.seconds, 2)}  ·  {lap.length_m:,.0f} m driven",
        )  # fmt: skip
        if self.bbox(facts)[0] < bar_left + bar_width + 90:
            self.delete(facts)  # a narrow picture has room for the scale only

    def _on_motion(self, event: tk.Event) -> None:
        self.delete("hover")
        lap = self.lap
        if lap is None or not self._placed:
            return
        index = min(
            range(len(self._placed)),
            key=lambda at: (self._placed[at][0] - event.x) ** 2
            + (self._placed[at][1] - event.y) ** 2,
        )
        x, y = self._placed[index]
        if (x - event.x) ** 2 + (y - event.y) ** 2 > 30**2:
            return
        self.create_oval(x - 7, y - 7, x + 7, y + 7, outline=INK, width=2, tags="hover")
        lines = [
            f"{race_time(index * lap.period_s, 2)} into the lap",
            f"{lap.speeds_kmh[index]:.0f} km/h",
        ]
        if index < len(self.off_line):
            lines.append(f"{self.off_line[index]:.0f} m from the map's line")
        box_width = max(len(line) for line in lines) * 7 + 24
        box_height = 17 * len(lines) + 12
        width, height = self.winfo_width(), self.winfo_height()
        bx = event.x + 16 if event.x + 16 + box_width < width - 6 else event.x - 16 - box_width
        by = min(max(6.0, event.y - box_height / 2), height - box_height - 6)
        rounded_rect(
            self, bx, by, bx + box_width, by + box_height, 8, fill=PAGE, outline=AXIS,
            tags="hover",
        )  # fmt: skip
        for row, text in enumerate(lines):
            self.create_text(
                bx + 10, by + 8 + row * 17, anchor="nw", text=text, fill=INK,
                font=(FONT_BOLD if row == 0 else FONT, 9), tags="hover",
            )  # fmt: skip


class ScrollBar(tk.Canvas):
    """A thin scroll bar in the panel's colours for a canvas that scrolls up and down:
    drag the bar, or click above or below it to move a page."""

    WIDTH = 10
    SHORTEST = 28  # the bar never gets shorter than this, so it stays easy to grab

    def __init__(self, master: tk.Misc, target: tk.Canvas) -> None:
        super().__init__(
            master, width=self.WIDTH, bg=PAGE, highlightthickness=0, bd=0, cursor="hand2"
        )
        self.target = target
        self._span = (0.0, 1.0)  # the part of the page on show, as fractions
        self._held: tuple[float, float] | None = None  # (pointer y, top) while dragged
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)

    def set(self, first: str | float, last: str | float) -> None:
        """What a canvas's ``yscrollcommand`` calls."""

        self._span = (float(first), float(last))
        self._draw()

    def _thumb(self) -> tuple[float, float]:
        first, last = self._span
        height = max(self.winfo_height(), 1)
        top = first * height
        return top, max(last * height, top + self.SHORTEST)

    def _draw(self) -> None:
        self.delete("all")
        first, last = self._span
        if last - first >= 0.999:
            return  # everything is on show: no bar
        top, bottom = self._thumb()
        color = AXIS if self._held is None else MUTED
        rounded_rect(self, 2, top + 1, self.WIDTH - 2, bottom - 1, 4, fill=color, outline="")

    def _press(self, event: tk.Event) -> None:
        top, bottom = self._thumb()
        if top <= event.y <= bottom:
            self._held = (event.y, self._span[0])
            self._draw()
        else:
            self.target.yview_scroll(-1 if event.y < top else 1, "pages")

    def _drag(self, event: tk.Event) -> None:
        if self._held is not None:
            start_y, start_top = self._held
            moved = (event.y - start_y) / max(self.winfo_height(), 1)
            self.target.yview_moveto(start_top + moved)

    def _release(self, _event: tk.Event) -> None:
        self._held = None
        self._draw()


class ScrollPage(tk.Frame):
    """A page that scrolls up and down with the mouse wheel when it is longer than the
    window, with a scroll bar too when asked. Put the page's widgets in ``body``."""

    def __init__(self, master: tk.Misc, *, scrollbar: bool = False) -> None:
        super().__init__(master, bg=PAGE)
        self.canvas = tk.Canvas(self, bg=PAGE, highlightthickness=0, bd=0)
        if scrollbar:
            self.bar = ScrollBar(self, self.canvas)
            self.bar.pack(side="right", fill="y", padx=(0, 6))
            self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(fill="both", expand=True)
        self.body = tk.Frame(self.canvas, bg=PAGE)
        self._window = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.body.bind("<Configure>", lambda _event: self._fit())
        self.canvas.bind("<Configure>", self._on_resize)
        self.bind("<Enter>", lambda _event: self._wheel(True))
        self.bind("<Leave>", lambda _event: self._wheel(False))

    def _wheel(self, on: bool) -> None:
        # Windows sends the wheel as <MouseWheel>; Linux (X11) as mouse buttons 4 and 5.
        for name in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            if on:
                self.canvas.bind_all(name, self._on_wheel)
            else:
                self.canvas.unbind_all(name)

    def _fit(self) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        if self.body.winfo_reqheight() <= self.canvas.winfo_height():
            self.canvas.yview_moveto(0.0)  # it all fits again (a card was folded): no gap

    def _on_resize(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self._window, width=event.width)
        self._fit()

    def _on_wheel(self, event: tk.Event) -> None:
        if self.body.winfo_height() > self.canvas.winfo_height():
            up = event.delta > 0 or getattr(event, "num", None) == 4
            self.canvas.yview_scroll(-1 if up else 1, "units")

    def clear(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()


# --------------------------------------------------------------------------------------
# Cards and form controls
# --------------------------------------------------------------------------------------


def card(master: tk.Misc, title: str | None = None) -> tk.Frame:
    frame = tk.Frame(master, bg=SURFACE, highlightthickness=1, highlightbackground=GRID)
    round_corners(frame, outside=str(master.cget("bg")))
    if title:
        tk.Label(frame, text=title.upper(), bg=SURFACE, fg=MUTED, font=(FONT_BOLD, 8)).pack(
            anchor="w", padx=16, pady=(14, 0)
        )
    return frame


def fold_arrow_image(background: str, opened: bool, color: str = MUTED) -> Any | None:
    """The arrow in front of a folding card's title: to the right while folded, down when
    open."""

    if Image is None:
        return None

    def make() -> Any:
        s, size = _SMOOTH + 1, 14
        picture = Image.new("RGB", (size * s, size * s), background)
        if opened:
            points = [(3 * s, 5 * s), (7 * s, 9 * s), (11 * s, 5 * s)]
        else:
            points = [(5 * s, 3 * s), (9 * s, 7 * s), (5 * s, 11 * s)]
        ImageDraw.Draw(picture).line(points, fill=color, width=2 * s, joint="curve")
        return ImageTk.PhotoImage(picture.resize((size, size), Image.LANCZOS))

    return _kept(("fold-arrow", background, opened, color), make)


def show_arrow(label: tk.Label, opened: bool, text: str = "", color: str = MUTED) -> None:
    """Put a fold arrow (and ``text`` after it) on ``label``."""

    picture = fold_arrow_image(str(label.cget("bg")), opened, color)
    if picture is None:
        label.configure(text=("▾ " if opened else "▸ ") + text)
        return
    label.configure(image=picture, compound="left", text=f"  {text}" if text else "")
    label.image = picture  # type: ignore[attr-defined]


class FoldingCard:
    """A card that folds to its title line: a click anywhere on that line opens or closes
    it. A short summary under the title says what is inside, and the right of the title line
    how things stand inside (``set_state``). Put the card's rows in ``body`` with ``add``."""

    def __init__(self, master: tk.Misc, title: str, summary: str, wrap: int) -> None:
        self.frame = card(master)
        self.head = tk.Frame(self.frame, bg=SURFACE)
        self.head.pack(fill="x", padx=16, pady=12)
        self.head.grid_columnconfigure(1, weight=1)
        self.arrow = tk.Label(self.head, bg=SURFACE, fg=MUTED, font=(FONT, 10))
        self.arrow.grid(row=0, column=0, sticky="w", padx=(0, 8))
        tk.Label(self.head, text=title, bg=SURFACE, fg=INK, font=(FONT_BOLD, 11)).grid(
            row=0, column=1, sticky="w"
        )
        self.state = tk.Label(self.head, text="", bg=SURFACE, fg=MUTED, font=(FONT, 9))
        self.state.grid(row=0, column=2, sticky="e")
        tk.Label(
            self.head, text=summary, bg=SURFACE, fg=MUTED, font=(FONT, 9), justify="left",
            anchor="w", wraplength=wrap,
        ).grid(row=1, column=1, columnspan=2, sticky="w")  # fmt: skip
        for widget in (self.head, *self.head.winfo_children()):
            widget.configure(cursor="hand2")
            widget.bind("<Button-1>", lambda _event: self.toggle())
        self.body = tk.Frame(self.frame, bg=SURFACE)
        self.body.grid_columnconfigure(0, weight=1)
        tk.Frame(self.body, bg=GRID, height=1).grid(row=0, column=0, sticky="ew")
        self._rows = 1
        self.opened = False
        self.set_open(False)

    def add(self, widget: tk.Widget, pady: tuple[int, int] = (12, 0)) -> None:
        widget.grid(row=self._rows, column=0, sticky="ew", pady=pady)
        self._rows += 1

    def set_open(self, opened: bool) -> None:
        self.opened = opened
        show_arrow(self.arrow, opened)
        if opened:
            self.body.pack(fill="x", padx=16, pady=(0, 16))
        else:
            self.body.pack_forget()

    def toggle(self) -> None:
        self.set_open(not self.opened)

    def set_state(self, text: str, color: str = MUTED) -> None:
        self.state.configure(text=text, fg=color)


def details_toggle(line: tk.Misc, details: tk.Label, **place: Any) -> tk.Label:
    """A small "?" for ``line`` that shows or hides ``details`` (packed with ``place``)."""

    chip = tk.Label(
        line, text="?", bg=RAISED, fg=MUTED, font=(FONT_BOLD, 8), padx=6, cursor="hand2"
    )

    def flip(_event: Any = None) -> None:
        if details.winfo_manager():
            details.pack_forget()
            chip.configure(bg=RAISED, fg=MUTED)
        else:
            details.pack(**place)
            chip.configure(bg=BLUE_DEEP, fg=INK)

    chip.bind("<Button-1>", flip)
    return chip


@dataclass
class SettingsRow:
    """A setting's widgets on the Settings tab: its name turns blue while one of its boxes
    (``keys``) holds something not yet saved."""

    section: str
    label: str
    keys: tuple[str, ...]
    frame: tk.Frame
    name: tk.Widget


@dataclass
class AdvancedRow:
    """A setting's widgets on the Advanced tab."""

    setting: AdvancedSetting
    section: str
    frame: tk.Frame
    name: tk.Widget
    reset: tk.Label


class Tile(tk.Frame):
    def __init__(self, master: tk.Misc, label: str, accent: str = BLUE) -> None:
        super().__init__(master, bg=SURFACE, highlightthickness=1, highlightbackground=GRID)
        round_corners(self)
        # A short strip of the tile's own colour down its left edge.
        tk.Frame(self, bg=accent, width=3).place(x=0, rely=0.26, relheight=0.48)
        tk.Label(self, text=label.upper(), bg=SURFACE, fg=MUTED, font=(FONT_BOLD, 8)).pack(
            anchor="w", padx=16, pady=(12, 0)
        )
        self.value = tk.Label(self, text="-", bg=SURFACE, fg=INK, font=(NUMBER_FONT, 19))
        self.value.pack(anchor="w", padx=16)
        self.detail = tk.Label(self, text="", bg=SURFACE, fg=INK_2, font=(FONT, 9))
        self.detail.pack(anchor="w", padx=16, pady=(0, 12))

    def set(self, value: str, detail: str = "") -> None:
        self.value.configure(text=value)
        self.detail.configure(text=detail)


class StatusPill(tk.Canvas):
    WIDTH = 240
    HEIGHT = 36

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(
            master, width=self.WIDTH, height=self.HEIGHT, bg=PAGE, highlightthickness=0
        )
        self._shown: tuple[str, str, str] | None = None
        self._pictures: list[Any] = []

    def set(self, label: str, detail: str, color: str) -> bool:
        """Show the state; whether the pill's width changed (it grows to fit its words)."""

        if (label, detail, color) == self._shown:
            return False
        self._shown = (label, detail, color)
        words = tkfont.Font(family=FONT_BOLD, size=10).measure(label) + 8
        words += tkfont.Font(family=FONT, size=9).measure(detail) if detail else 0
        width = max(self.WIDTH, 36 + words + 18)
        grew = width != int(self.cget("width"))
        if grew:
            self.configure(width=width)
        self.delete("all")
        middle = self.HEIGHT / 2
        back = rounded_image(width, self.HEIGHT, self.HEIGHT // 2, SURFACE, PAGE, border=GRID)
        light = dot_image(color, SURFACE)
        self._pictures = [back, light]
        if back is None:
            rounded_rect(self, 1, 1, width - 1, self.HEIGHT - 1, 16, fill=SURFACE, outline=GRID)
        else:
            self.create_image(0, 0, anchor="nw", image=back)
        if light is None:
            self.create_oval(14, middle - 5, 24, middle + 5, fill=color, outline="")
        else:
            self.create_image(20, middle, image=light)
        text = self.create_text(
            36, middle - 1, anchor="w", text=label, fill=INK, font=(FONT_BOLD, 10)
        )
        self.create_text(
            self.bbox(text)[2] + 8, middle - 1, anchor="w", text=detail, fill=MUTED,
            font=(FONT, 9),
        )  # fmt: skip
        return grew


class RoundButton(tk.Canvas):
    """A rounded button that lights up under the mouse.

    It takes the options the panel sets on a button through ``configure``, as ``tk.Button``
    does: ``text``, ``state``, ``command``, ``bg`` (its face) and ``fg`` (its text).
    """

    OWN: ClassVar[dict[str, str]] = {
        "text": "_text", "state": "_state", "command": "_command", "bg": "_face",
        "background": "_face", "fg": "_ink", "foreground": "_ink",
    }  # fmt: skip

    def __init__(
        self,
        master: tk.Misc,
        text: str,
        command: Callable[[], None] | None,
        color: str = AXIS,
        *,
        fg: str = INK,
        size: int = 10,
        pad_x: int = 18,
        pad_y: int = 9,
    ) -> None:
        self._text = text
        self._command = command
        self._face = color
        self._ink = fg
        self._state = "normal"
        self._over = False
        self._down = False
        self._shown: tuple[Any, ...] | None = None
        self._picture: Any = None
        self._pad = (pad_x, pad_y)
        self._font = tkfont.Font(family=FONT_BOLD, size=size)
        self._outside = str(master.cget("bg"))
        super().__init__(
            master, width=self._font.measure(text) + 2 * pad_x,
            height=self._font.metrics("linespace") + 2 * pad_y, bg=self._outside,
            highlightthickness=0, bd=0, takefocus=0, cursor="hand2",
        )  # fmt: skip
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Enter>", lambda _event: self._point(True))
        self.bind("<Leave>", lambda _event: self._point(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self._draw()

    def configure(self, cnf: Any = None, **options: Any) -> Any:  # type: ignore[override]
        merged = {**(cnf or {}), **options}
        if not merged:
            return super().configure()
        changed = False
        for name in [name for name in merged if name in self.OWN]:
            value = merged.pop(name)
            if getattr(self, self.OWN[name]) != value:
                setattr(self, self.OWN[name], value)
                changed = True
                if name == "text":
                    merged["width"] = self._font.measure(str(value)) + 2 * self._pad[0]
                if name == "state":
                    merged["cursor"] = "" if value == "disabled" else "hand2"
        if merged:
            super().configure(**merged)
        if changed:
            self._draw()
        return None

    config = configure  # type: ignore[assignment]

    def cget(self, key: str) -> Any:
        return getattr(self, self.OWN[key]) if key in self.OWN else super().cget(key)

    __getitem__ = cget  # type: ignore[assignment]

    def invoke(self) -> None:
        if self._state != "disabled" and self._command is not None:
            self._command()

    def resize(self, *, size: int, pad_x: int) -> None:
        """Another text size and side padding (the app bar's tabs in a narrow window)."""

        self._font.configure(size=size)
        self._pad = (pad_x, self._pad[1])
        tk.Canvas.configure(
            self,
            width=self._font.measure(self._text) + 2 * pad_x,
            height=self._font.metrics("linespace") + 2 * self._pad[1],
        )
        self._shown = None
        self._draw()

    def _lit(self, color: str) -> str:
        if self._state == "disabled":
            return color
        if self._down:
            return mix(color, PAGE, 0.28)
        return mix(color, INK, 0.12) if self._over else color

    def _draw(self) -> None:
        width, height = self.winfo_width(), self.winfo_height()
        if width < 4 or height < 4:  # not laid out yet
            width, height = self.winfo_reqwidth(), self.winfo_reqheight()
        enabled = self._state != "disabled"
        face = self._lit(self._face)
        # The accent button's face runs from blue to indigo.
        run = self._lit(INDIGO) if enabled and self._face == BLUE else None
        state = (width, height, face, run, self._text, enabled, self._ink)
        if state == self._shown:
            return
        self._shown = state
        self.delete("all")
        self._picture = rounded_image(
            width, height, BUTTON_RADIUS, face, self._outside, fill_to=run
        )
        if self._picture is None:
            rounded_rect(self, 0, 0, width - 1, height - 1, BUTTON_RADIUS, fill=face, outline="")
        else:
            self.create_image(0, 0, anchor="nw", image=self._picture)
        self.create_text(
            width / 2, height / 2 - 1, text=self._text, font=self._font,
            fill=self._ink if enabled else MUTED,
        )  # fmt: skip

    def _point(self, over: bool) -> None:
        self._over = over
        if not over:
            self._down = False
        self._draw()

    def _press(self, _event: Any) -> None:
        if self._state != "disabled":
            self._down = True
            self._draw()

    def _release(self, event: Any) -> None:
        inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        fire = self._down and inside
        self._down = False
        self._draw()
        if fire:
            self.invoke()


def styled_button(
    master: tk.Misc, text: str, command: Callable[[], None], color: str = AXIS
) -> RoundButton:
    return RoundButton(master, text, command, color)


def styled_spinbox(master: tk.Misc, variable: tk.Variable, low: int, high: int) -> tk.Spinbox:
    return tk.Spinbox(
        master, from_=low, to=high, textvariable=variable, width=8, bg=RAISED, fg=INK,
        buttonbackground=RAISED, insertbackground=INK, relief="flat", bd=4,
        highlightthickness=1, highlightbackground=GRID, highlightcolor=BLUE, font=(FONT, 10),
        justify="right",
    )  # fmt: skip


def styled_entry(master: tk.Misc, variable: tk.Variable, width: int = 10) -> tk.Entry:
    return tk.Entry(
        master, textvariable=variable, width=width, bg=RAISED, fg=INK, insertbackground=INK,
        relief="flat", bd=6, highlightthickness=1, highlightbackground=GRID,
        highlightcolor=BLUE, font=(FONT, 10),
    )  # fmt: skip


def _picture_toggle(button: tk.Checkbutton | tk.Radiobutton, kind: str) -> None:
    """Show the panel's own check box or radio picture instead of the system's."""

    pictures = toggle_images(kind, SURFACE)
    if pictures is None:
        return
    off, on = pictures
    button.configure(
        image=off, selectimage=on, indicatoron=False, compound="left", selectcolor=SURFACE,
        relief="flat", offrelief="flat", overrelief="flat", bd=0, cursor="hand2",
    )  # fmt: skip
    button.pictures = pictures  # type: ignore[union-attr]


def styled_check(master: tk.Misc, text: str, variable: tk.Variable) -> tk.Checkbutton:
    button = tk.Checkbutton(
        master, text=text, variable=variable, bg=SURFACE, fg=INK, selectcolor=RAISED,
        activebackground=SURFACE, activeforeground=INK, highlightthickness=0, bd=0,
        font=(FONT, 10), takefocus=0,
    )  # fmt: skip
    _picture_toggle(button, "check")
    return button


def styled_radio(master: tk.Misc, text: str, variable: tk.Variable, value: str) -> tk.Radiobutton:
    button = tk.Radiobutton(
        master, text=text, variable=variable, value=value, bg=SURFACE, fg=INK,
        selectcolor=RAISED, activebackground=SURFACE, activeforeground=INK,
        highlightthickness=0, bd=0, font=(FONT, 10), takefocus=0,
    )  # fmt: skip
    _picture_toggle(button, "radio")
    return button


def set_menu_width(menu: tk.OptionMenu, characters: int) -> None:
    """A menu's width in characters. Tk counts in pixels once a menu shows a picture."""

    if getattr(menu, "arrow", None) is None:
        menu.configure(width=characters)
        return
    font = tkfont.Font(font=menu.cget("font"))
    menu.configure(width=characters * font.measure("0") + 26)


def styled_menu(master: tk.Misc, variable: tk.StringVar, options: Sequence[str]) -> tk.OptionMenu:
    menu = tk.OptionMenu(master, variable, *options)
    menu.configure(
        bg=RAISED, fg=INK, activebackground=AXIS, activeforeground=INK, relief="flat",
        highlightthickness=1, highlightbackground=GRID, bd=0, font=(FONT, 10),
        takefocus=0, indicatoron=True, cursor="hand2",
    )  # fmt: skip
    arrow = chevron_image(RAISED)
    if arrow is not None:
        menu.configure(indicatoron=False, image=arrow, compound="right", padx=8, pady=5)
    menu.arrow = arrow  # type: ignore[attr-defined]
    set_menu_width(menu, 10)
    menu["menu"].configure(
        bg=RAISED, fg=INK, activebackground=BLUE, activeforeground=PAGE, bd=0, font=(FONT, 10),
        activeborderwidth=0,
    )  # fmt: skip
    return menu


def wrap_with(holder: tk.Misc, label: tk.Label, margin: int = 0) -> None:
    """Let ``label``'s lines fill ``holder``'s width, however wide the window is."""

    holder.bind(
        "<Configure>",
        lambda event: label.configure(wraplength=max(240, event.width - margin)),
        add="+",
    )


def fit_menu(menu: tk.OptionMenu, options: Sequence[str], minimum: int = 10) -> tk.OptionMenu:
    """Widen a menu so its longest option is never cut off."""

    set_menu_width(menu, max(minimum, *(len(option) + 2 for option in options)))
    return menu


def seconds(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else race_time(value, digits)


def lap_shown(lap: LapFile) -> str:
    """A kept lap on the Maps page: its time, or for a run that did not finish how far it
    got ("63% of the lap, checkpoint 5")."""

    return lap.progress or race_time(lap.seconds)


def tick_revision_name(lap: LapFile) -> str:
    """What a lap sent to TICK (Send to TICK) is called there."""

    if lap.progress:
        head = f"AI furthest run ({lap.progress})"
    elif lap.source == BRUTE_LABEL:
        head = f"Brute force {lap.seconds:.3f} s (not the AI)"
    else:
        head = f"AI {lap.seconds:.3f} s, {lap.source}"
    return f"{head}, run {lap.run}" if lap.run else head


def record_map_file(record: MapRecord) -> Path | None:
    """A file of a Maps page map that TICK can open: its track's map file, or the copy the
    project keeps in runs/maps/."""

    for track_id in record.track_ids:
        track = find_track(track_id)
        if track is None:
            continue
        kept = PROJECT_ROOT / "runs" / "maps" / f"{track.map_uid}.Map.Gbx"
        for path in (track.map_path, kept):
            with contextlib.suppress(OSError):
                if path and Path(path).is_file():
                    return Path(path)
    return None


def duration(value_s: float | None) -> str:
    if value_s is None:
        return "-"
    minutes = int(value_s // 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} m"


def parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


# --------------------------------------------------------------------------------------
# A new version of the trainer
# --------------------------------------------------------------------------------------

# The panel asks the website when it opens; while it stays open, again after this long.
UPDATE_CHECK_EVERY_S = 24 * 3600.0
UPDATE_WORKING = "Working ..."


def update_check_due(enabled: bool, now: float, next_check: float, occupied: bool) -> bool:
    """Whether to ask the website now which version it offers: only with the setting on,
    when it is time, and not while a look or an update is under way or just done."""

    return enabled and not occupied and now >= next_check


def update_line(update: trainer_updates.Update, installed: str) -> str:
    """The quiet line at the bottom of the window that offers a newer version."""

    have = f" (this is {installed})" if installed else ""
    notes = f"  {update.notes}" if update.notes else ""
    return f"Version {update.version} is available{have}.{notes}"


def update_refusal(running: bool, held: Sequence[str]) -> str:
    """Why the trainer cannot be updated right now; "" when it can. Its files are never
    replaced while anything trains or plays from this folder."""

    if held:
        what = ", ".join(held[:4])
    elif running:
        what = "a training or play session"
    else:
        return ""
    return (
        f"Training is running ({what}).\n\nStop it first, wait until it has saved, and "
        "press Update again. The trainer's files are not replaced while it runs."
    )


def update_question(update: trainer_updates.Update) -> str:
    """What the person agrees to before an update starts."""

    return (
        f"Version {update.version} ({trainer_updates.megabytes(update.size_bytes)}) will be "
        "downloaded from the trainer's website, checked, and put in place of this "
        "version's code.\n\n"
        "- Training must be stopped (it is). Do not start it until the update is done.\n"
        "- Your runs, your maps and this PC's setup are kept as they are.\n"
        "- The old code is kept as a backup in the folder .update; "
        f"'{launcher('UPDATE')} rollback' puts it back.\n\n"
        "Close the PANEL_LINK window first if it is open.\n\n"
        "Update now?"
    )


def update_done_text(version: str) -> str:
    """What to do once the new version is in place."""

    return (
        f"Updated to version {version}. Close this panel and open it again to use it. If "
        f"it does not start, run {launcher('SETUP')} once."
    )


def out_of_memory_words(run_root: Path, since: float | None) -> str | None:
    """What to say when training ended because the system ended the league's learner, as
    the league recorded it in its session-end record (newer than ``since``): most likely
    the PC ran out of memory (train_forever.py says so for a learner ended by SIGKILL).
    ``None`` for any other end."""

    record = read_session_end(run_root, since=since)
    outcome = str((record or {}).get("outcome", ""))
    if OUT_OF_MEMORY_WORDS not in outcome:
        return None
    return (
        "Training stopped: the system ended the league's learner, most likely because the PC "
        "ran out of memory. The league's replay is now sized to fit this PC's memory: start "
        "the league again to carry on."
    )


def update_failed_text(error: trainer_updates.UpdateError) -> str:
    """Why an update was not done, and whether the trainer's files were left alone."""

    return f"{error} The trainer's files are as they were." if error.intact else str(error)


# --------------------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------------------


class KillBlockWindow:
    """The window where the player adds, moves, sizes and removes a map's kill blocks.

    A kill block is a box where a training race ends if the car drives in (see
    ``kill_blocks.py``). The window shows the map from above with its reward line and the
    blocks, because the game does not draw them.
    """

    VIEW = 440

    def __init__(self, panel: ControlPanel, track: Track) -> None:
        self.panel = panel
        self.track = track
        self.blocks: list[KillBlock] = list(track.kill_blocks)
        self.selected: int | None = 0 if self.blocks else None
        self.car: CarPose | None = None
        self.line = read_line_points(PROJECT_ROOT / track.centerline)
        # Where the AI drives now: the fastest lap of the run on screen, if it is on this
        # map and has one.
        self.ai_path: list[tuple[float, float, float]] = []
        run = getattr(panel, "run_name", "")
        if run and run_track(run) == track.id:
            self.ai_path = read_line_points(RUNS_ROOT / run / BEST_LAP_PATH_FILE)
        self.window = tk.Toplevel(panel.root)
        self.window.title(f"Kill blocks: {track.name}")
        self.window.configure(bg=PAGE)
        self.window.geometry("1040x720")
        self.window.minsize(940, 680)
        self.window.transient(panel.root)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        # Now and once more when it is on screen: Tk can remake a window's frame as it
        # appears, and the title bar's colour belongs to the frame.
        dress_window(self.window)
        self.window.after(150, lambda: self.alive() and dress_window(self.window))
        tk.Label(
            self.window,
            text="A kill block is a box where the AI's training race ends, as in a crash, if "
            "it drives in. Put them on a route you do not want it to take; it then has to "
            "find and learn another way by itself. Blocks apply the next time training on "
            "this map starts. With the TMRL Kill Blocks plugin loaded, the game shows them "
            "too and they can be dragged and sized there; both places stay the same.",
            bg=PAGE, fg=INK_2, font=(FONT, 10), wraplength=1000, justify="left",
        ).pack(anchor="w", padx=20, pady=(16, 10))  # fmt: skip
        actions = tk.Frame(self.window, bg=PAGE)
        actions.pack(side="bottom", fill="x", padx=20, pady=(8, 14))
        styled_button(actions, "Save", self.save, BLUE).pack(side="right")
        styled_button(actions, "Close", self.close).pack(side="right", padx=(0, 8))
        self.message = tk.Label(
            actions, text="", bg=PAGE, fg=INK_2, font=(FONT, 10), wraplength=760, justify="left"
        )
        self.message.pack(side="left")
        body = tk.Frame(self.window, bg=PAGE)
        body.pack(fill="both", expand=True, padx=20)

        left = card(body, "Blocks on this map")
        left.pack(side="left", fill="y", padx=(0, 12))
        self.listbox = tk.Listbox(
            left, height=10, width=24, bg=RAISED, fg=INK, selectbackground=BLUE,
            selectforeground=INK, relief="flat", bd=6, highlightthickness=1,
            highlightbackground=GRID, font=(FONT, 10), activestyle="none", exportselection=False,
        )  # fmt: skip
        self.listbox.pack(padx=16, pady=(8, 8))
        self.listbox.bind("<<ListboxSelect>>", self._on_pick)
        styled_button(left, "Add at the car", self.add_at_car, BLUE).pack(
            fill="x", padx=16, pady=(0, 6)
        )
        styled_button(left, "Move to the car", self.move_to_car).pack(
            fill="x", padx=16, pady=(0, 6)
        )
        styled_button(left, "Add on the map", self.add_on_map).pack(
            fill="x", padx=16, pady=(0, 6)
        )
        styled_button(left, "Move on the map", self.move_on_map).pack(
            fill="x", padx=16, pady=(0, 6)
        )
        styled_button(left, "Add on the AI's detour", self.add_on_detour).pack(
            fill="x", padx=16, pady=(0, 6)
        )
        styled_button(left, "Remove", self.remove).pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(
            left,
            text="'Add at the car' puts a block where your car is in the game, lying along "
            "the way it faces. 'Add on the map' needs no game: click a spot on the map "
            "picture, and the block sits on the road there, along it. 'Add on the AI's "
            "detour' puts one where the AI's fastest lap leaves the map's line, clear of "
            "the line.",
            bg=SURFACE, fg=MUTED, font=(FONT, 9), wraplength=200, justify="left",
        ).pack(anchor="w", padx=16, pady=(2, 14))  # fmt: skip

        middle = card(body, "The selected block")
        middle.pack(side="left", fill="y", padx=(0, 12))
        self.form: dict[str, tk.StringVar] = {}
        for field, label in FORM_FIELDS:
            row = tk.Frame(middle, bg=SURFACE)
            tk.Label(row, text=label, bg=SURFACE, fg=INK, font=(FONT, 10)).pack(side="left")
            self.form[field] = tk.StringVar()
            entry = styled_entry(row, self.form[field], 14 if field == "name" else 9)
            entry.pack(side="right", padx=(12, 0))
            entry.bind("<Return>", lambda _event: self.apply())
            entry.bind("<FocusOut>", lambda _event: self.apply(quiet=True))
            row.pack(fill="x", padx=16, pady=(6, 0))
        tk.Label(
            middle,
            text="Length runs along the direction, width across it. Direction 0 points "
            "along +Z, 90 along +X. Press Enter to see a change in the picture.",
            bg=SURFACE, fg=MUTED, font=(FONT, 9), wraplength=250, justify="left",
        ).pack(anchor="w", padx=16, pady=(10, 14))  # fmt: skip

        right = card(body, "The map from above")
        right.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(
            right, width=self.VIEW, height=self.VIEW, bg=RAISED, highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True, padx=16, pady=(8, 6))
        self.canvas.bind("<Configure>", lambda _event: self._draw())
        self.canvas.bind("<Button-1>", self._on_map_click)
        # "add" or "move" while waiting for a click on the map; the drawing's scale for it.
        self.placing: str | None = None
        self.view: PlanView | None = None
        tk.Label(
            right,
            text="Grey: the map's own line. Orange: a lap by the AI of the run on screen. "
            "Red: kill blocks. Blue: your car, when read.",
            bg=SURFACE, fg=MUTED, font=(FONT, 9), wraplength=440, justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 12))  # fmt: skip
        self._refresh()

    # ---------------------------------------------------------------- state and drawing

    def alive(self) -> bool:
        try:
            return bool(self.window.winfo_exists())
        except tk.TclError:
            return False

    def lift(self) -> None:
        self.window.lift()
        self.window.focus_force()

    def close(self) -> None:
        if self.alive():
            self.window.destroy()

    def say(self, text: str, *, error: bool = False) -> None:
        self.message.configure(text=text, fg=CRITICAL if error else INK_2)

    def show_track(self, track: Track, note: str) -> None:
        """Show the map's blocks as they are now (they were changed in the game)."""

        self.track = track
        self.blocks = list(track.kill_blocks)
        if self.selected is not None and self.selected >= len(self.blocks):
            self.selected = len(self.blocks) - 1 if self.blocks else None
        elif self.selected is None and self.blocks:
            self.selected = 0
        self._refresh()
        self.say(note)

    def _refresh(self) -> None:
        """Show the list, the selected block's values and the picture."""

        self.listbox.delete(0, "end")
        for block in self.blocks:
            self.listbox.insert("end", f"{block.name}  ({block.length_m:g} x {block.width_m:g} m)")
        if self.selected is not None:
            self.listbox.selection_set(self.selected)
            for field, text in form_values(self.blocks[self.selected]).items():
                self.form[field].set(text)
        else:
            for variable in self.form.values():
                variable.set("")
        self._draw()

    def _draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        points = [(x, z) for x, _y, z in self.line + self.ai_path]
        for block in self.blocks:
            points.extend(block_corners(block))
        if self.car is not None:
            points.append((self.car.position[0], self.car.position[2]))
        if not points:
            canvas.create_text(
                width / 2, height / 2, text="No line for this map", fill=MUTED, font=(FONT, 10)
            )
            return
        view = PlanView.fit(points, width, height)
        self.view = view
        if len(self.line) > 1:
            flat = [value for x, _y, z in self.line for value in view.place(x, z)]
            canvas.create_line(*flat, fill=INK_2, width=2)
            start = view.place(self.line[0][0], self.line[0][2])
            canvas.create_text(
                start[0] + 8, start[1] - 10, text="start", fill=MUTED, font=(FONT, 8), anchor="w"
            )
        if len(self.ai_path) > 1:
            flat = [value for x, _y, z in self.ai_path for value in view.place(x, z)]
            canvas.create_line(*flat, fill=ORANGE, width=2)
        for index, block in enumerate(self.blocks):
            chosen = index == self.selected
            flat = [value for x, z in block_corners(block) for value in view.place(x, z)]
            canvas.create_polygon(
                *flat, outline=CRITICAL, width=3 if chosen else 1,
                fill=CRITICAL if chosen else "", stipple="gray50" if chosen else "",
            )  # fmt: skip
            at = view.place(block.center[0], block.center[2])
            canvas.create_text(at[0], at[1], text=block.name, fill=INK, font=(FONT, 8))
        if self.car is not None:
            x, z = view.place(self.car.position[0], self.car.position[2])
            fx, fz = self.car.forward[0], self.car.forward[2]
            canvas.create_oval(x - 5, z - 5, x + 5, z + 5, fill=BLUE, outline="")
            canvas.create_line(x, z, x + 18 * fx, z + 18 * fz, fill=BLUE, width=2, arrow="last")

    # ---------------------------------------------------------------- editing

    def apply(self, *, quiet: bool = False) -> bool:
        """Take the values typed for the selected block. False when they are not usable."""

        if self.selected is None:
            return True
        try:
            block = block_from_form({field: var.get() for field, var in self.form.items()})
        except KillBlockError as exc:
            if not quiet:
                self.say(str(exc), error=True)
            return False
        if block != self.blocks[self.selected]:
            self.blocks[self.selected] = block
            index = self.selected
            self.listbox.delete(index)
            self.listbox.insert(index, f"{block.name}  ({block.length_m:g} x {block.width_m:g} m)")
            self.listbox.selection_set(index)
            self._draw()
            self.say("Changed. Press Save to keep it.")
        return True

    def _on_pick(self, _event: Any = None) -> None:
        picked = self.listbox.curselection()
        if not picked or picked[0] == self.selected:
            return
        if not self.apply():
            self.listbox.selection_clear(0, "end")
            if self.selected is not None:
                self.listbox.selection_set(self.selected)
            return
        self.selected = int(picked[0])
        self._refresh()

    def remove(self) -> None:
        if self.selected is None:
            return
        gone = self.blocks.pop(self.selected)
        self.selected = min(self.selected, len(self.blocks) - 1) if self.blocks else None
        self._refresh()
        self.say(f"Removed '{gone.name}'. Press Save to keep it that way.")

    def add_at_car(self) -> None:
        if len(self.blocks) >= MAX_KILL_BLOCKS:
            self.say(f"A map can have at most {MAX_KILL_BLOCKS} kill blocks.", error=True)
            return
        if not self.apply():
            return
        self.say("Reading where your car is in the game ...")
        self.panel.request_car_pose(self._add_here)

    def move_to_car(self) -> None:
        if self.selected is None:
            self.say("Pick a block to move first, or use 'Add at the car'.", error=True)
            return
        if not self.apply():
            return
        self.say("Reading where your car is in the game ...")
        self.panel.request_car_pose(self._move_here)

    def _road_points(self) -> list[tuple[float, float, float]]:
        """Where a block picked on the map takes its height and way from: the map's line, or
        else the lap of the AI shown (a map added with no lap may have only that)."""

        return self.line if len(self.line) > 1 else self.ai_path

    def add_on_map(self) -> None:
        if len(self.blocks) >= MAX_KILL_BLOCKS:
            self.say(f"A map can have at most {MAX_KILL_BLOCKS} kill blocks.", error=True)
            return
        if not self.apply():
            return
        if len(self._road_points()) < 2:
            self.say(
                "This map has no line to place a block by yet; use 'Add at the car'.", error=True
            )
            return
        self.placing = "add"
        self.canvas.configure(cursor="crosshair")
        self.say("Click on the map picture where the block should go.")

    def move_on_map(self) -> None:
        if self.selected is None:
            self.say("Pick a block to move first, or use 'Add on the map'.", error=True)
            return
        if not self.apply():
            return
        if len(self._road_points()) < 2:
            self.say("This map has no line to place a block by yet.", error=True)
            return
        self.placing = "move"
        self.canvas.configure(cursor="crosshair")
        self.say(f"Click on the map picture where '{self.blocks[self.selected].name}' should go.")

    def add_on_detour(self) -> None:
        """A block where the AI's fastest lap (of the run on screen) leaves the map's line,
        as large as fits clear of the line (detour.line_departures): the first such stretch
        that no block closes yet."""

        if len(self.blocks) >= MAX_KILL_BLOCKS:
            self.say(f"A map can have at most {MAX_KILL_BLOCKS} kill blocks.", error=True)
            return
        if not self.apply():
            return
        if len(self.line) < 2 or len(self.ai_path) < 40:
            self.say(
                "This needs the map's line and a finished lap by the AI of the run on screen "
                "(choose the run on this map in Settings).",
                error=True,
            )
            return
        points, line = np.asarray(self.ai_path, dtype=float), np.asarray(self.line, dtype=float)
        try:
            found = lap_departures(points, line, name=next_block_name(self.blocks))
        except DetourError as exc:
            self.say(str(exc), error=True)
            return
        if not found:
            self.say(
                "The AI's fastest lap keeps to the map's line: no stretch of it is over 15 m "
                "from the line, so there is no detour to close."
            )
            return
        for away in found:
            stretch = points[away.start : away.end + 1]
            if any(path_enters(block, stretch) for block in self.blocks):
                continue  # a block closes this one already
            if away.block is None:
                self.say(
                    f"The AI's lap is {away.describe()}, but no block fits there clear of the "
                    "line. Place one by hand with 'Add on the map' if you want it closed.",
                    error=True,
                )
                return
            block = away.block
            self.blocks.append(block)
            self.selected = len(self.blocks) - 1
            self._refresh()
            self.say(
                f"Added '{block.name}' where the AI's lap is {away.describe()}: "
                f"{block.length_m:g} x {block.width_m:g} m, clear of the line. Keep it only if "
                "that way is slower than yours: press Save, then Stop and Start training."
            )
            return
        self.say("Every stretch where the AI's lap leaves the line has a block on it already.")

    def _on_map_click(self, event: Any) -> None:
        mode, self.placing = self.placing, None
        if mode is None or self.view is None:
            return
        self.canvas.configure(cursor="")
        x, z = self.view.unplace(float(event.x), float(event.y))
        if mode == "move" and self.selected is not None:
            old = self.blocks[self.selected]
            moved = block_on_map(
                old.name, x, z, self._road_points(),
                length_m=old.length_m, width_m=old.width_m, height_m=old.height_m,
            )  # fmt: skip
            if moved is None:
                return
            self.blocks[self.selected] = moved
            self._refresh()
            self.say(f"Moved '{moved.name}' there. Press Save to keep it.")
            return
        block = block_on_map(next_block_name(self.blocks), x, z, self._road_points())
        if block is None:
            return
        self.blocks.append(block)
        self.selected = len(self.blocks) - 1
        self._refresh()
        self.say(
            f"Added '{block.name}' there: {block.length_m:g} m long, {block.width_m:g} m wide, "
            "on the road and along it. Change its size or direction on the left, then press "
            "Save."
        )

    def _pose(self, result: CarPose | str) -> CarPose | None:
        """The car's pose if it was read and the game is on this map; else says why not."""

        if not self.alive():
            return None
        if isinstance(result, str):
            self.say(f"Could not read the car: {result}.", error=True)
            return None
        if result.map_uid_fingerprint != self.track.map_uid_fingerprint:
            self.say(
                f"The game is on another map. Load {self.track.name} and try again.", error=True
            )
            return None
        self.car = result
        return result

    def _add_here(self, result: CarPose | str) -> None:
        pose = self._pose(result)
        if pose is None:
            return
        block = block_at_car(next_block_name(self.blocks), pose.position, pose.forward)
        self.blocks.append(block)
        self.selected = len(self.blocks) - 1
        self._refresh()
        self.say(
            f"Added '{block.name}' at your car: {block.length_m:g} m long, {block.width_m:g} m "
            "wide. Change its size on the left, then press Save."
        )

    def _move_here(self, result: CarPose | str) -> None:
        pose = self._pose(result)
        if pose is None or self.selected is None:
            return
        old = self.blocks[self.selected]
        moved = block_at_car(
            old.name, pose.position, pose.forward,
            length_m=old.length_m, width_m=old.width_m, height_m=old.height_m,
        )  # fmt: skip
        self.blocks[self.selected] = moved
        self._refresh()
        self.say(f"Moved '{moved.name}' to your car. Press Save to keep it.")

    def save(self) -> None:
        if not self.apply():
            return
        try:
            blocks = kill_blocks_from_json([block.to_json() for block in self.blocks])
            current = find_track(self.track.id) or self.track
            self.track = dataclasses.replace(current, kill_blocks=blocks)
            write_track(TRACKS_ROOT, self.track)
        except (KillBlockError, TrackError, OSError) as exc:
            self.say(f"Not saved: {exc}", error=True)
            return
        self.blocks = list(blocks)
        self._refresh()
        count = len(blocks)
        text = (
            f"Saved {count} kill block{'' if count == 1 else 's'} for {self.track.name}. "
            "They apply the next time training on this map starts."
            if count
            else f"Saved: {self.track.name} has no kill blocks."
        )
        warnings = line_warnings(blocks, self.line)
        if warnings:
            text += " Careful: " + " ".join(warnings)
        self.say(text, error=bool(warnings))
        self.panel.kill_blocks_saved(self.track, count)


class ControlPanel:
    def __init__(self, root: tk.Tk, *, hotkeys: bool = True) -> None:
        self.root = root
        self.settings = PanelSettings.from_json(load_panel_file().get("settings"))
        self.run_name = self.settings.run_name
        self.run_root = RUNS_ROOT / self.run_name
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._sending_to_tick = False  # a Send to TICK on its way (Maps page)
        # The run on screen's files, read in full on a worker thread first (_load_monitor):
        # the run being read and the run wanted on screen, while a read is under way.
        self.monitor = LeagueRunMonitor(self.run_root)
        self._monitor_reading: Path | None = None
        self._monitor_wanted: Path | None = None
        self._load_monitor()
        self.child: subprocess.Popen[bytes] | None = None
        self.child_kind: str | None = None
        # The run the child was started for: the one Stop acts on, also while the dashboard
        # shows a step of it (IQN + SAC's leagues before its last step).
        self.child_run: str | None = None
        self._next_handover_look = 0.0
        self.child_exit: int | None = None
        # Sessions of this folder's trainer started outside the panel, and sessions of another
        # copy of the trainer (another folder) on this PC: never the panel's own to stop.
        self.external: list[tuple[int, str, str]] = []
        self.others: list[TrainerProcess] = []
        self._others_said: set[tuple[str, str, str]] = set()  # the other sessions told about
        self._tick_error = ""  # the last error the refresh wrote to the error log
        # (map, PB) of a run on screen that was started outside the panel. The settings
        # keep the map and run chosen here; only what is shown follows the other run.
        self._outside: tuple[str, float] | None = None
        self._outside_seen = 0.0  # when that run was last seen training
        self.stop_requested_at: float | None = None
        self.closing = False
        self.log_offset: int | None = None
        self.last_log_line = ""
        self.hotkeys_allowed = hotkeys
        self.hotkeys: GlobalHotkeys | None = None
        self._next_external_scan = 0.0
        self._next_data_poll = 0.0
        self._next_map_poll = 0.0
        self._charts_stale = True  # there is data the charts do not show yet
        self._next_chart_draw = 0.0
        self.game_map = GameMapWatcher()
        self._map_note = ""  # the last thing said about the game's map, to say it once
        self._capture: Any | None = None  # a lap being recorded for a map with no track yet
        self._capture_uid = ""
        self._capture_finish: Any | None = None  # that map's finish triggers
        self._kill_window: KillBlockWindow | None = None
        self._kill_files_seen: tuple[Any, ...] = ()  # what the last look at the files saw
        self.page = "dashboard"
        # The learner's own charts (critic value and loss) in place of the speed chart.
        self.learning_charts = load_panel_file().get("learning_charts") is True
        self._lap_seen: tuple[Any, ...] | None = None  # the lap files the map view shows
        self._steps = StepTracker()  # when the champion of the run on screen got faster
        # The Maps and Tests pages read many folders: a thread does, at most one at a time.
        self._scanning: set[str] = set()
        # What the Maps and Tests pages show now: a look that finds the same is not redrawn
        # (redrawing a whole page every minute made it flash).
        self._page_shown: dict[str, Any] = {}
        self._next_scan: dict[str, float] = {"maps": 0.0, "tests": 0.0}
        # A newer version of the trainer: the one the website offers, and how far an
        # update has got ("", "offered", "working", "done" or "failed").
        self._update: trainer_updates.Update | None = None
        self._update_state = ""
        self._update_looking = False  # the website is being asked right now
        self._update_problem_said = False  # a failed look is mentioned once, not daily
        self._next_update_check = 0.0
        # The website link (PANEL_LINK): its programs as last seen (None: not looked yet),
        # and a count that a click raises so an older look cannot undo what it did.
        self._link_pids: list[int] | None = None
        self._link_looking = False
        self._link_generation = 0
        self._next_link_look = 0.0
        self._link_shown = ""
        # TICK: whether it answered at the last look (None: not looked yet), and when the
        # panel last opened it.
        self._tick_up: bool | None = None
        self._tick_looking = False
        self._next_tick_look = 0.0
        self._tick_opened_at: float | None = None
        self._tick_shown = ""
        self._build()
        self._start_hotkeys()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(200, self._tick)

    # ================================================================ layout

    def _build(self) -> None:
        root = self.root
        root.title(APP_TITLE)
        root.configure(bg=PAGE)
        root.minsize(1280, 760)
        choose_fonts(root)
        dress_window(root)
        self._build_app_bar()
        self.footer = tk.Frame(root, bg=PAGE)
        self.footer.pack(side="bottom", fill="x", padx=20, pady=(6, 10))
        self.hotkey_hint = tk.Label(self.footer, text="", bg=PAGE, fg=INK_2, font=(FONT, 9))
        self.hotkey_hint.pack(side="left")
        # Whether TICK answers; while it does not, a click opens it.
        self.tick_button = RoundButton(
            self.footer, "Looking for TICK ...", self.open_tick, RAISED, fg=INK_2, size=9,
            pad_x=12, pad_y=4,
        )  # fmt: skip
        self.tick_button.pack(side="left", padx=(14, 0))
        self.pb_hint = tk.Label(self.footer, text="", bg=PAGE, fg=MUTED, font=(FONT, 9))
        self.pb_hint.pack(side="right")
        # The website link: shows whether it is on, and turns it on (or off) with a click.
        self.link_button = RoundButton(
            self.footer, LINK_OFF_TEXT, self.toggle_website_link, RAISED, fg=INK_2, size=9,
            pad_x=12, pad_y=4,
        )  # fmt: skip
        self.link_button.pack(side="right", padx=(0, 10))  # the charts button goes left of it
        self.charts_button = RoundButton(
            self.footer, "Show learning charts", self.toggle_learning_charts, RAISED,
            fg=INK_2, size=9, pad_x=12, pad_y=4,
        )  # fmt: skip
        self.charts_button.pack(side="right", padx=(0, 14))
        # One quiet line above the footer, shown only while there is a newer version of
        # the trainer to tell about (see _show_update).
        self.update_bar = tk.Frame(root, bg=PAGE)
        self.update_label = tk.Label(
            self.update_bar, text="", bg=PAGE, fg=INK_2, font=(FONT, 9), justify="left",
            anchor="w", wraplength=1000,
        )  # fmt: skip
        self.update_label.pack(side="left")
        self.update_button = RoundButton(
            self.update_bar, "Update", self.update_now, RAISED, fg=INK, size=9, pad_x=12,
            pad_y=4,
        )  # fmt: skip
        self.pages = tk.Frame(root, bg=PAGE)
        self.pages.pack(fill="both", expand=True)
        self.dashboard = tk.Frame(self.pages, bg=PAGE)
        self.maps_page = ScrollPage(self.pages)
        self.tests_page = ScrollPage(self.pages)
        self.settings_page = tk.Frame(self.pages, bg=PAGE)
        self.advanced_page = tk.Frame(self.pages, bg=PAGE)
        self.page_frames: dict[str, tk.Frame] = {
            "dashboard": self.dashboard,
            "maps": self.maps_page,
            "tests": self.tests_page,
            "settings": self.settings_page,
            "advanced": self.advanced_page,
        }
        self._build_dashboard(self.dashboard)
        self._build_settings(self.settings_page)
        self._build_advanced(self.advanced_page)
        self._show_maps(None)
        self._show_tests(None)
        self._show_page("dashboard")
        self._refresh_footer()

    def _build_app_bar(self) -> None:
        bar = tk.Frame(self.root, bg=PAGE)
        bar.pack(fill="x", padx=20, pady=(16, 10))
        self.app_bar = bar
        self._tight_tabs = False  # smaller tabs, for a window too narrow for the bar
        bar.bind("<Configure>", lambda _event: self._fit_app_bar())
        logo_widget(bar).pack(side="left")
        names = tk.Frame(bar, bg=PAGE)
        names.pack(side="left", padx=(12, 28))
        self.app_names = names
        self.app_title = tk.Label(
            names, text="Trackmania AI", bg=PAGE, fg=INK, font=(FONT_BOLD, 16)
        )
        self.app_title.pack(anchor="w")
        self.subtitle = tk.Label(names, text="", bg=PAGE, fg=MUTED, font=(FONT, 9))
        self.subtitle.pack(anchor="w")
        self._subtitle_text = ""  # all of it; the label may show it ended early
        self._subtitle_fit: str | None = None  # a fit of the subtitle waiting to run
        tabs = tk.Frame(bar, bg=PAGE)
        tabs.pack(side="left")
        self.tab_widgets: dict[str, RoundButton] = {}
        for key, text in (
            ("dashboard", "Dashboard"),
            ("maps", "Maps"),
            ("tests", "Tests"),
            ("settings", "Settings"),
            ("advanced", "Advanced"),
        ):
            tab = RoundButton(
                tabs, text, lambda page=key: self._show_page(page), PAGE, fg=MUTED, size=11,
                pad_x=16, pad_y=7,
            )  # fmt: skip
            tab.pack(side="left", padx=(0, 6))
            self.tab_widgets[key] = tab
        buttons = tk.Frame(bar, bg=PAGE)
        buttons.pack(side="right")
        self.start_button = styled_button(buttons, "Start training", self.start_training, BLUE)
        self.stop_button = styled_button(buttons, "Stop", self.request_stop)
        self.play_button = styled_button(buttons, "Play champion", self.start_play)
        self.brute_button = styled_button(buttons, "Brute force", self.start_brute_force)
        self.auto_button = styled_button(buttons, "Auto TAS", self.start_auto_tas)
        for button in (
            self.start_button, self.stop_button, self.play_button, self.brute_button,
            self.auto_button,
        ):  # fmt: skip
            button.pack(side="right", padx=(8, 0))
        self.pill = StatusPill(bar)
        self.pill.pack(side="right", padx=(0, 14))

    # The tabs as they are drawn: (text size, side padding, gap after the names), roomy and
    # tight. The tight ones leave the status and the buttons their room on a small screen.
    TAB_LOOKS: ClassVar[dict[bool, tuple[int, int, int]]] = {False: (11, 16, 28), True: (10, 9, 10)}

    def _fit_app_bar(self) -> None:
        """Make the tabs smaller while the app bar does not fit the window, and roomy again
        once it would fit with them roomy; then end the subtitle early if it still does not
        fit, so the status and the buttons keep their room."""

        width = self.app_bar.winfo_width()
        if width <= 1 or not getattr(self, "tab_widgets", None):
            return
        # As wide as the bar would be with all of the subtitle shown.
        needed = self.app_bar.winfo_reqwidth() - self.app_names.winfo_reqwidth()
        needed += max(self.app_title.winfo_reqwidth(), self._subtitle_width(self._subtitle_text))
        if self._tight_tabs:
            needed += self._tabs_width(False) - self._tabs_width(True)
        tight = needed > width
        if tight != self._tight_tabs:
            self._tight_tabs = tight
            size, pad_x, gap = self.TAB_LOOKS[tight]
            for tab in self.tab_widgets.values():
                tab.resize(size=size, pad_x=pad_x)
            self.app_names.pack_configure(padx=(12, gap))
        # A moment later, once the bar has taken the tabs' new size.
        if self._subtitle_fit is not None:
            self.root.after_cancel(self._subtitle_fit)
        self._subtitle_fit = self.root.after(60, self._fit_subtitle)

    def _subtitle_width(self, text: str) -> int:
        label = self.subtitle
        font = tkfont.Font(font=label.cget("font"))
        return font.measure(text) + label.winfo_reqwidth() - font.measure(label.cget("text"))

    def _fit_subtitle(self) -> None:
        """Show all of the subtitle where the bar has room for it, else as much of its start
        as fits, ended with "…"."""

        self._subtitle_fit = None
        width = self.app_bar.winfo_width()
        if width <= 1:
            return
        label = self.subtitle
        shown, full = label.cget("text"), self._subtitle_text
        others = self.app_bar.winfo_reqwidth() - self.app_names.winfo_reqwidth()
        room = width - others
        text = full
        if self._subtitle_width(full) > room:
            font = tkfont.Font(font=label.cget("font"))
            room -= self._subtitle_width("")
            low, high = 0, len(full)
            while low < high:  # the longest start of it that fits with "…"
                middle = (low + high + 1) // 2
                if font.measure(full[:middle].rstrip(" ·") + "…") <= room:
                    low = middle
                else:
                    high = middle - 1
            text = full[:low].rstrip(" ·") + "…" if low else ""
        if text != shown:
            label.configure(text=text)

    def _tabs_width(self, tight: bool) -> int:
        size, pad_x, gap = self.TAB_LOOKS[tight]
        font = tkfont.Font(family=FONT_BOLD, size=size)
        return gap + sum(
            font.measure(str(tab.cget("text"))) + 2 * pad_x for tab in self.tab_widgets.values()
        )

    def _show_page(self, page: str) -> None:
        self.page = page
        for frame in self.page_frames.values():
            frame.pack_forget()
        self.page_frames[page].pack(fill="both", expand=True)
        for key, tab in self.tab_widgets.items():
            active = key == page
            # The page on show is a filled pill; the others are plain words until pointed at.
            tab.configure(bg=mix(BLUE, PAGE, 0.78) if active else PAGE, fg=INK if active else MUTED)
        # The button that swaps the lower chart belongs to the dashboard.
        if page == "dashboard":
            self.charts_button.pack(side="right", padx=(0, 14))
        else:
            self.charts_button.pack_forget()
        if page == "settings":
            self._load_settings_form()
        elif page == "advanced":
            self._load_advanced_form()
        elif page in self._next_scan:
            self._scan_page(page, force=True)

    def _build_dashboard(self, page: tk.Frame) -> None:
        top = tk.Frame(page, bg=PAGE)
        top.pack(fill="x", padx=20)
        top.grid_columnconfigure(0, weight=3, uniform="top")
        top.grid_columnconfigure(1, weight=2, uniform="top")

        hero = card(top, "Road to your PB")
        hero.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        row = tk.Frame(hero, bg=SURFACE)
        row.pack(fill="x", padx=16, pady=(4, 0))
        self.hero_time = tk.Label(row, text="-", bg=SURFACE, fg=INK, font=(NUMBER_FONT, 30))
        self.hero_time.pack(side="left")
        self.hero_delta = tk.Label(row, text="", bg=SURFACE, fg=INK_2, font=(FONT, 11))
        self.hero_delta.pack(side="left", padx=(14, 0), pady=(10, 0))
        self.hero_bar = ProgressBar(hero, height=12, color=ORANGE)
        self.hero_bar.pack(fill="x", padx=16, pady=(8, 2))
        ends = tk.Frame(hero, bg=SURFACE)
        ends.pack(fill="x", padx=16, pady=(0, 6))
        self.hero_start = tk.Label(ends, text="", bg=SURFACE, fg=MUTED, font=(FONT, 9))
        self.hero_start.pack(side="left")
        self.hero_pb = tk.Label(ends, text="", bg=SURFACE, fg=MUTED, font=(FONT, 9))
        self.hero_pb.pack(side="right")
        # How it is going, in words: a light with its meaning written next to it.
        trend = tk.Frame(hero, bg=SURFACE)
        trend.pack(fill="x", padx=16, pady=(0, 12))
        self.trend_light = tk.Canvas(
            trend, width=12, height=12, bg=SURFACE, highlightthickness=0, bd=0
        )
        self.trend_light.pack(side="left", padx=(0, 6))
        self.trend_label = tk.Label(trend, text="", bg=SURFACE, fg=INK_2, font=(FONT, 9))
        self.trend_label.pack(side="left")

        session = card(top, "This session")
        session.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        srow = tk.Frame(session, bg=SURFACE)
        srow.pack(fill="x", padx=16, pady=(4, 0))
        self.session_time = tk.Label(srow, text="-", bg=SURFACE, fg=INK, font=(NUMBER_FONT, 21))
        self.session_time.pack(side="left")
        self.session_detail = tk.Label(srow, text="", bg=SURFACE, fg=INK_2, font=(FONT, 10))
        self.session_detail.pack(side="left", padx=(12, 0), pady=(6, 0))
        self.limit_label = tk.Label(session, text="", bg=SURFACE, fg=INK_2, font=(FONT, 9))
        self.limit_label.pack(anchor="w", padx=16, pady=(6, 0))
        self.limit_bar = ProgressBar(session, height=8)
        self.limit_bar.pack(fill="x", padx=16, pady=(2, 0))
        self.test_label = tk.Label(session, text="", bg=SURFACE, fg=INK_2, font=(FONT, 9))
        self.test_label.pack(anchor="w", padx=16, pady=(6, 0))
        self.test_bar = ProgressBar(session, height=8, color=ORANGE)
        self.test_bar.pack(fill="x", padx=16, pady=(2, 14))

        tiles = tk.Frame(page, bg=PAGE)
        tiles.pack(fill="x", padx=20, pady=(12, 0))
        names = [
            ("Training laps", BLUE),
            ("Recent average", CYAN),
            ("Fastest lap", GOOD),
            ("Training speed", VIOLET),
            ("Champion tests", ORANGE),
            ("Learning", WARNING),
        ]
        self.tiles = {}
        for column, (name, accent) in enumerate(names):
            tile = Tile(tiles, name, accent)
            tile.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 10, 0))
            tiles.grid_columnconfigure(column, weight=1, uniform="tiles")
            self.tiles[name] = tile

        log_frame = tk.Frame(page, bg=SURFACE, highlightthickness=1, highlightbackground=GRID)
        round_corners(log_frame)
        log_frame.pack(side="bottom", fill="x", padx=20, pady=(0, 2))
        self.log = tk.Text(
            log_frame, height=6, bg=SURFACE, fg=INK_2, insertbackground=INK, bd=0,
            font=(MONO, 9), wrap="none", padx=12, pady=8, takefocus=0,
        )  # fmt: skip
        self.log.tag_configure("error", foreground=CRITICAL)
        self.log.pack(fill="x")
        self.log.configure(state="disabled")

        charts = tk.Frame(page, bg=PAGE)
        charts.pack(fill="both", expand=True, padx=20, pady=12)
        self.lap_chart = Chart(
            charts,
            title="Lap times",
            subtitle="band: most training laps   line: the middle lap   lower is faster",
            y_format=lambda value: race_time(value, 2),
            x_label=lambda value: f"Training lap {value:,.0f}",
            empty_text="Lap times appear here after the first finished training lap.",
            focus=True,
        )
        self.test_chart = Chart(
            charts,
            title="Champion tests",
            subtitle="test-lap average per block",
            y_format=lambda value: race_time(value, 2),
            x_label=lambda value: f"Test block {value:,.0f}",
            empty_text="The first test runs after the set number of training laps.",
            focus=True,
        )
        self.test_chart.annotation_names = {
            PROMOTED_GLYPH: "Promoted to champion",
            ROLLBACK_GLYPH: "Rolled back to champion",
        }
        # The learner's own two charts share one place with the speed chart: the footer's
        # button swaps them (most days the speed of the lap says more).
        self.learning_frame = tk.Frame(charts, bg=PAGE)
        self.q_chart = Chart(
            self.learning_frame,
            title="Critic value",
            subtitle="average Q",
            y_format=lambda value: f"{value:.1f}",
            x_label=lambda value: f"Training lap {value:,.0f}",
        )
        self.loss_chart = Chart(
            self.learning_frame,
            title="Critic loss",
            subtitle="quantile loss",
            y_format=lambda value: f"{value:.3f}",
            x_label=lambda value: f"Training lap {value:,.0f}",
        )
        self.q_chart.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.loss_chart.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        for column in (0, 1):
            self.learning_frame.grid_columnconfigure(column, weight=1, uniform="learning")
        self.learning_frame.grid_rowconfigure(0, weight=1)
        self.speed_chart = Chart(
            charts,
            title="Speed along the fastest lap",
            subtitle="by seconds into the lap   the dips are its corners",
            y_format=lambda value: f"{value:.0f} km/h",
            x_label=lambda value: f"{race_time(value, 2)} into the lap",
            empty_text="The speed of the fastest lap appears here once a lap is finished.",
        )
        self.lap_view = LapView(charts)
        self.lap_chart.grid(
            row=0, column=0, columnspan=2, sticky="nsew", padx=(0, 6), pady=(0, 12)
        )
        self.test_chart.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.lap_view.grid(row=0, column=2, rowspan=2, sticky="nsew", padx=(6, 0))
        # "uniform" keeps the columns' share of the width whatever is inside them.
        for column, weight in ((0, 7), (1, 7), (2, 8)):
            charts.grid_columnconfigure(column, weight=weight, uniform="charts")
        charts.grid_rowconfigure(0, weight=5)
        charts.grid_rowconfigure(1, weight=4)
        self._place_lower_chart()

    def _place_lower_chart(self) -> None:
        """Show the speed chart, or the learner's two charts in its place."""

        self.speed_chart.grid_forget()
        self.learning_frame.grid_forget()
        shown = self.learning_frame if self.learning_charts else self.speed_chart
        shown.grid(row=1, column=1, sticky="nsew", padx=6)
        if hasattr(self, "charts_button"):
            self.charts_button.configure(
                text="Show the speed chart" if self.learning_charts else "Show learning charts"
            )

    def toggle_learning_charts(self) -> None:
        self.learning_charts = not self.learning_charts
        save_panel_file(learning_charts=self.learning_charts)
        self._place_lower_chart()
        self._charts_stale, self._next_chart_draw = True, 0.0

    def _refresh_lap(self) -> None:
        """Draw the fastest lap of the run on screen, when it, the map's line or the map's
        kill blocks have changed since they were last drawn."""

        def stamp(path: Path) -> int | None:
            try:
                return path.stat().st_mtime_ns
            except OSError:
                return None

        lap_path = self.run_root / BEST_LAP_PATH_FILE
        track_id = self._shown_track()
        seen = (
            self.run_name,
            stamp(lap_path),
            track_id,
            stamp(TRACKS_ROOT / track_id / "track.json"),
            self._shown_pb(),
        )
        if seen == self._lap_seen:
            return
        self._lap_seen = seen
        track = find_track(track_id)
        line = read_line_points(PROJECT_ROOT / track.centerline) if track is not None else []
        lap = read_lap(lap_path)
        self.lap_view.set_data(
            lap, line, () if track is None else track.kill_blocks,
            self._shown_pb(),
        )  # fmt: skip
        self.speed_chart.set_data(
            [] if lap is None else [Series("Fastest lap", ORANGE, lap.speed_trace())]
        )

    def _refresh_trend(self, live: bool, has_champion: bool) -> None:
        """One line under the PB bar on how the champion is moving."""

        steps = self._steps.take(
            self.monitor.tests, lambda test: (test.at_s, test.standing_champion_s)
        )
        stall = (
            self.settings.limits().polish_after_stall_minutes
            if league_size(self.run_name)
            else None
        )
        trend = champion_trend(
            steps, time.time(), running=live, has_champion=has_champion, stall_minutes=stall
        )
        color = {"improving": GOOD, "slowing": WARNING, "stuck": CRITICAL}.get(trend.state, MUTED)
        self.trend_label.configure(text=trend.text)
        self.trend_light.delete("all")
        if trend.text:
            self.trend_light.create_oval(2, 2, 10, 10, fill=color, outline="")

    # ================================================================ maps and tests pages

    def _scan_page(self, page: str, *, force: bool = False) -> None:
        """Read what the Maps or the Tests page shows. A thread does it: it is hundreds of
        small files, and the window must not wait for them."""

        now = time.monotonic()
        if page in self._scanning or (not force and now < self._next_scan[page]):
            return
        self._scanning.add(page)
        self._next_scan[page] = now + 60.0

        def work() -> None:
            try:
                result: Any = (
                    map_records(
                        tracks(), scan_runs(PROJECT_ROOT), PROJECT_ROOT, pbs=player_pbs()
                    )
                    if page == "maps"
                    else scan_queues(PROJECT_ROOT)
                )
            except Exception as exc:  # the page says so; the panel carries on
                result = f"{type(exc).__name__}: {exc}"
            self.events.put((f"{page}_read", result))

        threading.Thread(target=work, name=f"panel-{page}", daemon=True).start()

    def _page_head(self, page: ScrollPage, title: str, note: str) -> None:
        page.clear()
        head = tk.Frame(page.body, bg=PAGE)
        head.pack(fill="x", padx=20, pady=(2, 10))
        tk.Label(head, text=title, bg=PAGE, fg=INK, font=(FONT_BOLD, 13)).pack(anchor="w")
        tk.Label(
            head, text=note, bg=PAGE, fg=MUTED, font=(FONT, 9), wraplength=1200, justify="left"
        ).pack(anchor="w", pady=(2, 0))

    def _table(
        self,
        master: tk.Misc,
        heads: Sequence[str],
        rows: Sequence[Sequence[tuple[str, str] | str]],
        *,
        weights: Sequence[int] = (),
    ) -> tk.Frame:
        """A plain table on a card: muted headings, a thin line between rows. A cell is
        its words, or (words, colour)."""

        grid = tk.Frame(master, bg=SURFACE)
        for column, head in enumerate(heads):
            tk.Label(
                grid, text=head.upper(), bg=SURFACE, fg=MUTED, font=(FONT_BOLD, 8), anchor="w"
            ).grid(row=0, column=column, sticky="w", padx=(0, 26), pady=(0, 6))
            # "uniform": the columns of every table on a page line up under each other.
            grid.grid_columnconfigure(
                column, weight=weights[column] if column < len(weights) else 1, uniform="table"
            )
        for index, row in enumerate(rows):
            tk.Frame(grid, bg=GRID, height=1).grid(
                row=2 * index + 1, column=0, columnspan=len(heads), sticky="ew"
            )
            for column, cell in enumerate(row):
                words, color = cell if isinstance(cell, tuple) else (cell, INK)
                # The second column holds the figure the table is about.
                figure = column == 1 and words[:1].isdigit()
                label = tk.Label(
                    grid, text=words, bg=SURFACE, fg=color, anchor="w", justify="left",
                    font=(NUMBER_FONT, 12) if figure else (FONT, 10),
                )  # fmt: skip
                label.grid(row=2 * index + 2, column=column, sticky="w", padx=(0, 26), pady=7)
        return grid

    def _show_maps(self, records: list[MapRecord] | str | None) -> None:
        """Fill the Maps page: the fastest the AI has been on each map."""

        if records is not None and self._page_shown.get("maps") == records:
            return  # nothing new since the last look: the page stays as it is
        self._page_shown["maps"] = records
        self._page_head(
            self.maps_page,
            "Fastest on each map",
            "The best the AI has done on every map, over all the runs and test leagues kept "
            "on this PC. Champion: the average of its test laps. Headless runs' laps are from "
            "the simulator and are not checked in the real game. Brute force is not the AI: "
            "a search over the inputs of the map's best lap (the Brute force and Auto TAS "
            "buttons), kept apart from the AI's times.",
        )
        body = self.maps_page.body
        if not isinstance(records, list):
            words = "Reading the runs ..." if records is None else f"Could not read: {records}"
            tk.Label(body, text=words, bg=PAGE, fg=INK_2, font=(FONT, 10)).pack(
                anchor="w", padx=20, pady=10
            )
            return
        rows = []
        for record in records:
            champion = record.champion
            times = [
                run_time
                for run_time in (
                    None if champion is None else champion.champion_s,
                    None if record.tuned is None else record.tuned.tuned_s,
                )
                if run_time is not None
            ]
            against: tuple[str, str] | str = "-"
            if times and record.pb_s is not None:
                gap = min(times) - record.pb_s
                against = (
                    (f"{-gap:.3f} s faster than you", GOOD)
                    if gap < 0
                    else (f"{gap:.3f} s slower than you", INK_2)
                )
            # The fastest single lap: a training lap, or a champion's own lap from the start.
            single = fastest_single_lap_s(record)
            rows.append(
                [
                    record.name,
                    "-" if champion is None else race_time(champion.champion_s),
                    "-" if single is None else race_time(single),
                    "-" if record.tuned is None else race_time(record.tuned.tuned_s),
                    "-" if record.brute is None else race_time(record.brute.seconds),
                    "-" if record.pb_s is None else pb_words(record),
                    against,
                    ("no run yet" if champion is None else champion.label, INK_2),
                    (f"{record.runs}", INK_2),
                ]
            )
        frame = card(body)
        frame.pack(fill="x", padx=20, pady=(0, 12))
        self._table(
            frame,
            [
                "Map", "AI champion", "Fastest single lap", "After fine-tune", "Brute force",
                "Your PB", "AI against you", "Champion's run", "Runs",
            ],
            rows,
            weights=(3, 2, 2, 2, 2, 2, 3, 4, 1),
        ).pack(fill="x", padx=16, pady=14)  # fmt: skip
        self._lap_inputs_card(body, records)

    def _lap_inputs_card(self, body: tk.Misc, records: list[MapRecord]) -> None:
        """The fastest lap on each map whose inputs are kept, to copy into TICK."""

        frame = card(body, "Inputs of the fastest lap")
        frame.pack(fill="x", padx=20, pady=(0, 12))
        tk.Label(
            frame,
            text="The steering, gas and brake of the fastest lap the AI drove on each map, as "
            "TICK input text: the fastest lap any car drove from the start, a champion's own lap, "
            "or a fine-tuned champion's, whichever was fastest (From says which). Copy inputs "
            "puts them on the clipboard: paste them into TICK's input editor to watch the lap "
            "or drive against it. The first line sets the race seed the lap was driven with. "
            "On a map where no car has finished yet, the furthest run is offered instead: the "
            "race that got furthest, which did not finish. A map's brute-force best is listed "
            "on a line of its own. These are simulator laps.",
            bg=SURFACE, fg=MUTED, font=(FONT, 9), wraplength=1200, justify="left",
        ).pack(anchor="w", padx=16, pady=(2, 4))  # fmt: skip
        self.lap_copy_note = tk.Label(frame, text="", bg=SURFACE, fg=GOOD, font=(FONT, 10))
        self.lap_copy_note.pack(anchor="w", padx=16)
        # Where nothing finished yet: the furthest run, which did not finish (its own label).
        laps = [
            (record, record.fastest_inputs or record.furthest_run)
            for record in records
            if record.fastest_inputs or record.furthest_run
        ]
        # The brute force's best, under the AI's lap of its map: not the AI's.
        for record in records:
            if record.brute is not None:
                at = next(
                    (index + 1 for index, (other, _lap) in enumerate(laps) if other is record),
                    len(laps),
                )
                laps.insert(at, (record, record.brute))
        if not laps:
            tk.Label(
                frame, text="No lap's inputs are kept yet: a headless run keeps its fastest lap's.",
                bg=SURFACE, fg=INK_2, font=(FONT, 10),
            ).pack(anchor="w", padx=16, pady=(4, 14))  # fmt: skip
            return
        grid = tk.Frame(frame, bg=SURFACE)
        grid.pack(fill="x", padx=16, pady=(6, 14))
        for column, (head, weight) in enumerate(
            (("Map", 3), ("Lap", 2), ("From", 5), ("", 3))
        ):  # fmt: skip
            tk.Label(
                grid, text=head.upper(), bg=SURFACE, fg=MUTED, font=(FONT_BOLD, 8), anchor="w"
            ).grid(row=0, column=column, sticky="w", padx=(0, 26), pady=(0, 6))
            grid.grid_columnconfigure(column, weight=weight)
        for index, (record, lap) in enumerate(laps):
            assert lap is not None
            row = 2 * index + 2
            tk.Frame(grid, bg=GRID, height=1).grid(row=row - 1, column=0, columnspan=4, sticky="ew")
            tk.Label(grid, text=record.name, bg=SURFACE, fg=INK, font=(FONT, 10)).grid(
                row=row, column=0, sticky="w", padx=(0, 26), pady=6
            )
            tk.Label(grid, text=lap_shown(lap), bg=SURFACE, fg=INK, font=(NUMBER_FONT, 12)).grid(
                row=row, column=1, sticky="w", padx=(0, 26), pady=6
            )
            tk.Label(
                grid, text=f"{lap.source}, run {lap.run}" if lap.run else lap.source,
                bg=SURFACE, fg=INK_2, font=(FONT, 10),
            ).grid(row=row, column=2, sticky="w", padx=(0, 26), pady=6)  # fmt: skip
            buttons = tk.Frame(grid, bg=SURFACE)
            buttons.grid(row=row, column=3, sticky="e", pady=4)
            styled_button(
                buttons, "Copy inputs",
                lambda lap=lap, name=record.name: self.copy_lap_inputs(lap, name), BLUE,
            ).pack(side="left")  # fmt: skip
            styled_button(buttons, "Show file", lambda lap=lap: self.show_lap_file(lap)).pack(
                side="left", padx=(8, 0)
            )
            if push_available():  # tickgym 1.2 and TICK 3.5: the lap goes straight into TICK
                styled_button(
                    buttons, "Send to TICK",
                    lambda lap=lap, record=record: self.send_lap_to_tick(lap, record),
                ).pack(side="left", padx=(8, 0))  # fmt: skip

    def copy_lap_inputs(self, lap: LapFile, map_name: str) -> None:
        """Put a lap's inputs (TICK input text) on the clipboard."""

        try:
            if lap.path.stat().st_size > LAP_TEXT_MAX_BYTES:
                raise OSError("the file is too large for a lap")
            text = lap.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self.lap_copy_note.configure(text=f"Not copied: {exc}.", fg=CRITICAL)
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update_idletasks()
        lines = sum(1 for line in text.splitlines() if line.strip() and not line.startswith("#"))
        what = f"the {race_time(lap.seconds)} lap" if not lap.progress else f"the {lap.source}"
        self.lap_copy_note.configure(
            text=f"Copied {what} on {map_name} ({lines} lines). Paste it into TICK's input "
            "editor.",
            fg=GOOD,
        )

    def send_lap_to_tick(self, lap: LapFile, record: MapRecord) -> None:
        """Add a lap to the inputs open in TICK, to watch it there (tickgym 1.2, TICK 3.5).
        Opening the map in TICK takes a moment, so it runs beside the window."""

        what = f"the {race_time(lap.seconds)} lap" if not lap.progress else f"the {lap.source}"
        map_file = record_map_file(record)
        if map_file is None:
            self._lap_note(f"Not sent: no file of the map {record.name} was found.", CRITICAL)
            return
        if self._sending_to_tick:
            self._lap_note("A lap is already on its way to TICK: wait for it.", CRITICAL)
            return
        self._sending_to_tick = True
        self._lap_note(f"Sending {what} on {record.name} to TICK ...", INK_2)
        name = tick_revision_name(lap)

        def work() -> None:
            try:
                sent = send_lap(map_file, lap.path, name=name, map_name=record.name)
            except Exception as exc:  # the note says so; the panel carries on
                sent = Sent(False, f"{type(exc).__name__}: {exc}")
            self.events.put(("sent_to_tick", (sent, what, record.name)))

        threading.Thread(target=work, name="panel-send-to-tick", daemon=True).start()

    def _on_sent_to_tick(self, sent: Sent, what: str, map_name: str) -> None:
        self._sending_to_tick = False
        if sent.ok:
            self._lap_note(f"Sent {what} on {map_name}: {sent.words}.", GOOD)
        else:
            self._lap_note(f"{what[0].upper()}{what[1:]} was not sent: {sent.words}.", CRITICAL)

    def _lap_note(self, text: str, color: str) -> None:
        note = getattr(self, "lap_copy_note", None)
        if note is not None:
            with contextlib.suppress(tk.TclError):  # the Maps page was drawn again
                note.configure(text=text, fg=color)

    def show_lap_file(self, lap: LapFile) -> None:
        """Show a lap's inputs file in the file manager."""

        try:
            if os.name == "nt":
                explorer = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "explorer.exe"
                subprocess.Popen([str(explorer), f"/select,{lap.path}"])
            else:
                subprocess.Popen(["xdg-open", str(lap.path.parent)])
        except OSError as exc:
            self.lap_copy_note.configure(
                text=f"The folder could not be opened: {exc}.", fg=CRITICAL
            )

    def _show_tests(self, queues: list[QueueView] | str | None) -> None:
        """Fill the Tests page: the test queues, the running one first."""

        if queues is not None and self._page_shown.get("tests") == queues:
            return  # nothing new since the last look: the page stays as it is
        self._page_shown["tests"] = queues
        self._page_head(
            self.tests_page,
            "Tests",
            "What is being tried. A test trains fresh leagues for a set time, one setting "
            "after another, and then times each champion on 100 starts: the usual lap is "
            "the average of those. Simulator laps, one run per setting unless it says more.",
        )
        body = self.tests_page.body
        if not isinstance(queues, list):
            words = "Reading the tests ..." if queues is None else f"Could not read: {queues}"
            tk.Label(body, text=words, bg=PAGE, fg=INK_2, font=(FONT, 10)).pack(
                anchor="w", padx=20, pady=10
            )
            return
        if not queues:
            tk.Label(body, text="No tests yet.", bg=PAGE, fg=INK_2, font=(FONT, 10)).pack(
                anchor="w", padx=20, pady=10
            )
            return
        labels = track_labels()
        now = datetime.now()
        active = [queue_ for queue_ in queues if queue_.state in ("running", "waiting")]
        done = [queue_ for queue_ in queues if queue_.state not in ("running", "waiting")]
        for queue_ in active + done[:TESTS_SHOWN]:
            self._test_card(body, queue_, labels, now)
        if len(done) > TESTS_SHOWN:
            tk.Label(
                body, text=f"{len(done) - TESTS_SHOWN} older tests are not listed.", bg=PAGE,
                fg=MUTED, font=(FONT, 9),
            ).pack(anchor="w", padx=20, pady=(0, 12))  # fmt: skip

    def _test_card(
        self, body: tk.Misc, test: QueueView, labels: dict[str, str], now: datetime
    ) -> None:
        colors = {"running": GOOD, "waiting": WARNING, "ended early": CRITICAL}
        frame = card(body)
        frame.pack(fill="x", padx=20, pady=(0, 12))
        top = tk.Frame(frame, bg=SURFACE)
        top.pack(fill="x", padx=16, pady=(12, 0))
        tk.Label(top, text=test.name, bg=SURFACE, fg=INK, font=(FONT_BOLD, 12)).pack(side="left")
        light = tk.Canvas(top, width=12, height=12, bg=SURFACE, highlightthickness=0, bd=0)
        light.create_oval(2, 2, 10, 10, fill=colors.get(test.state, MUTED), outline="")
        light.pack(side="left", padx=(12, 5))
        tk.Label(
            top, text=test.state.capitalize(), bg=SURFACE, fg=INK_2, font=(FONT_BOLD, 9)
        ).pack(side="left")
        maps = ", ".join(labels.get(track, track) for track in test.track.split(", ") if track)
        tk.Label(top, text=maps, bg=SURFACE, fg=INK_2, font=(FONT, 10)).pack(
            side="left", padx=(16, 0)
        )
        when = ""
        if test.state == "running" and test.started is not None:
            when = f"started {test.started:%H:%M}"
            league_ends, all_ends = test.league_ends(), test.ends_about()
            if league_ends is not None:
                when += f"  ·  this league ends about {league_ends:%H:%M}"
            if all_ends is not None:
                # By the plan alone it could seem to end before the league now training.
                all_ends = max(all_ends, league_ends or all_ends)
                when += f"  ·  the whole test about {all_ends:%H:%M}"
        elif test.state == "waiting":
            when = f"waits for its turn  ·  about {ago_words(test.planned_minutes * 60)} long"
        elif test.started is not None and test.ended is not None:
            when = f"{test.started:%d %b %H:%M} to {test.ended:%H:%M}"
        tk.Label(top, text=when, bg=SURFACE, fg=MUTED, font=(FONT, 9)).pack(side="right")
        if test.note:
            tk.Label(
                frame, text=test.note, bg=SURFACE, fg=INK_2, font=(FONT, 9), wraplength=1200,
                justify="left",
            ).pack(anchor="w", padx=16, pady=(6, 0))  # fmt: skip
        if test.state == "running" and test.started is not None and test.planned_minutes > 0:
            bar = ProgressBar(frame, height=8, color=GOOD)
            bar.pack(fill="x", padx=16, pady=(10, 0))
            bar.set((now - test.started).total_seconds() / 60 / test.planned_minutes)
        states = {"done": INK_2, "running": GOOD, "waiting": MUTED, "no result": MUTED}
        rows = [
            [
                entry.name,
                "-" if entry.usual_s is None else race_time(entry.usual_s),
                entry.finished or "-",
                "-" if entry.board_s is None else race_time(entry.board_s),
                (entry.state, states.get(entry.state, INK_2)),
                (entry.note, INK_2),
            ]
            for entry in test.entries
        ]
        self._table(
            frame,
            ["Setting", "Usual lap", "Laps finished", "Best test average", "State", "Notes"],
            rows,
            weights=(3, 2, 2, 2, 2, 6),
        ).pack(fill="x", padx=16, pady=(12, 14))

    # ================================================================ settings page

    def _build_settings(self, page: tk.Frame) -> None:
        """The Settings tab: one column of folding sections (SETTINGS_SECTIONS), as on the
        Advanced tab. A setting whose box holds something not yet saved turns blue, and its
        section and the line at the top say so."""

        self.form: dict[str, tk.Variable] = {
            key: tk.BooleanVar() if check else tk.StringVar()
            for key, check in SETTINGS_FORM_KEYS.items()
        }
        for key in (
            "run_name", "new_run", "new_run_config", "new_run_backend", "new_run_source",
            "new_run_reward",
        ):  # fmt: skip
            self.form[key].trace_add("write", self._preview_run_config)
        self._loading_form = False
        self.form["track"].trace_add("write", self._on_map_chosen)
        # What the boxes held when the saved settings were last shown (_load_settings_form).
        self._settings_saved: dict[str, Any] = {}
        self._settings_rows: list[SettingsRow] = []
        self.settings_folds: dict[str, FoldingCard] = {}
        # Packed first and at the bottom, so they stay in view while the page scrolls.
        actions = tk.Frame(page, bg=PAGE)
        actions.pack(side="bottom", fill="x", padx=20, pady=(8, 10))
        styled_button(actions, "Save settings", self.save_settings, BLUE).pack(side="right")
        styled_button(actions, "Reset to defaults", self.reset_settings).pack(
            side="right", padx=(0, 8)
        )
        self.settings_message = tk.Label(
            actions, text="", bg=PAGE, fg=INK_2, font=(FONT, 10), justify="left", anchor="w",
            wraplength=1000,
        )  # fmt: skip
        self.settings_message.pack(side="left", fill="x", expand=True)
        self.settings_scroll = ScrollPage(page, scrollbar=True)
        self.settings_scroll.pack(fill="both", expand=True)
        width = round(ADVANCED_WIDTH_PX * page.winfo_fpixels("1i") / 96)
        self._settings_wrap = width - 40
        column = tk.Frame(self.settings_scroll.body, bg=PAGE)
        column.pack(anchor="n", pady=(4, 16))
        tk.Frame(column, bg=PAGE, width=width, height=0).pack()

        head = tk.Frame(column, bg=PAGE)
        head.pack(fill="x", pady=(0, 14))
        tk.Label(head, text="Settings", bg=PAGE, fg=INK, font=(FONT_BOLD, 15)).pack(anchor="w")
        tk.Label(
            head,
            text="Which map and run to train, and when to stop. Click a section to open or "
            "close it; the ? next to a setting says more. Press Save settings to keep what you "
            "change. The learning itself is on the Advanced tab.",
            bg=PAGE, fg=MUTED, font=(FONT, 10), justify="left", anchor="w", wraplength=width,
        ).pack(fill="x", pady=(4, 0))  # fmt: skip
        self.settings_status = tk.Label(
            head, text="", bg=PAGE, fg=GOOD, font=(FONT_BOLD, 10), justify="left", anchor="w",
            wraplength=width,
        )  # fmt: skip
        self.settings_status.pack(fill="x", pady=(12, 0))

        folds = tk.Frame(column, bg=PAGE)
        folds.pack(fill="x")
        folds.grid_columnconfigure(0, weight=1)
        for index, section in enumerate(SETTINGS_SECTIONS):
            fold = FoldingCard(folds, section.title, section.summary, self._settings_wrap)
            fold.frame.grid(row=index, column=0, sticky="ew", pady=(0, 10))
            fold.set_open(section.opened)
            self.settings_folds[section.key] = fold
        self._build_map_section()
        self._build_stop_section()
        self._build_new_run_section()
        setup = self.settings_folds["setup"]
        self.setup_grid = tk.Frame(setup.body, bg=SURFACE)
        setup.add(self.setup_grid)
        for column_index in range(SETUP_COLUMNS):
            self.setup_grid.grid_columnconfigure(column_index, weight=1)
        tk.Label(
            setup.body,
            text="Set by the run's config file. To learn with other numbers, choose or make a "
            "recipe on the Advanced tab and start a new run.",
            bg=SURFACE, fg=MUTED, font=(FONT, 9), justify="left", anchor="w",
            wraplength=self._settings_wrap,
        ).grid(row=setup._rows, column=0, sticky="ew", pady=(8, 0))  # fmt: skip
        self._build_tests_section()
        self._build_panel_section()
        for variable in self.form.values():
            variable.trace_add("write", self._mark_settings_changes)
        self.form["new_run_backend"].trace_add("write", self._show_new_run_rows)

    def _settings_setting(
        self, section: str, label: str, short: str, more: str = "", *,
        keys: tuple[str, ...] = (), check: str | None = None,
    ) -> tuple[tk.Frame, tk.Frame]:  # fmt: skip
        """A setting of the Settings tab in its section: returns its frame and the line its
        box goes on (packed on the right). ``check`` names a check box's form key."""

        fold = self.settings_folds[section]
        row, line, name = self._setting_line(
            fold.body, label, short, more,
            check=self.form[check] if check else None, wrap=self._settings_wrap,
        )  # fmt: skip
        fold.add(row)
        if keys:
            self._settings_rows.append(SettingsRow(section, label, keys, row, name))
        return row, line

    def _unit(self, master: tk.Misc, text: str) -> None:
        """Words after a box on its line, such as "seconds" (packed right, so call first)."""

        tk.Label(master, text=text, bg=SURFACE, fg=INK_2, font=(FONT, 10)).pack(
            side="right", padx=(8, 0)
        )

    def _build_map_section(self) -> None:
        _row, line = self._settings_setting(
            "map", "Map",
            "The map to train on. Add a map sets up the one the game is on, or a map file.",
            "With the game on a map (and the game plugins loaded), Add a map records a lap you "
            "drive there and builds the reward line from it. Otherwise it asks for a map file "
            "(from Documents/Trackmania/Maps, the game's cache or a map site), offers the "
            "replay of your PB on it that the game saved (no plugin needed), and else asks "
            "for a lap: a game replay or a TICK input file. Only the car's positions are "
            "kept. With no lap at all, a league grows its own line from its driving.",
            keys=("track",),
        )  # fmt: skip
        styled_button(line, "Add a map ...", self.add_map).pack(side="right", padx=(8, 0))
        self.map_menu_holder = tk.Frame(line, bg=SURFACE)
        self.map_menu_holder.pack(side="right")
        _row, line = self._settings_setting(
            "map", "Reward line from your PB",
            "Give the chosen map a reward line from your PB, or from another lap of yours.",
            "For a map added with no lap that cannot find the finish, or one whose line you "
            "want to change. The map's current line stays for the runs trained on it: a new "
            "version of the map is added with the new line (named '... (PB line)'), chosen "
            "here, and you start a new run on it. Only the car's positions are kept.",
        )  # fmt: skip
        styled_button(line, "Line from my PB ...", self.add_line_from_lap).pack(side="right")
        _row, line = self._settings_setting(
            "map", "Kill blocks",
            "Boxes on the map where a training race ends, to keep the AI off a way you do not "
            "want.",
            "Edit them in the window the button opens, or move them in the game with the "
            "TMRLKillBlocks plugin (Openplanet, Club access): the two are kept the same. A run "
            "uses the blocks there are when it starts.",
        )  # fmt: skip
        styled_button(line, "Kill blocks ...", self.edit_kill_blocks).pack(side="right")
        self.kill_block_note = tk.Label(line, text="", bg=SURFACE, fg=INK_2, font=(FONT, 10))
        self.kill_block_note.pack(side="right", padx=(0, 12))
        self._settings_setting(
            "map", "Follow the map I am on in the game",
            "When you load another map in Trackmania, the panel switches to it. A map it does "
            "not know yet is set up from a lap you drive. Needs the game plugins (Openplanet, "
            "Club access); the AI Trainer window installs them.",
            keys=("follow_game_map",), check="follow_game_map",
        )  # fmt: skip
        row, line = self._settings_setting(
            "map", "Run", "",
            "A run is one AI on this map: its driver, its champion and its history. A league "
            "of several cars is one run. Start training and Play champion use the run chosen "
            "here.",
            keys=("run_name",),
        )  # fmt: skip
        self.run_menu_holder = tk.Frame(line, bg=SURFACE)
        self.run_menu_holder.pack(side="right")
        self.run_config_label = tk.Label(
            row, text="", bg=SURFACE, fg=MUTED, font=(FONT, 9), justify="left", anchor="w",
            wraplength=self._settings_wrap,
        )  # fmt: skip
        self.run_config_label.pack(fill="x", pady=(1, 0), after=line)
        _row, line = self._settings_setting(
            "map", "Or start a new run named",
            "Type a name to make a new run on this map (letters, numbers, - _ and .). How it "
            "is made is under 'How a new run is made'.",
            keys=("new_run",),
        )  # fmt: skip
        styled_entry(line, self.form["new_run"], 18).pack(side="right")

    def _build_stop_section(self) -> None:
        row, _line = self._settings_setting(
            "stop", "Training stops",
            "When a session ends by itself. A change applies at once, even to a session that "
            "is running.",
            keys=("stop_mode", "stop_laps", "stop_minutes"),
        )  # fmt: skip
        choices = tk.Frame(row, bg=SURFACE)
        choices.pack(fill="x", pady=(4, 0))
        mode = self.form["stop_mode"]
        styled_radio(choices, "When I stop it", mode, "never").pack(anchor="w")
        for value, key, unit in (
            ("laps", "stop_laps", "training laps"), ("minutes", "stop_minutes", "minutes")
        ):  # fmt: skip
            line = tk.Frame(choices, bg=SURFACE)
            line.pack(anchor="w", pady=(2, 0))
            styled_radio(line, "After", mode, value).pack(side="left")
            styled_spinbox(line, self.form[key], 1, 100_000).pack(side="left", padx=8)
            tk.Label(line, text=unit, bg=SURFACE, fg=INK, font=(FONT, 10)).pack(side="left")
        _row, line = self._settings_setting(
            "stop", "Your personal best",
            "Your best time on this map. The progress bar measures the champion against it, "
            "and it is kept with the map.",
            keys=("pb_seconds",),
        )  # fmt: skip
        self._unit(line, "seconds")
        box = styled_entry(line, self.form["pb_seconds"], 9)
        box.configure(justify="right")
        box.pack(side="right")
        self._settings_setting(
            "stop", "Also stop when the champion beats my PB",
            "Ends the session once the champion's lap is faster than your personal best.",
            keys=("stop_at_pb",), check="stop_at_pb",
        )  # fmt: skip
        _row, line = self._settings_setting(
            "stop", "Fine-tune the champion when it stops improving",
            "Leagues only: after this many minutes of a session without a faster champion, "
            "the league stops and the champion's lap time is fine-tuned instead. Only on "
            "maps whose races take a minute or less; on longer ones training goes on.",
            "Fine-tuning trains the champion on its lap time alone (tools/auto_polish.py). On "
            "two of the tested maps it took 0.1 to 0.15 s off the champion's lap; on a third "
            "it gained nothing. On a 7-minute race it cannot tell a better driver from luck, "
            "so a league there trains on instead. Other kinds of run train on as before.",
            keys=("polish_when_stalled", "polish_stall_minutes"), check="polish_when_stalled",
        )  # fmt: skip
        self._unit(line, "minutes")
        styled_spinbox(line, self.form["polish_stall_minutes"], 10, 100_000).pack(side="right")

    def _build_new_run_section(self) -> None:
        self._new_run_rows: dict[str, tk.Frame] = {}
        _row, line = self._settings_setting(
            "new", "What drives it",
            "Headless runs drive in TICK's simulator, far faster than the game, and need TICK "
            "running; Live game drives your Trackmania window.",
            "Headless (tickgym): one car. Headless league: several cars that share their "
            "fastest champion, each learning on the processor. Headless league, one GPU "
            "learner: the cars only drive, and one learner on the graphics card learns for all "
            "of them; it learned fastest when the kinds were compared. Live game needs the "
            "game's TMRLSpeedrunBridge plugin (Openplanet, Club access); headless runs need no "
            "plugin.",
            keys=("new_run_backend",),
        )  # fmt: skip
        drives = styled_menu(line, self.form["new_run_backend"], list(BACKEND_LABELS.values()))
        set_menu_width(drives, 30)
        drives.pack(side="right")
        row, line = self._settings_setting(
            "new", "Cars in a new league",
            "Each car uses one processor core. The first setup proposed a number for this PC.",
            keys=("league_cars",),
        )  # fmt: skip
        styled_spinbox(line, self.form["league_cars"], 2, 16).pack(side="right")
        self._new_run_rows["league_cars"] = row
        row, line = self._settings_setting(
            "new", "What a GPU league is paid for",
            "Standard: distance along the line, with checkpoint and finish bonuses, looking far "
            "ahead. Short look-ahead: distance and time only, about 10 seconds ahead.",
            "A recipe chosen on the Advanced tab replaces both.",
            keys=("new_run_reward",),
        )  # fmt: skip
        reward = styled_menu(line, self.form["new_run_reward"], list(REWARD_LABELS.values()))
        set_menu_width(reward, 38)
        reward.pack(side="right")
        self._new_run_rows["new_run_reward"] = row
        row, line = self._settings_setting(
            "new", "Config",
            "The config file a one-car run or a league on the processor learns with. A recipe "
            "chosen on the Advanced tab replaces it.",
            f"{DEFAULT_NEW_RUN_CONFIG} is for carrying on in the live game. A one-car "
            f"headless run from scratch learns with {FRESH_HEADLESS_CONFIG} in its place "
            f"({FRESH_NO_LAP_CONFIG} on a map added with no lap); another config chosen here "
            "is used as it is.",
            keys=("new_run_config",),
        )  # fmt: skip
        self.config_menu_holder = tk.Frame(line, bg=SURFACE)
        self.config_menu_holder.pack(side="right")
        self._new_run_rows["new_run_config"] = row
        _row, line = self._settings_setting(
            "new", "Start from",
            "An untrained driver, or a copy of another run's champion to carry on from.",
            keys=("new_run_source",),
        )  # fmt: skip
        self.source_menu_holder = tk.Frame(line, bg=SURFACE)
        self.source_menu_holder.pack(side="right")

    def _build_tests_section(self) -> None:
        for key, label, unit, short, low, high in (
            ("eval_every", "Test every", "training laps",
             "Training laps between two races of the learning driver against the champion.",
             2, 500),
            ("laps_per_side", "Test laps per driver", "",
             "Laps each of the two drives in one test. Headless runs give each lap another "
             "start; 8 is a good value there. In the live game every lap is driven in real "
             "time from the same start, so a run there is tested with 3 laps and a 100 ms "
             "margin while these two are at 8 and 10; other values are used as they are. A "
             "league's champion is timed with its laps per driver: after a change, its next "
             "test replaces it whatever its time.", 1, 10),
            ("promote_margin_ms", "Winning margin", "ms",
             "The learning driver becomes champion only when it is at least this much faster. "
             "The tested headless leagues use 10 ms; a larger margin keeps a slower champion.",
             0, 5_000),
            ("rollback_after", "Back to the champion after", "tests without a win",
             "After this many tests in a row without a new champion, the learning driver "
             "starts again from the champion.", 1, 50),
        ):  # fmt: skip
            _row, line = self._settings_setting("tests", label, short, keys=(key,))
            if unit:
                self._unit(line, unit)
            styled_spinbox(line, self.form[key], low, high).pack(side="right")

    def _build_panel_section(self) -> None:
        _row, line = self._settings_setting(
            "panel", "Play champion drives",
            "Laps the Play champion button drives; 0 drives until you stop it.",
            "A headless run first saves one exact lap for TICK, then shows the driver in the "
            "game; there 0 is one lap.",
            keys=("play_laps",),
        )  # fmt: skip
        self._unit(line, "laps")
        styled_spinbox(line, self.form["play_laps"], 0, 100_000).pack(side="right")
        self._settings_setting(
            "panel", "Keyboard shortcuts",
            "Start and stop training with keys while Trackmania is the active window.",
            keys=("hotkeys_enabled",), check="hotkeys_enabled",
        )  # fmt: skip
        for key, label in (("toggle_key", "Start or stop training"), ("stop_key", "Stop")):
            _row, line = self._settings_setting("panel", label, "", keys=(key,))
            styled_menu(line, self.form[key], list(FUNCTION_KEYS)).pack(side="right")
            tk.Label(line, text="Ctrl+Alt+", bg=SURFACE, fg=INK_2, font=(FONT, 10)).pack(
                side="right", padx=(0, 4)
            )
        self._settings_setting(
            "panel", "Beep when a shortcut is pressed", "",
            keys=("sounds",), check="sounds",
        )  # fmt: skip
        self._settings_setting(
            "panel", "Tell me when a new version is available",
            "Asks the trainer's website when the panel opens and once a day. It installs "
            "nothing by itself.",
            keys=("check_updates",), check="check_updates",
        )  # fmt: skip

    def _show_new_run_rows(self, *_args: Any) -> None:
        """Show only the new-run settings that mean something for the kind of run chosen."""

        rows = getattr(self, "_new_run_rows", None)
        if not rows:
            return
        backend = self._read_new_run_choices().new_run_backend
        for key, row in rows.items():
            if backend in NEW_RUN_APPLIES[key]:
                row.grid()
            else:
                row.grid_remove()

    def _mark_settings_changes(self, *_args: Any) -> None:
        """Mark what is not saved yet: the setting (blue), its section's title line and the
        line at the top of the tab. A folded section says how it is set."""

        if self._loading_form or not self._settings_saved or not self.settings_folds:
            return
        values = {key: variable.get() for key, variable in self.form.items()}
        counts = dict.fromkeys(self.settings_folds, 0)
        changed: list[str] = []
        for row in self._settings_rows:
            differs = any(
                not same_form_value(values[key], self._settings_saved.get(key, ""))
                for key in row.keys
            )
            row.name.configure(fg=BLUE if differs else INK)
            if differs:
                counts[row.section] += 1
                changed.append(row.label)
        for key, fold in self.settings_folds.items():
            if counts[key]:
                fold.set_state(f"{counts[key]} not saved", BLUE)
            elif key == "setup":
                fold.set_state(getattr(self, "_setup_shown", "") or "", MUTED)
            else:
                fold.set_state(settings_fold_state(key, values), MUTED)
        if changed:
            many = len(changed)
            self.settings_status.configure(
                text=f"{many} change{'' if many == 1 else 's'} not saved yet: "
                f"{', '.join(changed)}. Press Save settings to keep "
                f"{'it' if many == 1 else 'them'}.",
                fg=BLUE,
            )
        else:
            self.settings_status.configure(text="Everything here is saved.", fg=GOOD)

    def _load_settings_form(self, settings: PanelSettings | None = None) -> None:
        current = settings or self.settings
        labels = track_labels()
        self._track_ids = {label: track_id for track_id, label in labels.items()}
        self._loading_form = True
        try:
            for key, variable in self.form.items():
                if key == "new_run":
                    variable.set("")
                elif key == "track":
                    variable.set(labels.get(current.track, labels[DEFAULT_TRACK_ID]))
                elif key == "new_run_backend":
                    variable.set(BACKEND_LABELS[current.new_run_backend])
                elif key == "new_run_reward":
                    variable.set(REWARD_LABELS[current.new_run_reward])
                elif key == "new_run_source":
                    variable.set(
                        FRESH_SOURCE_LABEL
                        if current.new_run_fresh
                        else current.new_run_source or ORIGINAL_SOURCE_LABEL
                    )
                elif hasattr(current, key):
                    value = getattr(current, key)
                    variable.set(f"{value:.3f}" if key == "pb_seconds" else value)
        finally:
            self._loading_form = False
        for child in self.map_menu_holder.winfo_children():
            child.destroy()
        maps = sorted(labels.values())
        fit_menu(styled_menu(self.map_menu_holder, self.form["track"], maps), maps, 22).pack()
        self._fill_run_menu(current.track, current.run_name)
        self._refresh_kill_block_note()
        for child in self.config_menu_holder.winfo_children():
            child.destroy()
        configs = forever_configs() or [current.new_run_config]
        menu = styled_menu(self.config_menu_holder, self.form["new_run_config"], configs)
        fit_menu(menu, configs, 30).pack()
        for child in self.source_menu_holder.winfo_children():
            child.destroy()
        sources = [ORIGINAL_SOURCE_LABEL, FRESH_SOURCE_LABEL, *champion_runs()]
        if current.new_run_source and current.new_run_source not in sources:
            sources.append(current.new_run_source)
        menu = styled_menu(self.source_menu_holder, self.form["new_run_source"], sources)
        fit_menu(menu, sources, 30).pack()
        self._preview_run_config()
        if settings is None:
            # The saved settings as the boxes show them: a box that holds something else
            # from now on is marked as not saved.
            self._settings_saved = {key: variable.get() for key, variable in self.form.items()}
        self._show_new_run_rows()
        self._mark_settings_changes()
        self.settings_message.configure(text="", fg=INK_2)

    def _fill_run_menu(self, track_id: str, preferred: str) -> None:
        """Offer the runs of one map; ``preferred`` is chosen when it is one of them."""

        for child in self.run_menu_holder.winfo_children():
            child.destroy()
        runs = selectable_runs(preferred, track_id) or [NO_RUNS_LABEL]
        self.form["run_name"].set(preferred if preferred in runs else runs[0])
        fit_menu(styled_menu(self.run_menu_holder, self.form["run_name"], runs), runs, 30).pack()

    def _form_track(self) -> str:
        label = str(self.form["track"].get())
        return getattr(self, "_track_ids", {}).get(label, DEFAULT_TRACK_ID)

    def _on_map_chosen(self, *_args: Any) -> None:
        """Another map was picked in the form: show its runs, its PB and sensible new-run
        choices. Nothing changes until Save settings."""

        if self._loading_form or not hasattr(self, "run_menu_holder"):
            return
        track_id = self._form_track()
        remembered = load_panel_file().get("last_runs")
        last = remembered.get(track_id) if isinstance(remembered, dict) else None
        own = selectable_runs("", track_id)
        own = [run for run in own if run]
        in_use = self.settings.run_name
        preferred = (
            last if last in own else in_use if in_use in own else own[0] if own else NO_RUNS_LABEL
        )
        self._fill_run_menu(track_id, preferred)
        self._refresh_kill_block_note()
        track = find_track(track_id)
        if track is not None and track.pb_seconds is not None:
            self.form["pb_seconds"].set(f"{track.pb_seconds:.3f}")
        if own:
            self.form["new_run"].set("")
        else:
            # A map nobody has trained on: a league from scratch is the way in.
            self.form["new_run"].set(first_run_name(track_id))
            self.form["new_run_backend"].set(BACKEND_LABELS[first_league_backend()])
            self.form["new_run_source"].set(FRESH_SOURCE_LABEL)
        self._preview_run_config()

    # ================================================================ kill blocks

    def _refresh_kill_block_note(self) -> None:
        if not hasattr(self, "kill_block_note"):
            return
        track = find_track(self._form_track())
        count = 0 if track is None else len(track.kill_blocks)
        self.kill_block_note.configure(
            text="No kill blocks on this map"
            if count == 0
            else f"{count} kill block{'' if count == 1 else 's'} on this map"
        )

    def edit_kill_blocks(self) -> None:
        """Open the window that edits the chosen map's kill blocks."""

        track = find_track(self._form_track())
        if track is None:
            self.settings_message.configure(
                text="This map has no record in tracks/, so it cannot hold kill blocks. "
                "Set the map up with 'Add a map' first.",
                fg=CRITICAL,
            )
            return
        window = self._kill_window
        if window is not None and window.alive():
            if window.track.id == track.id:
                window.lift()
                return
            window.close()
        self._kill_window = KillBlockWindow(self, track)

    def request_car_pose(self, callback: Callable[[CarPose | str], None]) -> None:
        """Read where the car is in the game and hand it to ``callback`` on the window's
        own thread; a text instead says why it could not be read."""

        if self._capture is not None:
            callback("the panel is recording a lap for a new map; finish or cancel that first")
            return
        running, kind, run = self._running()
        if running and (kind == "play" or (run is not None and run_backend(run) is None)):
            callback(f"'{run}' is using the game's telemetry; stop it first")
            return
        if self.others:
            # What another copy drives cannot be told from here: it may hold the game's only
            # telemetry connection.
            callback(f"{other_copy_words(self.others[0])} first: it may be using the game")
            return

        def work() -> None:
            try:
                result: CarPose | str = read_car_pose()
            except CarPoseError as exc:
                result = str(exc)
            except Exception as exc:  # never let a read take the panel down
                result = f"{type(exc).__name__}: {exc}"
            self.events.put(("car_pose", (callback, result)))

        threading.Thread(target=work, daemon=True).start()

    def _sync_kill_blocks(self, *, force: bool = False) -> None:
        """Keep the chosen map's kill blocks and the game plugin's file the same: blocks
        moved in the game are taken into the map's record, and blocks changed here are
        written for the game to show. Looks at the files only when one of them changed."""

        track_id = self.settings.track
        record = TRACKS_ROOT / track_id / "track.json"
        try:
            record_changed_at = record.stat().st_mtime
        except OSError:
            return  # a map with no record holds no kill blocks
        try:
            track = find_track(track_id)
            if track is None:
                return
            file = game_file(track.map_uid)
            try:
                file_changed_at = file.stat().st_mtime
            except OSError:
                file_changed_at = None
            seen = (track_id, record_changed_at, file_changed_at)
            if seen == self._kill_files_seen and not force:
                return
            self._kill_files_seen = seen
            # Without Openplanet on this PC its folder is not made: the file is only read.
            what, blocks = sync_with_game(
                track.kill_blocks, record_changed_at, file, track.map_uid,
                write=openplanet_home().is_dir(),
            )  # fmt: skip
            if what != "from_game":
                return
            checked = kill_blocks_from_json([block.to_json() for block in blocks])
            updated = dataclasses.replace(track, kill_blocks=checked)
            write_track(TRACKS_ROOT, updated)
        except (KillBlockError, TrackError, OSError) as exc:
            self._append_log(
                f"Kill blocks could not be kept in step with the game: {exc}", error=True
            )
            return
        count = len(updated.kill_blocks)
        running, _kind, run = self._running()
        self._append_log(
            f"Kill blocks of {updated.name} changed in the game: now {count}."
            + (
                f" '{run}' keeps the ones it started with; stop and start it to use these."
                if running
                else " They apply the next time training on this map starts."
            )
        )
        warnings = line_warnings(
            updated.kill_blocks, read_line_points(PROJECT_ROOT / updated.centerline)
        )
        if warnings:
            self._append_log("Careful: " + " ".join(warnings), error=True)
        self._refresh_kill_block_note()
        window = self._kill_window
        if window is not None and window.alive() and window.track.id == updated.id:
            window.show_track(updated, "Updated from the game.")

    def kill_blocks_saved(self, track: Track, count: int) -> None:
        self._sync_kill_blocks(force=True)
        self._refresh_kill_block_note()
        running, _kind, run = self._running()
        self._append_log(
            f"{track.name} now has {count} kill block{'' if count == 1 else 's'}."
            + (
                f" '{run}' keeps the ones it started with; stop and start it to use these."
                if running and count
                else ""
            )
        )

    def add_map(self) -> None:
        """Set up the map the game is on from a lap driven now (with the game plugin). Else
        offer the map of the player's newest PB with that PB (no plugin needed). Else ask
        for a map file, then offer the game's replay of the player's PB on it when there is
        one, else ask for a lap (a game replay or a TICK input file; the reward line is built
        from it) or for nothing more (the league grows the line from its own driving)."""

        if self._add_current_map():
            return
        if self._add_newest_pb_map():
            return
        from tkinter import filedialog

        maps = game_folders().maps
        map_file = filedialog.askopenfilename(
            parent=self.root,
            title="1 of 2: choose the map file",
            initialdir=str(maps) if maps is not None and maps.is_dir() else None,
            filetypes=[("Trackmania maps", "*.Map.Gbx"), ("All files", "*.*")],
        )
        if not map_file:
            return
        from tkinter import messagebox

        lap_file: str | None = None
        pb = usable_pb_replay(Path(map_file))
        if pb is not None:
            use_pb = messagebox.askyesnocancel(PB_TITLE, pb_question(pb[1]), parent=self.root)
            if use_pb is None:
                return
            if use_pb:
                lap_file = str(pb[0])
        if lap_file is None:
            has_lap = messagebox.askyesnocancel(NO_LAP_TITLE, NO_LAP_QUESTION, parent=self.root)
            if has_lap is None:
                return
            if has_lap:
                replays = game_folders().replays
                lap_file = filedialog.askopenfilename(
                    parent=self.root,
                    title="2 of 2: choose one lap driven on this map (a replay or a TICK file)",
                    initialdir=str(replays) if replays is not None and replays.is_dir() else None,
                    filetypes=[
                        ("Game replays and TICK input files", "*.Replay.Gbx *.txt"),
                        ("Game replays", "*.Replay.Gbx"),
                        ("TICK input files", "*.txt"),
                        ("All files", "*.*"),
                    ],
                )
                if not lap_file:
                    return
        self._start_track_add(map_file, lap_file)

    def _add_newest_pb_map(self) -> bool:
        """Offer the map of the player's newest PB, with that PB as its lap (no game plugin
        needed). False when there is nothing to offer or the player wants to choose a map
        file instead; True when that was asked and answered with Yes or Cancel."""

        offer, note = newest_pb_offer()
        if offer is None:
            if note:
                self.settings_message.configure(text=note, fg=INK_2)
            return False
        from tkinter import messagebox

        answer = messagebox.askyesnocancel(
            NEWEST_PB_TITLE, newest_pb_question(offer), parent=self.root
        )
        if not answer:
            return answer is None
        map_file = self._map_file_for(offer.uid)
        if map_file is None:
            self.settings_message.configure(
                text=f"The file of {offer.name} could not be found any more.", fg=CRITICAL
            )
            return True
        self._start_track_add(str(map_file), str(offer.replay), offer.name)
        return True

    def add_line_from_lap(self) -> None:
        """Give the chosen map a reward line from the game's replay of the player's PB on it,
        or else from a lap file. The map's own line is not changed (its runs were trained on
        it): a new version of the map is added with the new line, and chosen."""

        track = find_track(self._form_track())
        if track is None:
            self.settings_message.configure(
                text="Choose a map that is set up (or set one up with 'Add a map') first.",
                fg=CRITICAL,
            )
            return
        map_file: Path | None = Path(str(track.map_path)).expanduser() if track.map_path else None
        if map_file is None or not map_file.is_file():
            map_file = self._map_file_for(track.map_uid)
        if map_file is None:
            self.settings_message.configure(
                text=f"The file of {track.name} could not be found on this PC.", fg=CRITICAL
            )
            return
        from tkinter import filedialog, messagebox

        lap_file: str | None = None
        pb = usable_pb_replay(map_file)
        if pb is not None:
            use_pb = messagebox.askyesnocancel(
                LINE_TITLE, line_from_pb_question(track.name, pb[1]), parent=self.root
            )
            if use_pb is None:
                return
            if use_pb:
                lap_file = str(pb[0])
        if lap_file is None:
            if pb is None:
                self.settings_message.configure(
                    text=f"No usable PB replay of {track.name} was found (one driven in one "
                    "go, in Documents/Trackmania/Replays/Autosaves): choose a lap instead.",
                    fg=INK_2,
                )
            replays = game_folders().replays
            lap_file = filedialog.askopenfilename(
                parent=self.root,
                title=f"Choose one lap driven on {track.name} (a replay or a TICK file)",
                initialdir=str(replays) if replays is not None and replays.is_dir() else None,
                filetypes=[
                    ("Game replays and TICK input files", "*.Replay.Gbx *.txt"),
                    ("Game replays", "*.Replay.Gbx"),
                    ("TICK input files", "*.txt"),
                    ("All files", "*.*"),
                ],
            )
            if not lap_file:
                return
        kind = "PB line" if pb is not None and lap_file == str(pb[0]) else "lap line"
        new_id = free_track_id(f"{track.id}-{'pb' if kind == 'PB line' else 'lap'}")
        self._start_track_add(str(map_file), lap_file, f"{track.name} ({kind})", new_id)

    def _start_track_add(
        self,
        map_file: str,
        lap_file: str | None,
        name: str | None = None,
        track_id: str | None = None,
    ) -> None:
        self.settings_message.configure(
            text=(
                "Adding the map: replaying the lap in a headless gym (TICK must be running) ..."
                if lap_file
                else "Adding the map with no lap: reading its start (TICK must be running) ..."
            ),
            fg=INK_2,
        )
        threading.Thread(
            target=self._run_track_add, args=(map_file, lap_file, name, track_id), daemon=True
        ).start()

    def _run_track_add(
        self,
        map_file: str,
        lap_file: str | None,
        name: str | None = None,
        track_id: str | None = None,
    ) -> None:
        command = track_add_command(map_file, lap_file, name, track_id)
        try:
            done = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                check=False,
            )
            ok = done.returncode == 0
            lines = [line for line in (done.stdout if ok else done.stderr).splitlines() if line]
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok, lines = False, [f"Track not added: {exc}"]
        self.events.put(("track_added", (ok, lines, map_file, name, track_id)))

    def _on_track_added(
        self,
        ok: bool,
        lines: list[str],
        map_file: str,
        name: str | None = None,
        track_id: str | None = None,
    ) -> None:
        for line in lines:
            self._append_log(line, error=not ok)
        if not ok:
            text = lines[-1] if lines else "The map was not added."
            if self._running()[0]:
                # Adding a map from a lap replays the lap in TICK's simulator, which the
                # training is using too: the likeliest cause, said in words.
                text += (
                    " Training is running: stop it, wait until it has saved, and add the map "
                    "again (the lap is replayed in TICK, which the training is using)."
                )
            self.settings_message.configure(text=text, fg=CRITICAL)
            return
        labels = track_labels()
        self._track_ids = {label: track_id for track_id, label in labels.items()}
        for child in self.map_menu_holder.winfo_children():
            child.destroy()
        maps = sorted(labels.values())
        fit_menu(styled_menu(self.map_menu_holder, self.form["track"], maps), maps, 22).pack()
        with contextlib.suppress(TrackError):
            added = labels.get(track_id or track_id_from_name(name or Path(map_file).name))
            if added is not None:
                self.form["track"].set(added)  # shows the new map's (empty) run list
        self.settings_message.configure(
            text="Map added. Check the new run's choices, then press Save settings and "
            "Start training.",
            fg=GOOD,
        )

    def _preview_run_config(self, *_args: Any) -> None:
        """Show which config the run chosen in the form uses (or will be created with)."""

        if not hasattr(self, "setup_grid"):
            return
        typed = str(self.form["new_run"].get()).strip()
        run_name = typed or str(self.form["run_name"].get())
        choices = self._read_new_run_choices()
        chosen = new_run_config_name(choices) or DEFAULT_NEW_RUN_CONFIG
        name, origin = run_config(run_name, chosen) if valid_run_name(run_name) else (chosen, "new")
        headless = valid_run_name(run_name) and run_backend(run_name) is not None
        planned = describe_new_run(choices)
        self.run_config_label.configure(
            text={
                "recorded": (
                    f"Run '{run_name}' is a headless league of {league_size(run_name)} cars "
                    "that share their fastest champion."
                    if valid_run_name(run_name) and league_size(run_name)
                    else f"Run '{run_name}' uses {name}"
                    + (" in a headless tickgym gym." if headless else ".")
                ),
                "assumed": f"Run '{run_name}' uses {name} (created before configs were recorded).",
                "new": (
                    f"Run '{run_name}' is new: {planned}."
                    if self._read_new_run_choices().new_run_backend in LEAGUE_BACKENDS
                    else f"Run '{run_name}' is new: {name}, {planned}."
                ),
            }[origin],
            wraplength=getattr(self, "_settings_wrap", 620),
            justify="left",
        )
        iqn = iqn_settings_file(run_name, origin, choices)
        own = actor_critic_settings_file(run_name, origin, choices)  # CrossQ or REDQ
        ppo = ppo_settings_file(run_name, origin, choices)
        if (
            name != getattr(self, "_setup_shown", None)
            or iqn != getattr(self, "_setup_iqn", None)
            or own != getattr(self, "_setup_own", None)
            or ppo != getattr(self, "_setup_ppo", None)
        ):
            self._setup_shown = name
            self._setup_iqn = iqn
            self._setup_own = own
            self._setup_ppo = ppo
            self._fill_learning_setup(name, iqn, own, ppo)
            self._mark_settings_changes()  # the setup section's title line names the config

    def _fill_learning_setup(
        self,
        config_name: str,
        iqn: Path | None = None,
        own: tuple[str, Path] | None = None,
        ppo: Path | None = None,
    ) -> None:
        for child in self.setup_grid.winfo_children():
            child.destroy()
        for index, (label, value) in enumerate(learning_setup(config_name, iqn, own, ppo)):
            cell = tk.Frame(self.setup_grid, bg=SURFACE)
            cell.grid(
                row=index // SETUP_COLUMNS, column=index % SETUP_COLUMNS, sticky="w",
                padx=(0, 30), pady=3,
            )  # fmt: skip
            tk.Label(cell, text=label, bg=SURFACE, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
            tk.Label(cell, text=value, bg=SURFACE, fg=INK, font=(FONT, 10)).pack(anchor="w")

    def _read_new_run_choices(self) -> PanelSettings:
        """Only the new-run choices from the form (the menus hold display labels)."""

        label = str(self.form["new_run_backend"].get())
        backend = next((key for key, text in BACKEND_LABELS.items() if text == label), BACKEND_LIVE)
        source = str(self.form["new_run_source"].get())
        reward_label = str(self.form["new_run_reward"].get())
        reward = next(
            (key for key, text in REWARD_LABELS.items() if text == reward_label), REWARD_STANDARD
        )
        try:
            cars = int(str(self.form["league_cars"].get()).strip())
        except ValueError:
            cars = PanelSettings.league_cars
        return PanelSettings(
            **advanced_values(self.settings),  # the Advanced tab's, as saved
            track=self._form_track(),
            new_run_config=str(self.form["new_run_config"].get()),
            new_run_backend=backend,
            new_run_reward=reward,
            new_run_source=(
                "" if source in ("", ORIGINAL_SOURCE_LABEL, FRESH_SOURCE_LABEL) else source
            ),
            new_run_fresh=source == FRESH_SOURCE_LABEL,
            league_cars=cars,
        )

    def _read_form(self) -> PanelSettings:
        def integer(key: str) -> int:
            low, high = PanelSettings.LIMITS[key]
            try:
                value = int(str(self.form[key].get()).strip())
            except ValueError:
                raise ValueError(f"'{self.form[key].get()}' is not a whole number") from None
            if not low <= value <= high:
                raise ValueError(f"{key.replace('_', ' ')} must be between {low} and {high}")
            return value

        try:
            pb_seconds = float(str(self.form["pb_seconds"].get()).strip())
        except ValueError:
            raise ValueError("the PB must be a number of seconds, like 49.314") from None
        if not PB_RANGE_S[0] <= pb_seconds <= PB_RANGE_S[1]:
            raise ValueError("the PB must be between 1 second and 10 hours")
        new_run = str(self.form["new_run"].get()).strip()
        run_name = new_run or str(self.form["run_name"].get())
        track_id = self._form_track()
        if run_name == NO_RUNS_LABEL:
            raise ValueError("this map has no runs yet; type a name for its first run")
        if not valid_run_name(run_name):
            raise ValueError("run names may use letters, numbers, - _ and . (up to 40)")
        if (RUNS_ROOT / run_name / RUN_FILE).is_file() and run_track(run_name) != track_id:
            raise ValueError(f"run '{run_name}' belongs to another map; choose a different name")
        toggle_key = str(self.form["toggle_key"].get())
        stop_key = str(self.form["stop_key"].get())
        if toggle_key == stop_key:
            raise ValueError("the two hotkeys must be different")
        return PanelSettings(
            **advanced_values(self.settings),  # kept: the Advanced tab saves its own
            run_name=run_name,
            track=track_id,
            stop_mode=str(self.form["stop_mode"].get()),
            stop_laps=integer("stop_laps"),
            stop_minutes=integer("stop_minutes"),
            stop_at_pb=bool(self.form["stop_at_pb"].get()),
            polish_when_stalled=bool(self.form["polish_when_stalled"].get()),
            polish_stall_minutes=integer("polish_stall_minutes"),
            pb_seconds=pb_seconds,
            eval_every=integer("eval_every"),
            laps_per_side=integer("laps_per_side"),
            promote_margin_ms=integer("promote_margin_ms"),
            rollback_after=integer("rollback_after"),
            play_laps=integer("play_laps"),
            hotkeys_enabled=bool(self.form["hotkeys_enabled"].get()),
            toggle_key=toggle_key,
            stop_key=stop_key,
            sounds=bool(self.form["sounds"].get()),
            follow_game_map=bool(self.form["follow_game_map"].get()),
            new_run_config=str(self.form["new_run_config"].get()),
            new_run_backend=self._read_new_run_choices().new_run_backend,
            new_run_source=self._read_new_run_choices().new_run_source,
            new_run_fresh=self._read_new_run_choices().new_run_fresh,
            new_run_reward=self._read_new_run_choices().new_run_reward,
            league_cars=integer("league_cars"),
            check_updates=bool(self.form["check_updates"].get()),
        )

    def save_settings(self) -> None:
        try:
            updated = self._read_form()
        except ValueError as exc:
            self.settings_message.configure(text=f"Not saved: {exc}.", fg=CRITICAL)
            return
        running, _kind, running_run = self._running()
        if updated.run_name != self.settings.run_name and running:
            self.settings_message.configure(
                text=f"Not saved: stop the current session before switching runs "
                f"(running: {running_run}).",
                fg=CRITICAL,
            )
            return
        previous = self.settings
        self.settings = updated
        remembered = load_panel_file().get("last_runs")
        last_runs = dict(remembered) if isinstance(remembered, dict) else {}
        last_runs[previous.track] = previous.run_name  # so coming back finds it again
        last_runs[updated.track] = updated.run_name
        save_panel_file(settings=dataclasses.asdict(updated), last_runs=last_runs)
        notes = ["Saved."]
        # The PB belongs to the map, so it comes back when the map is chosen again.
        track = find_track(updated.track)
        if track is not None and track.pb_seconds != updated.pb_seconds:
            try:
                write_track(TRACKS_ROOT, dataclasses.replace(track, pb_seconds=updated.pb_seconds))
            except (OSError, TrackError) as exc:
                notes.append(f"(The map's PB was not stored: {exc}.)")
        if running and self._outside is not None:
            # Its stop rules are its own: a queue of leagues gives each league its time.
            notes.append(
                f"Stop rules were not applied to '{self.run_name}', which was started "
                "outside this panel."
            )
        elif running and self.child_kind != "play":
            updated.limits().write(self.run_root / SESSION_LIMITS_FILE)
            notes.append("Stop rules applied to the running session.")
            if (
                updated.eval_every,
                updated.laps_per_side,
                updated.promote_margin_ms,
                updated.rollback_after,
            ) != (
                previous.eval_every,
                previous.laps_per_side,
                previous.promote_margin_ms,
                previous.rollback_after,
            ):
                notes.append("Testing changes apply next start.")
        if updated.run_name != previous.run_name or (
            self._outside is None and updated.run_name != self.run_name
        ):
            self._outside = None
            self._switch_run(updated.run_name)
            notes.append(f"Now showing run '{updated.run_name}'.")
        if (updated.hotkeys_enabled, updated.toggle_key, updated.stop_key) != (
            previous.hotkeys_enabled,
            previous.toggle_key,
            previous.stop_key,
        ):
            self._start_hotkeys()
        if updated.check_updates != previous.check_updates:
            self._update_setting_changed(updated.check_updates)
        self._refresh_footer()
        self._refresh_tiles()
        self._load_settings_form()
        self.settings_message.configure(text=" ".join(notes), fg=GOOD)

    def reset_settings(self) -> None:
        """Load the defaults into the form, except the map, its run and PB and the choices
        for a new run (RESET_KEEPS), and, once runs exist here, the champion test rule they
        are tested by. Nothing is saved until Save settings."""

        current = self.settings
        defaults = PanelSettings(**{name: getattr(current, name) for name in RESET_KEEPS})
        kept = "map, run, PB and new-run choices"
        if runs_made_here():
            # The runs here are tested by the saved rule, and a league's champion timed under
            # another rule is replaced at its next test whatever its time (TEST_RULE_FIELDS).
            for name in TEST_RULE_FIELDS:
                setattr(defaults, name, getattr(current, name))
            kept = "map, run, PB, new-run choices and test rule"
        self._load_settings_form(defaults)
        self.settings_message.configure(
            text=f"Defaults loaded ({kept} kept); press Save settings to keep them.", fg=INK_2
        )

    # ================================================================ advanced page

    def _build_advanced(self, page: tk.Frame) -> None:
        defaults = PanelSettings()
        self.advanced_form: dict[str, tk.Variable] = {
            name: tk.BooleanVar() if isinstance(getattr(defaults, name), bool) else tk.StringVar()
            for name in ADVANCED_FIELDS
        }
        # What each box shows at the tested setup: a setting that shows something else is
        # marked as changed.
        self._advanced_defaults = {
            name: shown_advanced(name, getattr(defaults, name)) for name in ADVANCED_FIELDS
        }
        self._advanced_rows: dict[str, AdvancedRow] = {}
        self.advanced_folds: dict[str, FoldingCard] = {}
        self._advanced_backend = self.settings.new_run_backend
        # Packed first and at the bottom, so they stay in view while the page scrolls.
        actions = tk.Frame(page, bg=PAGE)
        actions.pack(side="bottom", fill="x", padx=20, pady=(8, 10))
        styled_button(actions, "Save settings", self.save_advanced, BLUE).pack(side="right")
        styled_button(actions, "Reset all to the tested setup", self.reset_advanced).pack(
            side="right", padx=(0, 8)
        )
        self.advanced_message = tk.Label(
            actions, text="", bg=PAGE, fg=INK_2, font=(FONT, 10), justify="left", anchor="w",
            wraplength=1000,
        )  # fmt: skip
        self.advanced_message.pack(side="left", fill="x", expand=True)
        self.advanced_scroll = ScrollPage(page, scrollbar=True)
        self.advanced_scroll.pack(fill="both", expand=True)
        # One column of a width that reads well, in the middle of the page.
        width = round(ADVANCED_WIDTH_PX * page.winfo_fpixels("1i") / 96)
        self._advanced_wrap = width - 40
        column = tk.Frame(self.advanced_scroll.body, bg=PAGE)
        column.pack(anchor="n", pady=(4, 16))
        tk.Frame(column, bg=PAGE, width=width, height=0).pack()

        head = tk.Frame(column, bg=PAGE)
        head.pack(fill="x", pady=(0, 14))
        tk.Label(head, text="Advanced settings", bg=PAGE, fg=INK, font=(FONT_BOLD, 15)).pack(
            anchor="w"
        )
        tk.Label(
            head,
            text="You do not have to change anything here: every setting starts at the setup "
            "that tested best. Click a section to open it; the ? next to a setting says more. "
            "Changes apply when a new run or league is made, so a run that exists keeps what "
            "it was made with.",
            bg=PAGE, fg=MUTED, font=(FONT, 10), justify="left", anchor="w", wraplength=width,
        ).pack(fill="x", pady=(4, 0))  # fmt: skip
        self.advanced_status = tk.Label(
            head, text="", bg=PAGE, fg=GOOD, font=(FONT_BOLD, 10), justify="left", anchor="w",
            wraplength=width,
        )  # fmt: skip
        self.advanced_status.pack(fill="x", pady=(12, 0))
        self.advanced_plan = tk.Label(
            head, text="", bg=PAGE, fg=INK_2, font=(FONT, 9), justify="left", anchor="w",
            wraplength=width,
        )  # fmt: skip
        self.advanced_plan.pack(fill="x", pady=(4, 0))

        folds = tk.Frame(column, bg=PAGE)
        folds.pack(fill="x")
        folds.grid_columnconfigure(0, weight=1)
        for index, section in enumerate(ADVANCED_SECTIONS):
            fold = FoldingCard(folds, section.title, section.summary, self._advanced_wrap)
            fold.frame.grid(row=index, column=0, sticky="ew", pady=(0, 10))
            self.advanced_folds[section.key] = fold
            for setting in section.settings:
                self._advanced_rows[setting.name] = self._advanced_setting(
                    fold, section.key, setting
                )
        self._build_recipe_fold(folds, len(ADVANCED_SECTIONS))
        for variable in self.advanced_form.values():
            variable.trace_add("write", self._mark_advanced_changes)

    def _setting_line(
        self, master: tk.Misc, label: str, short: str, more: str = "", *,
        check: tk.Variable | None = None, warn: bool = False, wrap: int | None = None,
    ) -> tuple[tk.Frame, tk.Frame, tk.Widget]:  # fmt: skip
        """A setting on the Advanced or Settings tab, not yet placed: its name (or a check
        box) with a "?" that shows ``more``, one plain sentence under the name (none when
        ``short`` is empty), and room on the right of the name's line for its box. Returns
        the setting's frame, the name's line and the name."""

        wrap = self._advanced_wrap if wrap is None else wrap
        row = tk.Frame(master, bg=SURFACE)
        line = tk.Frame(row, bg=SURFACE)
        line.pack(fill="x")
        if check is None:
            name: tk.Widget = tk.Label(line, text=label, bg=SURFACE, fg=INK, font=(FONT, 10))
        else:
            name = styled_check(line, label, check)
        name.pack(side="left")
        indent = 26 if check is not None else 0  # under the words, past the check box
        above: tk.Widget = line
        if short:
            above = tk.Label(
                row, text=short, bg=SURFACE, fg=WARNING if warn else MUTED, font=(FONT, 9),
                justify="left", anchor="w", wraplength=wrap - indent,
            )  # fmt: skip
            above.pack(fill="x", padx=(indent, 0), pady=(1, 0))
        if more:
            details = tk.Label(
                row, text=more, bg=SURFACE, fg=INK_2, font=(FONT, 9), justify="left",
                anchor="w", wraplength=wrap - indent,
            )  # fmt: skip
            chip = details_toggle(line, details, fill="x", padx=(indent, 0), pady=(3, 0),
                                  after=above)  # fmt: skip
            chip.pack(side="left", padx=(8, 0))
        return row, line, name

    def _advanced_setting(
        self, fold: FoldingCard, section: str, setting: AdvancedSetting
    ) -> AdvancedRow:
        variable = self.advanced_form[setting.name]
        row, line, name = self._setting_line(
            fold.body, setting.label, setting.short, setting.more,
            check=variable if setting.control == "check" else None, warn=setting.warn,
        )  # fmt: skip
        fold.add(row)
        box: tk.Widget | None = None
        if setting.control == "entry":
            box = styled_entry(line, variable, setting.width)
            box.configure(justify="right")
        elif setting.control == "spin":
            low, high = PanelSettings.LIMITS[setting.name]
            box = styled_spinbox(line, variable, low, high)
        elif setting.control == "menu":
            labels = list(ADVANCED_MENUS[setting.name].values())
            assert isinstance(variable, tk.StringVar)
            box = fit_menu(styled_menu(line, variable, labels), labels, 12)
        if box is not None:
            box.pack(side="right")
        # Shown left of the box while the setting differs from the tested setup.
        reset = tk.Label(
            line, text="Reset", bg=SURFACE, fg=BLUE, font=(FONT, 9, "underline"), cursor="hand2"
        )
        default = self._advanced_defaults[setting.name]
        reset.bind("<Button-1>", lambda _event: variable.set(default))
        return AdvancedRow(setting, section, row, name, reset)

    def _mark_advanced_changes(self, *_args: Any) -> None:
        """Mark what differs from the tested setup: the setting itself (blue, with a Reset
        link), its section's title line and the line at the top of the page."""

        backend = self._advanced_backend
        changed: list[str] = []
        counts = dict.fromkeys(self.advanced_folds, 0)
        for name, row in self._advanced_rows.items():
            differs = not same_shown(self.advanced_form[name].get(), self._advanced_defaults[name])
            row.name.configure(fg=BLUE if differs else INK)
            if differs and not row.reset.winfo_manager():
                row.reset.pack(side="right", padx=(0, 12))
            elif not differs and row.reset.winfo_manager():
                row.reset.pack_forget()
            if differs and backend in APPLIES[row.setting.where][1]:
                changed.append(row.setting.label)
                counts[row.section] += 1
        recipe = str(self.advanced_form["new_run_recipe"].get())
        auto = recipe in ("", RECIPE_AUTO_LABEL)
        if not auto:
            changed.append(f"{METHOD_NAMES[recipe_method(recipe)]} recipe {recipe}")
            counts["recipe"] += 1
        own = str(self.advanced_form["new_run_method"].get())
        if own in OWN_METHODS:  # IQN, Rainbow, CrossQ, REDQ or PPO
            changed.append(f"learning method {METHOD_LABELS[own]}")
            counts["recipe"] += 1
        for key, fold in self.advanced_folds.items():
            if counts[key]:
                fold.set_state(f"{counts[key]} changed", BLUE)
            else:
                fold.set_state("Tested setup", MUTED)
        if changed:
            many = len(changed)
            text = (
                f"{many} setting{'' if many == 1 else 's'} changed from the tested setup: "
                f"{', '.join(changed)}."
            )
        else:
            text = "Everything here is at the tested setup."
        try:
            unsaved = read_advanced(self.settings, self._advanced_texts()) != self.settings
        except ValueError:
            unsaved = True
        if unsaved:
            text += "  Not saved yet: press Save settings to keep it."
        self.advanced_status.configure(text=text, fg=BLUE if changed else GOOD)

    def _build_recipe_fold(self, folds: tk.Frame, index: int) -> None:
        fold = FoldingCard(
            folds, "Learning method and recipe",
            "QR-SAC, TQC, or IQN, Rainbow, CrossQ, REDQ, PPO or IQN + SAC (experimental), the "
            "kind of network, and the recipe: the numbers it learns with. You can make your own "
            "recipe.",
            self._advanced_wrap,
        )  # fmt: skip
        fold.frame.grid(row=index, column=0, sticky="ew", pady=(0, 10))
        self.advanced_folds["recipe"] = fold
        # QR-SAC and TQC are not kept by themselves: each is the chosen recipe's (QR-SAC for
        # Auto). IQN, Rainbow, CrossQ, REDQ and PPO, which are not recipes, are kept as the
        # setting new_run_method.
        self.recipe_method = tk.StringVar(value=METHOD_LABELS[METHOD_QRSAC])
        row, line, _name = self._setting_line(
            fold.body, "Learning method",
            "How the AI learns from its own driving. The recipe menus below list only this "
            "method's recipes.",
            METHOD_HELP,
        )  # fmt: skip
        fold.add(row)
        # Rebuilt when the kind of new run changes: IQN, Rainbow, CrossQ, REDQ and PPO are
        # offered for a GPU league only.
        self.method_menu_holder = tk.Frame(line, bg=SURFACE)
        self.method_menu_holder.pack(side="right")
        self._fill_method_menu()
        self.iqn_note = tk.Label(
            fold.body, text=IQN_NOTE, bg=SURFACE, fg=WARNING, font=(FONT, 9), justify="left",
            anchor="w", wraplength=self._advanced_wrap,
        )  # fmt: skip
        fold.add(self.iqn_note, pady=(8, 0))
        self.iqn_note.grid_remove()
        for setting in RECIPE_SECTION_SETTINGS:
            self._advanced_rows[setting.name] = self._advanced_setting(fold, "recipe", setting)
        row, line, _name = self._setting_line(
            fold.body, "Recipe for a new run or league",
            "With QR-SAC, Auto uses the tested recipe for the kind of run. A recipe chosen here "
            "is used by every car of a new league.",
            "Auto follows the Settings tab: 'New runs use config' for a single run, 'Reward in "
            "a new GPU league' for a GPU league (on a map added with no lap the trainer then "
            "picks the short recipe), and the tested mix of recipes for a league without a GPU "
            "learner. A GPU league is offered only the recipes of the larger driver it "
            "learns (tickgym-big).",
        )  # fmt: skip
        fold.add(row)
        self._recipe_row = row  # hidden while IQN is chosen
        self.recipe_menu_holder = tk.Frame(line, bg=SURFACE)
        self.recipe_menu_holder.pack(side="right")
        self.recipe_about = tk.Label(
            row, text="", bg=SURFACE, fg=INK_2, font=(FONT, 9), justify="left", anchor="w",
            wraplength=self._advanced_wrap,
        )  # fmt: skip
        self.recipe_about.pack(fill="x", pady=(3, 0))
        self.recipe_method.trace_add("write", self._method_chosen)
        self.advanced_form["new_run_recipe"].trace_add("write", self._describe_recipe)
        self.recipe_opener = tk.Label(
            fold.body, bg=SURFACE, fg=BLUE, font=(FONT_BOLD, 10), cursor="hand2", anchor="w"
        )
        fold.add(self.recipe_opener, pady=(18, 0))
        self.recipe_opener.bind(
            "<Button-1>", lambda _event: self.show_recipe_maker(not self._recipe_maker_shown)
        )
        self.recipe_maker = tk.Frame(fold.body, bg=SURFACE)
        fold.add(self.recipe_maker, pady=(6, 0))
        self._build_recipe_maker(self.recipe_maker)
        self.show_recipe_maker(False)

    def show_recipe_maker(self, shown: bool) -> None:
        self._recipe_maker_shown = shown
        words = "Hide the recipe maker" if shown else "Make your own recipe"
        show_arrow(self.recipe_opener, shown, words, BLUE)
        if shown and self._chosen_method() not in (*IQN_METHODS, METHOD_HANDOVER):
            self.recipe_maker.grid()
        else:
            self.recipe_maker.grid_remove()

    def _fill_method_menu(self) -> None:
        """(Re)build the Learning method menu for the kind of new run: IQN and Rainbow (and
        the other experimental methods) are offered for a GPU league only. The method chosen
        is always shown, offered or not (a new run is then refused in words, see
        ``check_iqn_choices``)."""

        offered = [METHOD_LABELS[method] for method in methods_for(self._advanced_backend)]
        shown = str(self.recipe_method.get())
        if shown not in offered:
            offered.append(shown)
        for child in self.method_menu_holder.winfo_children():
            child.destroy()
        menu = styled_menu(self.method_menu_holder, self.recipe_method, offered)
        fit_menu(menu, offered, 12).pack()

    def _show_method_rows(self) -> None:
        """While IQN or Rainbow is chosen the recipe and network menus do not apply: they are
        hidden, and one sentence (IQN_NOTE, RAINBOW_NOTE) says why. While CrossQ, REDQ or PPO
        is chosen only the network menu is hidden (they keep QR-SAC's driver on plain
        layers); the recipe menus stay, and the sentence says which of the recipe's numbers
        they use. With PPO the settings that mean nothing to it (PPO_HIDDEN_SETTINGS) are
        hidden too."""

        if not hasattr(self, "recipe_maker"):
            return  # still being built
        method = self._chosen_method()
        # IQN + SAC's recipe follows the reward too: the recipe menus are hidden as for IQN.
        iqn = method in (*IQN_METHODS, METHOD_HANDOVER)
        ppo = method == METHOD_PPO
        plain_only = method in OWN_METHODS
        for widget in (self._recipe_row, self.recipe_opener):
            if iqn:
                widget.grid_remove()
            else:
                widget.grid()
        if iqn or not self._recipe_maker_shown:
            self.recipe_maker.grid_remove()
        else:
            self.recipe_maker.grid()
        network = self._advanced_rows.get("gym_network")
        if network is not None:
            if plain_only or self._advanced_backend not in APPLIES[network.setting.where][1]:
                network.frame.grid_remove()
            else:
                network.frame.grid()
        if plain_only:
            self.iqn_note.configure(text=own_method_note(method))
            self.iqn_note.grid()
        else:
            self.iqn_note.grid_remove()
        backend = self._advanced_backend
        for name in PPO_HIDDEN_SETTINGS:
            row = self._advanced_rows.get(name)
            if row is None:
                continue
            if ppo or backend not in APPLIES[row.setting.where][1]:
                row.frame.grid_remove()
            else:
                row.frame.grid()
        # A section left with nothing to show folds away (with PPO: "Speed and memory").
        for key, fold in self.advanced_folds.items():
            if key == "recipe":
                continue
            shown = any(
                row.section == key
                and backend in APPLIES[row.setting.where][1]
                and not (ppo and row.setting.name in PPO_HIDDEN_SETTINGS)
                for row in self._advanced_rows.values()
            )
            if shown:
                fold.frame.grid()
            else:
                fold.frame.grid_remove()

    def _build_recipe_maker(self, maker: tk.Frame) -> None:
        wrap = self._advanced_wrap
        tk.Label(
            maker,
            text="Start from a recipe, change the numbers you want to try (a changed number "
            "turns blue), give it a name and save it. Only the numbers you change differ from "
            "the recipe you started from, the trainer's own checks read it before it is kept, "
            "and the recipes that came with the trainer are never changed.",
            bg=SURFACE, fg=MUTED, font=(FONT, 9), justify="left", anchor="w", wraplength=wrap,
        ).pack(fill="x")  # fmt: skip
        row, _line, _name = self._setting_line(
            maker, "Before you make one",
            "A run that continues a champion needs the champion's network size and look-ahead "
            "points.",
            "Start from offers the recipes of the learning method chosen above. A recipe with "
            "Top quantiles dropped above 0 is TQC, else QR-SAC, and it is listed under that "
            "method once saved. A GPU league uses the 'big' recipes (tickgym-big) or one saved "
            "from them, and takes its samples per update and replay size from How a league "
            "learns, not from the recipe. The network type is chosen above. Plain SAC is only "
            "in the old live-game trainer. CrossQ and REDQ are not recipes: they are the "
            "experimental learning methods above, and with them a recipe's critic, learning-rate "
            "and update numbers are not used.",
        )  # fmt: skip
        row.pack(fill="x", pady=(10, 0))

        self.recipe_base = tk.StringVar()
        self.recipe_name = tk.StringVar()
        self.recipe_all = tk.BooleanVar(value=False)
        self.recipe_vars = {(field.section, field.key): tk.StringVar() for field in RECIPE_FIELDS}
        self._recipe_shown: dict[tuple[str, str], str] = {}  # each box as the base has it
        self._recipe_boxes: dict[tuple[str, str], tk.Entry] = {}
        self._recipe_expert: list[tk.Widget] = []  # hidden until "Show every number"
        top = tk.Frame(maker, bg=SURFACE)
        top.pack(fill="x", pady=(14, 0))
        tk.Label(top, text="Start from", bg=SURFACE, fg=INK, font=(FONT, 10)).pack(side="left")
        self.recipe_base_holder = tk.Frame(top, bg=SURFACE)
        self.recipe_base_holder.pack(side="left", padx=(8, 0))
        styled_check(maker, "Show every number (for experts)", self.recipe_all).pack(
            anchor="w", pady=(10, 0)
        )
        self.recipe_hint = tk.Label(
            maker, text="Point at a number to see what it does.", bg=RAISED, fg=INK_2,
            font=(FONT, 9), justify="left", anchor="w", wraplength=wrap - 20, padx=10, pady=6,
        )  # fmt: skip
        self.recipe_hint.pack(fill="x", pady=(10, 0))

        groups = tk.Frame(maker, bg=SURFACE)
        groups.pack(fill="x", pady=(10, 0))
        for column, (title, fields) in enumerate(RECIPE_GROUPS):
            groups.grid_columnconfigure(column, weight=1, uniform="recipe")
            group = tk.Frame(groups, bg=SURFACE)
            group.grid(row=0, column=column, sticky="new", padx=(0 if column == 0 else 20, 0))
            group.grid_columnconfigure(0, weight=1)
            tk.Label(group, text=title.upper(), bg=SURFACE, fg=MUTED, font=(FONT_BOLD, 8)).grid(
                row=0, column=0, columnspan=2, sticky="w", pady=(0, 4)
            )
            index = 1
            for field in fields:
                key = (field.section, field.key)
                label = tk.Label(
                    group, text=field.label, bg=SURFACE, fg=INK, font=(FONT, 9), anchor="w",
                    justify="left", wraplength=180,
                )  # fmt: skip
                box = styled_entry(group, self.recipe_vars[key], 8)
                if field.kind == "floats":  # a long list: its box gets a line of its own
                    label.grid(row=index, column=0, columnspan=2, sticky="w", pady=(2, 0))
                    box.configure(width=18)
                    box.grid(row=index + 1, column=0, columnspan=2, sticky="ew", pady=2)
                    index += 2
                else:
                    label.grid(row=index, column=0, sticky="w", pady=2)
                    box.grid(row=index, column=1, sticky="e", pady=2)
                    index += 1
                self._recipe_boxes[key] = box
                if not field.basic:
                    self._recipe_expert += [label, box]
                for widget in (label, box):
                    widget.bind("<Enter>", lambda _e, f=field: self._recipe_hint(f), add="+")
                box.bind("<FocusIn>", lambda _e, f=field: self._recipe_hint(f), add="+")
                self.recipe_vars[key].trace_add(
                    "write", lambda *_args, f=field: self._mark_recipe_box(f)
                )

        bottom = tk.Frame(maker, bg=SURFACE)
        bottom.pack(fill="x", pady=(16, 0))
        tk.Label(bottom, text="Name: custom-", bg=SURFACE, fg=INK, font=(FONT, 10)).pack(
            side="left"
        )
        styled_entry(bottom, self.recipe_name, 18).pack(side="left", padx=(2, 10))
        styled_button(bottom, "Save as new recipe", self.save_recipe, BLUE).pack(side="left")
        self.recipe_message = tk.Label(
            maker, text="", bg=SURFACE, fg=INK_2, font=(FONT, 10), wraplength=wrap,
            justify="left", anchor="w",
        )  # fmt: skip
        self.recipe_message.pack(fill="x", pady=(10, 0))
        self.recipe_base.trace_add("write", self._fill_recipe_editor)
        self.recipe_all.trace_add("write", self._show_recipe_fields)
        self._fill_recipe_menus()  # (it also picks the recipe to start from)
        self._show_recipe_fields()

    def _recipe_hint(self, field: RecipeField) -> None:
        self.recipe_hint.configure(text=f"{field.label}: {field.help}", fg=INK)

    def _mark_recipe_box(self, field: RecipeField) -> None:
        """A number that differs from the recipe started from is blue."""

        key = (field.section, field.key)
        same = same_recipe_text(field, self.recipe_vars[key].get(), self._recipe_shown.get(key, ""))
        self._recipe_boxes[key].configure(fg=INK if same else BLUE)

    def _show_recipe_fields(self, *_args: Any) -> None:
        every = bool(self.recipe_all.get())
        for widget in self._recipe_expert:
            if every:
                widget.grid()
            else:
                widget.grid_remove()

    def _chosen_method(self) -> str:
        shown = self.recipe_method.get()
        return next((key for key, words in METHOD_LABELS.items() if words == shown), METHOD_QRSAC)

    def _method_chosen(self, *_args: Any) -> None:
        """Keep the chosen recipe one of the chosen method's (Auto is QR-SAC), and list only
        that method's recipes. IQN and Rainbow have none: the recipe goes back to Auto and the
        network to plain layers (IQN's own network is all they build), and both menus are
        hidden. CrossQ and REDQ take QR-SAC's recipes (a TQC one goes back to Auto) and plain
        layers: the network menu is hidden."""

        method = self._chosen_method()
        self.advanced_form["new_run_method"].set(method if method in OWN_METHODS else "")
        chosen = self.advanced_form["new_run_recipe"]
        current = str(chosen.get())
        auto = current in ("", RECIPE_AUTO_LABEL)
        if method in (*IQN_METHODS, METHOD_HANDOVER):
            if not auto:
                chosen.set(RECIPE_AUTO_LABEL)
            self.advanced_form["gym_network"].set(NETWORK_LABELS[PLAIN_NETWORK])
            self._fill_recipe_menus()
            self._show_method_rows()
            return
        if method in DRIVER_METHODS:
            if not auto and recipe_method(current) != METHOD_QRSAC:
                chosen.set(RECIPE_AUTO_LABEL)
            self.advanced_form["gym_network"].set(NETWORK_LABELS[PLAIN_NETWORK])
            self._fill_recipe_menus()
            self._show_method_rows()
            return
        self._show_method_rows()
        if (method == METHOD_QRSAC) if auto else recipe_method(current) == method:
            self._fill_recipe_menus()
            return
        if method == METHOD_QRSAC:
            chosen.set(RECIPE_AUTO_LABEL)
        else:
            choices = recipes_for(method, self._advanced_backend)
            if not choices:
                self.advanced_message.configure(
                    text=f"There is no {METHOD_NAMES[method]} recipe for this kind of run yet: "
                    "make one under Make your own recipe (Top quantiles dropped above 0).",
                    fg=WARNING,
                )
                self.recipe_method.set(METHOD_LABELS[recipe_method(current) if not auto
                                                     else METHOD_QRSAC])  # fmt: skip
                return
            chosen.set(first_recipe(choices))
        self._fill_recipe_menus()

    def _fill_recipe_menus(self) -> None:
        """(Re)build the two recipe menus with the chosen method's recipes (for a GPU league
        only the big ones), so a recipe saved a moment ago is offered too."""

        method = self._chosen_method()
        mine = recipes_for(method, self._advanced_backend)
        chosen = self.advanced_form["new_run_recipe"]
        assert isinstance(chosen, tk.StringVar)
        current = str(chosen.get())
        # Auto is QR-SAC's tested recipe, which CrossQ and REDQ take as well.
        auto = method in (METHOD_QRSAC, *DRIVER_METHODS)
        options = ([RECIPE_AUTO_LABEL] if auto else []) + mine
        if current and current != RECIPE_AUTO_LABEL and current not in options:
            options.append(current)  # what was chosen is always shown as it is
        bases = mine or forever_configs()
        for holder, variable, items in (
            (self.recipe_menu_holder, chosen, options or [RECIPE_AUTO_LABEL]),
            (self.recipe_base_holder, self.recipe_base, bases or [""]),
        ):
            for child in holder.winfo_children():
                child.destroy()
            fit_menu(styled_menu(holder, variable, items), items, 30).pack()
        if bases and str(self.recipe_base.get()) not in bases:
            self.recipe_base.set(first_recipe(bases))

    def _describe_recipe(self, *_args: Any) -> None:
        """Say in a line what the chosen recipe is (for Auto, the one it stands for now)."""

        chosen = str(self.advanced_form["new_run_recipe"].get())
        if chosen not in ("", RECIPE_AUTO_LABEL):
            self.recipe_about.configure(text=f"This recipe: {recipe_words(chosen)}.")
            return
        backend = self._advanced_backend
        if backend == BACKEND_LEAGUE:
            text = "Auto is the tested mix of recipes for a league without a GPU learner."
        else:
            plan = dataclasses.replace(
                self.settings, new_run_backend=backend, new_run_recipe="", new_run_method=""
            )
            name = new_run_config_name(plan)
            text = f"Auto is now {name}: {recipe_words(name)}."
            if backend == BACKEND_GPU_LEAGUE:
                text += " On a map added with no lap the trainer picks the short recipe instead."
        self.recipe_about.configure(text=text)

    def _fill_recipe_editor(self, *_args: Any) -> None:
        """Show the chosen recipe's numbers in the editor's boxes."""

        from tmrl_speedrun.config import load_config

        base = str(self.recipe_base.get())
        try:
            config = load_config(CONFIGS_DIR / base)
        except Exception as exc:  # the editor says so; the panel carries on
            self.recipe_message.configure(text=f"{base} cannot be read: {exc}", fg=CRITICAL)
            return
        for field in RECIPE_FIELDS:
            key = (field.section, field.key)
            text = recipe_text(field, recipe_value(config, field))
            self._recipe_shown[key] = text  # first, so the box is not marked as changed
            self.recipe_vars[key].set(text)
        self.recipe_message.configure(
            text=f"Showing the numbers of {base}. Change some, give the new recipe a name and "
            "press Save as new recipe.",
            fg=INK_2,
        )

    def save_recipe(self) -> None:
        edits = {key: str(variable.get()) for key, variable in self.recipe_vars.items()}
        try:
            path = write_custom_recipe(str(self.recipe_base.get()), self.recipe_name.get(), edits)
        except ValueError as exc:
            self.recipe_message.configure(text=f"Not saved: {exc}.", fg=CRITICAL)
            return
        self.recipe_name.set("")
        self._fill_recipe_menus()
        method = METHOD_NAMES[recipe_method(path.name)]
        self.recipe_message.configure(
            text=f"Saved configs/{path.name}, a {method} recipe. To use it, choose Learning "
            f"method {method} and then it under 'Recipe for a new run or league' above (or "
            "'New runs use config' on the Settings tab), and press Save settings.",
            fg=GOOD,
        )
        self._append_log(f"Recipe saved: configs/{path.name} (from {self.recipe_base.get()}).")

    def _load_advanced_form(self, settings: PanelSettings | None = None) -> None:
        current = settings or self.settings
        self._advanced_backend = current.new_run_backend  # the recipe menus depend on it
        for name, variable in self.advanced_form.items():
            value = shown_advanced(name, getattr(current, name))
            variable.set(bool(value) if isinstance(variable, tk.BooleanVar) else value)
        # The method menu follows the recipe (or IQN, kept by itself); setting it refills the
        # recipe menus and shows or hides the rows that IQN does not use.
        self.recipe_method.set(METHOD_LABELS[chosen_method(current)])
        self._describe_recipe()
        self._refresh_advanced_plan(current)
        if settings is None:
            self.advanced_message.configure(text="", fg=INK_2)

    def _advanced_texts(self) -> dict[str, Any]:
        """What the Advanced tab's boxes hold, with the menus' words turned back into the
        values the settings keep."""

        def key_of(labels: Mapping[str, str], shown: Any, default: str) -> str:
            return next((key for key, text in labels.items() if text == shown), default)

        texts: dict[str, Any] = {}
        for name, variable in self.advanced_form.items():
            value = variable.get()
            if name == "gym_sight":
                value = key_of(SIGHT_LABELS, value, SIGHT_AUTO)
            elif name == "gym_network":
                value = key_of(NETWORK_LABELS, value, PLAIN_NETWORK)
            elif name == "gym_steering":
                value = key_of(STEERING_LABELS, value, DEFAULT_STEERING)
            elif name == "new_run_recipe" and value == RECIPE_AUTO_LABEL:
                value = ""
            texts[name] = value
        return texts

    def _refresh_advanced_plan(self, current: PanelSettings) -> None:
        """Show only the settings that apply to the kind of run new runs drive, and say what
        the next new run would be."""

        backend = current.new_run_backend
        self._advanced_backend = backend
        hidden = 0
        shown_sections = {"recipe"}
        for row in self._advanced_rows.values():
            if backend in APPLIES[row.setting.where][1]:
                row.frame.grid()
                shown_sections.add(row.section)
            else:
                row.frame.grid_remove()
                hidden += 1
        for key, fold in self.advanced_folds.items():
            if key in shown_sections:
                fold.frame.grid()
            else:
                fold.frame.grid_remove()
        # IQN is offered for a GPU league only, and hides the network row while chosen.
        self._fill_method_menu()
        self._show_method_rows()
        try:
            check_advanced_choices(current)
            problem = ""
        except ValueError as exc:
            problem = f" A new run would not start with these settings: {exc}."
        others = (
            f" {hidden} setting{'' if hidden == 1 else 's'} for other kinds of run "
            f"{'is' if hidden == 1 else 'are'} hidden."
            if hidden
            else ""
        )
        self.advanced_plan.configure(
            text=f"Showing the settings for new runs that drive: {BACKEND_LABELS[backend]} "
            f"(chosen on the Settings tab).{others}\nThe next new run: "
            f"{describe_new_run(current)}.{problem}",
            fg=WARNING if problem else INK_2,
        )
        self._mark_advanced_changes()

    def save_advanced(self) -> None:
        try:
            updated = read_advanced(self.settings, self._advanced_texts())
        except ValueError as exc:
            self.advanced_message.configure(text=f"Not saved: {exc}.", fg=CRITICAL)
            return
        previous = self.settings
        self.settings = updated
        save_panel_file(settings=dataclasses.asdict(updated))
        notes = [
            "Saved. These apply to the next new run or league; runs that exist keep what they "
            "were made with."
        ]
        running, _kind, _run = self._running()
        if updated.stop_below_seconds != previous.stop_below_seconds and running:
            if self._outside is not None:
                notes.append(
                    f"The stop rule was not applied to '{self.run_name}', which was started "
                    "outside this panel."
                )
            elif self.child_kind != "play":
                updated.limits().write(self.run_root / SESSION_LIMITS_FILE)
                notes.append("The stop rule applies to the running session too.")
        blocks_changed = updated.kill_blocks_when_stalled != previous.kill_blocks_when_stalled
        if (
            blocks_changed
            and running
            and self._outside is None
            and self.child_kind != "play"
            and one_learner_league(updated, self.run_name)
        ):
            updated.limits().write(self.run_root / SESSION_LIMITS_FILE)
            notes.append("The kill block rule applies to the league that is training too.")
        self._load_advanced_form()
        try:
            check_advanced_choices(updated)
        except ValueError as exc:
            notes.append(f"Careful: a new run would not start with these: {exc}.")
            self.advanced_message.configure(text=" ".join(notes), fg=WARNING)
            return
        self.advanced_message.configure(text=" ".join(notes), fg=GOOD)

    def reset_advanced(self) -> None:
        defaults = dataclasses.replace(self.settings, **advanced_values(PanelSettings()))
        self._load_advanced_form(defaults)
        self.advanced_message.configure(
            text="Defaults loaded into this tab; press Save settings to keep them.", fg=INK_2
        )

    def _switch_run(self, run_name: str) -> None:
        self.run_name = run_name
        self.run_root = RUNS_ROOT / run_name
        self.monitor = LeagueRunMonitor(self.run_root)
        self._load_monitor()
        self._steps = StepTracker()
        self._lap_seen = None
        self.log_offset = None
        self.last_log_line = ""
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self._refresh_charts()
        self._charts_stale, self._next_chart_draw = True, 0.0

    def _load_monitor(self) -> None:
        """Read the files of the run on screen (``run_root``) on a worker thread, then show
        them (_on_monitor_read). A long run's event log is gigabytes and takes seconds to
        read, which on the window's own thread froze it. Until then the empty monitor in
        ``monitor`` is not polled; after it, the window's thread reads only what is new.
        One read at a time: a run chosen while another is read is read next."""

        root = self.run_root
        self._monitor_wanted = root
        if self._monitor_reading is not None:
            return
        self._monitor_reading = root

        def work() -> None:
            try:
                monitor: RunMonitor | None = read_run_monitor(root)
            except Exception:  # (MemoryError and the like) the window's thread tries instead
                monitor = None
            self.events.put(("monitor_read", (root, monitor)))

        threading.Thread(target=work, name="panel-run-read", daemon=True).start()

    def _on_monitor_read(self, root: Path, monitor: RunMonitor | None) -> None:
        """A worker's read of a run is in: shown if that run is still the one on screen."""

        self._monitor_reading = None
        if self._monitor_wanted != root:
            self._load_monitor()  # another run was chosen meanwhile: read that one now
            return
        self._monitor_wanted = None
        if monitor is not None and root == self.run_root:
            self.monitor = monitor
        self._charts_stale, self._next_chart_draw = True, 0.0
        self._refresh_tiles()

    # ------------------------------------------------ a run started outside the panel

    def _shown_track(self) -> str:
        """The map of the run on screen."""

        return self.settings.track if self._outside is None else self._outside[0]

    def _shown_pb(self) -> float:
        """The PB the run on screen is measured against: its own map's."""

        return self.settings.pb_seconds if self._outside is None else self._outside[1]

    def _follow_outside_run(self, now: float) -> None:
        """Show a training session that was started outside the panel (a queue of leagues,
        a command) while it runs, and go back to the chosen run some minutes after it has
        ended. Only what is on screen changes: the settings, the map's kill blocks and
        Start keep to the map and run chosen here."""

        if self.child is not None and self.child.poll() is None:
            return
        run = outside_run_to_show(self.external, self.run_name)
        if run is not None:
            track_id = run_track(run)
            track = find_track(track_id)
            pb_s = (
                track.pb_seconds
                if track is not None and track.pb_seconds is not None
                else self.settings.pb_seconds
            )
            self._outside = (track_id, float(pb_s))
            self._outside_seen = now
            self._switch_run(run)
            self._refresh_footer()
            self._refresh_tiles()
            self._append_log(
                f"Showing run '{run}' on {track_labels().get(track_id, track_id)}: it is "
                "training, started outside this panel. The panel goes back to run "
                f"'{self.settings.run_name}' when it has ended."
            )
            return
        if self._outside is None:
            return
        if any(
            kind == "train" and name == self.run_name for _pid, kind, name in self.external
        ) or whole_run_of(self.external, self.run_name):
            self._outside_seen = now
        elif now - self._outside_seen > OUTSIDE_GRACE_S:
            self._leave_outside_run("the session started outside this panel has ended")

    def _follow_handover_step(self) -> None:
        """While IQN + SAC runs its first steps, show the league of the step that is
        running (its own folder is empty until the last step). Start and Stop still act on
        the run as a whole (``child_run``)."""

        run = self.child_run
        if not run or self._outside is not None:
            return
        want = handover_step_to_show(run) or run
        if want == self.run_name:
            return
        self._switch_run(want)
        self._refresh_tiles()
        self._append_log(
            f"Showing league '{want}', the step of IQN + SAC that is running; Stop stops "
            f"run '{run}' as a whole."
            if want != run
            else f"Showing run '{run}': IQN + SAC's last step, the league itself, has started."
        )

    def _leave_outside_run(self, why: str) -> None:
        """Back to the run chosen in Settings, if another one is on screen."""

        if self._outside is None:
            return
        self._outside = None
        self._switch_run(self.settings.run_name)
        self._refresh_footer()
        self._refresh_tiles()
        self._append_log(f"Back on run '{self.settings.run_name}': {why}.")

    # ================================================================ a new version

    def _show_update(
        self, text: str, button: str | None = None, *, error: bool = False, usable: bool = True
    ) -> None:
        """Show the line about a new version above the footer, with or without its button;
        no text takes the line away."""

        if not text:
            self.update_bar.pack_forget()
            return
        self.update_label.configure(text=text, fg=CRITICAL if error else INK_2)
        if button is None:
            self.update_button.pack_forget()
        else:
            self.update_button.configure(text=button, state="normal" if usable else "disabled")
            self.update_button.pack(side="left", padx=(12, 0))
        self.update_bar.pack(side="bottom", fill="x", padx=20, pady=(4, 0), after=self.footer)

    def _look_for_update(self) -> None:
        """Ask the website which version it offers. A thread asks, so the window never
        waits for the network; the answer comes back through the panel's queue."""

        self._update_looking = True

        def work() -> None:
            try:
                result = trainer_updates.check(PROJECT_ROOT)
            except Exception as exc:  # the look must never take the panel down
                result = trainer_updates.CheckResult("", problem=f"{type(exc).__name__}: {exc}.")
            self.events.put(("update_checked", result))

        threading.Thread(target=work, name="panel-update-check", daemon=True).start()

    def _on_update_checked(self, result: trainer_updates.CheckResult) -> None:
        self._update_looking = False
        if self._update_state in ("working", "done"):
            return
        if result.problem:
            # No internet is no news: said once in the log, and what is shown stays.
            if not self._update_problem_said:
                self._update_problem_said = True
                self._append_log(
                    f"Could not look for a new version of the trainer. {result.problem} "
                    "(The Settings tab has the switch for this look.)"
                )
            return
        offered = result.update
        if offered is None:
            self._update, self._update_state = None, ""
            self._show_update("")
            return
        if self._update is None or self._update.version != offered.version:
            self._append_log(
                f"Version {offered.version} of the trainer is available: see the line at "
                "the bottom of the window."
            )
        self._update, self._update_state = offered, "offered"
        self._show_update(update_line(offered, result.installed), "Update")

    def _update_setting_changed(self, enabled: bool) -> None:
        """The look for new versions was switched on (look now) or off (say no more)."""

        if enabled:
            self._next_update_check = 0.0
        elif self._update_state in ("offered", "failed"):
            self._update, self._update_state = None, ""
            self._show_update("")

    def _update_refused(self) -> bool:
        """Whether the trainer cannot be updated right now; the person is told why."""

        refusal = update_refusal(self._running()[0], trainer_updates.busy(PROJECT_ROOT))
        if refusal:
            messagebox.showwarning("Stop training first", refusal, parent=self.root)
        return bool(refusal)

    def update_now(self) -> None:
        """The Update button: ask first, then download the new version, check it and put
        it in place. A thread does the work and the line shows each step."""

        update = self._update
        if update is None or self._update_state not in ("offered", "failed"):
            return
        if self._update_refused():
            return
        if not messagebox.askyesno(
            "Update the trainer?", update_question(update), parent=self.root
        ):
            return
        if self._update_refused():  # training can be started while the question is up
            return
        self._update_state = "working"
        self._show_update(f"Updating to version {update.version} ...", UPDATE_WORKING, usable=False)

        def work() -> None:
            try:
                done = trainer_updates.install(
                    update, PROJECT_ROOT, say=lambda text: self.events.put(("update_step", text))
                )
                outcome = (True, done.version)
            except trainer_updates.UpdateError as exc:
                outcome = (False, update_failed_text(exc))
            except Exception as exc:  # install() turns every failure into an UpdateError
                outcome = (False, f"{type(exc).__name__}: {exc}")
            self.events.put(("update_done", outcome))

        # Not a daemon thread: closing the window must not cut the moving of folders short.
        threading.Thread(target=work, name="panel-update").start()

    def _on_update_done(self, ok: bool, text: str) -> None:
        if ok:
            self._update_state = "done"
            said = update_done_text(text)
            self._show_update(said)
            self._append_log(said)
            messagebox.showinfo("Updated", said, parent=self.root)
            return
        self._update_state = "failed"
        self._show_update(f"Not updated: {text}", "Try again", error=True)
        self._append_log(f"The trainer was not updated: {text}", error=True)
        messagebox.showerror("Not updated", text, parent=self.root)

    # ================================================================ hotkeys

    def _start_hotkeys(self) -> None:
        if self.hotkeys is not None:
            self.hotkeys.stop()
            self.hotkeys = None
        if not (self.hotkeys_allowed and self.settings.hotkeys_enabled):
            return
        toggle_name, stop_name = self.settings.hotkey_names()
        self.hotkeys = GlobalHotkeys(
            {
                HOTKEY_TOGGLE: (FUNCTION_KEYS[self.settings.toggle_key], toggle_name),
                HOTKEY_STOP: (FUNCTION_KEYS[self.settings.stop_key], stop_name),
            },
            lambda hotkey: self.events.put(("hotkey", hotkey)),
        )
        self.hotkeys.start()
        self.hotkeys.ready.wait(2.0)
        if self.hotkeys.failed:
            self._append_log(
                "Could not register hotkey(s) "
                + ", ".join(self.hotkeys.failed)
                + " (another program uses them). Pick other keys on the Settings tab.",
                error=True,
            )

    def _refresh_footer(self) -> None:
        if self.hotkeys_allowed and self.settings.hotkeys_enabled:
            toggle_name, stop_name = self.settings.hotkey_names()
            text = (
                f"Hotkeys (work while the game is in front):   {toggle_name}  start / stop "
                f"training      {stop_name}  stop"
            )
        else:
            text = "Global hotkeys are off (Settings tab)."
        self.hotkey_hint.configure(text=text)
        self.pb_hint.configure(
            text=f"Your PB {race_time(self._shown_pb())}  ·  times use the training timer, "
            "not official PBs"
        )
        config_name, _origin = run_config(self.run_name, new_run_config_name(self.settings))
        short = config_name.removeprefix("tmrl-train-qrsac-").removesuffix(".toml")
        map_name = track_labels().get(self._shown_track(), self._shown_track())
        self._subtitle_text = (
            f"Control Panel  ·  {map_name}  ·  run {self.run_name}  ·  {short}"
            + (
                f"  ·  league of {league_size(self.run_name)} cars"
                if league_size(self.run_name)
                else "  ·  headless"
                if self._headless()
                else ""
            )
            + ("" if self._outside is None else "  ·  started outside this panel")
        )
        self.subtitle.configure(text=self._subtitle_text)
        # A longer or shorter subtitle can make the bar too wide, or roomy enough again.
        self.root.after_idle(self._fit_app_bar)

    # ================================================================ actions

    def _headless(self) -> bool:
        """Whether this run drives a headless gym: recorded, or chosen for a run not yet made."""

        if run_backend(self.run_name) is not None:
            return True
        _name, origin = run_config(self.run_name, self.settings.new_run_config)
        return origin == "new" and self.settings.new_run_backend != BACKEND_LIVE

    def _take_processes(self, processes: Sequence[TrainerProcess]) -> None:
        """Keep what a look at the PC's processes found: this folder's sessions as the
        panel's (``external``), another copy's apart (``others``), each told about once.
        One session can show as two processes (the venv's python.exe starts the real one),
        so a session is told about by what it is, not by its process number."""

        self.external = [(each.pid, each.kind, each.run) for each in processes if each.own]
        self.others = [each for each in processes if not each.own]
        seen = {(other.kind, other.run, str(other.script)) for other in self.others}
        for other in self.others:
            key = (other.kind, other.run, str(other.script))
            if key not in self._others_said:
                self._others_said.add(key)
                self._append_log(
                    f"Busy: {other_copy_words(other)}. Start waits until it has ended."
                )
        self._others_said &= seen  # one that ended is told about again if it comes back

    def _running(self) -> tuple[bool, str | None, str | None]:
        """(something of this folder's trainer is driving, "train" or "play", its run).
        Another copy's session is not counted (``others``): it is not the panel's to stop."""

        if self.child is not None and self.child.poll() is None:
            return True, self.child_kind, self.child_run or self.run_name
        if self.external:
            # Stop is for an IQN + SAC run as a whole, not for the step on screen.
            whole = whole_run_of(self.external, self.run_name)
            if whole is not None:
                return True, "train", whole
            # Prefer the session of the run on screen when several are running.
            for _pid, kind, run in self.external:
                if run == self.run_name:
                    return True, kind, run
            _pid, kind, run = self.external[0]
            return True, kind, run
        return False, None, None

    def _act_on_the_chosen_run(self) -> None:
        """Start and Play are for the run chosen in Settings, never for a run that is on
        screen only because it was training when it was started somewhere else."""

        if not self._running()[0]:
            self._leave_outside_run("Start and Play use the run chosen in Settings")

    def start_training(self) -> None:
        self._act_on_the_chosen_run()
        # A block moved in the game a moment ago must be in the map's record before the
        # trainer reads it.
        self._sync_kill_blocks(force=True)
        settings = self.settings
        limits = settings.limits()
        arguments = [
            "--eval-every", str(settings.eval_every),
            "--laps-per-side", str(settings.laps_per_side),
            "--promote-margin-ms", str(settings.promote_margin_ms),
            "--rollback-after", str(settings.rollback_after),
        ]  # fmt: skip
        if limits.max_training_laps is not None:
            arguments += ["--max-laps", str(limits.max_training_laps)]
        if limits.max_minutes is not None:
            arguments += ["--max-minutes", f"{limits.max_minutes:g}"]
        if limits.stop_below_ms is not None:
            arguments += ["--stop-below-seconds", f"{limits.stop_below_ms / 1000:.3f}"]
        if limits.polish_after_stall_minutes is not None:
            # Only a league acts on it; any other run trains on as before.
            arguments += ["--polish-when-stalled", f"{limits.polish_after_stall_minutes:g}"]
        arguments += session_arguments(settings, self.run_name)
        try:
            arguments += one_learner_arguments(settings, self.run_name)
        except ValueError as exc:
            self._append_log(f"Not started: {exc}.", error=True)
            return
        name, origin = run_config(self.run_name, settings.new_run_config)
        if origin == "new":
            made_by = settings
            if settings.new_run_method != METHOD_HANDOVER and handover_in_progress(self.run_name):
                # An IQN + SAC run that was stopped before its last step carries on as one,
                # whatever method is chosen now.
                made_by = dataclasses.replace(
                    settings, new_run_method=METHOD_HANDOVER, new_run_fresh=True,
                    new_run_source="", new_run_recipe="",
                )  # fmt: skip
                self._append_log(f"'{self.run_name}' is an IQN + SAC run: carrying on its steps.")
            try:
                arguments += new_run_arguments(made_by, name)
            except ValueError as exc:
                self._append_log(f"Not started: {exc}.", error=True)
                return
        self._spawn("train", arguments)

    # ================================================================ the game's map

    def _say_about_map(self, text: str, *, error: bool = False) -> None:
        if text != self._map_note:
            self._map_note = text
            self._append_log(text, error=error)

    def _follow_game_map(self) -> None:
        """Keep the panel on the map the game is on; start setting up a map it has no track
        for. Sets nothing up while a session of this folder's trainer or of another copy's
        is running: recording a lap needs the game's only telemetry connection."""

        uid = self.game_map.poll()
        wanted = self.settings.follow_game_map and bool(uid) and game_is_running()
        if self._capture is not None and (not wanted or uid != self._capture_uid):
            self._stop_capture()
        if not wanted or uid is None:
            return
        track = track_for_map(uid, self.settings.track)
        running, _kind, running_run = self._running()
        if track is not None:
            self._stop_capture()  # the map has its track now; nothing is left to record
            if track.id == self.settings.track:
                self._map_note = ""
            elif running:
                self._say_about_map(
                    f"The game is on {track.name}; the panel switches to it when "
                    f"'{running_run}' stops."
                )
            else:
                self.switch_track(track.id, because="the game is on it")
            return
        if running or self.others or self._capture is not None:
            return
        map_file = self._map_file_for(uid)
        if map_file is None:
            self._say_about_map(
                "The game is on a map whose file is not on this PC yet (not in "
                "Documents/Trackmania/Maps and not among the maps the game has downloaded), "
                "so it cannot be trained on.",
                error=True,
            )
            return
        self._start_capture(uid, map_file)

    def _map_file_for(self, uid: str) -> Path | None:
        """A map's file: one of the player's own maps, else the copy the game downloaded,
        which is copied out of the game's cache because the game may empty it."""

        map_file = find_map_file(uid)
        if map_file is not None:
            return map_file
        cached = find_cached_map(uid)
        if cached is None:
            return None
        try:
            return keep_cached_map(cached, uid, KEPT_MAPS_ROOT)
        except OSError as exc:
            self._append_log(
                f"The map could not be copied out of the game's cache: {exc}", error=True
            )
            return None

    def _add_current_map(self) -> bool:
        """Start setting up the map the game is on, from a lap driven now. False when the
        game is on no map or the map's file cannot be found, so there is nothing to do."""

        uid = self.game_map.poll()
        if not uid or not game_is_running():
            return False
        track = track_for_map(uid, self.settings.track)
        if track is not None:
            self.settings_message.configure(
                text=f"The game is on {track.name}, which is already set up.", fg=INK_2
            )
            return True
        running, _kind, running_run = self._running()
        if running:
            self.settings_message.configure(
                text=f"Stop '{running_run}' first: recording a lap needs the game's telemetry.",
                fg=CRITICAL,
            )
            return True
        if self.others:
            self.settings_message.configure(
                text=f"Not now: {other_copy_words(self.others[0])} first. Recording a lap "
                "needs the game's telemetry.",
                fg=CRITICAL,
            )
            return True
        if self._capture is None:
            map_file = self._map_file_for(uid)
            if map_file is None:
                return False
            self._start_capture(uid, map_file)
        self.settings_message.configure(
            text="Setting up the map you are on: restart the race and drive one full lap down "
            "the middle of the road. The log on the dashboard shows when it is recorded.",
            fg=INK_2,
        )
        return True

    def switch_track(self, track_id: str, *, because: str = "") -> None:
        """Show another map: its last run, or a first run that learns it from scratch."""

        track = find_track(track_id)
        previous = self.settings
        remembered = load_panel_file().get("last_runs")
        last_runs = dict(remembered) if isinstance(remembered, dict) else {}
        last_runs[previous.track] = previous.run_name
        own = [run for run in selectable_runs("", track_id) if run]
        last = last_runs.get(track_id)
        run_name = last if last in own else own[0] if own else first_run_name(track_id)
        updated = dataclasses.replace(previous, track=track_id, run_name=run_name)
        if track is not None and track.pb_seconds is not None:
            updated.pb_seconds = track.pb_seconds
        if not own:
            # Nobody has trained here: a league that learns from scratch is the way in.
            updated.new_run_backend = first_league_backend()
            updated.new_run_fresh = True
            updated.new_run_source = ""
        last_runs[track_id] = run_name
        self.settings = updated
        save_panel_file(settings=dataclasses.asdict(updated), last_runs=last_runs)
        self._outside = None
        self._switch_run(run_name)
        self._refresh_footer()
        self._refresh_tiles()
        if self.page == "settings":
            self._load_settings_form()
        label = track_labels().get(track_id, track_id)
        self._map_note = ""
        self._append_log(
            f"Now on {label}"
            + (f" ({because})" if because else "")
            + (
                f": run '{run_name}'."
                if own
                else f": no AI for this map yet. Press Start training to begin run "
                f"'{run_name}', a league that learns it from scratch."
            )
        )

    def _start_capture(self, uid: str, map_file: Path) -> None:
        from tmrl_speedrun.lap_recorder import LapRecorder, LiveLapCapture, read_finish_zone
        from tmrl_speedrun.protocol import map_uid_fingerprint
        from tmrl_speedrun.tracks import TrackError as _TrackError

        identity = map_identity(map_file)
        name = identity[1] if identity is not None else map_file.name
        finish = None
        with contextlib.suppress(_TrackError, OSError):
            # TICK can keep a race going past the line; the trigger's shape still ends the lap.
            _uid, finish = read_finish_zone(map_file)
        self._capture_finish = finish  # the line it becomes ends in the middle of the finish
        recorder = LapRecorder(map_uid_fingerprint(uid), finish)
        capture = LiveLapCapture(
            recorder,
            on_lap=lambda lap: self.events.put(("lap_recorded", (uid, map_file, name, lap))),
            on_status=lambda text: self.events.put(("capture_status", text)),
            trace_path=CAPTURE_TRACE_FILE,
        )
        self._capture, self._capture_uid = capture, uid
        capture.start()
        laps = recorder.race_laps
        self._say_about_map(
            f"New map: {name}. Restart the race and drive one full lap down the middle of "
            "the road (any speed, no respawns). Its reward line is made from that lap."
            if laps == 1
            else f"New map: {name}, a race of {laps} laps. Restart the race and drive one "
            "lap down the middle of the road (any speed, no respawns), then keep going into "
            "lap 2 for a moment, until you are back on the road you started on. Its reward "
            f"line is that lap, repeated for all {laps} laps."
        )

    def _stop_capture(self) -> None:
        capture, self._capture, self._capture_uid = self._capture, None, ""
        if capture is not None:
            capture.stop()

    def _on_lap_recorded(self, uid: str, map_file: Path, name: str, lap: Any) -> None:
        self._stop_capture()
        self._append_log(
            f"Lap recorded ({race_time(lap.time_ms / 1000)}). Building the reward line for "
            f"{name} ..."
        )
        threading.Thread(
            target=self._build_track_from_lap, args=(uid, map_file, name, lap), daemon=True
        ).start()

    def _build_track_from_lap(self, uid: str, map_file: Path, name: str, lap: Any) -> None:
        import numpy as np

        from tmrl_speedrun.config import load_config
        from tmrl_speedrun.track_builder import LapTrace, add_track_from_trace

        lines: list[str] = []
        try:
            # The game's telemetry has no checkpoint count: it is found from where the lap
            # went through the map's checkpoints (all zero if that cannot be done). On a
            # multi-lap map the race is made from the one lap.
            positions, counts = recorded_race(map_file, lap, lines.append)
            laps = int(getattr(lap, "race_laps", 1) or 1)
            if laps > 1:
                lines.append(
                    f"Its reference time is your lap times {laps} "
                    f"({race_time(laps * lap.time_ms / 1000, 1)}), an estimate: laps after "
                    "the first start at speed."
                )
            trace = LapTrace(
                map_uid=uid,
                positions=np.asarray(positions, dtype=np.float64),
                checkpoints=np.asarray(counts, dtype=np.int64),
                finish_ms=int(lap.time_ms) * laps,
            )
            track = add_track_from_trace(
                trace,
                tracks_root=TRACKS_ROOT,
                project_root=PROJECT_ROOT,
                map_path=map_file,
                progress=load_config(CONFIGS_DIR / TRACK_CHECK_CONFIG).progress,
                name=name,
                downloaded=KEPT_MAPS_ROOT in map_file.parents,
                finish_zone=self._capture_finish,
                strict_checkpoints=True,  # the player's own lap: every checkpoint counts
                log=lines.append,
            )
            self.events.put(("track_built", (True, lines, track.id)))
        except Exception as exc:  # the panel must survive a lap that cannot become a line
            lines.append(f"The map was not set up: {exc}")
            self.events.put(("track_built", (False, lines, "")))

    def _on_track_built(self, ok: bool, lines: list[str], track_id: str) -> None:
        for line in lines:
            self._append_log(line, error=not ok)
        if ok:
            self.switch_track(track_id, because="set up from your lap")
        else:
            self._map_note = ""  # the next poll offers to record again

    def start_play(self) -> None:
        self._act_on_the_chosen_run()
        if not (self.run_root / CHAMPION_ACTOR_FILE).exists():
            self._append_log("No champion yet - train first.", error=True)
            return
        laps = self.settings.play_laps
        self._spawn("play", ["--laps", str(laps if laps > 0 else 100_000)])

    def start_brute_force(self) -> None:
        """Brute force the best lap on the chosen run's map (tools/brute_force.py), while
        nothing trains: it starts from the fastest lap on the map whose inputs are kept."""

        self._act_on_the_chosen_run()
        track = find_track(self.settings.track)
        if track is None or not track.map_uid:
            self._append_log(
                "Brute force needs a map: choose a run of a map in Settings first.", error=True
            )
            return
        (BRUTE_ROOT / BRUTE_STOP_FILE).unlink(missing_ok=True)
        self._spawn("brute", ["--map-uid", track.map_uid], script=BRUTE_SCRIPT, command_word="run")

    def start_auto_tas(self) -> None:
        """Every TAS step in turn on the chosen run's map, from the AI's lap (tools/auto_tas.py,
        through tools/brute_force.py run --auto), while nothing trains: TICK's brute force,
        the input beam, the driven beam, path following, and TICK's brute force again."""

        self._act_on_the_chosen_run()
        track = find_track(self.settings.track)
        if track is None or not track.map_uid:
            self._append_log(
                "Auto TAS needs a map: choose a run of a map in Settings first.", error=True
            )
            return
        (BRUTE_ROOT / BRUTE_STOP_FILE).unlink(missing_ok=True)
        self._spawn(
            "brute", ["--map-uid", track.map_uid, "--auto"], script=BRUTE_SCRIPT,
            command_word="run",
            starting="Starting Auto TAS: TICK's brute force from the AI's lap, the input beam, "
            "the driven beam, path following and a last brute force, about five hours in all "
            "(Stop keeps what was found). TICK must be running; the game window is not needed. "
            "What it finds is kept as the map's brute-force time, apart from the AI's.",
        )  # fmt: skip

    def _spawn(
        self,
        kind: str,
        arguments: list[str],
        *,
        script: Path = TRAINER_SCRIPT,
        command_word: str = "",
        starting: str = "",
    ) -> None:
        running, running_kind, _run = self._running()
        if running:
            doing = doing_words(running_kind)
            self._append_log(f"Already {doing}.")
            return
        if self._update_state in ("working", "done"):
            # The trainer's files are being replaced, or this window still runs the old ones.
            self._append_log(
                "Not started: the trainer is being updated. Wait until that is done."
                if self._update_state == "working"
                else "Not started: the trainer was updated. Close this panel and open it "
                "again first.",
                error=True,
            )
            return
        if self.others:
            # It shares this PC's processor, graphics card and TICK with what would start.
            self._append_log(
                f"Not started: {other_copy_words(self.others[0])}, then start here.",
                error=True,
            )
            return
        if (kind == "brute" or self._headless()) and self._tick_missing(
            "the brute force" if kind == "brute" else "this run"
        ):
            return
        # A lap being recorded holds the game's only telemetry connection.
        self._stop_capture()
        python = trainer_python()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        if kind != "brute":
            self.run_root.mkdir(parents=True, exist_ok=True)
        command = [
            str(python),
            "-u",
            str(script),
            command_word or kind,
            "--run-name",
            self.run_name,
        ]
        try:
            self.child = subprocess.Popen(
                command + arguments,
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            self._append_log(f"Could not start: {exc}", error=True)
            return
        self.child_kind = kind
        self.child_run = self.run_name
        self.child_exit = None
        self.child_started_at = time.time()  # what the session-end record must be newer than
        self.stop_requested_at = None
        self.last_log_line = ""
        threading.Thread(target=self._read_stderr, args=(self.child,), daemon=True).start()
        what = "training" if kind == "train" else "champion play"
        self._append_log(
            starting
            or "Starting the brute force ... TICK must be running; the game window is not "
            "needed. What it finds is kept as the map's brute-force time, apart from the AI's."
            if starting or kind == "brute"
            else f"Starting the league's {league_size(self.run_name) or self.settings.league_cars} "
            "cars ... TICK must be running; the game window is not needed."
            if kind == "train"
            and (
                league_size(self.run_name)
                or (
                    self.settings.new_run_backend in LEAGUE_BACKENDS
                    and run_config(self.run_name, self.settings.new_run_config)[1] == "new"
                )
            )
            else "Playing the champion: one exact headless lap first, then a lap shown in the "
            "game. Click on the Trackmania window when asked."
            if kind == "play" and self._headless()
            else f"Starting {what} in a headless gym ... TICK must be running; the game window "
            "is not needed."
            if self._headless()
            else f"Starting {what} ... click on the Trackmania window if it is not in front."
        )
        self._refresh_status()
        self._refresh_footer()

    def _read_stderr(self, child: subprocess.Popen[bytes]) -> None:
        assert child.stderr is not None
        for raw in iter(child.stderr.readline, b""):
            text = raw.decode("utf-8", errors="replace").rstrip()
            if text:
                self.events.put(("stderr", text))

    def request_stop(self) -> None:
        running, _kind, run = self._running()
        if not running:
            if self.others:
                # Its stop file is in its own folder: one written here would not reach it.
                self._append_log(f"Not stopped: {other_copy_words(self.others[0])}.", error=True)
            else:
                self._append_log("Nothing is running.")
            return
        # A brute force has its own stop file, apart from the runs.
        brute = _kind == "brute"
        stop_root = BRUTE_ROOT if brute else RUNS_ROOT / (run or self.run_name)
        stop_root.mkdir(parents=True, exist_ok=True)
        stop_file = stop_root / (BRUTE_STOP_FILE if brute else STOP_FILE)
        stop_file.write_text(datetime.now().isoformat() + "\n", encoding="utf-8")
        self.stop_requested_at = time.monotonic()
        self._append_log("Stop requested: releasing controls and saving ...")
        self._refresh_status()

    def _on_hotkey(self, hotkey: int) -> None:
        running, _kind, _run = self._running()
        if hotkey == HOTKEY_STOP or (hotkey == HOTKEY_TOGGLE and running):
            if running:
                if self.settings.sounds:
                    beep("stop")
                self.request_stop()
        elif hotkey == HOTKEY_TOGGLE:
            if self.settings.sounds:
                beep("start")
            self.start_training()

    def on_close(self) -> None:
        if self._update_state == "working":
            messagebox.showinfo(
                "One moment",
                "The trainer is being updated. The panel can be closed when that is done; "
                "it takes some seconds.",
                parent=self.root,
            )
            return
        if self.child is not None and self.child.poll() is None:
            if not messagebox.askyesno(
                "Stop and close?",
                "Training (or champion play, or a brute force) started from this window is "
                "still running.\n\n"
                "Stop it safely and close the panel?",
                parent=self.root,
            ):
                return
            if self.stop_requested_at is None:
                self.request_stop()
            self.closing = True
            return
        self._shutdown()

    def _shutdown(self) -> None:
        with contextlib.suppress(OSError, tk.TclError):
            save_panel_file(geometry=self.root.wm_geometry(), state=self.root.state())
        if self.hotkeys is not None:
            self.hotkeys.stop()
        self._stop_capture()
        self.root.destroy()

    # ================================================================ refresh loop

    def _tick(self) -> None:
        """The refresh, every 250 ms. Its next turn is booked whatever happens in this one:
        an error here is written to the error log (once while it repeats) and the panel goes
        on, where one error used to freeze the display, the hotkeys and closing for good."""

        alive = True
        try:
            alive = self._tick_once()
            self._tick_error = ""
        except Exception:
            text = traceback.format_exc()
            if text != self._tick_error:
                self._tick_error = text
                write_error_log(text)
        finally:
            if alive:
                with contextlib.suppress(tk.TclError):  # the window is already gone
                    self.root.after(250, self._tick)

    def _tick_once(self) -> bool:
        """One turn of the refresh; False when the window has been closed in it."""

        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "hotkey":
                    self._on_hotkey(int(payload))
                elif kind == "stderr":
                    text = str(payload)
                    # IQN + SAC's and the brute force's own lines say how they go: they
                    # are not errors.
                    self._append_log(text, error=is_error_line(text))
                elif kind == "track_added":
                    self._on_track_added(*payload)
                elif kind == "capture_status":
                    if self._capture is not None:
                        self._say_about_map(f"Recording for the new map: {payload}.")
                elif kind == "lap_recorded":
                    self._on_lap_recorded(*payload)
                elif kind == "track_built":
                    self._on_track_built(*payload)
                elif kind == "car_pose":
                    callback, result = payload
                    callback(result)
                elif kind == "sent_to_tick":
                    self._on_sent_to_tick(*payload)
                elif kind == "maps_read":
                    self._scanning.discard("maps")
                    self._show_maps(payload)
                elif kind == "tests_read":
                    self._scanning.discard("tests")
                    self._show_tests(payload)
                elif kind == "update_checked":
                    self._on_update_checked(payload)
                elif kind == "update_step":
                    if self._update_state == "working":
                        self._show_update(str(payload), UPDATE_WORKING, usable=False)
                elif kind == "update_done":
                    self._on_update_done(*payload)
                elif kind == "monitor_read":
                    self._on_monitor_read(*payload)
                elif kind == "link_seen":
                    generation, pids = payload
                    self._link_looking = False
                    if generation == self._link_generation:
                        self._link_pids = list(pids)
                elif kind == "tick_seen":
                    self._tick_looking = False
                    self._take_tick_state(bool(payload))
        except queue.Empty:
            pass
        now = time.monotonic()
        if update_check_due(
            self.settings.check_updates,
            now,
            self._next_update_check,
            self._update_looking or self._update_state in ("working", "done"),
        ):
            self._next_update_check = now + UPDATE_CHECK_EVERY_S
            self._look_for_update()
        if self.child is not None and self.child.poll() is not None and self.child_exit is None:
            self.child_exit = self.child.returncode
            if self._outside is None and self.child_run and self.run_name != self.child_run:
                self._switch_run(self.child_run)  # back from a step of IQN + SAC
            what = {"train": "Training", "brute": "Brute force"}.get(
                self.child_kind or "", "Champion play"
            )
            if self.child_kind == "brute" and self.child_exit in BRUTE_NOT_STARTED:
                pass  # it said why itself
            elif self.child_kind == "brute" and self.child_exit == 0:
                self._scan_page("maps", force=True)  # the map's brute-force time
            elif self.child_exit == 0:
                self._append_log(f"{what} finished.")
            elif self.child_kind == "train" and self.child_exit == EXIT_INTERRUPTED:
                # Too little disk space, or a frozen learner it ended (train_forever.py).
                self._append_log(
                    f"{what} stopped early, to be carried on: the log above says why. Start it "
                    "again to go on from where it was saved.",
                    error=True,
                )
            else:
                memory = (
                    out_of_memory_words(self.run_root, getattr(self, "child_started_at", None))
                    if self.child_kind == "train"
                    else None
                )
                self._append_log(
                    memory or f"{what} exited with code {self.child_exit}.", error=True
                )
            self.stop_requested_at = None
            if self.closing:
                self._shutdown()
                return False
        if (
            self.child is not None
            and self.child.poll() is None
            and self.child_kind == "train"
            and now >= self._next_handover_look
        ):
            self._next_handover_look = now + 5.0
            self._follow_handover_step()
        if now >= self._next_external_scan and (
            self.child is None or self.child.poll() is not None
        ):
            self._next_external_scan = now + 3.0
            self._take_processes(find_trainer_processes())
            self._follow_outside_run(now)
        if now >= self._next_data_poll:
            self._next_data_poll = now + 1.0
            self._tail_console_log()
            # While the run's first read is under way on its thread (_load_monitor), the
            # empty monitor waits for it: polling it would read the whole log here.
            if self._monitor_wanted is None and self.monitor.poll():
                self._charts_stale = True
            self._refresh_tiles()
            if self.page == "dashboard":
                self._refresh_lap()
            elif self.page in self._next_scan:
                self._scan_page(self.page)  # a page left open keeps itself up to date
        self._draw_charts_when_due(now)
        if now >= self._next_map_poll:
            self._next_map_poll = now + 2.0
            self._follow_game_map()
            self._sync_kill_blocks()
        if now >= self._next_link_look and not self._link_looking:
            self._next_link_look = now + LINK_LOOK_EVERY_S
            self._look_for_link()
        self._show_link_state()
        if now >= self._next_tick_look and not self._tick_looking:
            self._next_tick_look = now + TICK_LOOK_EVERY_S
            self._look_for_tick()
        return True

    # ------------------------------------------------------------ TICK

    def _look_for_tick(self) -> None:
        """Ask on a thread whether TICK answers (the window must not wait for it)."""

        self._tick_looking = True

        def work() -> None:
            try:
                up = tick_answers()
            except Exception:
                up = False
            self.events.put(("tick_seen", up))

        threading.Thread(target=work, name="panel-tick-look", daemon=True).start()

    def _take_tick_state(self, up: bool) -> None:
        """Show whether TICK answers; say so in the log when it stops or comes back."""

        was = self._tick_up
        self._tick_up = up
        if up:
            self._tick_opened_at = None
        if was is not None and was != up:
            running, _kind, _run = self._running()
            if up:
                self._append_log("TICK answers again.")
            elif running and self._headless():
                self._append_log(
                    "TICK stopped answering. A league waits for it (up to 3 hours) and starts "
                    "its cars again when it answers: press 'TICK is off: start it' below, or "
                    "start TICK from its desktop shortcut.",
                    error=True,
                )
            else:
                self._append_log("TICK stopped answering.")
        self._show_tick_state()

    def _show_tick_state(self) -> None:
        opening = (
            self._tick_opened_at is not None
            and time.monotonic() - self._tick_opened_at < TICK_START_GRACE_S
        )
        if self._tick_up:
            text, color = TICK_ON_TEXT, GOOD
        elif opening:
            text, color = TICK_STARTING_TEXT, INK_2
        elif self._tick_up is None:
            text, color = "Looking for TICK ...", INK_2
        else:
            text, color = TICK_OFF_TEXT, CRITICAL
        if text == self._tick_shown:
            return
        self._tick_shown = text
        self.tick_button.configure(text=text, fg=color)

    def open_tick(self) -> None:
        """Open TICK as its desktop shortcut does, when it does not answer. It runs on its
        own: closing the panel does not close it."""

        if self._tick_up:
            self._append_log("TICK is already running.")
            return
        try:
            opened = start_tick()
        except OSError as exc:  # FileNotFoundError too: TICK is not where it usually is
            self._append_log(
                f"TICK could not be opened: {exc}. Start it from its own shortcut.", error=True
            )
            return
        self._tick_opened_at = time.monotonic()
        self._next_tick_look = time.monotonic() + 3.0
        self._append_log(
            f"Opening TICK ({opened.name}). If its window asks, press its 'Start Services'; "
            "the button at the bottom turns green once it answers."
        )
        self._show_tick_state()

    def _tick_missing(self, what: str) -> bool:
        """For a headless start: True (and a line in the log) when TICK does not answer now,
        so the start waits rather than failing a moment later."""

        up = tick_answers()
        self._take_tick_state(up)
        if up:
            return False
        self._append_log(
            f"Not started: TICK is not running, and {what} drives in it. Press 'TICK is off: "
            "start it' (bottom left) or start TICK from its shortcut, then press again.",
            error=True,
        )
        return True

    # ------------------------------------------------------------ the website link

    def _look_for_link(self) -> None:
        """Look for the website link's programs on a thread (it reads every program's
        command line, which the window must not wait for)."""

        self._link_looking = True
        generation = self._link_generation

        def work() -> None:
            try:
                pids = find_link_helpers()
            except Exception:  # the button keeps what it showed
                pids = self._link_pids or []
            self.events.put(("link_seen", (generation, pids)))

        threading.Thread(target=work, name="panel-website-link", daemon=True).start()

    def _show_link_state(self) -> None:
        if self._link_pids is None:
            text = LINK_STARTING_TEXT if self._link_generation else LINK_OFF_TEXT
        else:
            text = LINK_ON_TEXT if self._link_pids else LINK_OFF_TEXT
        if text == self._link_shown:
            return
        self._link_shown = text
        self.link_button.configure(text=text, fg=GOOD if text == LINK_ON_TEXT else INK_2)

    def toggle_website_link(self) -> None:
        """Turn the website link on (its window opens) or, after asking, off."""

        helpers = find_link_helpers()
        self._link_generation += 1  # a look under way when this was clicked is out of date
        self._next_link_look = time.monotonic() + 2.0
        if helpers:
            if not messagebox.askyesno(
                "Turn the website link off?",
                "The website and your phone will show this PC as offline until the link "
                "is turned on again. Training is not affected.",
                parent=self.root,
            ):
                self._link_pids = helpers
                return
            end_link_helpers(find_link_helpers())
            self._link_pids = []
            self._append_log("Website link turned off: the website shows this PC as offline.")
            return
        try:
            problem = start_link_helper()
        except OSError as exc:
            problem = str(exc)
        if problem:
            self._link_pids = []
            self._append_log(f"The website link could not be turned on: {problem}", error=True)
            return
        self._link_pids = None  # starting: the next look says whether it runs
        self._append_log(
            "Website link turned on: a window opened that keeps this PC linked to the "
            "website while it is open (the first time it shows a code to type on the "
            "website, under My PCs, Link a PC)."
        )

    def _draw_charts_when_due(self, now: float) -> None:
        """Redraw the charts when there is new data, they can be seen, and it is their turn.

        Drawing happens on the thread that also moves and repaints the window, so the
        charts wait at least 25 times as long as their last drawing took: on a busy PC they
        update less often instead of making the window stutter.
        """

        if not self._charts_stale or now < self._next_chart_draw:
            return
        if not self.lap_chart.winfo_viewable():
            return  # minimised or on another tab: draw when they are shown again
        started = time.perf_counter()
        self._refresh_charts()
        self.root.update_idletasks()  # the canvas draws here, so it is part of the cost
        cost = time.perf_counter() - started
        self._charts_stale = False
        self._next_chart_draw = now + chart_pause_s(cost)

    def _tail_console_log(self) -> None:
        path = self.run_root / "console.log"
        try:
            size = path.stat().st_size
        except OSError:
            return
        if self.log_offset is None:
            self.log_offset = max(0, size - 6000)
        if size < self.log_offset:
            self.log_offset = 0
        if size == self.log_offset:
            return
        try:
            with path.open("rb") as handle:
                handle.seek(self.log_offset)
                data = handle.read(size - self.log_offset)
        except OSError:
            return
        cut = data.rfind(b"\n")
        if cut < 0:
            return
        self.log_offset += cut + 1
        for raw in data[: cut + 1].splitlines():
            line = raw.decode("utf-8", errors="replace")
            if line.strip():
                self.last_log_line = line
                self._append_log(line, error="error" in line.lower(), stamp=False)

    def _append_log(self, text: str, *, error: bool = False, stamp: bool = True) -> None:
        line = f"{datetime.now():%H:%M:%S}  {text}" if stamp else text
        if stamp:  # unstamped lines are the trainer's own, already in its console.log
            keep_panel_log_line(f"{datetime.now():%Y-%m-%d} {line}")
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n", ("error",) if error else ())
        excess = int(self.log.index("end-1c").split(".")[0]) - 400
        if excess > 0:
            self.log.delete("1.0", f"{excess + 1}.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _state(self) -> tuple[str, str, str]:
        """(label, detail, status colour) for the status pill."""

        running, kind, run = self._running()
        status = self.monitor.status or {}
        if not running and self.others:
            doing = {"train": "training", "brute": "brute forcing"}.get(
                self.others[0].kind, "playing"
            )
            return "Busy", f"another copy is {doing}", WARNING
        if not running:
            outcome = self.monitor.last_session_outcome or ""
            if self.child_exit not in (None, 0) or outcome.startswith("error"):
                return "Error", "see the log", CRITICAL
            for marker, detail in (
                ("lap limit", "lap limit reached"),
                ("time limit", "time limit reached"),
                ("champion reached", "PB target reached"),
            ):
                if marker in outcome:
                    return "Stopped", detail, MUTED
            tuning = (self._fine_tuning() or {}).get("state")
            if tuning == "done":
                return "Stopped", "fine-tuning finished", MUTED
            if tuning == "stopped":
                return "Stopped", "fine-tuning paused", MUTED
            return "Stopped", "ready", MUTED
        if kind == "brute":
            if self.stop_requested_at is not None:
                return "Stopping", "saving", WARNING
            status = brute_status()
            if status.get("auto_step_number"):
                return "Auto TAS", auto_status_words(status), VIOLET
            return "Brute forcing", brute_status_words(status), VIOLET
        if run is not None and run != self.run_name:
            return "Busy", f"run '{run}' is driving", WARNING
        if self.stop_requested_at is not None:
            return "Stopping", "saving", WARNING
        cars = league_size(self.run_name)
        if cars and status.get("running") is True:
            league_status = status.get("league") if isinstance(status.get("league"), dict) else {}
            note = str(status.get("note", ""))
            if note == "training":
                return "Training", f"{league_status.get('running_members', cars)} cars", GOOD
            if note == "stopping":
                return "Stopping", "saving every car", WARNING
            return "Preparing", f"starting {cars} cars", WARNING
        tuning = self._fine_tuning() if cars else None
        if tuning is not None and tuning.get("state") in FINE_TUNING_STATES:
            # The league stalled and stopped; the same session now fine-tunes its champion.
            step = str(tuning.get("step") or "").split(":")[0]
            return "Fine-tuning", step or "the champion", VIOLET
        line = self.last_log_line
        if "Click on the Trackmania window" in line:
            return "Waiting", "click the game window", WARNING
        if kind == "play":
            return "Playing", "champion, no learning", GOOD
        if any(
            marker in line
            for marker in ("critic warm-up", "Re-fitting", "Checking source", "Packaging the")
        ):
            return "Preparing", "first-run setup", WARNING
        if "Opening a headless" in line:
            return "Starting", "opening the gym", WARNING
        if "Stopping automatically" in line:
            return "Stopping", "saving", WARNING
        if any(marker in line for marker in ("[test lap]", "Testing the current", "re-testing")):
            return "Testing", "vs champion", GOOD
        if any(
            marker in line
            for marker in ("[train ", "Training started", "Test result", "champion", "Rolled")
        ):
            return "Training", "learning", GOOD
        if status.get("running") is True and str(status.get("note", "")).startswith("testing"):
            return "Testing", "vs champion", GOOD
        return "Starting", "connecting", WARNING

    def _fine_tuning(self) -> dict[str, Any] | None:
        """The automatic fine-tuning that followed this run's last league session, if any."""

        status = self.monitor.status or {}
        return fine_tuning_state(self.run_name, parse_utc(status.get("updated_at_utc")))

    def _refresh_status(self) -> None:
        label, detail, color = self._state()
        if self.pill.set(label, detail, color):
            self.root.after_idle(self._fit_app_bar)
        running, _kind, _run = self._running()
        # Another copy's session holds Start and Play back, but Stop cannot reach it.
        free = not running and not self.others
        for button, enabled, color_on in (
            (self.start_button, free, BLUE),
            (self.play_button, free, AXIS),
            (getattr(self, "brute_button", None), free, AXIS),
            (getattr(self, "auto_button", None), free, AXIS),
            (self.stop_button, running, STOP_RED),
        ):
            if button is None:
                continue
            # Disabled buttons drop back so only usable actions stand out.
            button.configure(
                state="normal" if enabled else "disabled", bg=color_on if enabled else RAISED
            )

    def _refresh_tiles(self) -> None:
        self._refresh_status()
        monitor = self.monitor
        status = monitor.status or {}
        counters = status.get("counters") or {}
        running, kind, _run = self._running()
        pb_s = self._shown_pb()

        # Road to your PB. A league champion timed on fresh starts shows that time: the
        # tests' own average flatters it with the starts it won on.
        champion = monitor.latest_champion_mean_s()
        board = board_timing(self.run_root)
        if board is not None:
            champion = board.seconds
        start = monitor.first_champion_mean_s()
        if champion is None:
            self.hero_time.configure(text="-")
            self.hero_delta.configure(text=no_champion_note(monitor.latest_champion_finishes()))
            self.hero_bar.set(None)
            self.hero_start.configure(text="")
        else:
            self.hero_time.configure(text=race_time(champion))
            gap = champion - pb_s
            self.hero_delta.configure(
                text=f"{gap:.2f} s slower than your PB"
                if gap > 0
                else f"{-gap:.3f} s under your PB!"
            )
            fraction = None
            if start is not None and start > pb_s:
                fraction = (start - champion) / (start - pb_s)
            self.hero_bar.set(fraction)
            parts = [] if start is None else [f"first test {race_time(start)}"]
            if start is not None and fraction is not None:
                parts.append(f"{max(0.0, fraction):.0%} of the way")
            if board is not None:
                parts.append(board.words())
            self.hero_start.configure(text="   ·   ".join(parts))
        self.hero_pb.configure(text=f"your PB {race_time(pb_s)}")

        # This session
        session = status.get("session") if isinstance(status.get("session"), dict) else {}
        started = parse_utc(session.get("started_at_utc"))
        live = running and kind == "train"
        self._refresh_trend(live, champion is not None)
        elapsed = (
            (datetime.now(UTC) - started).total_seconds()
            if live and started is not None
            else session.get("elapsed_s")
        )
        laps = int(session.get("training_laps") or 0)
        self.session_time.configure(
            text=duration(elapsed if isinstance(elapsed, (int, float)) else None)
        )
        self.session_detail.configure(
            text=f"{laps} training laps" + ("" if live else "  (last session)")
        )
        limits = (
            self.settings.limits()
            if not live
            else SessionLimits.load(self.run_root / SESSION_LIMITS_FILE)
        )
        if limits.max_training_laps is not None:
            self.limit_label.configure(
                text=f"Stops after {limits.max_training_laps} training laps  ·  "
                f"{max(0, limits.max_training_laps - laps)} to go"
            )
            self.limit_bar.set(laps / limits.max_training_laps)
        elif limits.max_minutes is not None:
            minutes_done = (elapsed or 0) / 60 if isinstance(elapsed, (int, float)) else 0.0
            self.limit_label.configure(
                text=f"Stops after {duration(limits.max_minutes * 60)}  ·  "
                f"{duration(max(0.0, limits.max_minutes - minutes_done) * 60)} left"
            )
            self.limit_bar.set(minutes_done / limits.max_minutes)
        else:
            self.limit_label.configure(text="Trains until you stop it")
            self.limit_bar.set(None)
        if limits.stop_below_ms is not None:
            self.limit_label.configure(text=self.limit_label.cget("text") + "  ·  stops at your PB")
        if limits.polish_after_stall_minutes is not None and league_size(self.run_name):
            champion_s = self.monitor.latest_champion_mean_s()
            self.limit_label.configure(
                text=self.limit_label.cget("text")
                + (
                    "  ·  races this long are not fine-tuned: training goes on"
                    if champion_s is not None and fine_tune_too_long(champion_s * 1000)
                    else f"  ·  fine-tunes after "
                    f"{duration(limits.polish_after_stall_minutes * 60)} without a faster "
                    "champion"
                )
            )
        if limits.blocks_after_stall_minutes is not None and one_learner_league(
            self.settings, self.run_name
        ):
            after = duration(limits.blocks_after_stall_minutes * 60)
            self.limit_label.configure(
                text=self.limit_label.cget("text") + f"  ·  tries a kill block after {after}"
            )
        tuning = self._fine_tuning() if live else None
        if tuning is not None and tuning.get("state") in FINE_TUNING_STATES:
            lap_ms = tuning.get("current_ms")
            self.limit_label.configure(
                text=f"Fine-tuning the champion  ·  {tuning.get('step') or 'starting'}"
                + (
                    f"  ·  usual lap {race_time(lap_ms / 1000)}"
                    if isinstance(lap_ms, (int, float))
                    else ""
                )
            )
            self.limit_bar.set(None)
        every = int(status.get("eval_every_episodes") or self.settings.eval_every)
        since = int(counters.get("episodes_since_eval") or 0)
        self.test_label.configure(
            text=f"Next champion test in {max(0, every - since)} training laps"
        )
        self.test_bar.set(since / every if every else None)

        # Tiles
        rate = monitor.recent_finish_rate()
        reached = monitor.recent_progress()
        self.tiles["Training laps"].set(
            f"{len(monitor.laps):,}",
            ""
            if rate is None
            else f"{rate:.0%} finished (last 50)"
            if rate > 0 or reached is None
            else f"reaching {reached[0]:.0%} of the lap",
        )
        rolling = monitor.rolling_mean(20)
        self.tiles["Recent average"].set(
            seconds(rolling[-1][1] if rolling else None), "last 20 laps, with exploration"
        )
        # The fastest lap from the start: a training lap, or a champion test's lap (kept in
        # best-lap.json, the lap the Maps page hands out) or the champion's own lap.
        best = monitor.best_training_lap_s()
        kept = fastest_lap_from_start_s(self.run_root)
        if kept is not None and (best is None or kept < best):
            best = kept
        furthest = (
            furthest_tile(
                read_furthest_record(self.run_root), None if reached is None else reached[0]
            )
            if best is None
            else None
        )
        if furthest is not None:
            # No finish yet: the furthest any car got (its run can be copied on the Maps page).
            self.tiles["Fastest lap"].set(*furthest)
        elif best is None and reached is not None:
            # A driver learning from nothing: show how far round it gets until it finishes.
            self.tiles["Fastest lap"].set(
                f"{reached[1]:.0%}", f"of the lap (last 20 average {reached[0]:.0%})"
            )
        else:
            self.tiles["Fastest lap"].set(
                seconds(best, 3),
                "" if best is None else f"{best - pb_s:+.3f} s vs your PB  ·  one lap",
            )
        speed = monitor.training_speed()
        cars = league_size(self.run_name)
        league_status = status.get("league") if isinstance(status.get("league"), dict) else {}
        if cars and running and isinstance(league_status.get("combined_speed"), (int, float)):
            # Every running car's own speed, added up.
            speed = float(league_status["combined_speed"])
        if cars:
            driving = int(league_status.get("running_members") or 0) if running else 0
            where = f"{driving} of {cars} cars" if running else f"league of {cars} cars"
        else:
            where = "headless" if self._headless() else "live game"
        self.tiles["Training speed"].set(
            "-" if speed is None else f"{speed:.0f}x" if speed >= 20 else f"{speed:.1f}x",
            "vs real time  ·  " + where,
        )
        promoted = sum(1 for test in monitor.tests if test.decision == "promote")
        rolled = sum(1 for test in monitor.tests if test.decision.startswith("rollback"))
        self.tiles["Champion tests"].set(
            f"{len(monitor.tests):,}",
            f"{promoted} faster champion{'' if promoted == 1 else 's'} found"
            if cars
            else f"{promoted} promoted  ·  {rolled} rolled back",
        )
        updates = int(counters.get("online_updates", 0) or 0)
        replay = int(status.get("replay_rows", 0) or 0)
        self.tiles["Learning"].set(f"{updates:,}", f"updates  ·  {replay:,} replay rows")

    def _refresh_charts(self) -> None:
        monitor = self.monitor
        # A test in which a driver did not finish every lap has no time to draw: its
        # average holds the stand-in score for an unfinished lap.
        champion_points = [
            (float(test.training_episode), seconds)
            for test in monitor.tests
            if (seconds := test.standing_champion_s) is not None
        ]
        champion = monitor.latest_champion_mean_s()
        pb_s = self._shown_pb()
        self.lap_chart.set_data(
            [
                # Hundreds of thousands of laps: the band most of them fall in and the
                # middle lap, not a dot for each.
                Series("Training laps", BLUE, monitor.finished_laps(), kind="spread"),
                Series(
                    "Champion",
                    ORANGE,
                    champion_points,
                    kind="step",
                    label_last=True,
                    last_text=None if champion is None else f"champion {race_time(champion)}",
                ),
            ],
            references=[RefLine(pb_s, MUTED, f"your PB {race_time(pb_s)}")],
        )
        tests = monitor.tests
        many = len(tests) > 60
        self.test_chart.set_data(
            [
                Series(
                    "Current driver",
                    BLUE,
                    [
                        (test.number, test.candidate_mean_ms / 1000)
                        for test in tests
                        if test.candidate_finished
                    ],
                    kind="spread" if many else "line+dots",
                    radius=3,
                ),
                Series(
                    "Champion",
                    ORANGE,
                    [
                        (test.number, test.champion_mean_ms / 1000)
                        for test in tests
                        if test.champion_finished
                    ],
                    kind="step",
                    label_last=True,
                    last_text=None if champion is None else race_time(champion),
                ),
            ],
            annotations=[
                (test.number, PROMOTED_GLYPH if test.decision == "promote" else ROLLBACK_GLYPH)
                for test in tests
                if test.decision == "promote" or test.decision.startswith("rollback")
            ],
        )
        self.q_chart.set_data([Series("Critic value", BLUE, monitor.metric_series("q_mean"))])
        self.loss_chart.set_data(
            [Series("Critic loss", BLUE, monitor.metric_series("critic_loss"))]
        )


def place_window(root: tk.Tk) -> None:
    """Restore the last position, or fill the right-most monitor on first launch."""

    saved = load_panel_file()
    if isinstance(saved.get("geometry"), str):
        try:
            root.geometry(saved["geometry"])
            if saved.get("state") == "zoomed":
                root.after(50, lambda: root.state("zoomed"))
            return
        except tk.TclError:
            pass
    areas = monitor_work_areas()
    if not areas:
        root.geometry("1400x940")
        return
    left, top, right, bottom = max(areas, key=lambda area: area[0])
    margin = 12
    root.geometry(
        f"{right - left - 2 * margin}x{bottom - top - 2 * margin - 32}"
        f"+{left + margin}+{top + margin}"
    )


def write_error_log(text: str) -> None:
    """Add an error's report to the panel's error log (ERROR_LOG); never raises."""

    try:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ERROR_LOG.open("a", encoding="utf-8") as handle:
            handle.write(f"--- {datetime.now().isoformat()}\n{text}\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-hotkeys", action="store_true")
    args = parser.parse_args(argv)
    os.chdir(PROJECT_ROOT)
    enable_dpi_awareness()
    set_app_identity()
    root = tk.Tk()

    def report(*exc_info: Any) -> None:
        write_error_log("".join(traceback.format_exception(*exc_info)))

    root.report_callback_exception = report  # type: ignore[assignment]
    place_window(root)
    ControlPanel(root, hotkeys=not args.no_hotkeys)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
