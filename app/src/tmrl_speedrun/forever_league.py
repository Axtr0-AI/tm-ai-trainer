"""A league: several forever trainers on one map that share their fastest champion.

On this CPU the learner, not the simulator, limits a headless run, and a learner this small
cannot use more than a core or two. A league spends the remaining cores on more learners:
every member is an ordinary forever run with its own gym, replay, random stream and learning
settings. Because a gym lap is exactly repeatable, champion lap times are comparable between
members, so after each of its champion tests a member

- publishes its champion to the league's board when it is the fastest so far, and
- adopts the board's champion when that is faster than its own by the adoption margin.

The league folder under ``runs/forever`` looks like a single run to the tools that read one
(status, events and console log), with every member's laps and tests merged into it.

GUI-free and process-free: the trainer tool starts the member processes and feeds this
module's :class:`LeagueAggregator`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard

from tmrl_speedrun.algorithms.method_names import LEAGUE_METHODS, METHOD_CONFIG_METHODS
from tmrl_speedrun.file_lock import try_lock, unlock
from tmrl_speedrun.forever_files import (
    BUSY_TIMEOUT_S,
    STATUS_BUSY_TIMEOUT_S,
    atomic_json,
    replace_file,
    retry_while_busy,
)
from tmrl_speedrun.forever_monitor import DECISION_PERIOD_S, RunMonitor
from tmrl_speedrun.forever_training import (
    CHAMPION_ACTOR_FILE,
    CHAMPION_LAP_INPUTS,
    CHAMPION_LAP_RECORD,
    CHAMPION_UNTIMED_FILE,
    EVENTS_FILE,
    STANDARD_START_VARIANT,
    STATUS_FILE,
    TIME_SEMANTICS,
    SessionLimits,
    actor_fingerprint,
    remove_champion_lap,
    write_champion_lap,
)
from tmrl_speedrun.kill_blocks import (
    KillBlock,
    KillBlockError,
    block_on_path,
    kill_blocks_from_json,
    laps_still_allowed,
    read_line_points,
)
from tmrl_speedrun.safe_load import load_state
from tmrl_speedrun.shared_learner import SET_ASIDE_FOLDER, keep_as_backup, read_learner_status
from tmrl_speedrun.tickgym_environment import (
    BEST_LAP_INPUTS_FILE,
    BEST_LAP_PATH_FILE,
    BEST_LAP_RECORD_FILE,
    FURTHEST_RUN_INPUTS_FILE,
    FURTHEST_RUN_PATH_FILE,
    FURTHEST_RUN_RECORD_FILE,
    further_than,
)
from tmrl_speedrun.weight_noise import DEFAULT_SIZES, check_sizes

LEAGUE_KEY = "league"
MEMBER_KEY = "member"
BOARD_STATE_FILE = "league-best.pt"
BOARD_RECORD_FILE = "league-best.json"
BOARD_LOCK_FILE = "league.lock"
# The driver whose test lap from the standard (real, unchanged) start is the fastest seen,
# with its weights in the champion actor file's format (FileRecordBoard). Only kept by the
# cars of a league started with ``train_forever.py train --record-board``.
RECORD_ACTOR_FILE = "record-actor.pt"
RECORD_FILE = "record.json"
RECORD_LOCK_FILE = "record.lock"
# The kill blocks the league's champion and fastest lap were made under.
KILL_BLOCKS_RECORD_FILE = "kill-blocks.json"
# The league's champion files hold weights. Each keeps the save before it beside it
# (``write_champion_file``), read when the newest will not load (``read_champion_file``):
# league-best.bak.pt beside league-best.pt, and so on.
CHAMPION_FILES = (BOARD_STATE_FILE, CHAMPION_ACTOR_FILE, RECORD_ACTOR_FILE)
FAST_CONFIG = "configs/tmrl-train-qrsac-forever-tickgym-v2-fast.toml"
BOLD_CONFIG = "configs/tmrl-train-qrsac-forever-tickgym-v2-fast-bold.toml"
STEADY_CONFIG = "configs/tmrl-train-qrsac-forever-tickgym-v1.toml"
# (config, entropy temperature multiplier): what each new member tries. Members differ so the
# champion tests can show which way of learning finds faster laps; the first entries are
# used first, so a small league is mostly the plain fast recipe.
DEFAULT_RECIPE: tuple[tuple[str, float], ...] = (
    (FAST_CONFIG, 1.0),
    (FAST_CONFIG, 2.0),
    (BOLD_CONFIG, 1.0),
    (STEADY_CONFIG, 1.0),
    (FAST_CONFIG, 1.0),
    (BOLD_CONFIG, 2.0),
    (FAST_CONFIG, 4.0),
    (STEADY_CONFIG, 2.0),
    (BOLD_CONFIG, 1.0),
    (FAST_CONFIG, 1.0),
)
# A from-scratch league: one new, larger driver learned four ways. The recipes share the
# network and inputs, so a car that falls far behind can continue from the leader.
BIG_RECIPE: tuple[tuple[str, float], ...] = (
    ("configs/tmrl-train-qrsac-forever-tickgym-big-a.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-b.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-c.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-a.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-b.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-d.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-a.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-b.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-c.toml", 1.0),
    ("configs/tmrl-train-qrsac-forever-tickgym-big-d.toml", 1.0),
)
# The big driver with less forced randomness, next to two unchanged big-a cars as the
# comparison: three entropy targets (-1, -2, -3 nats; see the big-calm configs). Meant to
# continue from the from-scratch league's champion (--source-run), not to start fresh.
_BIG_A = "configs/tmrl-train-qrsac-forever-tickgym-big-a.toml"
_CALM = "configs/tmrl-train-qrsac-forever-tickgym-big-calm{}.toml"
CALM_RECIPE: tuple[tuple[str, float], ...] = (
    (_BIG_A, 1.0),
    (_CALM.format(1), 1.0),
    (_CALM.format(2), 1.0),
    (_CALM.format(3), 1.0),
    (_CALM.format(1), 1.0),
    (_CALM.format(2), 1.0),
    (_BIG_A, 1.0),
    (_CALM.format(1), 1.0),
    (_CALM.format(2), 1.0),
    (_CALM.format(3), 1.0),
)
# Every car calm, for continuing from a big-driver champion once the comparison is done.
CALM_ONLY_RECIPE: tuple[tuple[str, float], ...] = tuple(
    (_CALM.format(level), 1.0) for level in (2, 3, 1, 2, 3, 1, 2, 3, 1, 2)
)
# What every car of a shared-learner league drives with: one learner means one recipe.
SHARED_LEARNER_CONFIG = _CALM.format(2)
RECIPES = {
    "default": DEFAULT_RECIPE,
    "big": BIG_RECIPE,
    "calm": CALM_RECIPE,
    "calm-only": CALM_ONLY_RECIPE,
}
MAX_MEMBERS = 32
# How a session's stop reason begins when the league stalled and its champion is to
# be fine-tuned (``SessionLimits.polish_after_stall_minutes``).
STALL_REASON = "no faster champion"
# The automatic fine-tune judges its small changes on real laps. On long races one lap's
# time swings by seconds from start to start (G - Sanded Scree, 10 laps of 43 s: about
# 6.5 s per start, 2026-12-04), so it cannot see a gain of hundredths and would only stop a
# league that is still getting faster. Above this champion time a stalled league trains on.
FINE_TUNE_LONGEST_RACE_MS = 60_000.0


def fine_tune_too_long(champion_ms: float | None) -> bool:
    """Whether races this long are past what the automatic fine-tune can measure."""

    return champion_ms is not None and champion_ms > FINE_TUNE_LONGEST_RACE_MS


# A shared learner rewrites learner-status.json every 5 seconds while it learns. Silent this
# long after its first write, it is taken to be frozen (on 20 November one hung in a disk
# write for 27 minutes while the cars drove its last driver). The block step's trials use
# the same rule (tools/auto_detour.py).
FROZEN_LEARNER_S = 240.0
# The words that end the stop reason of a league that stopped for a frozen learner
# (tools/train_forever.py). The settings queue of the project this trainer came from looks
# for them in the league's status file to start such a league again.
FROZEN_STOP_WORDS = "seems frozen"
# The note a league's status file carries from the moment it decides to stop until its cars
# and learner have saved and ended (tools/train_forever.py). The control panel reads it.
STOPPING_NOTE = "stopping"
# A pass of the controller's loop, or a car's look at the controller's heartbeat, that comes
# this much later than the one before means the PC was asleep (or the process was held up
# just as long). The controller's loop passes every half second or so.
CLOCK_JUMP_S = 60.0
# How a league's session ended (tools/train_forever.py, ``league_session``), told by the exit
# code of ``train`` and by SESSION_END_FILE in the league's folder, written as it ends:
# - completed: it stopped as asked, or by its own time limit or stall rule;
# - failed: its shared learner or every car ended by itself, or the controller hit an error;
# - interrupted: it stopped (or would not start) to be carried on later: too little disk
#   space, or a frozen learner it ended. Starting it again carries it on.
SESSION_COMPLETED = "completed"
SESSION_FAILED = "failed"
SESSION_INTERRUPTED = "interrupted"
EXIT_COMPLETED = 0
EXIT_FAILED = 1
# sysexits' EX_TEMPFAIL ("try again later"). Any code but 0 and this one is a failure, also
# one a caller does not know (Python's own 1 for a crash, argparse's 2).
EXIT_INTERRUPTED = 75
SESSION_EXIT_CODES = {
    SESSION_COMPLETED: EXIT_COMPLETED,
    SESSION_FAILED: EXIT_FAILED,
    SESSION_INTERRUPTED: EXIT_INTERRUPTED,
}
SESSION_END_FILE = "session-end.json"


def session_state_of(exit_code: int | None) -> str:
    """What an exit code of ``train_forever.py train`` says about how the session ended."""

    if exit_code == EXIT_COMPLETED:
        return SESSION_COMPLETED
    if exit_code == EXIT_INTERRUPTED:
        return SESSION_INTERRUPTED
    return SESSION_FAILED


def write_session_end(root: Path, state: str, outcome: str, seconds: float | None) -> None:
    """Record how the league's session that is ending ended (SESSION_END_FILE)."""

    atomic_json(
        root / SESSION_END_FILE,
        {
            "state": state,
            "exit_code": SESSION_EXIT_CODES[state],
            "outcome": outcome,
            # Training time, as its time limit counts it: time the PC slept is left out.
            "minutes": None if seconds is None else round(seconds / 60, 2),
            "ended_at": time.time(),
            "ended_at_utc": _now_utc(),
        },
    )


def read_session_end(root: Path, *, since: float | None = None) -> dict[str, Any] | None:
    """How the league's last session ended, as it recorded it; ``None`` if it recorded
    nothing (a league from before the record, or one that never got that far), or, with
    ``since`` (a ``time.time()``), nothing written since then."""

    try:
        record = json.loads((root / SESSION_END_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("state") not in SESSION_EXIT_CODES:
        return None
    ended = record.get("ended_at")
    if since is not None and not (isinstance(ended, (int, float)) and ended >= since):
        return None
    return record


# How much of the end of each car's event log the league reads when it starts: what the
# speed shown for the cars is measured over (their last 100 laps; a lap's line is about
# 1 kB). The whole logs reach gigabytes after a few days, which took 30-50 s and 1 GB of
# memory to read at every start.
MEMBER_TAIL_BYTES = 512 * 1024
# The laps and tests of each car the league keeps in memory while it runs; the rest are in
# the car's own log.
MEMBER_KEEP_LAPS = 500
MEMBER_KEEP_TESTS = 50
# Where the league's status file keeps a summary of its own event log: the totals up to a
# place in the log, so a later start reads only what was written after that place.
LOG_SUMMARY_KEY = "log_summary"


class LeagueError(RuntimeError):
    """The league cannot be created or continued as described."""


def _now_utc() -> str:
    return datetime.now(UTC).isoformat()


# A car's name is a folder's name under runs/forever: plain letters, digits, dots, dashes and
# underscores, and never "." or "..", so a league record can never name a place elsewhere.
_MEMBER_NAME = re.compile(r"[A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class LeagueMember:
    name: str
    config: str  # relative to the project
    seed_offset: int
    alpha_multiplier: float = 1.0

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "config": self.config,
            "seed_offset": self.seed_offset,
            "alpha_multiplier": self.alpha_multiplier,
        }

    @classmethod
    def from_json(cls, raw: Any) -> LeagueMember:
        if not isinstance(raw, dict):
            raise ValueError("a league member must be an object")
        name = raw["name"]
        if not isinstance(name, str) or not _MEMBER_NAME.fullmatch(name) or name in (".", ".."):
            raise ValueError(f"{str(name)[:80]!r} is not a car's folder name")
        return cls(
            name=name,
            config=str(raw["config"]),
            seed_offset=int(raw["seed_offset"]),
            alpha_multiplier=float(raw.get("alpha_multiplier", 1.0)),
        )


@dataclass(frozen=True, slots=True)
class SharedLearnerSpec:
    """One learner for every car of a league (see ``shared_learner.py``)."""

    device: str = "cuda"  # "cuda": the GPU, in WSL; "cpu": a process next to the cars
    batch_size: int = 4096
    # Cars that also test the driver against the champion; the others only drive, since
    # every car has the same driver and testing it ten times over would waste their laps.
    testers: int = 2
    # Set: the learner also keeps a running average of its driver (each update moves the
    # average this fraction of the way towards the old average), and the cars that test
    # drive that steadier copy.
    average_decay: float | None = None
    # Set for a league that starts from an untrained driver: the learner keeps the driver
    # more random until the league has its first champion, then uses the recipe's target.
    explore_until_champion: bool = False
    # How many of the cars that do not test are scouts: each of their laps takes one
    # detour, so the league keeps trying ways round that its driver would not (scout.py).
    scouts: int = 0
    # Set: the scouts also save moments of their laps and take most of their races up
    # from one of them, so a place reached by a detour gets practised from.
    practice: bool = False
    # Set: the learner reads its safety checks back from the graphics card in groups
    # (lean_learner.py): the same learning, with more updates a second.
    lean_update: bool = False
    # Set: the learner also groups the driver's guard and the metrics and judges only the
    # drawn pedal choice in its targets (fast_learner.py): the same learning again.
    fast_update: bool = False
    # Set: the learner records that update on the graphics card once and replays it
    # (graph_learner.py): the same learning to rounding, with more updates a second.
    graph_update: bool = False
    # More than 0: after a change of reward or discount, the learner's first updates teach
    # only the critics, so the trained driver is not unlearned while they catch up.
    critic_warmup_updates: int = 0
    # More than 0: this share of the training laps of the cars that do not test begin with
    # pedals picked at random, so the driver's habits at the start stay open to change
    # (start_tries.py).
    start_tries: float = 0.0
    # More than 0: how many rows the learner's replay holds (its own default is 3,000,000).
    # Several leagues learning at once share the machine's memory, so each takes less.
    replay_rows: int = 0
    # Set: the learner keeps its replay on its device (the graphics card) instead of in
    # RAM: the same rows and batches, about 5 GB of RAM freed (card_replay.py).
    replay_on_card: bool = False
    # How the driver learns: "qrsac" (the recipe's QR-SAC, as always) or "iqn" (a
    # Q-network over key presses, set up the way Linesight uses it; algorithms/iqn.py).
    # ``iqn_config`` is the settings file an IQN league was made from (for the record; the
    # league keeps its own copy, iqn.SETTINGS_FILE).
    method: str = "qrsac"
    iqn_config: str = ""
    # Or, experimental, "crossq" or "redq": QR-SAC's driver with CrossQ's or REDQ's critics
    # (algorithms/league_methods.py), or "ppo": QR-SAC's driver network learning by PPO from
    # fresh rows only (algorithms/ppo.py). ``method_config`` is the settings file such a
    # league was made from (for the record; the league keeps its own copy,
    # league_methods.SETTINGS_FILES or ppo.SETTINGS_FILE).
    method_config: str = ""
    # How many of the cars that do not test are noise scouts: each of their training
    # races is driven by a copy of the driver whose weights were changed a little, by one
    # of ``noise_sizes`` (weight_noise.py). Nothing is forced on the driver, unlike the
    # detours of ``scouts``; the two kinds of scout are different cars.
    noise_scouts: int = 0
    noise_sizes: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.method not in LEAGUE_METHODS:
            raise ValueError(
                "a shared learner's method is 'qrsac' or 'iqn', or the experimental 'crossq', "
                "'redq' or 'ppo'"
            )
        if self.method_config and self.method not in METHOD_CONFIG_METHODS:
            raise ValueError(
                "CrossQ, REDQ or PPO settings are for a shared learner whose method is "
                "'crossq', 'redq' or 'ppo'"
            )
        if self.method == "ppo":
            # PPO has no replay, and learns only from the rows of the driver the cars drive
            # (a noise scout's driver is a changed one).
            refused = [
                name
                for name, used in (
                    ("scouts", self.scouts),
                    ("noise scouts", self.noise_scouts),
                    ("practice", self.practice),
                    ("random starts", self.start_tries),
                    ("a critic warm-up", self.critic_warmup_updates),
                    ("exploring until a champion", self.explore_until_champion),
                    ("a running average of the driver", self.average_decay is not None),
                    (
                        "the lean, fast or graph update",
                        self.lean_update or self.fast_update or self.graph_update,
                    ),
                    ("a replay size", self.replay_rows),
                    ("a replay on the card", self.replay_on_card),
                )
                if used
            ]
            if refused:
                raise ValueError("a PPO learner takes none of: " + ", ".join(refused))
        if self.method == "iqn":
            refused = [
                name
                for name, used in (
                    ("scouts", self.scouts),
                    ("noise scouts", self.noise_scouts),
                    ("practice", self.practice),
                    ("random starts", self.start_tries),
                    ("a critic warm-up", self.critic_warmup_updates),
                    ("exploring until a champion", self.explore_until_champion),
                )
                if used
            ]
            if refused:
                raise ValueError("an IQN learner takes none of: " + ", ".join(refused))
        elif self.iqn_config:
            raise ValueError("IQN settings are for a shared learner whose method is 'iqn'")
        if (
            isinstance(self.noise_scouts, bool)
            or not isinstance(self.noise_scouts, int)
            or self.noise_scouts < 0
        ):
            raise ValueError("a shared learner's noise scout count is a whole number, 0 or more")
        if self.noise_scouts:
            # Checked and kept as plain numbers; a league without noise scouts has none.
            object.__setattr__(self, "noise_sizes", check_sizes(self.noise_sizes or DEFAULT_SIZES))
        elif self.noise_sizes:
            raise ValueError("noise sizes are for a league with noise scouts")
        if isinstance(self.replay_rows, bool) or not (
            self.replay_rows == 0 or 50_000 <= self.replay_rows <= 20_000_000
        ):
            raise ValueError("a shared learner's replay holds 50,000 to 20,000,000 rows")
        if self.device not in ("cuda", "cpu"):
            raise ValueError("a shared learner runs on 'cuda' or 'cpu'")
        if isinstance(self.start_tries, bool) or not 0.0 <= self.start_tries <= 1.0:
            raise ValueError("a shared learner's share of other starts is from 0 to 1")
        if not 32 <= self.batch_size <= 1_000_000 or self.testers < 1:
            raise ValueError("shared learner batch size or tester count is out of range")
        if isinstance(self.scouts, bool) or not isinstance(self.scouts, int) or self.scouts < 0:
            raise ValueError("a shared learner's scout count is a whole number, 0 or more")
        if self.average_decay is not None and not 0.5 <= self.average_decay < 1.0:
            raise ValueError("a shared learner's average decay is between 0.5 and 1")
        if isinstance(self.critic_warmup_updates, bool) or self.critic_warmup_updates < 0:
            raise ValueError("a shared learner's critic warm-up cannot be negative")

    def noise_scout(self, index: int, cars: int) -> bool:
        """Whether car ``index`` (from 0) of a league of ``cars`` is a noise scout.

        The first cars test and the very last take detours (``scouts``); the noise scouts
        are the last of the cars in between, so no car is both kinds of scout and a car
        that tests is never one.
        """

        last = cars - self.scouts
        return index >= self.testers and last - self.noise_scouts <= index < last

    def to_json(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "device": self.device,
            "batch_size": self.batch_size,
            "testers": self.testers,
        }
        if self.average_decay is not None:
            record["average_decay"] = self.average_decay
        if self.explore_until_champion:
            record["explore_until_champion"] = True
        if self.scouts:
            record["scouts"] = self.scouts
        if self.practice:
            record["practice"] = True
        if self.lean_update:
            record["lean_update"] = True
        if self.fast_update:
            record["fast_update"] = True
        if self.graph_update:
            record["graph_update"] = True
        if self.critic_warmup_updates:
            record["critic_warmup_updates"] = self.critic_warmup_updates
        if self.start_tries:
            record["start_tries"] = self.start_tries
        if self.replay_rows:
            record["replay_rows"] = self.replay_rows
        if self.replay_on_card:
            record["replay_on_card"] = True
        if self.method == "iqn":
            record["method"] = self.method
            record["iqn_config"] = self.iqn_config
        elif self.method in METHOD_CONFIG_METHODS:
            record["method"] = self.method
            record["method_config"] = self.method_config
        if self.noise_scouts:
            record["noise_scouts"] = self.noise_scouts
            record["noise_sizes"] = list(self.noise_sizes)
        return record

    @classmethod
    def from_json(cls, raw: Any) -> SharedLearnerSpec | None:
        if not isinstance(raw, dict):
            return None
        # A record from before noise scouts existed, or with something odd in it, has none.
        noise_scouts = raw.get("noise_scouts", 0)
        if isinstance(noise_scouts, bool) or not isinstance(noise_scouts, int) or noise_scouts < 0:
            noise_scouts = 0
        noise_sizes = raw.get("noise_sizes")
        return cls(
            device=str(raw.get("device", "cuda")),
            batch_size=int(raw.get("batch_size", 4096)),
            testers=int(raw.get("testers", 2)),
            average_decay=(
                float(raw["average_decay"])
                if isinstance(raw.get("average_decay"), (int, float))
                else None
            ),
            explore_until_champion=raw.get("explore_until_champion") is True,
            scouts=int(raw.get("scouts", 0)),
            practice=raw.get("practice") is True,
            lean_update=raw.get("lean_update") is True,
            fast_update=raw.get("fast_update") is True,
            graph_update=raw.get("graph_update") is True,
            critic_warmup_updates=int(raw.get("critic_warmup_updates", 0)),
            start_tries=(
                float(raw["start_tries"])
                if isinstance(raw.get("start_tries"), (int, float))
                and not isinstance(raw.get("start_tries"), bool)
                else 0.0
            ),
            replay_rows=int(raw.get("replay_rows", 0)),
            replay_on_card=raw.get("replay_on_card") is True,
            # A record from before IQN existed learns by QR-SAC.
            method=raw["method"] if raw.get("method") in LEAGUE_METHODS else "qrsac",
            iqn_config=(
                raw["iqn_config"]
                if raw.get("method") == "iqn" and isinstance(raw.get("iqn_config"), str)
                else ""
            ),
            method_config=(
                raw["method_config"]
                if raw.get("method") in METHOD_CONFIG_METHODS
                and isinstance(raw.get("method_config"), str)
                else ""
            ),
            noise_scouts=noise_scouts,
            noise_sizes=(
                tuple(noise_sizes) if noise_scouts and isinstance(noise_sizes, list) else ()
            ),
        )


@dataclass(frozen=True, slots=True)
class LeagueSpec:
    members: tuple[LeagueMember, ...]
    source_run: str | None = None
    # New members start from an untrained driver instead of a source champion.
    fresh: bool = False
    # False: members never roll back to their champion (see ForeverSettings).
    rollback: bool = True
    # How far behind the league's champion a member must be to adopt it; ``None`` uses the
    # promotion margin.
    adopt_margin_ms: float | None = None
    # Set: the cars only drive and one process learns for all of them.
    shared_learner: SharedLearnerSpec | None = None

    def to_json(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "members": [member.to_json() for member in self.members],
            "source_run": self.source_run,
            "fresh": self.fresh,
            "rollback": self.rollback,
            "adopt_margin_ms": self.adopt_margin_ms,
        }
        if self.shared_learner is not None:
            record["shared_learner"] = self.shared_learner.to_json()
        return record

    @classmethod
    def from_json(cls, raw: Any) -> LeagueSpec:
        if not isinstance(raw, dict) or not isinstance(raw.get("members"), list):
            raise ValueError("not a league record")
        members = tuple(LeagueMember.from_json(item) for item in raw["members"])
        if not members:
            raise ValueError("a league needs at least one member")
        source = raw.get("source_run")
        margin = raw.get("adopt_margin_ms")
        return cls(
            members=members,
            source_run=source if isinstance(source, str) else None,
            fresh=raw.get("fresh") is True,
            rollback=raw.get("rollback") is not False,
            adopt_margin_ms=(
                float(margin)
                if isinstance(margin, (int, float)) and not isinstance(margin, bool)
                else None
            ),
            shared_learner=SharedLearnerSpec.from_json(raw.get("shared_learner")),
        )


def default_members(
    league_name: str, count: int, *, recipe: tuple[tuple[str, float], ...] = DEFAULT_RECIPE
) -> tuple[LeagueMember, ...]:
    """Member names, configs and temperatures for a new league of ``count`` cars."""

    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_MEMBERS:
        raise LeagueError(f"a league has 1 to {MAX_MEMBERS} members")
    if not recipe:
        raise LeagueError("the league recipe is empty")
    return tuple(
        LeagueMember(
            name=f"{league_name}-m{index + 1:02d}",
            config=recipe[index % len(recipe)][0],
            # Each member gets its own random stream; equal seeds would drive equal laps.
            seed_offset=index + 1,
            alpha_multiplier=recipe[index % len(recipe)][1],
        )
        for index in range(count)
    )


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _read_run_record(run_file: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def read_league_spec(run_file: Path) -> LeagueSpec | None:
    """The league recorded in a run file; ``None`` for an ordinary run."""

    raw = _read_run_record(run_file)
    if raw is None or LEAGUE_KEY not in raw:
        return None
    try:
        return LeagueSpec.from_json(raw[LEAGUE_KEY])
    except (KeyError, TypeError, ValueError) as exc:
        raise LeagueError(f"{run_file.name} records an invalid league: {exc}") from exc


def _update_run_record(run_file: Path, key: str, value: dict[str, Any]) -> None:
    raw = _read_run_record(run_file)
    if raw is None:
        raise LeagueError(f"cannot read {run_file}")
    raw[key] = value
    atomic_json(run_file, raw)


def record_league_spec(run_file: Path, spec: LeagueSpec) -> None:
    _update_run_record(run_file, LEAGUE_KEY, spec.to_json())


@dataclass(frozen=True, slots=True)
class MemberRecord:
    """What a member run remembers about its league, so every later start rejoins it."""

    league: str
    seed_offset: int
    alpha_multiplier: float = 1.0

    def to_json(self) -> dict[str, Any]:
        return {
            "league": self.league,
            "seed_offset": self.seed_offset,
            "alpha_multiplier": self.alpha_multiplier,
        }


def read_member_record(run_file: Path) -> MemberRecord | None:
    raw = _read_run_record(run_file)
    member = None if raw is None else raw.get(MEMBER_KEY)
    if not isinstance(member, dict):
        return None
    try:
        return MemberRecord(
            league=str(member["league"]),
            seed_offset=int(member["seed_offset"]),
            alpha_multiplier=float(member.get("alpha_multiplier", 1.0)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LeagueError(f"{run_file.name} records an invalid league membership: {exc}") from exc


def record_member(run_file: Path, record: MemberRecord) -> None:
    _update_run_record(run_file, MEMBER_KEY, record.to_json())


# --------------------------------------------------------------------------------------
# The shared champion
# --------------------------------------------------------------------------------------


@contextlib.contextmanager
def _locked(path: Path, *, timeout_s: float = 20.0) -> Iterator[None]:
    """Hold an OS lock on ``path`` so two members never write the board at once."""

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    locked = False
    try:
        deadline = time.monotonic() + timeout_s
        while not try_lock(handle):
            if time.monotonic() >= deadline:
                raise LeagueError(f"could not lock {path.name}")
            time.sleep(0.05)
        locked = True
        yield
    finally:
        if locked:
            unlock(handle)
        handle.close()


def champion_backup(path: Path) -> Path:
    """Where the save before one of the league's champion files is kept: beside it, with
    ``.bak`` before its ending (league-best.bak.pt), as a learner's state keeps its own."""

    return path.with_name(f"{path.stem}.bak{path.suffix}")


def write_champion_file(path: Path, payload: Any) -> None:
    """Write one of the league's champion files the way a learner's state is written
    (``shared_learner.write_learner_state``): to a temporary file that is flushed to the
    disk before it takes the place of the newest one, which is kept as the backup
    (``champion_backup``; by a second name where the disk allows, so nothing is written
    twice, and the newest file is never missing). A power cut or a crash of the PC just
    after a faster champion is published can then cut off the newest file, but never the
    one before it."""

    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        # A folder that does not take this (some network folders) still gets a whole file
        # once it is in place; it is only not yet sure to be on the disk.
        with contextlib.suppress(OSError):
            os.fsync(handle.fileno())
    if path.exists():
        keep_as_backup(path, champion_backup(path))
    replace_file(temporary, path)


# Errors that say nothing about the file itself: another program still holding it once the
# wait for it is over (Windows), no right to read it, or too little memory. Reading the save
# before would hide them, so they are raised as they are (as shared_learner's reader does).
_NOT_A_BROKEN_FILE: tuple[type[Exception], ...] = (PermissionError, MemoryError)


def read_champion_file(path: Path, log: Callable[[str], None] = print) -> tuple[Path, Any]:
    """(the file read, what it holds) for one of the league's champion files, waiting while
    a car is replacing it.

    When the newest file is missing or will not load (cut off by a power cut or a crash of
    the PC), the save before it is read instead (``champion_backup``), and that is said. The
    record a champion file holds belongs to the weights it was saved with, so a reader of
    the backup gets the older champion's own time. When neither loads, the newest file's
    error is raised, and so is one that says nothing about the file (``_NOT_A_BROKEN_FILE``).
    Nothing is moved or repaired here: the readers (the cars, Play) do not hold the board's
    lock, and the next faster champion puts a whole file in place.
    """

    backup = champion_backup(path)
    problem: Exception
    try:
        payload = retry_while_busy(lambda: load_champion_payload(path))
    except _NOT_A_BROKEN_FILE:
        raise
    except Exception as exc:  # a cut-off file: torch raises many kinds for one
        if not backup.is_file():
            raise
        problem = exc
    else:
        if isinstance(payload, dict) or not backup.is_file():
            return path, payload
        problem = ValueError(f"{path.name} does not hold a saved driver")
    try:
        older = retry_while_busy(lambda: load_champion_payload(backup))
    except _NOT_A_BROKEN_FILE:
        raise
    except Exception:
        raise problem from None
    if not isinstance(older, dict):
        raise problem
    log(
        f"{path.name} cannot be used ({type(problem).__name__}: {problem}); read "
        f"{backup.name}, the save before it, instead."
    )
    return backup, older


# Where tools/auto_polish.py keeps the fine-tunes of a run's champions, beside runs/forever:
# runs/polish/auto/<run>/<champion>/ with champion.pt (the driver it started from),
# polished-actor.pt and, once finished, result.json.
FINE_TUNE_FOLDER = Path("runs") / "polish" / "auto"


@dataclass(frozen=True, slots=True)
class FineTunedChampion:
    """The driver a finished fine-tune made of the champion that stands in a run now."""

    path: Path
    actor: dict[str, Any]
    usual_ms: float  # its mean lap on the fine-tune's held-out real laps
    champion_ms: float  # the champion's mean on the same laps


def _actor_weights(saved: Any) -> dict[str, Any] | None:
    """The driver's weights in a saved file: a champion's, a fine-tune's or a learner's."""

    if isinstance(saved, dict):
        if isinstance(saved.get("actor"), dict):
            return saved["actor"]
        learner = saved.get("learner")
        if isinstance(learner, dict) and isinstance(learner.get("actor"), dict):
            return learner["actor"]
    return None


def clearly_faster(check: dict[str, Any]) -> bool:
    """Whether a fine-tune's final check shows it faster by more than luck: start by start
    it must gain on average by more than its own give-or-take (two standard errors), or be
    faster on clearly more starts than it is slower (a sign test at about two standard
    deviations). A lower mean alone is not enough: on a 7-minute race two equal drivers
    differ by about a second from start to start, so a fine-tune that changed nothing
    would replace the played driver about half the time. A check written before these
    numbers were kept (no ``difference_ms``) is judged by its means, as it was then."""

    difference = check.get("difference_ms")
    if not isinstance(difference, int | float) or isinstance(difference, bool):
        return True
    if difference >= 0:
        return False
    give_or_take = check.get("give_or_take_ms")
    if (
        isinstance(give_or_take, int | float)
        and not isinstance(give_or_take, bool)
        and difference + give_or_take < 0
    ):
        return True
    faster, slower = check.get("b_faster_on"), check.get("b_slower_on")
    if isinstance(faster, int) and isinstance(slower, int) and faster + slower > 0:
        return (faster - slower) >= 2.0 * math.sqrt(faster + slower)
    return False


def fine_tuned_champion(root: Path, champion_actor: dict[str, Any]) -> FineTunedChampion | None:
    """The driver the automatic fine-tune made of the champion whose weights are
    ``champion_actor``, when its own final check timed it faster than that champion on
    the same held-out real laps and it finished as many of them; ``None`` otherwise (no
    finished fine-tune, one of an earlier champion, one that gained nothing). A fine-tune
    is tied to the champion by weights: it keeps a copy of the driver it started from."""

    import torch

    from tmrl_speedrun.safe_load import load_state

    if len(root.parents) < 3:
        return None
    polish = root.parents[2] / FINE_TUNE_FOLDER / root.name

    def newest_first(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    try:
        results = sorted(polish.glob("*/result.json"), key=newest_first, reverse=True)
    except OSError:
        return None
    for result_path in results:
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        check = result.get("check") if isinstance(result, dict) else None
        if not isinstance(check, dict):
            continue
        numbers = [check.get(key) for key in ("a_mean_ms", "b_mean_ms", "a_finished", "b_finished")]
        if not all(
            isinstance(number, (int, float)) and not isinstance(number, bool) for number in numbers
        ):
            continue
        champion_ms, usual_ms, champion_finished, finished = (float(n) for n in numbers)
        if not (usual_ms < champion_ms and finished >= champion_finished):
            continue
        if not clearly_faster(check):
            continue
        folder = result_path.parent
        try:
            started = _actor_weights(load_state(folder / "champion.pt"))
            tuned = _actor_weights(load_state(folder / "polished-actor.pt"))
        except Exception:  # a missing or unreadable file: this fine-tune is not used
            continue
        if started is None or tuned is None:
            continue
        if set(started) != set(champion_actor) or set(tuned) != set(champion_actor):
            continue
        same = all(
            torch.equal(torch.as_tensor(started[key]), torch.as_tensor(champion_actor[key]))
            for key in champion_actor
        )
        fits = all(
            torch.as_tensor(tuned[key]).shape == torch.as_tensor(champion_actor[key]).shape
            for key in champion_actor
        )
        if same and fits:
            return FineTunedChampion(folder / "polished-actor.pt", tuned, usual_ms, champion_ms)
    return None


def _file_mark(path: Path) -> tuple[int, int] | None:
    """(change time, size) of a file, or ``None`` when it is not there."""

    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


# A car writes its fastest lap's three files one right after another: its inputs, its path
# and its record (best-lap.json), the record last. Files further apart than this in time are
# of two laps, one of them still being written.
LAP_FILES_TOGETHER_S = 5.0


def _one_lap_marks(record: Path, *others: Path) -> tuple[tuple[int, int], ...] | None:
    """The marks of a lap's record and its other files when every one is there and they
    were written together (``LAP_FILES_TOGETHER_S``); ``None`` otherwise."""

    paths = (record, *others)
    marks = tuple(mark for mark in map(_file_mark, paths) if mark is not None)
    if len(marks) != len(paths):
        return None
    if any(abs(mark[0] - marks[0][0]) > LAP_FILES_TOGETHER_S * 1e9 for mark in marks[1:]):
        return None
    return marks


def fastest_before(
    recorded: dict[str, Any] | None, time_ms: float, protocol: str
) -> dict[str, Any] | None:
    """The fastest champion the board has had under ``protocol``, from its record (and what
    that record kept of an earlier one under ``fastest_ever``), when it was faster than
    ``time_ms``: a champion published while a faster one could not be loaded must not wipe
    that faster time from the record. ``None`` when there is none such."""

    if not isinstance(recorded, dict):
        return None
    faster = [
        {key: value for key, value in entry.items() if key != "fastest_ever"}
        for entry in (recorded.get("fastest_ever"), recorded)
        if isinstance(entry, dict)
        and entry.get("protocol") == protocol
        and isinstance(entry.get("time_ms"), (int, float))
        and entry["time_ms"] < time_ms
    ]
    return min(faster, key=lambda entry: entry["time_ms"]) if faster else None


class FileChampionBoard:
    """The league's fastest champion, kept as files in the league folder.

    The record travels inside the state file, so a reader always gets a time that belongs
    to the weights it loaded even if a faster champion is published meanwhile.
    """

    def __init__(self, root: Path, *, log: Callable[[str], None] = print) -> None:
        self.root = root
        self.log = log
        # Which champion file loads, as last looked (``_loadable``): for the files as they
        # were then (name, change time, size), so a look costs a stat until one changes.
        self._looked_at: tuple[Any, ...] | None = None
        self._loadable_now: tuple[str, dict[str, Any] | None] = ("newest", None)

    def recorded(self) -> dict[str, Any] | None:
        """The board's record file (league-best.json) as it is: the newest champion's,
        whether its weights load or not."""

        try:
            raw = json.loads((self.root / BOARD_RECORD_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    def read(self) -> dict[str, Any] | None:
        """The record of the champion the league really has: the time a new champion has
        to beat, and what the cars compare with. That is league-best.json's, unless the
        newest champion file cannot be loaded: the cars then get the save before it
        (``read_champion_file``), and its own record stands. Otherwise a damaged champion
        that was faster than every one after it would keep them all off the board, and the
        league stuck on a driver nobody can load. ``None``: no champion loads at all."""

        raw = self.recorded()
        which, record = self._loadable()
        return raw if which == "newest" else record

    def _loadable(self) -> tuple[str, dict[str, Any] | None]:
        """("newest", None) when league-best.pt loads (or there is no champion file to
        load), ("backup", its record) when only the save before it does, ("none", None)
        when neither does. Said once each time it changes."""

        newest = self.root / BOARD_STATE_FILE
        backup = champion_backup(newest)
        marks = tuple(_file_mark(path) for path in (newest, backup))
        if marks == self._looked_at:
            return self._loadable_now
        self._looked_at = marks
        before = self._loadable_now[0]
        if marks[0] is None and marks[1] is None:
            self._loadable_now = ("newest", None)
            return self._loadable_now
        try:
            used, payload = read_champion_file(newest, log=lambda _line: None)
        except _NOT_A_BROKEN_FILE:
            # Held by another program, or too little memory: nothing is known of the files.
            # The record stands as it is, and they are looked at again next time.
            self._looked_at = None
            return ("newest", None)
        except Exception as exc:  # neither loads (torch raises many kinds for a cut-off file)
            self._loadable_now = ("none", None)
            if before != "none":
                self.log(
                    f"[league] Neither {newest.name} nor the save before it can be loaded "
                    f"({type(exc).__name__}): the next champion found becomes the league's, "
                    "whatever its time."
                )
            return self._loadable_now
        if used == newest:
            self._loadable_now = ("newest", None)
            return self._loadable_now
        record = payload.get("record") if isinstance(payload, dict) else None
        self._loadable_now = ("backup", record if isinstance(record, dict) else None)
        if before != "backup":
            time_ms = (record or {}).get("time_ms") if isinstance(record, dict) else None
            shown = f"{time_ms / 1000:.3f}s" if isinstance(time_ms, (int, float)) else "untimed"
            self.log(
                f"[league] {newest.name} cannot be loaded, so the cars get the champion before "
                f"it ({used.name}, {shown}). Until a new champion is published, that one's time "
                "is the one to beat; the faster time is kept in the record as fastest_ever."
            )
        return self._loadable_now

    def load(self) -> tuple[dict[str, Any], dict[str, Any]]:

        # Another car may be publishing a faster champion at this very moment. A newest file
        # that will not load gives the champion before it, with its own record.
        _read, payload = read_champion_file(self.root / BOARD_STATE_FILE)
        return payload["learner"], payload["record"]

    def _last_sequence(self, current: dict[str, Any] | None) -> int:
        """The highest champion number this league has given: the board's, and those of
        the champions set aside after a kill-block change. The fine-tune and the block step
        file their work by this number (tools/auto_polish.py, tools/auto_detour.py), so it
        must not start again at 1 after a set-aside (a league went from 67 back to 1 on 18
        November)."""

        numbers = [int((current or {}).get("sequence", 0))]
        for record_file in (self.root / SET_ASIDE_FOLDER).glob(f"*/{BOARD_RECORD_FILE}"):
            try:
                raw = json.loads(record_file.read_text(encoding="utf-8"))
                numbers.append(int(raw.get("sequence", 0)))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        return max(numbers)

    def publish(
        self,
        *,
        member: str,
        time_ms: float,
        learner: dict[str, Any],
        actor_payload: dict[str, Any],
        protocol: str = "single_start_v1",
        lap_from: Path | None = None,
        details: dict[str, Any] | None = None,
    ) -> bool:
        """Make this champion the league's best unless a faster one is already there.

        A champion timed with a different test protocol is replaced whatever its time:
        the two numbers do not measure the same thing.

        ``lap_from`` is the folder of the car that publishes it. Where that car kept a test
        lap from the real start of exactly the champion's weights (``actor_payload``'s), the
        lap goes beside the champion (champion-lap.json, its inputs; ``write_champion_lap``),
        naming the board's sequence. Otherwise the lap kept beside the champion before is
        taken away: it belonged to another driver.
        """

        with _locked(self.root / BOARD_LOCK_FILE):
            # Compared with the champion that really loads (``read``), numbered on from the
            # newest record, loadable or not.
            recorded = self.recorded()
            current = self.read()
            best = None if current is None else current.get("time_ms")
            same_protocol = current is not None and current.get("protocol") == protocol
            if same_protocol and isinstance(best, (int, float)) and best <= time_ms:
                return False
            record: dict[str, Any] = {
                "member": member,
                "time_ms": float(time_ms),
                "protocol": protocol,
                "sequence": self._last_sequence(recorded) + 1,
                "published_at_utc": _now_utc(),
                "time_semantics": TIME_SEMANTICS,
            }
            # Extra facts about the champion (``finished_all``); never the fields above.
            for key, value in (details or {}).items():
                record.setdefault(key, value)
            fastest = fastest_before(recorded, time_ms, protocol)
            if fastest is not None:
                record["fastest_ever"] = fastest
            for name, payload in (
                (BOARD_STATE_FILE, {"learner": learner, "record": record}),
                (CHAMPION_ACTOR_FILE, actor_payload),
            ):
                # Flushed to the disk, with the champion before kept (write_champion_file).
                write_champion_file(self.root / name, payload)
            atomic_json(self.root / BOARD_RECORD_FILE, record)
            try:
                write_champion_lap(
                    lap_from,
                    self.root,
                    actor_fingerprint(actor_payload.get("actor")),
                    champion={"sequence": record["sequence"], "member": member},
                )
            except Exception as exc:  # the lap is an extra: the champion stands without it
                with contextlib.suppress(OSError):
                    remove_champion_lap(self.root)
                self.log(f"[league] The champion's lap could not be put beside it: {exc}")
            return True


class FileRecordBoard:
    """The league's fastest driver from the standard start, kept as files in its folder.

    The board's champion is chosen on its mean over every test start, so a driver that is
    the fastest from the real, unchanged start can lose to one with a better mean and be
    gone. This keeps that driver's exact weights (``record-actor.pt``, the champion actor
    file's format) to drive or fine-tune later, beside ``record.json``. Nothing in the league
    reads these to promote, adopt or drive. The record also travels inside the weights file,
    so a reader always gets the time that belongs to the weights it loaded.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def read(self) -> dict[str, Any] | None:
        try:
            raw = json.loads((self.root / RECORD_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    def load(self) -> dict[str, Any]:
        """The record driver's actor payload, its record under ``"record"``."""

        # Another car may be keeping a faster driver at this very moment. A newest file that
        # will not load gives the driver before it, with its own record.
        payload: dict[str, Any] = read_champion_file(self.root / RECORD_ACTOR_FILE)[1]
        return payload

    def offer(
        self,
        *,
        member: str,
        time_ms: float,
        actor_payload: dict[str, Any],
        protocol: str,
        details: dict[str, Any] | None = None,
    ) -> bool:
        """Keep this driver unless one at least as fast from the standard start is kept.

        Only a strictly faster time replaces the record. A record timed under a different
        test protocol is replaced whatever its time, as on the champion board.
        """

        with _locked(self.root / RECORD_LOCK_FILE):
            current = self.read()
            best = None if current is None else current.get("time_ms")
            same_protocol = current is not None and current.get("protocol") == protocol
            if same_protocol and isinstance(best, (int, float)) and best <= time_ms:
                return False
            record = {
                **(details or {}),
                "member": member,
                "time_ms": float(time_ms),
                "protocol": protocol,
                "start_variant": STANDARD_START_VARIANT,
                "sequence": int((current or {}).get("sequence", 0)) + 1,
                "published_at_utc": _now_utc(),
                "time_semantics": TIME_SEMANTICS,
            }
            # Flushed to the disk, with the driver before kept (write_champion_file).
            write_champion_file(self.root / RECORD_ACTOR_FILE, {**actor_payload, "record": record})
            atomic_json(self.root / RECORD_FILE, record)
            return True


def _own_car_folders(
    root: Path, runs_root: Path, spec: LeagueSpec, log: Callable[[str], None]
) -> list[Path]:
    """The folders of the league's cars that its records may be moved from: named as the
    league names its cars (``<league>-mNN``, ``default_members``) and inside ``runs_root``.
    A car named otherwise is said and left alone."""

    own = re.compile(re.escape(root.name) + r"-m[0-9]{2}")
    base = runs_root.resolve()
    folders = []
    for member in spec.members:
        folder = runs_root / member.name
        if own.fullmatch(member.name) is None or base not in folder.resolve().parents:
            log(f"Car '{member.name}' is not one of this league's own folders; its records "
                "are left as they are.")  # fmt: skip
            continue
        folders.append(folder)
    return folders


def set_aside_records(
    root: Path,
    runs_root: Path,
    spec: LeagueSpec,
    blocks: tuple[KillBlock, ...],
    log: Callable[[str], None],
) -> bool:
    """Before a session: put away records that the map's present kill blocks rule out.

    A champion and a fastest lap stand for a route. When a block has been added, moved or
    resized since they were made, they may drive where no car is allowed now; left in
    place, the league would keep showing them and no slower-but-allowed driver could
    become champion. So they are moved (not deleted) into a dated folder, each car is told
    its champion's time no longer counts, and the first driver to finish every test lap
    under the new blocks becomes the champion. The fastest driver from the real start
    (FileRecordBoard), where a league keeps one, stands for a route too and goes with
    them. Returns whether anything was set aside.
    """

    record_file = root / KILL_BLOCKS_RECORD_FILE
    recorded: tuple[KillBlock, ...] | None = None
    try:
        recorded = kill_blocks_from_json(json.loads(record_file.read_text(encoding="utf-8")))
    except (OSError, ValueError, KillBlockError):
        recorded = None  # a league from before this file, or an unreadable one
    # The saves before the champion files go with them: a reader falls back to one when the
    # newest file is missing (read_champion_file), and would find the champion set aside.
    backups = tuple(champion_backup(Path(name)).name for name in CHAMPION_FILES)
    # The champion's own lap from the start goes with the champion (its record first), and
    # the furthest run before any finish with the fastest lap.
    champion_lap = (CHAMPION_LAP_RECORD, CHAMPION_LAP_INPUTS)
    furthest = (FURTHEST_RUN_RECORD_FILE, FURTHEST_RUN_INPUTS_FILE, FURTHEST_RUN_PATH_FILE)
    league_files = (
        *champion_lap, *furthest, BOARD_RECORD_FILE, BOARD_STATE_FILE, CHAMPION_ACTOR_FILE,
        BEST_LAP_RECORD_FILE, BEST_LAP_INPUTS_FILE, BEST_LAP_PATH_FILE, RECORD_FILE,
        RECORD_ACTOR_FILE, *backups,
    )  # fmt: skip
    lap_files = (
        *champion_lap, *furthest, BEST_LAP_RECORD_FILE, BEST_LAP_INPUTS_FILE, BEST_LAP_PATH_FILE,
    )  # fmt: skip
    has_records = any((root / name).exists() for name in league_files)
    reason = None
    if has_records and blocks:
        if recorded is not None and not laps_still_allowed(recorded, blocks):
            reason = "the map's kill blocks changed"
        else:
            # Whatever is on record, a fastest lap through a block is no lap any more.
            crossed = block_on_path(blocks, read_line_points(root / BEST_LAP_PATH_FILE))
            if crossed is not None:
                reason = f"the fastest lap passes through kill block '{crossed.name}'"
    if reason is not None:
        # Said only where a league kept one, so the line is as it was for every other.
        actor = root / RECORD_ACTOR_FILE
        with_record = any(
            path.exists() for path in (root / RECORD_FILE, actor, champion_backup(actor))
        )
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        folder = root / SET_ASIDE_FOLDER / stamp
        extra = 1
        while folder.exists():  # never on top of an earlier set of records
            extra += 1
            folder = root / SET_ASIDE_FOLDER / f"{stamp}-{extra}"
        cars = _own_car_folders(root, runs_root, spec, log)
        # In an order a stop half way cannot spoil. Each car is told first that its
        # champion's time no longer counts (telling it twice does no harm); then the cars'
        # laps go, and the league's own files last, its fastest lap's path the very last.
        # While any of the league's files is left, the next start finds the same reason and
        # finishes the work, and no car can put a time made through a block on the board.
        for car in cars:
            if car.is_dir():
                touch(car / CHAMPION_UNTIMED_FILE)
        moved = 0
        own_files = (
            *(name for name in league_files if name != BEST_LAP_PATH_FILE), BEST_LAP_PATH_FILE,
        )  # fmt: skip
        places = [(car, lap_files, folder / car.name) for car in cars]
        places.append((root, own_files, folder))
        for source_root, names, target in places:
            for name in names:
                if (source_root / name).exists():
                    target.mkdir(parents=True, exist_ok=True)
                    replace_file(source_root / name, target / name)
                    moved += 1
        log(
            f"Because {reason}, the champion and fastest lap made before are set aside in "
            f"{SET_ASIDE_FOLDER}/{folder.name} ({moved} files"
            + (", the fastest driver from the real start among them" if with_record else "")
            + "). The first driver to finish "
            "every test lap with the blocks as they are now becomes the champion."
        )
    atomic_json(record_file, [block.to_json() for block in blocks])
    return reason is not None


# --------------------------------------------------------------------------------------
# One merged view of every member
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class _MemberView:
    member: LeagueMember
    monitor: RunMonitor
    laps_seen: int = 0
    tests_seen: int = 0


def _read_from_near_end(monitor: RunMonitor, tail_bytes: int) -> None:
    """Make ``monitor`` read only about the last ``tail_bytes`` of its run's event log,
    from the first whole line there. A shorter log is read whole, as before."""

    path = monitor.run_root / EVENTS_FILE
    try:
        size = path.stat().st_size
        if size <= tail_bytes:
            return
        start = size - tail_bytes
        with path.open("rb") as handle:
            handle.seek(start)
            window = handle.read(min(tail_bytes, 64 * 1024))
    except OSError:
        return
    newline = window.find(b"\n")
    # RunMonitor reads on from here (its own place in the file; it has no other way to be
    # told). A line cut in two is never a whole record, so without a line end in the window
    # the piece is simply not understood and skipped.
    monitor._offset = start if newline < 0 else start + newline + 1


def _whole_number(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class LeagueAggregator:
    """Merge the members' laps and tests into the league folder's status and event log."""

    def __init__(
        self,
        root: Path,
        runs_root: Path,
        spec: LeagueSpec,
        *,
        eval_every_episodes: int,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.root = root
        self.spec = spec
        self.eval_every_episodes = eval_every_episodes
        self.log = log
        self.clock = clock
        self.board = FileChampionBoard(root, log=log)
        self.record_board = FileRecordBoard(root)
        self.views = [
            _MemberView(member, RunMonitor(runs_root / member.name)) for member in spec.members
        ]
        self.runs_root = runs_root
        self.limits = SessionLimits()
        self._limits_mtime: int | None = None
        self.note = "starting"
        self.stop_reason: str | None = None
        self.session_started_utc: str | None = None
        self._session_started: float | None = None
        # When this session last got a faster champion (or began): what a stall counts from.
        self._last_faster_at: float | None = None
        self._last_lap_at: float | None = None
        self._summary_due = 0.0
        self.session_laps = 0
        self.best_time_ms: float | None = None
        self.best_member: str | None = None
        self.last_evaluation: dict[str, Any] | None = None
        self.recent_finishes: deque[int] = deque(maxlen=20)
        # Totals already in the league's own event log, from earlier sessions.
        self.total_laps = 0
        self.total_finishes = 0
        self.total_tests = 0
        self.promotions = 0
        self.best_training_finish_ms: int | None = None
        # The tests in the log that made a faster champion. ``promotions`` can be one ahead
        # while a faster champion's test is still to come, so the summary keeps this count.
        self._logged_promotions = 0
        # Where the league's event log ends, as far as the totals above go; ``None`` once
        # that is not known (then no summary is written, and the next start reads it all).
        self._events_offset: int | None = 0
        self._load_totals()
        self._board_sequence = 0
        self._board_protocol: str | None = None
        # (member, previous best) of a faster champion whose test has not been merged yet.
        self._awaiting: tuple[str, float] | None = None
        self._read_board(announce=False)
        # Members' history from before this session is already merged. Only the end of each
        # car's log is read: what the cars' speeds are measured over.
        for view in self.views:
            _read_from_near_end(view.monitor, MEMBER_TAIL_BYTES)
            view.monitor.poll()
            view.laps_seen = len(view.monitor.laps)
            view.tests_seen = len(view.monitor.tests)
            self._keep_recent(view)

    def _load_totals(self) -> None:
        """The league's totals from its own event log: from the summary its status file
        keeps, plus the lines written after it, or, for a league from before that summary
        (or one whose summary does not fit its log), from the whole log once."""

        events = self.root / EVENTS_FILE
        try:
            size = events.stat().st_size
        except OSError:
            size = 0
        summary = self._saved_summary(size)
        earlier = RunMonitor(self.root)
        if summary is not None:
            earlier._offset = int(summary["offset"])  # only the lines after the summary
            self.total_laps = int(summary["laps"])
            self.total_finishes = int(summary["finishes"])
            self.total_tests = int(summary["tests"])
            self._logged_promotions = int(summary["promotions"])
            best = summary.get("best_finish_ms")
            self.best_training_finish_ms = int(best) if _whole_number(best) and best else None
            self.recent_finishes.extend(int(value) for value in summary["recent"])
        earlier.poll()
        self.total_laps += len(earlier.laps)
        self.total_finishes += sum(1 for lap in earlier.laps if lap.finish_ms)
        self.total_tests += len(earlier.tests)
        self._logged_promotions += sum(1 for test in earlier.tests if test.decision == "promote")
        self.promotions = self._logged_promotions
        finished = [lap.finish_ms for lap in earlier.laps if lap.finish_ms]
        if finished:
            fastest = min(finished)
            if self.best_training_finish_ms is None or fastest < self.best_training_finish_ms:
                self.best_training_finish_ms = fastest
        self.recent_finishes.extend(finished[-20:])
        self._events_offset = size

    def _saved_summary(self, size: int) -> dict[str, Any] | None:
        """The summary of the event log in the league's status file, if it is whole and
        still fits the log (``size`` bytes): its place must be the end of a line in it."""

        try:
            status = json.loads((self.root / STATUS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        summary = status.get(LOG_SUMMARY_KEY) if isinstance(status, dict) else None
        if not isinstance(summary, dict):
            return None
        numbers = ("offset", "laps", "finishes", "tests", "promotions")
        if not all(_whole_number(summary.get(name)) for name in numbers):
            return None
        best, recent = summary.get("best_finish_ms"), summary.get("recent")
        if best is not None and not _whole_number(best):
            return None
        if not isinstance(recent, list) or not all(_whole_number(value) for value in recent):
            return None
        offset = int(summary["offset"])
        if offset > size:
            return None  # the log was replaced or cut since
        if offset:
            try:
                with (self.root / EVENTS_FILE).open("rb") as handle:
                    handle.seek(offset - 1)
                    if handle.read(1) != b"\n":
                        return None
            except OSError:
                return None
        return summary

    def _keep_recent(self, view: _MemberView) -> None:
        """Forget all but a car's newest laps and tests: the league only merges new ones and
        measures the speed over the last 100, and over days the lists would fill memory."""

        laps, tests = view.monitor.laps, view.monitor.tests
        extra = len(laps) - MEMBER_KEEP_LAPS
        if extra > 0:
            del laps[:extra]
            view.laps_seen = max(0, view.laps_seen - extra)
        extra = len(tests) - MEMBER_KEEP_TESTS
        if extra > 0:
            del tests[:extra]
            view.tests_seen = max(0, view.tests_seen - extra)

    # ----------------------------------------------------------------------------------

    def start_session(self) -> None:
        now = self.clock()
        self._session_started = now
        self._last_faster_at = now
        self._last_lap_at = now
        self._summary_due = now + 60.0
        self.session_started_utc = _now_utc()
        self.session_laps = 0
        self.stop_reason = None
        self.note = "preparing"
        self._event("session_start", members=[member.name for member in self.spec.members])

    def end_session(self, outcome: str) -> None:
        self.note = outcome
        self._event("session_end", outcome=outcome)
        self.write_status(running=False, active=set())

    def poll(self, *, active: set[str]) -> None:
        """Merge whatever the members wrote since the last poll and refresh the status."""

        now = self.clock()
        new_laps: list[tuple[str, Any]] = []
        new_tests: list[tuple[str, Any]] = []
        for view in self.views:
            view.monitor.poll()
            laps, tests = view.monitor.laps, view.monitor.tests
            if len(laps) < view.laps_seen or len(tests) < view.tests_seen:
                view.laps_seen, view.tests_seen = 0, 0  # the member's log was replaced
            new_laps += [(view.member.name, lap) for lap in laps[view.laps_seen :]]
            new_tests += [(view.member.name, test) for test in tests[view.tests_seen :]]
            view.laps_seen, view.tests_seen = len(laps), len(tests)
            self._keep_recent(view)
        if new_laps:
            if self.note == "preparing":
                self.note = "training"
            # Laps overlap in time, so each merged lap is charged the wall-clock time since
            # the previous one: summed, steps over durations is the league's combined speed.
            since = now - (self._last_lap_at if self._last_lap_at is not None else now)
            self._last_lap_at = now
            share = max(since, 1e-6) / len(new_laps)
            for name, lap in new_laps:
                self.total_laps += 1
                self.session_laps += 1
                if lap.finish_ms:
                    self.total_finishes += 1
                    self.recent_finishes.append(lap.finish_ms)
                    if (
                        self.best_training_finish_ms is None
                        or lap.finish_ms < self.best_training_finish_ms
                    ):
                        self.best_training_finish_ms = lap.finish_ms
                self._event(
                    "training_episode",
                    episode=self.total_laps,
                    member=name,
                    reason=lap.reason,
                    finish_time_ms=lap.finish_ms,
                    progress_fraction=lap.progress,
                    steps=lap.steps,
                    duration_s=share,
                    metrics={"q_mean": lap.q_mean, "critic_loss": lap.critic_loss},
                )
        # Members publish before they log the test, so the board is never behind a test.
        self._read_board(announce=True)
        for name, test in new_tests:
            self._merge_test(name, test)
        self._keep_best_lap()
        self._keep_furthest_run()
        if now >= self._summary_due and self.note == "training":
            self._summary_due = now + 60.0
            speed = self.combined_speed()
            # Only a league whose cars keep a record board has one to show.
            record = self.record_board.read() or {}
            from_start = record.get("time_ms")
            self.log(
                f"[league] {self.total_laps} laps, {self.total_tests} tests, best champion "
                + ("-" if self.best_time_ms is None else f"{self.best_time_ms / 1000:.3f}s")
                + (
                    f", fastest from the real start {from_start / 1000:.3f}s"
                    if isinstance(from_start, (int, float)) and not isinstance(from_start, bool)
                    else ""
                )
                + ("" if speed is None else f", {speed:.0f}x real time")
                + f", {len(active)} of {len(self.views)} cars running"
            )
        self.write_status(running=True, active=active)

    def _read_board(self, *, announce: bool) -> None:
        """Follow the league's champion on the board, which is what the members act on."""

        record = self.board.read()
        if record is None or not isinstance(record.get("time_ms"), (int, float)):
            return
        sequence = int(record.get("sequence", 0))
        if sequence == self._board_sequence:
            return
        before, protocol = self.best_time_ms, record.get("protocol")
        comparable = protocol == self._board_protocol and before is not None
        self._board_sequence, self._board_protocol = sequence, protocol
        self.best_time_ms, self.best_member = float(record["time_ms"]), str(record.get("member"))
        if before is None or not comparable or self.best_time_ms < before:
            self._last_faster_at = self.clock()  # a first or a faster champion: not stalled
        if not announce:
            return
        if comparable and before is not None and self.best_time_ms < before:
            self.promotions += 1
            self._awaiting = (self.best_member, before)
            self.log(
                f"[league] {self.best_member} found a faster champion: "
                f"{self.best_time_ms / 1000:.3f}s (was {before / 1000:.3f}s)"
            )
        else:
            self._awaiting = None
            self.log(
                f"[league] champion timed at {self.best_time_ms / 1000:.3f}s by {self.best_member}"
            )

    def _merge_test(self, name: str, test: Any) -> None:
        self.total_tests += 1
        improved = (
            self._awaiting is not None and self._awaiting[0] == name and test.decision == "promote"
        )
        before = self.best_time_ms
        if improved:
            assert self._awaiting is not None
            before = self._awaiting[1]
            self._awaiting = None
        evidence = {
            "decision": "promote" if improved else "keep",
            "member": name,
            "member_decision": test.decision,
            "candidate_ms": list(test.candidate_ms),
            "champion_ms": list(test.champion_ms),
            "candidate_mean_ms": (
                self.best_time_ms
                if improved and self.best_time_ms is not None
                else test.candidate_mean_ms
            ),
            "champion_mean_ms": test.champion_mean_ms if before is None else before,
            "training_episode": self.total_laps,
            "at_utc": _now_utc(),
            "time_semantics": TIME_SEMANTICS,
        }
        self.last_evaluation = evidence
        if improved:
            self._logged_promotions += 1
        self._event("evaluation", **evidence)

    def _keep_best_lap(self) -> None:
        """Copy the fastest lap any member has driven into the league folder.

        Only a lap whose record, inputs and path are all there and were written together
        (``_one_lap_marks``), and none of which changed while they were copied: a lap the
        car is still writing is tried again at the next poll, so the league never pairs one
        lap's time with another lap's path. The league's files are put in place whole, the
        record last, as the car writes its own."""

        try:
            own = json.loads((self.root / BEST_LAP_RECORD_FILE).read_text(encoding="utf-8"))
            best = own.get("finish_ms") if isinstance(own, dict) else None
        except (OSError, ValueError):
            best = None
        for view in self.views:
            member_root = self.runs_root / view.member.name
            record_file = member_root / BEST_LAP_RECORD_FILE
            sources = (member_root / BEST_LAP_INPUTS_FILE, member_root / BEST_LAP_PATH_FILE)
            before = _one_lap_marks(record_file, *sources)
            if before is None:
                continue
            try:
                record = json.loads(record_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            time_ms = record.get("finish_ms") if isinstance(record, dict) else None
            if not isinstance(time_ms, int) or (isinstance(best, int) and time_ms >= best):
                continue
            copies: list[tuple[Path, Path]] = []
            try:
                for source in sources:
                    temporary = self.root / f".{source.name}.{os.getpid()}.tmp"
                    copies.append((temporary, self.root / source.name))
                    shutil.copyfile(source, temporary)
                if _one_lap_marks(record_file, *sources) != before:
                    continue  # the car wrote a lap meanwhile
                for temporary, target in copies:
                    replace_file(temporary, target)
                atomic_json(
                    self.root / BEST_LAP_RECORD_FILE, {**record, "member": view.member.name}
                )
            except OSError:
                continue
            finally:
                for temporary, _target in copies:
                    with contextlib.suppress(OSError):
                        temporary.unlink(missing_ok=True)
            best = time_ms

    def _keep_furthest_run(self) -> None:
        """Copy the furthest run any member has kept (a race that did not finish, before its
        car finished a lap: ``TickGymEnvironment._note_furthest``) into the league folder, as
        the fastest lap is copied (``_keep_best_lap``): only one whose three files were
        written together and did not change while copied, put in place whole, the record
        last. Further is the cars' own rule (``further_than``)."""

        try:
            own: Any = json.loads((self.root / FURTHEST_RUN_RECORD_FILE).read_text("utf-8"))
        except (OSError, ValueError):
            own = None
        for view in self.views:
            member_root = self.runs_root / view.member.name
            record_file = member_root / FURTHEST_RUN_RECORD_FILE
            sources = (member_root / FURTHEST_RUN_INPUTS_FILE, member_root / FURTHEST_RUN_PATH_FILE)
            before = _one_lap_marks(record_file, *sources)
            if before is None:
                continue
            try:
                record = json.loads(record_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not further_than(record, own):
                continue
            copies: list[tuple[Path, Path]] = []
            try:
                for source in sources:
                    temporary = self.root / f".{source.name}.{os.getpid()}.tmp"
                    copies.append((temporary, self.root / source.name))
                    shutil.copyfile(source, temporary)
                if _one_lap_marks(record_file, *sources) != before:
                    continue  # the car wrote a run meanwhile
                for temporary, target in copies:
                    replace_file(temporary, target)
                kept = {**record, "member": view.member.name}
                atomic_json(self.root / FURTHEST_RUN_RECORD_FILE, kept)
                own = kept
            except OSError:
                continue
            finally:
                for temporary, _target in copies:
                    with contextlib.suppress(OSError):
                        temporary.unlink(missing_ok=True)

    # ----------------------------------------------------------------------------------
    # Limits and reporting
    # ----------------------------------------------------------------------------------

    def limit_reached(self, limits_file: Path) -> str | None:
        """The reason this session should stop by itself, re-reading the limits live."""

        try:
            mtime: int | None = limits_file.stat().st_mtime_ns
        except OSError:
            mtime = None
        if mtime != self._limits_mtime:
            self._limits_mtime = mtime
            limits = SessionLimits.load(limits_file)
            if limits != self.limits:
                self.limits = limits
                self.log(f"Session limits: {limits.describe()}")
        limits = self.limits
        if limits.max_training_laps is not None and self.session_laps >= limits.max_training_laps:
            return f"lap limit reached after {self.session_laps} training laps"
        if limits.max_minutes is not None and self._session_started is not None:
            minutes = (self.clock() - self._session_started) / 60
            if minutes >= limits.max_minutes:
                return f"time limit reached after {minutes:.0f} min"
        if (
            limits.stop_below_ms is not None
            and self.best_time_ms is not None
            and self.best_time_ms <= limits.stop_below_ms
        ):
            return (
                f"champion reached {self.best_time_ms / 1000:.3f}s (target "
                f"{limits.stop_below_ms / 1000:.3f}s)"
            )
        # The sooner of the fine-tuning and the block step (SessionLimits.stall_minutes).
        stall, minutes = limits.stall_minutes(), self.stalled_minutes()
        if stall is not None and minutes is not None and minutes >= stall:
            return f"{STALL_REASON} for {minutes:.0f} min"
        return None

    def session_seconds(self) -> float | None:
        """How long this session has trained, as its time limit counts it (time the PC
        slept left out); ``None`` before it started."""

        if self._session_started is None:
            return None
        return max(0.0, self.clock() - self._session_started)

    def skip_time(self, seconds: float) -> None:
        """Leave ``seconds`` out of this session's timers: time in which the league did not
        run, because the PC was asleep. The clock the timers use keeps counting during
        sleep on Windows, so after a night asleep the time limit and the stall rule would
        otherwise fire the moment the PC wakes, and the first laps after it would each be
        charged hours of driving."""

        if seconds <= 0:
            return
        if self._session_started is not None:
            self._session_started += seconds
        if self._last_faster_at is not None:
            self._last_faster_at += seconds
        if self._last_lap_at is not None:
            self._last_lap_at += seconds
        self._summary_due += seconds

    def stalled_minutes(self) -> float | None:
        """How long this session's league has gone without a faster champion; ``None``
        while it has no champion at all."""

        if self.best_time_ms is None or self._last_faster_at is None:
            return None
        return (self.clock() - self._last_faster_at) / 60

    def combined_speed(self, window: int = 100) -> float | None:
        """Race time driven per second of real time by all running members together."""

        speeds = [view.monitor.training_speed(window) for view in self.views]
        known = [speed for speed in speeds if speed is not None]
        return sum(known) if known else None

    def member_rows(self, active: set[str]) -> list[dict[str, Any]]:
        rows = []
        for view in self.views:
            status = view.monitor.status or {}
            counters: dict[str, Any] = _mapping(status.get("counters"))
            champion: dict[str, Any] = _mapping(status.get("champion"))
            # The car's own count: the league keeps only its newest laps in memory.
            laps = counters.get("training_episodes")
            rows.append(
                {
                    "name": view.member.name,
                    "config": Path(view.member.config).name,
                    "alpha_multiplier": view.member.alpha_multiplier,
                    "running": view.member.name in active,
                    "laps": int(laps) if _whole_number(laps) else len(view.monitor.laps),
                    "speed": view.monitor.training_speed(),
                    "champion_ms": status.get("champion_mean_ms"),
                    "champion_origin": champion.get("origin"),
                    "promotions": counters.get("promotions", 0),
                    "adoptions": counters.get("adoptions", 0),
                    "rollbacks": counters.get("rollbacks", 0),
                    "best_lap_ms": counters.get("best_training_finish_ms"),
                    "online_updates": counters.get("online_updates", 0),
                    "replay_rows": status.get("replay_rows", 0),
                    "episodes_since_eval": counters.get("episodes_since_eval", 0),
                }
            )
        return rows

    def status(self, *, running: bool, active: set[str]) -> dict[str, Any]:
        rows = self.member_rows(active)
        recent = list(self.recent_finishes)
        updates = sum(int(row["online_updates"] or 0) for row in rows)
        replay_rows = sum(int(row["replay_rows"] or 0) for row in rows)
        if self.spec.shared_learner is not None:
            # The cars learn nothing and each shows the one learner's count, so adding
            # them up would say ten times too much; the learner's own numbers are right.
            learner = read_learner_status(self.root) or {}
            updates = int(learner.get("updates") or 0)
            replay_rows = int(learner.get("replay_rows") or 0)
        elapsed = None if self._session_started is None else self.clock() - self._session_started
        summary: dict[str, Any] = {}
        if self._events_offset is not None:
            # The totals as far as the event log goes up to this place in it: a later start
            # reads only the lines after it (``_load_totals``).
            summary[LOG_SUMMARY_KEY] = {
                "offset": self._events_offset,
                "laps": self.total_laps,
                "finishes": self.total_finishes,
                "tests": self.total_tests,
                "promotions": self._logged_promotions,
                "best_finish_ms": self.best_training_finish_ms,
                "recent": list(self.recent_finishes),
            }
        return {
            "schema_version": 1,
            "kind": "tmrl_forever_status_v1",
            "updated_at_utc": _now_utc(),
            "running": running,
            "note": self.note,
            "counters": {
                "training_episodes": self.total_laps,
                "training_finishes": self.total_finishes,
                "environment_steps": 0,
                "training_steps": 0,
                "online_updates": updates,
                # The soonest next test of any member.
                "episodes_since_eval": max(
                    (int(row["episodes_since_eval"] or 0) for row in rows), default=0
                ),
                "eval_blocks": self.total_tests,
                "promotions": self.promotions,
                "rollbacks": sum(int(row["rollbacks"] or 0) for row in rows),
                "adoptions": sum(int(row["adoptions"] or 0) for row in rows),
                "stale_blocks": 0,
                "best_training_finish_ms": self.best_training_finish_ms,
                "sessions": 0,
            },
            "training_finish_rate": (
                self.total_finishes / self.total_laps if self.total_laps else None
            ),
            "recent_training_finish_ms": recent,
            "recent_training_mean_ms": sum(recent) / len(recent) if recent else None,
            "replay_rows": replay_rows,
            "champion": {
                "origin": "league",
                "member": self.best_member,
                "time_ms": self.best_time_ms,
                "promoted_at_training_episode": self.total_laps,
            },
            "champion_mean_ms": self.best_time_ms,
            "last_evaluation": self.last_evaluation,
            "eval_every_episodes": self.eval_every_episodes,
            "session": {
                "started_at_utc": self.session_started_utc,
                "training_laps": self.session_laps,
                "elapsed_s": elapsed,
                "limits": self.limits.to_json(),
                "stop_reason": self.stop_reason,
            },
            "league": {
                "members": rows,
                "running_members": len(active),
                "combined_speed": self.combined_speed(),
                "decision_period_s": DECISION_PERIOD_S,
            },
            "time_semantics": TIME_SEMANTICS,
            # What a test lap that does not finish scores, as the cars say: the panel's
            # records read lap times against it (a 7-minute lap is a lap, not a non-finish).
            **self._nonfinish_score(),
            **summary,
        }

    def _nonfinish_score(self) -> dict[str, int]:
        scores = [
            int(value)
            for view in self.views
            if isinstance(value := _mapping(view.monitor.status).get("nonfinish_score_ms"), int)
            and not isinstance(value, bool)
        ]
        return {"nonfinish_score_ms": max(scores)} if scores else {}

    def write_status(self, *, running: bool, active: set[str]) -> None:
        # The status is rewritten every few seconds, so one that cannot be written because
        # a reader holds the file is skipped; it must never end the league.
        with contextlib.suppress(PermissionError):
            atomic_json(
                self.root / STATUS_FILE,
                self.status(running=running, active=active),
                timeout_s=STATUS_BUSY_TIMEOUT_S if running else BUSY_TIMEOUT_S,
            )

    def _event(self, kind: str, **values: Any) -> None:
        record = {"at_utc": _now_utc(), "event": kind, **values}
        path = self.root / EVENTS_FILE
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        except OSError:
            # The totals may now count a line the log does not have.
            self._events_offset = None
            raise
        if self._events_offset is None:
            return
        try:
            # Only this controller writes the league's log, so its end is this line's end.
            self._events_offset = path.stat().st_size
        except OSError:
            self._events_offset = None  # unknown: no summary, and the next start reads it all


# --------------------------------------------------------------------------------------
# Rules for the member processes
# --------------------------------------------------------------------------------------

HEARTBEAT_FILE = "heartbeat"
_SHARED_SECTIONS = ("action", "observation", "progress", "episode", "reward")
_SHARED_ALGORITHM_FIELDS = (
    "name",
    "hidden_sizes",
    "gamma",
    "n_step",
    "critic_type",
    "num_quantiles",
    "num_critics",
    "pedal_modes",
    "hybrid_mode_distribution",
    "actor_log_probability_semantics",
)


def check_compatible(configs: dict[str, Any]) -> None:
    """Refuse a league whose members could not compare lap times or swap champions.

    ``configs`` maps a label to a loaded project config. Members may differ in how they
    learn (batch size, update cadence, learning rates, tether), but a champion's lap time
    and its critic only mean the same thing under equal driving, reward and network rules.
    """

    labels = list(configs)
    if not labels:
        raise LeagueError("a league needs at least one config")
    first = configs[labels[0]]
    for label in labels[1:]:
        other = configs[label]
        for section in _SHARED_SECTIONS:
            if getattr(other, section) != getattr(first, section):
                raise LeagueError(
                    f"{label} and {labels[0]} differ in [{section}], so their lap times "
                    "are not comparable"
                )
        for name in _SHARED_ALGORITHM_FIELDS:
            if getattr(other.algorithm, name) != getattr(first.algorithm, name):
                raise LeagueError(
                    f"{label} and {labels[0]} differ in algorithm.{name}, so they cannot "
                    "share a champion"
                )
        if other.replay.action_semantics != first.replay.action_semantics:
            raise LeagueError(f"{label} and {labels[0]} store replay actions differently")


class ControllerWatch:
    """A member's stop check that also stops it when the league's controller has gone.

    The controller touches the heartbeat file while it runs. A member started by it would
    otherwise keep a core busy forever if the controller were killed.

    When the PC wakes from sleep, the heartbeat is as old as the sleep was long until the
    controller's next pass touches it, and a car that looked first would stop for good. So
    a car that has not looked for longer than a heartbeat may be old (its own clock jumped,
    or it was held up that long) judges the heartbeat from that moment on instead, once per
    wake: a controller that is really gone is still noticed ``stale_s`` later.
    """

    def __init__(
        self,
        stop: Callable[[], bool],
        request: Callable[[str], None],
        heartbeat: Path,
        *,
        stale_s: float = 60.0,
        every: int = 500,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.stop = stop
        self.request = request
        self.heartbeat = heartbeat
        self.stale_s = stale_s
        self.every = every
        self.clock = clock
        self._calls = 0
        self._last_look: float | None = None
        self._woke_at: float | None = None

    def __call__(self) -> bool:
        if self.stop():
            return True
        self._calls += 1
        if self._calls % self.every:
            return False
        now = self.clock()
        try:
            stamp: float | None = self.heartbeat.stat().st_mtime
        except OSError:
            stamp = None
        jumped = self._last_look is not None and now - self._last_look > self.stale_s
        self._last_look = now
        # One grace per wake: a new one only once the controller has touched the heartbeat
        # since the last began, so a car that only ever looks rarely still notices a
        # controller that is gone.
        if jumped and (
            self._woke_at is None or (stamp is not None and stamp > self._woke_at)
        ):
            self._woke_at = now
        newest = max(
            (value for value in (stamp, self._woke_at) if value is not None),
            default=None,
        )
        age = float("inf") if newest is None else now - newest
        if age <= self.stale_s:
            return False
        self.request("the league controller is no longer running")
        return True


def load_champion_payload(path: Path) -> Any:
    """What one champion file holds, read so that the file cannot run code (safe_load.py).
    A champion file only holds weights, numbers and text, which the safe loader takes."""

    return load_state(path)


class LearnerWatch:
    """Notice a league's shared learner that has stopped working but not exited.

    The league otherwise notices its learner only when the learner's process ends. A hung
    learner leaves the cars driving its last driver for ever, and the stall rule ends that
    only sometimes. The learner rewrites ``learner-status.json`` every 5 seconds while it
    learns, so a file that has not changed for ``frozen_s`` after the learner's first write
    of this session means a frozen learner. Before that first write the learner may still be
    loading gigabytes of replay, and a file left from an earlier session says nothing.

    Only a change of the file counts, never its time stamp against this side's clock: the
    learner may write it from WSL, whose clock need not agree.

    Time in which the PC slept is not the learner's silence. The controller says so with
    ``skip_time`` when it notices a sleep at the top of its loop, but a sleep in the middle
    of a pass (while it reads the cars' logs) is only noticed there on the next pass, after
    this watch was asked in the same pass. So the watch also notices its own gaps, as the
    cars' ``ControllerWatch`` does: a call that comes more than ``jump_s`` after the one
    before leaves that gap out. Time already left out one way is not left out again the
    other way, so a learner that really froze is still noticed ``frozen_s`` after the wake.
    """

    def __init__(
        self,
        status_file: Path,
        *,
        frozen_s: float = FROZEN_LEARNER_S,
        jump_s: float = CLOCK_JUMP_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.status_file = status_file
        self.frozen_s = frozen_s
        self.jump_s = jump_s
        self.clock = clock
        self._seen = self._stamp()
        self._written = False
        self._changed_at = clock()
        # The moment up to which time has been looked at or left out; None before the first
        # look (a sleep before it does not matter: nothing is judged before the first write).
        self._counted_to: float | None = None

    def _stamp(self) -> tuple[int, int] | None:
        try:
            info = self.status_file.stat()
        except OSError:
            return None
        return info.st_mtime_ns, info.st_size

    def skip_time(self, seconds: float) -> None:
        """Leave out time in which the PC was asleep (see ``LeagueAggregator.skip_time``):
        the ``seconds`` up to now, less any of them this watch has already left out itself."""

        if seconds <= 0:
            return
        now = self.clock()
        start = now - seconds
        if self._counted_to is not None:
            start = max(start, self._counted_to)
        if now > start:
            self._changed_at += now - start
        self._counted_to = now if self._counted_to is None else max(self._counted_to, now)

    def quiet_minutes(self) -> float | None:
        """How long the learner has been silent, once that is long enough to call it frozen;
        ``None`` while it is not (or has not written yet)."""

        now = self.clock()
        if self._counted_to is not None and now - self._counted_to > self.jump_s:
            # The PC slept since the last look (or this process was held up as long).
            self._changed_at += now - self._counted_to
        self._counted_to = now
        stamp = self._stamp()
        if stamp != self._seen:
            self._seen, self._changed_at = stamp, now
            self._written = self._written or stamp is not None
            return None
        quiet = now - self._changed_at
        if not self._written or quiet < self.frozen_s:
            return None
        return quiet / 60


class JumpWatch:
    """Notice time jumping between two passes of a loop, as it does when the PC sleeps.

    Called once a pass, it returns the time since the pass before when that is more than
    ``jump_s`` (and 0 otherwise), measured on the clock the league's timers use. Where that
    clock does not count sleep (Linux), a sleep shows no jump and needs none taken out.
    """

    def __init__(
        self, *, jump_s: float = CLOCK_JUMP_S, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.jump_s = jump_s
        self.clock = clock
        self._last: float | None = None

    def __call__(self) -> float:
        now = self.clock()
        last, self._last = self._last, now
        if last is None:
            return 0.0
        gap = now - last
        return gap if gap > self.jump_s else 0.0


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8"):
        os.utime(path, None)
