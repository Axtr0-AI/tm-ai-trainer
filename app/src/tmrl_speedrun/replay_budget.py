"""How many rows a league's shared learner may keep in its replay on this PC.

A replay row holds two observations and a little more (``replay_row_bytes``): about 1.1 kB
for the usual inputs, about 1.5 kB with a no-lap map's lidar. The default replay of 3,000,000
rows is then 3.5 to 4.6 GB, which a PC with 16 GB and eight cars does not have to spare: on
one such PC (Linux, 2026-11) the system ended the learner (exit code -9) as its replay
filled, and again as it read the saved replay back at the next start.

So the replay is sized from the memory where the learner runs (``replay_rows_for``): what is
left after the system, TICK, the panel, the learner itself and the cars (about 0.4 GB each,
as ``tools/pc_setup.py`` counts them), of which a safe share holds rows. A learner in WSL
counts WSL's own memory, in which only it runs; the cars run beside it on Windows. With the
replay on the graphics card, the card's free memory limits it too. Never more than the
3,000,000 rows of before, and never fewer than 200,000 (the warm start, ``WARM_START_ROWS``):
a PC with plenty of memory keeps what it had.
"""

from __future__ import annotations

import contextlib
import os
import platform
import re
from pathlib import Path

import numpy as np

from tmrl_speedrun.reward import REWARD_COMPONENTS

GB = 1024**3
# What else needs the memory where the learner runs, in GB: the system and desktop, TICK's
# simulator, the control panel, the learner itself (PyTorch, its networks and batches) and
# each car. In WSL only the learner and WSL's own Linux run.
SYSTEM_GB = 2.5
TICK_GB = 1.5
PANEL_GB = 0.5
LEARNER_GB = 2.0
CAR_GB = 0.4
WSL_OWN_GB = 1.0
# Of what is left, the replay may take this share (``SAFE_SHARE``) when the size is the
# trainer's own choice. A size set by the person is kept unless it passes ``HARD_SHARE``: the
# learner would then be ended by the system again, at every start.
SAFE_SHARE = 0.5
HARD_SHARE = 0.85
# On the graphics card: its free memory, less what the networks and batches take, of which
# this share holds rows.
CARD_LEARNER_GB = 1.5
CARD_SHARE = 0.8
MOST_ROWS = 3_000_000  # the replay of before: a PC with plenty of memory keeps it
LEAST_ROWS = 200_000  # the warm start; a replay never shrinks below it
# The laps that reached the finish are kept apart too (shared_learner's
# DEFAULT_FINISHED_CAPACITY), in rows of the same size.
FINISHED_ROWS = 200_000
# How a learner the system ended ends: by SIGKILL (-9, or 128 + 9 through a shell, as from
# WSL), which on Linux is how the system frees memory it has run out of. The league says so
# in these words, and the panel looks for them.
KILLED_EXIT_CODES = (-9, 137)
OUT_OF_MEMORY_WORDS = "most likely because the PC ran out of memory"


def replay_row_bytes(
    observation_dim: int,
    storage_dtype: str = "float32",
    *,
    components: int = len(REWARD_COMPONENTS),
    action_dim: int = 3,
) -> int:
    """What one replay row takes in memory: its observation and the next one, its action,
    reward, the reward's parts (float32), and its two flags and n-step count (a byte each)."""

    item = np.dtype(storage_dtype).itemsize
    return 2 * int(observation_dim) * item + 4 * action_dim + 4 + 3 + 4 * components


def room_for_replay_bytes(
    total_bytes: float, *, cars: int, in_wsl: bool = False, share: float = SAFE_SHARE
) -> float:
    """The memory a replay may take, of ``total_bytes`` where the learner runs."""

    if in_wsl:
        reserve = WSL_OWN_GB + LEARNER_GB
    else:
        reserve = SYSTEM_GB + TICK_GB + PANEL_GB + LEARNER_GB + CAR_GB * max(0, cars)
    return max(0.0, float(total_bytes) - reserve * GB) * share


def replay_rows_for(
    total_bytes: float,
    row_bytes: int,
    *,
    cars: int,
    in_wsl: bool = False,
    card_free_bytes: float | None = None,
    share: float = SAFE_SHARE,
    finished_rows: int = FINISHED_ROWS,
    most: int | None = MOST_ROWS,
) -> int:
    """The replay rows that fit: the room where the learner runs (``room_for_replay_bytes``)
    and, with the replay on the graphics card, the card's free memory, less the finished
    laps kept apart. Between LEAST_ROWS and ``most`` (``None``: no top, for a size the
    person set)."""

    room = room_for_replay_bytes(total_bytes, cars=cars, in_wsl=in_wsl, share=share)
    if card_free_bytes is not None:
        room = min(room, max(0.0, card_free_bytes - CARD_LEARNER_GB * GB) * CARD_SHARE)
    rows = int(room // max(1, row_bytes)) - max(0, finished_rows)
    if most is not None:
        rows = min(most, rows)
    return max(LEAST_ROWS, rows)


def total_memory_bytes() -> int | None:
    """The memory of the system this runs on (in WSL: WSL's own); ``None`` if not known."""

    with contextlib.suppress(Exception):
        import psutil

        return int(psutil.virtual_memory().total)
    with contextlib.suppress(AttributeError, OSError, ValueError):
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    return None


def running_in_wsl() -> bool:
    """Whether this runs inside WSL (where the memory is WSL's own, not the PC's)."""

    return bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().lower()


_MEMORY = re.compile(r"^\s*memory\s*=\s*([0-9.]+)\s*([kmgt]?)b?\s*$", re.IGNORECASE)


def wsl_memory_bytes(host_bytes: int, wslconfig: Path | None = None) -> int:
    """The memory WSL has on a Windows PC with ``host_bytes``: what ``.wslconfig`` sets
    (``memory=12GB`` under ``[wsl2]``), else WSL's default of half the PC's."""

    path = wslconfig if wslconfig is not None else Path.home() / ".wslconfig"
    with contextlib.suppress(OSError, ValueError):
        section = ""
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                section = stripped[1:-1].strip().lower()
                continue
            found = _MEMORY.match(stripped)
            if section == "wsl2" and found is not None:
                scale = {"": GB, "k": 1024, "m": 1024**2, "g": GB, "t": 1024 * GB}
                return min(host_bytes, int(float(found.group(1)) * scale[found.group(2).lower()]))
    return host_bytes // 2


def describe_rows(rows: int, row_bytes: int) -> str:
    """A replay's size in words: rows and gigabytes."""

    return f"{rows:,} rows (about {rows * row_bytes / GB:.1f} GB)"
