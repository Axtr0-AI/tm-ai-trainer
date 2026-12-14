"""TICK, the simulator the headless cars drive in: does it answer, and how to start it.

On 2026-12-04 a league stopped twice because TICK went away (once Windows Defender had put
its program aside, once it closed with the program that had started it). Every car ended
with a connection error and the league ended with them. The league now waits for TICK to
answer again and restarts its cars (``tools/train_forever.py``), and the panel shows
whether TICK answers and can start it.

Only the system is asked here: nothing is sent to TICK but an empty request to see that it
answers, and TICK's own files (its session and keys) are never read.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import urllib.error
import urllib.request
from http.client import HTTPException
from pathlib import Path

# The simulator service tickgym talks to.
TICK_ADDRESS = "http://127.0.0.1:46323"
TICK_TIMEOUT_S = 1.5
# 127.0.0.1 is asked directly, never through a proxy the PC may have set.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# What a car's console says when TICK stopped answering in the middle of a race or at its
# start (tickgym's errors and the Windows socket errors under them).
_OUTAGE = re.compile(
    r"TransportError|TickError: unreachable|forcibly closed by the remote host|"
    r"actively refused|ConnectionRefusedError|ConnectionResetError|WinError 1006[14]|"
    r"Connection refused|Connection reset",
)


def tick_answers(address: str = TICK_ADDRESS, timeout: float = TICK_TIMEOUT_S) -> bool:
    """Whether TICK's simulator service answers on this PC. Any HTTP answer counts, also
    "401 not allowed": it shows that TICK is there."""

    try:
        _DIRECT.open(address, timeout=timeout).close()
    except urllib.error.HTTPError as answer:
        answer.close()
        return True
    except (OSError, ValueError, HTTPException):
        return False
    return True


def outage_in(text: str) -> bool:
    """Whether a car's last console lines say it stopped because TICK stopped answering."""

    return _OUTAGE.search(text) is not None


def console_tail(path: Path, size: int = 4_000) -> str:
    """The end of a console log, or "" when it cannot be read."""

    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - size))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def tick_program_candidates() -> list[Path]:
    """Where TICK's own starter usually is, most likely first: the desktop shortcut its
    installer makes, then the starter in its folder under the user's local app data."""

    found: list[Path] = []
    profile = os.environ.get("USERPROFILE")
    if profile:
        for desktop in (Path(profile) / "Desktop", Path(profile) / "OneDrive" / "Desktop"):
            found.append(desktop / "TICK TAS Tool.lnk")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        found.append(Path(local) / "TICK" / "TICK.exe")
    return found


def find_tick_program() -> Path | None:
    """TICK's starter on this PC, or ``None`` when none of the usual places has it."""

    for path in tick_program_candidates():
        with contextlib.suppress(OSError):
            if path.is_file():
                return path
    return None


def start_tick(program: Path | None = None) -> Path:
    """Open TICK the way its own shortcut does, on its own: it keeps running when the
    program that opened it ends. Returns what was opened; raises ``FileNotFoundError`` when
    TICK is not where it usually is. TICK may still ask for "Start Services" in its own
    window."""

    chosen = program or find_tick_program()
    if chosen is None:
        raise FileNotFoundError("TICK's starter was not found (TICK TAS Tool on the desktop)")
    if os.name == "nt":
        os.startfile(str(chosen))  # type: ignore[attr-defined]  # as a double-click does
    else:
        subprocess.Popen(
            [str(chosen)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    return chosen
