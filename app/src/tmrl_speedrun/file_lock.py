"""One exclusive lock on an open file, the same on Windows and on Linux.

The trainer keeps two sessions from driving the same run, and two cars from writing the
league's board at once, with a lock the operating system holds on an open file. A lock ends
by itself when its process ends, so a crashed trainer never leaves a run locked.
"""

from __future__ import annotations

import os
from typing import Any


def try_lock(handle: Any) -> bool:
    """Take the lock without waiting; ``False`` when another process holds it."""

    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def unlock(handle: Any) -> None:
    """Give the lock back (closing the file does it too)."""

    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
