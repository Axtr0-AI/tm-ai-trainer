"""File writes for forever runs that survive another program having the file open.

On Windows a file cannot be replaced while any process has it open without delete sharing,
which is how Python, most editors and virus scanners open files. A forever run has many
such readers (the control panel, the ``status`` command, the other cars of a league), so a
replace that lands inside one of their short reads fails with ``PermissionError``. The hold
lasts milliseconds, so waiting briefly and trying again is the whole fix.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

BUSY_TIMEOUT_S = 10.0
# A status file is rewritten every few seconds, so its writes give up sooner.
STATUS_BUSY_TIMEOUT_S = 2.0
_FIRST_WAIT_S = 0.01
_LONGEST_WAIT_S = 0.25

T = TypeVar("T")


def retry_while_busy(
    action: Callable[[], T],
    *,
    timeout_s: float = BUSY_TIMEOUT_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    """Run ``action``, trying again while it fails because another program holds the file.

    The last failure is raised once ``timeout_s`` has passed.
    """

    deadline = clock() + timeout_s
    wait = _FIRST_WAIT_S
    while True:
        try:
            return action()
        except PermissionError:
            if clock() >= deadline:
                raise
        sleep(wait)
        wait = min(wait * 2, _LONGEST_WAIT_S)


def replace_file(
    source: str | Path, target: str | Path, *, timeout_s: float = BUSY_TIMEOUT_S
) -> None:
    """``os.replace`` that waits for a reader of ``target`` to let go."""

    retry_while_busy(lambda: os.replace(source, target), timeout_s=timeout_s)


def atomic_json(path: str | Path, value: Any, *, timeout_s: float = BUSY_TIMEOUT_S) -> None:
    """Write ``value`` as JSON so a reader sees the old file or the new one, never a part."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temporary, target, timeout_s=timeout_s)
    finally:
        temporary.unlink(missing_ok=True)
