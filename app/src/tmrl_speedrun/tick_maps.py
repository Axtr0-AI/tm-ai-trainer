"""Opening a map in TICK, wherever TICK runs.

TICK is normally told where the map's file is and reads it itself. That needs TICK to see
the file under the same name as this program does. On Linux TICK may run inside a Windows
layer (Wine or Proton), where the same file has another name, and TICK then refuses a path
written the Linux way. tickgym has a second way for exactly that, a map "that is not a file
on this machine": the file's contents are sent instead. Off Windows that way is tried when
the first is refused. On Windows nothing changes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

WINDOWS = os.name == "nt"


def open_gym_map(client: Any, map_path: Path | str) -> Any:
    """A tickgym session on ``map_path``; raises tickgym's own error when TICK refuses."""

    import tickgym

    try:
        return client.open_map(map_path)
    except tickgym.TickError as refused:
        if (
            WINDOWS
            or getattr(refused, "code", None) == "unreachable"
            or not hasattr(client, "open_map_bytes")
        ):
            raise
    return client.open_map_bytes(Path(map_path).read_bytes())
