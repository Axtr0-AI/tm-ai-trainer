"""Which map the game is on, and where that map's file is.

The TMRL Openplanet plugins write a line to Openplanet's log whenever the game enters or
leaves a map, with the map's full UID. Reading that log tells the control panel where the
player is without holding the telemetry connection, which only one program can have. The
plugins load in Openplanet's Developer signature mode only; without them nothing is logged
and the map is simply unknown.

A map's UID is also in the header of its ``.Map.Gbx`` file, which is how a UID is turned
into a file.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from tmrl_speedrun.game_folders import game_folders

# Where these are on Windows. The functions below ask game_folders, which also finds them
# inside the Wine (Proton, Lutris, Bottles) folder the game runs in on Linux.
OPENPLANET_LOG = Path.home() / "OpenplanetNext" / "Openplanet.log"
MAPS_ROOT = Path.home() / "Documents" / "Trackmania" / "Maps"
# Where the game keeps the maps it downloads.
CACHE_ROOT = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Trackmania" / "Cache"
_MAP_LINES = (
    re.compile(rb"\[TMRLSpeedrunBridge\]\s+Map session changed: uid='([^']*)'"),
    re.compile(
        rb"\[TMRLMapGeometryExtractor\]\s+Observed RootMap UID change: '[^']*' -> '([^']*)'"
    ),
)
_IDENT = re.compile(rb'<ident\s+uid="([^"]+)"\s+name="([^"]*)"')
_HEADER_BYTES = 65_536
_FORMAT_CODE = re.compile(r"\$(?:[0-9a-fA-F]{3}|[lhp]\[[^\]]*\]|.)")


def uid_in_log_line(line: bytes) -> str | None:
    """The map UID a log line reports: ``""`` for leaving a map, ``None`` for any other line."""

    for pattern in _MAP_LINES:
        match = pattern.search(line)
        if match is not None:
            return match.group(1).decode("ascii", errors="replace")
    return None


class GameMapWatcher:
    """Follows Openplanet's log and remembers the last map the game reported.

    ``poll`` returns the UID: ``""`` when the game is on no map, ``None`` when no TMRL plugin
    has reported anything since the log began (the plugins are not loaded, or the game has
    not run).
    """

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path  # None: Openplanet's log wherever game_folders finds it
        self._offset = 0
        self._partial = b""
        self.uid: str | None = None

    def poll(self) -> str | None:
        log_path = self.log_path or game_folders().openplanet_log
        try:
            if log_path is None:
                raise FileNotFoundError("no Openplanet log on this PC")
            size = log_path.stat().st_size
        except OSError:
            self._offset, self._partial, self.uid = 0, b"", None
            return None
        if size < self._offset:
            # A new game session started the log again; what was known is over.
            self._offset, self._partial, self.uid = 0, b"", None
        if size == self._offset:
            return self.uid
        try:
            with log_path.open("rb") as handle:
                handle.seek(self._offset)
                data = handle.read(size - self._offset)
        except OSError:
            return self.uid
        self._offset += len(data)
        lines = (self._partial + data).split(b"\n")
        self._partial = lines.pop()  # a line still being written is finished next time
        for line in lines:
            uid = uid_in_log_line(line)
            if uid is not None:
                self.uid = uid
        return self.uid


def clean_map_name(name: str) -> str:
    """A map name without Trackmania's ``$`` colour and style codes."""

    return _FORMAT_CODE.sub("", name).strip() or name.strip()


def map_identity(path: Path) -> tuple[str, str] | None:
    """(UID, name) from a ``.Map.Gbx`` header; ``None`` when the file is not a readable map."""

    try:
        with path.open("rb") as handle:
            head = handle.read(_HEADER_BYTES)
    except OSError:
        return None
    match = _IDENT.search(head)
    if match is None:
        return None
    uid = match.group(1).decode("ascii", errors="replace")
    name = match.group(2).decode("utf-8", errors="replace")
    return uid, clean_map_name(name)


def find_map_file(uid: str, maps_root: Path | None = None) -> Path | None:
    """The map file with this UID under the game's Maps folder (by default the one
    game_folders finds), newest first if copied."""

    maps_root = game_folders().maps if maps_root is None else maps_root
    if not uid or maps_root is None or not maps_root.is_dir():
        return None
    found = [
        path
        for path in maps_root.rglob("*.Map.Gbx")
        if (identity := map_identity(path)) is not None and identity[0] == uid
    ]
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


def find_cached_map(uid: str, cache_root: Path | None = None) -> Path | None:
    """The file of a map the game downloaded (a campaign, Weekly Shorts or club map).

    The game keeps the maps it downloads in its own cache under hashed names. A map found
    here exists online, where it has leaderboards.
    """

    cache_root = game_folders().cache if cache_root is None else cache_root
    if cache_root is None:
        return None
    return find_map_file(uid, cache_root)


def keep_cached_map(cached: Path, uid: str, keep_root: Path) -> Path:
    """Copy a map out of the game's cache, which the game may empty, and return the copy."""

    kept = keep_root / f"{uid}.Map.Gbx"
    if not kept.is_file() or kept.stat().st_size != cached.stat().st_size:
        keep_root.mkdir(parents=True, exist_ok=True)
        temporary = kept.with_name(kept.name + ".tmp")
        shutil.copyfile(cached, temporary)
        os.replace(temporary, kept)
    return kept
