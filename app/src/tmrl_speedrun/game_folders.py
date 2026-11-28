"""Where Trackmania 2020 and Openplanet keep their files on this PC.

On Windows they are the player's ``Documents/Trackmania`` (maps and replays; Documents is
where Windows says it is, which is often inside OneDrive on Windows 11),
``%PROGRAMDATA%/Trackmania/Cache`` (the maps the game downloaded) and
``%USERPROFILE%/OpenplanetNext`` (Openplanet, its plugins, their files and its log).

On Linux (Linux Mint and others) the game runs on Wine, usually through Steam's Proton, and
also through Lutris or Bottles. Each keeps a Windows-like folder tree of its own (a "prefix",
the folder that holds ``drive_c``), so the same folders are
``<prefix>/drive_c/users/<name>/Documents/Trackmania``,
``<prefix>/drive_c/ProgramData/Trackmania/Cache`` and
``<prefix>/drive_c/users/<name>/OpenplanetNext``. This module finds the prefix that holds
Trackmania: Steam's libraries (also the Flatpak Steam, and the other library folders Steam
lists), ``~/Games/*`` (Lutris), Bottles and ``~/.wine``. With several, the one whose
Trackmania folder changed last is taken. ``TM_AI_WINE_PREFIX`` names a prefix by hand.

Only the standard library is used, so the AI Trainer window (which runs before any package
is installed) can use this file too. Nothing here writes anything.
"""

from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PREFIX_VARIABLE = "TM_AI_WINE_PREFIX"
_LIBRARY_PATH = re.compile(r'"path"\s+"([^"]+)"')
_REMEMBER_S = 30.0  # how long a search on Linux is reused (the starter looks every few seconds)


@dataclass(frozen=True)
class GameFolders:
    """The game's folders on this PC; None where one is not known."""

    documents: Path | None  # Documents/Trackmania: Maps, Replays
    cache: Path | None  # the maps the game downloaded
    openplanet: Path | None  # OpenplanetNext (it may not exist: Openplanet not installed)
    prefix: Path | None = None  # Linux: the Wine prefix they are in

    @property
    def maps(self) -> Path | None:
        return None if self.documents is None else self.documents / "Maps"

    @property
    def replays(self) -> Path | None:
        return None if self.documents is None else self.documents / "Replays"

    @property
    def autosaves(self) -> Path | None:
        return None if self.documents is None else self.documents / "Replays" / "Autosaves"

    @property
    def openplanet_log(self) -> Path | None:
        return None if self.openplanet is None else self.openplanet / "Openplanet.log"


def steam_roots(home: Path) -> list[Path]:
    """Where Steam keeps itself on Linux: the usual places, and the Flatpak one."""

    roots = [
        home / ".steam" / "steam",
        home / ".steam" / "root",
        home / ".local" / "share" / "Steam",
        home / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam",
        home / ".var" / "app" / "com.valvesoftware.Steam" / "data" / "Steam",
    ]
    return [root for root in roots if root.is_dir()]


def steam_libraries(root: Path) -> list[Path]:
    """A Steam's library folders: its own and those it lists in libraryfolders.vdf (a game's
    Proton prefix is in the library the game is installed in)."""

    libraries = [root]
    for vdf in (root / "steamapps" / "libraryfolders.vdf", root / "config" / "libraryfolders.vdf"):
        try:
            text = vdf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        libraries += [Path(found) for found in _LIBRARY_PATH.findall(text)]
    return libraries


def wine_prefixes(home: Path | None = None, environ: dict[str, str] | None = None) -> list[Path]:
    """Folders that may be the Wine prefix Trackmania runs in (each holds ``drive_c``)."""

    home = Path.home() if home is None else home
    environ = dict(os.environ) if environ is None else environ
    candidates: list[Path] = []
    named = environ.get(PREFIX_VARIABLE, "").strip()
    if named:
        candidates.append(Path(named).expanduser())
    for root in steam_roots(home):
        for library in steam_libraries(root):
            try:
                candidates += [
                    data / "pfx" for data in (library / "steamapps" / "compatdata").iterdir()
                ]
            except OSError:
                continue
    for parent in (
        home / "Games",
        home / ".local" / "share" / "bottles" / "bottles",
        home / ".var" / "app" / "com.usebottles.bottles" / "data" / "bottles" / "bottles",
    ):
        try:
            candidates += [entry for entry in parent.iterdir() if entry.is_dir()]
        except OSError:
            continue
    candidates.append(home / ".wine")
    seen: set[str] = set()
    prefixes = []
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if (candidate / "drive_c").is_dir():
            prefixes.append(candidate)
    return prefixes


def _users(prefix: Path) -> list[Path]:
    try:
        return [user for user in (prefix / "drive_c" / "users").iterdir() if user.is_dir()]
    except OSError:
        return []


def _changed(path: Path) -> float:
    newest = 0.0
    for place in (path, path / "Replays" / "Autosaves", path / "Maps"):
        try:
            newest = max(newest, place.stat().st_mtime)
        except OSError:
            continue
    return newest


def find_in_prefixes(prefixes: list[Path]) -> GameFolders | None:
    """The Trackmania folders in the prefix that has them (the most recently used one when
    several have)."""

    found: list[tuple[float, Path, Path]] = []  # (changed, prefix, user)
    for prefix in prefixes:
        for user in _users(prefix):
            documents = user / "Documents" / "Trackmania"
            if documents.is_dir():
                found.append((_changed(documents), prefix, user))
    if not found:
        # No Trackmania folder yet: Openplanet's own folder still tells where the game is.
        for prefix in prefixes:
            for user in _users(prefix):
                if (user / "OpenplanetNext").is_dir():
                    found.append((0.0, prefix, user))
    if not found:
        return None
    _changed_at, prefix, user = max(found, key=lambda item: item[0])
    return GameFolders(
        documents=user / "Documents" / "Trackmania",
        cache=prefix / "drive_c" / "ProgramData" / "Trackmania" / "Cache",
        openplanet=user / "OpenplanetNext",
        prefix=prefix,
    )


# Windows' own id of the player's Documents folder (FOLDERID_Documents).
_DOCUMENTS_ID = (0xFDD39AD0, 0x238F, 0x46AF, (0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7))


def known_documents() -> Path | None:
    """Where Windows says the player's Documents folder is; None off Windows, or when Windows
    does not say. Windows 11 often moves Documents into OneDrive (and the game's folder goes
    with it), so the folder is asked for (SHGetKnownFolderPath) rather than assumed to be
    ``home/Documents``."""

    if sys.platform != "win32":
        return None
    import ctypes

    class Guid(ctypes.Structure):
        _fields_ = [
            ("data1", ctypes.c_uint32), ("data2", ctypes.c_uint16),
            ("data3", ctypes.c_uint16), ("data4", ctypes.c_ubyte * 8),
        ]  # fmt: skip

    first, second, third, rest = _DOCUMENTS_ID
    folder_id = Guid(first, second, third, (ctypes.c_ubyte * 8)(*rest))
    found = ctypes.c_wchar_p()
    try:
        result = ctypes.windll.shell32.SHGetKnownFolderPath(
            ctypes.byref(folder_id), 0, None, ctypes.byref(found)
        )
        try:
            path = found.value if result == 0 else None
        finally:
            ctypes.windll.ole32.CoTaskMemFree(found)  # Windows' own memory, freed either way
    except (AttributeError, OSError, ValueError):
        return None
    return Path(path) if path else None


def windows_documents(home: Path, known: Path | None) -> Path:
    """The Documents folder that holds the game's: the one Windows names (``known``), else
    ``home/Documents``. If only one of the two has a Trackmania folder, that one (a PC whose
    Documents was moved after the game made its folder).

    A folder that cannot be looked in counts as having no Trackmania folder: school and lab
    PCs often keep Documents on a network share, and Python 3.11 to 3.13 raise an error,
    instead of saying "no", for a share that cannot be reached or refuses the sign-in."""

    usual = home / "Documents"
    if known is None or known == usual:
        return usual  # only one place it can be: nothing to look at on the disk
    for folder in (known, usual):
        try:
            if (folder / "Trackmania").is_dir():
                return folder
        except OSError:
            continue
    return known


def windows_folders(home: Path | None = None, environ: dict[str, str] | None = None) -> GameFolders:
    """The game's folders on Windows. Windows is asked where the player's Documents folder is
    only when no ``home`` is given (it answers for the player's own home)."""

    known = known_documents() if home is None else None
    home = Path.home() if home is None else home
    environ = dict(os.environ) if environ is None else environ
    program_data = Path(environ.get("PROGRAMDATA", r"C:\ProgramData"))
    return GameFolders(
        documents=windows_documents(home, known) / "Trackmania",
        cache=program_data / "Trackmania" / "Cache",
        openplanet=home / "OpenplanetNext",
    )


_remembered: tuple[float, GameFolders] | None = None


def game_folders(
    *, windows: bool | None = None, home: Path | None = None, environ: dict[str, str] | None = None
) -> GameFolders:
    """The game's folders on this PC (on Linux, a search that is reused for a few seconds)."""

    global _remembered
    windows = os.name == "nt" if windows is None else windows
    if windows:
        return windows_folders(home, environ)
    usual = home is None and environ is None
    if usual and _remembered is not None and time.monotonic() - _remembered[0] < _REMEMBER_S:
        return _remembered[1]
    found = find_in_prefixes(wine_prefixes(home, environ)) or GameFolders(None, None, None)
    if usual:
        _remembered = (time.monotonic(), found)
    return found


def forget() -> None:
    """Search again next time (after the player installed the game or Openplanet)."""

    global _remembered
    _remembered = None
