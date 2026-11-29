"""The PC's side of the web panel: what this PC tells the website and how it stays linked.

The website (a separate project; its wire rules are in its ``docs/PROTOCOL.md``) never
connects to this PC. A helper here connects OUT to it, sends what the panel shows as JSON
messages, and receives four fixed commands. This module holds the parts with no window and
no training in them: building and checking the messages, reading a command, keeping the
PC's link token (in Windows' own credential store; on Linux in a file only its owner can
read), linking, and the connection loop. What to
send and what a command does come from a ``Source`` (see ``tools/panel_link.py``).

The site closes the connection on any message that breaks its rules, so everything built
here is cut to those rules: text without control characters and within its length, finite
numbers, series within their point counts, a whole message under 256 KiB.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import math
import os
import random
import re
import ssl
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from tmrl_speedrun.forever_training import NONFINISH_SCORE_MS
from tmrl_speedrun.panel_lap import LapPicture
from tmrl_speedrun.panel_queues import QueueView
from tmrl_speedrun.panel_records import MapRecord, fastest_single_lap_s

USER_AGENT = "AI-Training-Panel-Helper/0.1"
FRAME_LIMIT = 256 * 1024  # a message must be strictly smaller, in UTF-8 bytes
TEXT_LIMIT = 256
LABEL_LIMIT = 80
SERIES_LIMIT = 8192
TABLE_ROWS = 1024
SEND_GAP_S = 0.07  # the site allows 20 messages a second
STATUS_EVERY_S = 10.0  # the site wants one within 45 s; a slower beat spends less of its free plan
ACTIONS = ("start_training", "stop", "play_champion")
# Commands obeyed in a minute, and new runs begun by the site in an hour. More than this is
# not a person at a phone; it would only fill the disk or keep the PC busy.
COMMANDS_PER_MINUTE = 20
NEW_RUNS_PER_HOUR = 4
SAFE_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
SAFE_OPTION = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# Close codes with which the site says the fault is ours or the link is gone: trying again
# with the same token and the same messages cannot help.
FINAL_CLOSE_CODES = frozenset({1003, 1007, 1009})
# While connected, how often the helper looks whether this PC still keeps its token (it also
# looks after each command and before each new connection). Forgotten here (``--unlink``),
# or replaced by a new link, the helper stops: it would otherwise stay linked on its own.
TOKEN_LOOK_S = 60.0
UNLINKED_HERE = "unlinked here"

Message = dict[str, Any]


class LinkError(Exception):
    """Something the person at the PC should read; never holds a token."""


# --------------------------------------------------------------------------------------
# Building messages
# --------------------------------------------------------------------------------------


def clean(text: Any, limit: int = TEXT_LIMIT) -> str:
    """Text the site accepts: no control characters, at most ``limit`` UTF-16 units."""

    words = CONTROL.sub(" ", str(text))
    while len(words.encode("utf-16-le")) // 2 > limit:
        words = words[: min(len(words) - 1, limit)]
    return words


def label(text: Any, fallback: str = "-") -> str:
    """A short label that is never blank."""

    words = clean(text, LABEL_LIMIT).strip()
    return words or fallback


def number(value: Any, digits: int = 3) -> float | None:
    """A finite number the site accepts, rounded; ``None`` for anything else."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or abs(value) > 1e9:
        return None
    return round(float(value), digits)


def milliseconds(seconds: float | None) -> int | None:
    """A lap time for the site: whole milliseconds, or ``None`` when there is none."""

    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return None
    return round(seconds * 1000)


def thin(points: Sequence[Any], limit: int) -> list[Any]:
    """At most ``limit`` of the points, evenly spread, the first and last kept."""

    if len(points) <= limit:
        return list(points)
    if limit < 2:
        return list(points[:limit])
    step = (len(points) - 1) / (limit - 1)
    return [points[round(index * step)] for index in range(limit)]


@dataclass(frozen=True, slots=True)
class RunFacts:
    """What the status message says about the run on the panel."""

    run_name: str
    map_name: str
    state: tuple[str, str, str]  # label, detail, level (good, warning, error or idle)
    champion_s: float | None = None
    best_s: float | None = None  # the person's own best on this map
    first_champion_s: float | None = None
    trend: tuple[str, str] = ("none", "")
    facts: tuple[tuple[str, str], ...] = ()
    tiles: tuple[tuple[str, str, str], ...] = ()


def progress(first_s: float | None, champion_s: float | None, best_s: float | None) -> float | None:
    """How far the champion has come from its first time to the person's best, 0 to 1."""

    if first_s is None or champion_s is None or best_s is None or first_s <= best_s:
        return None
    return min(1.0, max(0.0, (first_s - champion_s) / (first_s - best_s)))


def status_message(facts: RunFacts) -> Message:
    state_label, detail, level = facts.state
    trend_state, trend_text = facts.trend
    return {
        "type": "status",
        "run_name": clean(facts.run_name, LABEL_LIMIT),
        "map_name": clean(facts.map_name, LABEL_LIMIT),
        "state": {
            "label": label(state_label),
            "detail": clean(detail),
            "level": level if level in ("good", "warning", "error", "idle") else "idle",
        },
        "champion_ms": milliseconds(facts.champion_s),
        "best_ms": milliseconds(facts.best_s),
        "progress": progress(facts.first_champion_s, facts.champion_s, facts.best_s),
        "trend": {"state": label(trend_state, "none"), "text": clean(trend_text)},
        "facts": [
            {"label": label(name), "value": clean(value)} for name, value in facts.facts[:64]
        ],
        "tiles": [
            {"label": label(name), "value": clean(value), "detail": clean(detail)}
            for name, value, detail in facts.tiles[:64]
        ],
    }


def lap_time_band(laps: Sequence[tuple[int, float]], columns: int = 240) -> list[list[float]]:
    """Finished laps summed up for a chart: per stretch of the run that has laps, the lap
    index in its middle and the 10th percentile, the middle and the 90th of their times."""

    if not laps:
        return []
    first, last = min(lap for lap, _ in laps), max(lap for lap, _ in laps)
    span = max(last - first, 1)
    groups: dict[int, list[float]] = {}
    for lap, seconds in laps:
        if seconds >= 0 and math.isfinite(seconds):
            groups.setdefault(min(columns - 1, int((lap - first) / span * columns)), []).append(
                seconds
            )
    band = []
    for column in sorted(groups):
        values = sorted(groups[column])
        top = len(values) - 1
        band.append(
            [
                round(first + (column + 0.5) / columns * span, 1),
                round(values[round(0.1 * top)], 3),
                round(values[top // 2], 3),
                round(values[round(0.9 * top)], 3),
            ]
        )
    return band


def champion_line(champions: Iterable[tuple[int, float]]) -> list[list[float]]:
    """The champion's time as a step line: a point at each lap index where it got faster."""

    line: list[list[float]] = []
    best: float | None = None
    for lap, seconds in sorted(champions):
        if seconds < 0 or not math.isfinite(seconds):
            continue
        if best is None or seconds < best - 1e-9:
            best = seconds
            line.append([float(max(lap, 0)), round(seconds, 3)])
    return thin(line, SERIES_LIMIT)


def charts_message(
    laps: Sequence[tuple[int, float]],
    champions: Iterable[tuple[int, float]],
    lap: LapPicture | None,
) -> Message:
    speed = (
        [] if lap is None else [[round(t, 3), round(max(v, 0.0), 1)] for t, v in lap.speed_trace()]
    )
    return {
        "type": "charts",
        "lap_times": {"band": lap_time_band(laps), "champion": champion_line(champions)},
        "speed": thin(speed, SERIES_LIMIT),
    }


def lap_message(
    lap: LapPicture | None,
    line: Sequence[Sequence[float]],
    blocks: Iterable[Sequence[tuple[float, float]]] = (),
) -> Message:
    """The fastest lap seen from above: (x, z, km/h) along the lap, the map's own line and
    the kill blocks as polygons, all in the map's metres."""

    trace = []
    if lap is not None:
        trace = [
            [round(x, 2), round(z, 2), round(max(speed, 0.0), 1)]
            for (x, _y, z), speed in zip(lap.points, lap.speeds_kmh, strict=True)
        ]
    polygons = [[[round(x, 2), round(z, 2)] for x, z in corners] for corners in blocks]
    return {
        "type": "lap",
        "trace": thin(trace, 2000),
        "map_line": thin([[round(p[0], 2), round(p[2], 2)] for p in line], 2000),
        "blocked": [polygon for polygon in polygons if 3 <= len(polygon) <= 1024][:128],
    }


def cell(value: Any) -> Any:
    """A table cell the site accepts."""

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return number(value)
    return clean(value)


def table_message(kind: str, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> Message:
    heads = [label(column) for column in columns][:32]
    body = [[cell(value) for value in row][: len(heads)] for row in rows]
    return {
        "type": kind,
        "columns": heads,
        "rows": [row for row in body if len(row) == len(heads)][:TABLE_ROWS],
    }


def seconds_text(value: float | None) -> str | None:
    return None if value is None else f"{value:.3f} s"


def maps_message(records: Sequence[MapRecord]) -> Message:
    """The Maps page: the fastest the AI has been on each map."""

    rows = []
    for record in records:
        champion, tuned = record.champion, record.tuned
        times = [
            time_s
            for time_s in (
                None if champion is None else champion.champion_s,
                None if tuned is None else tuned.tuned_s,
            )
            if time_s is not None
        ]
        against = None
        if times and record.pb_s is not None:
            gap = min(times) - record.pb_s
            against = f"{-gap:.3f} s faster than you" if gap < 0 else f"{gap:.3f} s slower than you"
        rows.append(
            [
                record.name,
                seconds_text(None if champion is None else champion.champion_s),
                # A training lap, or a champion's own lap from the start where faster (as
                # on the panel's Maps page).
                seconds_text(fastest_single_lap_s(record)),
                seconds_text(None if tuned is None else tuned.tuned_s),
                seconds_text(record.pb_s),
                against,
                None if champion is None else champion.label,
                record.runs,
            ]
        )
    return table_message(
        "maps",
        ["Map", "AI champion", "Fastest single lap", "After fine-tune", "Your best",
         "AI against you", "Champion's run", "Runs"],
        rows,
    )  # fmt: skip


def tests_message(
    queues: Sequence[QueueView], map_names: dict[str, str], finished_shown: int = 8
) -> Message:
    """The Tests page: one row per setting of each test, the running test first."""

    active = [queue for queue in queues if queue.state in ("running", "waiting")]
    done = [queue for queue in queues if queue.state not in ("running", "waiting")]
    rows = []
    for queue in active + done[:finished_shown]:
        maps = ", ".join(map_names.get(track, track) for track in queue.track.split(", ") if track)
        if queue.state == "running" and queue.started is not None:
            ends = queue.league_ends()
            when = f"started {queue.started:%H:%M}"
            if ends is not None:
                when += f", this league ends about {ends:%H:%M}"
        elif queue.state == "waiting":
            when = "waits for its turn"
        elif queue.started is not None and queue.ended is not None:
            when = f"{queue.started:%d %b %H:%M} to {queue.ended:%H:%M}"
        else:
            when = ""
        for entry in queue.entries:
            rows.append(
                [
                    queue.name,
                    maps,
                    entry.name,
                    entry.state
                    if queue.state in ("running", "finished")
                    else "waiting"
                    if queue.state == "waiting"
                    else f"{entry.state} (test {queue.state})",
                    seconds_text(entry.usual_s),
                    entry.finished or None,
                    seconds_text(entry.board_s),
                    entry.note or None,
                    when,
                ]
            )
    return table_message(
        "tests",
        ["Test", "Map", "Setting", "State", "Usual lap", "Laps finished", "Best test average",
         "Notes", "When"],
        rows,
    )  # fmt: skip


def event_message(kind: str, text: str) -> Message:
    return {"type": "event", "event": kind, "text": clean(text)}


def result_message(command_id: str, ok: bool, text: str) -> Message:
    return {"type": "result", "id": command_id, "ok": bool(ok), "text": clean(text)}


# --------------------------------------------------------------------------------------
# Things worth a notification
# --------------------------------------------------------------------------------------


@dataclass
class EventWatch:
    """Turns what the status shows into the few events worth telling a phone about.

    A league finds many small improvements early on: the first is told at once, the ones
    in the ``bundle_s`` after it are told together. Nothing is told about the past: the
    first look at a run only notes where it stands.
    """

    bundle_s: float = 600.0
    run: str | None = None
    champion_s: float | None = None
    training: bool = False
    stuck: bool = False
    error: bool = False
    held: int = 0  # improvements not told yet
    last_told: float = -1e18

    def observe(
        self,
        *,
        run: str,
        map_name: str,
        champion_s: float | None,
        best_s: float | None,
        training: bool,
        stuck: bool,
        error: bool,
        now: float,
        stop_reason: str = "",
    ) -> list[Message]:
        events: list[Message] = []
        if run != self.run:  # another run is on the panel: nothing to compare it with
            self.run, self.champion_s, self.held = run, champion_s, 0
            self.training, self.stuck, self.error = training, stuck, error
            return events
        before = self.champion_s
        if champion_s is not None and (before is None or champion_s < before - 1e-9):
            if best_s is not None and champion_s < best_s and (before is None or before >= best_s):
                events.append(
                    event_message(
                        "beat_best",
                        f"The AI beat your best on {map_name}: {champion_s:.3f} s "
                        f"against your {best_s:.3f} s.",
                    )
                )
            self.held += 1
            self.champion_s = champion_s
        if self.held and champion_s is not None and now - self.last_told >= self.bundle_s:
            events.append(
                event_message(
                    "new_champion",
                    f"Faster champion on {map_name}: {champion_s:.3f} s."
                    if self.held == 1
                    else f"{self.held} faster champions on {map_name}, now {champion_s:.3f} s.",
                )
            )
            self.held, self.last_told = 0, now
        if training and stuck and not self.stuck:
            events.append(
                event_message("stalled", f"No faster champion on {map_name} for an hour.")
            )
        if self.training and not training:
            events.append(
                event_message(
                    "stopped",
                    f"Training on {map_name} stopped"
                    + (f": {stop_reason}." if stop_reason else "."),
                )
            )
        if error and not self.error:
            events.append(event_message("error", f"Training on {map_name} ended with an error."))
        self.training, self.stuck, self.error = training, stuck, error
        return events


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


def setting(
    key: str,
    text: str,
    kind: str,
    value: Any,
    *,
    group: str = "",
    low: float | None = None,
    high: float | None = None,
    options: Sequence[str] | None = None,
) -> Message:
    """One setting as the site draws it. A choice whose value or options the site would
    refuse (letters, digits, - and _ only) is sent as words to read, not to change."""

    described: Message = {"key": key, "label": label(text), "kind": kind, "value": value}
    if group:
        described["group"] = clean(group, LABEL_LIMIT)
    if kind in ("int", "float"):
        described["min"], described["max"] = low, high
    elif kind == "choice":
        safe = [option for option in dict.fromkeys(options or ()) if SAFE_OPTION.match(option)][:64]
        if not safe or value not in safe:
            return {**described, "kind": "text", "value": clean(value)}
        described["options"] = safe
    elif kind == "text":
        described["value"] = clean(value)
    return described


def valid_setting_value(described: Message, value: Any) -> bool:
    """Whether a value fits a setting as it was described to the site. The site checks the
    same; the PC checks again, because the PC is what acts on it."""

    kind = described.get("kind")
    if kind == "bool":
        return isinstance(value, bool)
    if kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        try:
            number = float(value)
        except (OverflowError, ValueError):  # a whole number too large to be a setting
            return False
        if not math.isfinite(number) or (kind == "int" and not number.is_integer()):
            return False
        low, high = described.get("min"), described.get("max")
        return (low is None or value >= low) and (high is None or value <= high)
    if kind == "choice":
        return isinstance(value, str) and value in (described.get("options") or ())
    return False  # words to read: nothing to set


def settings_message(described: Sequence[Message]) -> Message:
    return {"type": "settings", "settings": list(described)[:128]}


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Command:
    id: str
    name: str  # start_training, stop, play_champion or set_setting
    key: str = ""
    value: Any = None


def parse_command(raw: Any) -> Command | None:
    """A command from the site, or ``None`` for anything that is not exactly one of the
    four. Nothing else in the message is ever looked at, let alone run."""

    if not isinstance(raw, dict) or raw.get("type") != "command":
        return None
    try:
        command_id = str(uuid.UUID(raw["id"]))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    name = raw.get("name")
    if name in ACTIONS and set(raw) == {"type", "id", "name"}:
        return Command(command_id, name)
    if name == "set_setting" and set(raw) == {"type", "id", "name", "args"}:
        args = raw["args"]
        if isinstance(args, dict) and set(args) == {"key", "value"}:
            key = args["key"]
            if isinstance(key, str) and SAFE_KEY.match(key):
                return Command(command_id, name, key, args["value"])
    return None


class Source(Protocol):
    """What the connection sends and obeys; ``tools/panel_link.py`` has the real one."""

    def everything(self) -> list[Message]:
        """Every message type in full, for a connection that has just opened."""

    def changes(self, now: float) -> list[Message]:
        """What changed since the last call (called about once a second)."""

    def obey(self, command: Command) -> list[Message]:
        """Carry out a command; the first message returned is its result."""


# --------------------------------------------------------------------------------------
# The link token: in Windows' credential store, or on Linux in a file only its owner reads
# --------------------------------------------------------------------------------------


def credential_name(origin: str) -> str:
    return f"AI Training Panel helper ({urlsplit(origin).netloc})"


class FileTokenStore:
    """Linux: keeps the PC's link token in a file that only its owner can read, the way SSH
    keeps a person's keys: ``~/.config/ai-training-panel/<site>.token`` (file mode 600 in a
    folder of mode 700). Never in the project folder, so a copied or shared folder does not
    carry the link along."""

    def __init__(self, origin: str, folder: Path | None = None) -> None:
        if folder is None:
            config = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
            folder = Path(config) / "ai-training-panel"
        site = re.sub(r"[^A-Za-z0-9.-]", "_", urlsplit(origin).netloc) or "site"
        self.path = folder / f"{site}.token"

    def read(self) -> str | None:
        try:
            return self.path.read_text(encoding="utf-8").strip() or None
        except (OSError, UnicodeDecodeError):
            return None

    def write(self, token: str) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(self.path.parent, 0o700)
            fresh = self.path.with_name(self.path.name + ".new")
            # Made unreadable to others before a single letter of the token is in it.
            handle = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                os.chmod(fresh, 0o600)
                file.write(token + "\n")
            os.replace(fresh, self.path)
        except OSError as error:
            raise LinkError(f"The link token could not be saved ({error}).") from error

    def delete(self) -> None:
        with contextlib.suppress(OSError):
            self.path.unlink()


def TokenStore(origin: str) -> Any:
    """Where this system keeps the PC's link token: Windows' Credential Manager, or on Linux a
    file only the person's own account can read (``FileTokenStore``)."""

    return WindowsTokenStore(origin) if sys.platform == "win32" else FileTokenStore(origin)


class WindowsTokenStore:
    """Keeps the PC's link token where Windows keeps saved passwords (Credential Manager),
    under the site's name: not in the project folder, not in a file."""

    CRED_TYPE_GENERIC = 1
    CRED_PERSIST_LOCAL_MACHINE = 2

    def __init__(self, origin: str) -> None:
        if sys.platform != "win32":
            raise LinkError("Windows' credential store is only there on Windows.")
        import ctypes
        from ctypes import wintypes

        class Credential(ctypes.Structure):
            _fields_ = (
                ("Flags", wintypes.DWORD),
                ("Type", wintypes.DWORD),
                ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR),
                ("LastWritten", wintypes.FILETIME),
                ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
                ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD),
                ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR),
                ("UserName", wintypes.LPWSTR),
            )

        self._ctypes = ctypes
        self._credential = Credential
        self._api = ctypes.WinDLL("advapi32", use_last_error=True)
        pointer = ctypes.POINTER(Credential)
        self._api.CredReadW.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(pointer),
        )  # fmt: skip
        self._api.CredReadW.restype = wintypes.BOOL
        self._api.CredWriteW.argtypes = (pointer, wintypes.DWORD)
        self._api.CredWriteW.restype = wintypes.BOOL
        self._api.CredDeleteW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD)
        self._api.CredDeleteW.restype = wintypes.BOOL
        self._api.CredFree.argtypes = (ctypes.c_void_p,)
        self._api.CredFree.restype = None
        self.name = credential_name(origin)

    def read(self) -> str | None:
        ctypes = self._ctypes
        found = ctypes.POINTER(self._credential)()
        if not self._api.CredReadW(self.name, self.CRED_TYPE_GENERIC, 0, ctypes.byref(found)):
            return None
        try:
            blob = ctypes.string_at(
                found.contents.CredentialBlob, found.contents.CredentialBlobSize
            )
        finally:
            self._api.CredFree(found)
        try:
            return blob.decode("utf-8") or None
        except UnicodeDecodeError:
            return None

    def write(self, token: str) -> None:
        ctypes = self._ctypes
        blob = token.encode("utf-8")
        buffer = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        credential = self._credential()
        credential.Type = self.CRED_TYPE_GENERIC
        credential.TargetName = self.name
        credential.Comment = "Links this PC to the AI Training Panel website"
        credential.CredentialBlobSize = len(blob)
        credential.CredentialBlob = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte))
        credential.Persist = self.CRED_PERSIST_LOCAL_MACHINE
        credential.UserName = "ai-training-panel"
        if not self._api.CredWriteW(ctypes.byref(credential), 0):
            raise LinkError("Windows would not store the link token.")

    def delete(self) -> None:
        self._api.CredDeleteW(self.name, self.CRED_TYPE_GENERIC, 0)


# --------------------------------------------------------------------------------------
# Linking this PC to an account
# --------------------------------------------------------------------------------------


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None  # a token never follows a redirect to another address


def tls_context() -> ssl.SSLContext:
    """Checks the site's certificate against the roots Windows trusts for servers. (Python's
    default also loads Windows' cached intermediates, which can be out of date.)"""

    if sys.platform != "win32":
        return ssl.create_default_context()
    roots = "".join(
        ssl.DER_cert_to_PEM_cert(cert)
        for cert, encoding, trust in ssl.enum_certificates("ROOT")
        if encoding == "x509_asn" and (trust is True or ssl.Purpose.SERVER_AUTH.oid in trust)
    )
    return ssl.create_default_context(cadata=roots)


def site_origin(raw: str) -> str:
    """The site's address as ``https://host``; refuses anything else (a path, a login in
    the address, plain http to anything but this PC)."""

    parsed = urlsplit(raw.strip())
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or not (parsed.scheme == "https" or (local and parsed.scheme == "http"))
    ):
        raise LinkError("Give the site's address as https://its.host and nothing after it.")
    return f"{parsed.scheme}://{parsed.netloc}"


def socket_address(origin: str) -> str:
    return (
        ("wss" if origin.startswith("https:") else "ws")
        + origin[origin.index(":") :]
        + "/api/device/ws"
    )


def _post(origin: str, path: str, body: Message, context: ssl.SSLContext, timeout: float = 10.0):
    opener = build_opener(_NoRedirect(), HTTPSHandler(context=context))
    request = Request(
        origin + path,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            payload = response.read(16385)
            if len(payload) > 16384:
                raise LinkError("The site's answer was too long to be a pairing answer.")
            return response.status, json.loads(payload)
    except HTTPError as error:
        error.close()
        return error.code, {}
    except (ValueError, UnicodeError):
        raise LinkError("The site's answer could not be read.") from None


def pair(
    origin: str,
    say: Callable[[str], None] = print,
    *,
    context: ssl.SSLContext | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Link this PC: ask the site for a code, show it, and wait until the signed-in owner
    has typed it in. Returns the PC's link token (shown nowhere)."""

    context = context or tls_context()
    try:
        status, start = _post(origin, "/api/device/pair/start", {}, context)
    except (URLError, TimeoutError, OSError) as error:
        raise LinkError(f"The site could not be reached: {type(error).__name__}.") from None
    code, token = start.get("code"), start.get("poll_token")
    if status != 201 or not isinstance(code, str) or not isinstance(token, str) or not token:
        raise LinkError(f"The site would not start linking (HTTP {status}).")
    if not re.fullmatch(r"[A-Z0-9]{8}", code):
        raise LinkError("The site sent a code that is not a linking code.")
    interval = max(5, min(60, int(start.get("interval", 5))))
    deadline = time.monotonic() + min(600, int(start.get("expires_in", 600)))
    say("")
    say(f"  Open {origin} on your phone or PC and sign in.")
    say("  Choose  My PCs  ->  Link a PC  and type this code:")
    say("")
    say(f"        {code[:4]} {code[4:]}")
    say("")
    say("  The code works for 10 minutes. Waiting ...")
    delay = float(interval)
    while time.monotonic() < deadline:
        sleep(max(0.0, min(delay, deadline - time.monotonic())))
        try:
            status, reply = _post(origin, "/api/device/pair/finish", {"poll_token": token}, context)
        except (URLError, TimeoutError, OSError):
            delay = min(30.0, delay * 2)
            continue
        if status == 200 and isinstance(reply.get("device_token"), str) and reply["device_token"]:
            return reply["device_token"]
        if status == 202:
            delay = float(interval)
        elif status == 429 or 500 <= status <= 599:
            delay = min(60.0, delay * 2)
        elif status == 410:
            raise LinkError("The code ran out or was already used. Start the helper again.")
        else:
            raise LinkError(f"Linking failed (HTTP {status}).")
    raise LinkError("The code ran out. Start the helper again for a new one.")


# --------------------------------------------------------------------------------------
# The connection
# --------------------------------------------------------------------------------------


def encode(message: Message) -> str:
    """A message as the text that goes on the wire; refuses one the site would refuse."""

    text = json.dumps(message, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    if len(text.encode("utf-8")) >= FRAME_LIMIT:
        raise LinkError(f"A '{message.get('type')}' message is too large for the site.")
    return text


@dataclass
class Link:
    """Keeps this PC connected to the site: sends what the source has, obeys commands, and
    connects again after a break, waiting longer each time."""

    origin: str
    token: str = field(repr=False)  # never shown, not even when the object is printed
    source: Source
    say: Callable[[str], None] = print
    connect: Callable[..., Any] | None = None  # the WebSocket opener; tests pass their own
    sleep: Callable[[float], None] = time.sleep
    # Where this PC keeps its token (``TokenStore``); with one, the helper stops once the
    # token kept there is no longer its own (``still_linked``).
    store: Any = field(default=None, repr=False)
    last_sent: str = field(default="", init=False)
    _recent: list[float] = field(default_factory=list, init=False, repr=False)

    def _send(self, socket: Any, messages: Iterable[Message]) -> None:
        for message in messages:
            self.last_sent = str(message.get("type"))
            socket.send(encode(message))
            self.sleep(SEND_GAP_S)

    def still_linked(self) -> None:
        """Raise ``LinkError(UNLINKED_HERE)`` when this PC no longer keeps this helper's
        token: it was forgotten with ``--unlink``, or a new link replaced it."""

        if self.store is None:
            return
        kept = self.store.read()
        if not isinstance(kept, str) or not hmac.compare_digest(
            kept.encode("utf-8"), self.token.encode("utf-8")
        ):
            raise LinkError(UNLINKED_HERE)

    def serve(self, socket: Any, until: float | None = None) -> None:
        """One connection, from its opening burst until it breaks (or ``until``)."""

        self._send(socket, self.source.everything())
        next_look = time.monotonic() + TOKEN_LOOK_S
        while until is None or time.monotonic() < until:
            if time.monotonic() >= next_look:
                next_look = time.monotonic() + TOKEN_LOOK_S
                self.still_linked()
            self._send(socket, self.source.changes(time.monotonic()))
            try:
                raw = socket.recv(timeout=1.0)
            except TimeoutError:
                continue
            command = None
            if isinstance(raw, str):  # the site sends text only; anything else is not a command
                try:
                    command = parse_command(json.loads(raw))
                except (ValueError, RecursionError):  # RecursionError: nested past any limit
                    command = None
            if command is None:
                # Not one of the four commands: it is not acted on, and not answered. One odd
                # message never ends the helper: a stop must still get through after it.
                self.say("Ignored a message from the site that is not a known command.")
                continue
            # A person presses a button now and then. A site that sends a stream of commands
            # is broken or hostile: the stream is dropped, and the PC goes on as it was.
            moment = time.monotonic()
            self._recent = [at for at in self._recent if moment - at < 60.0]
            if len(self._recent) >= COMMANDS_PER_MINUTE:
                if len(self._recent) == COMMANDS_PER_MINUTE:
                    self.say("Too many commands from the site in a minute; ignoring them.")
                self._recent.append(moment)
                continue
            self._recent.append(moment)
            self.say(
                f"Command from the site: {command.name}"
                + (f" {command.key}" if command.key else "")
            )
            try:
                answer = self.source.obey(command)
            except Exception as error:
                # Whatever went wrong, the helper stays up: a stop must still get through.
                self.say(f"  -> failed: {type(error).__name__}")
                answer = [result_message(command.id, False, "The PC could not carry this out.")]
            self._send(socket, answer)
            self.still_linked()

    def run(self, until: float | None = None) -> None:
        """Stay linked until ``until`` (forever when ``None``), Ctrl+C, or the site says
        the link is gone."""

        from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

        opener = self.connect
        if opener is None:
            from websockets.sync.client import connect as opener
        address = socket_address(self.origin)
        context = tls_context() if address.startswith("wss:") else None
        delay = 2.0
        while until is None or time.monotonic() < until:
            self.still_linked()  # before every connection, the first and each one again
            started = time.monotonic()
            try:
                with opener(
                    address,
                    additional_headers={"Authorization": "Bearer " + self.token},
                    user_agent_header=USER_AGENT,
                    ssl=context,
                    compression=None,
                    open_timeout=10,
                    close_timeout=2,
                    max_size=FRAME_LIMIT - 1,
                ) as socket:
                    self.say("Linked to the site. Sending this PC's training numbers.")
                    self.serve(socket, until)
            except InvalidStatus as error:
                status = error.response.status_code
                if status == 401:
                    raise LinkError("unlinked") from None
                if status != 429 and not 500 <= status <= 599:
                    raise LinkError(f"The site refused the connection (HTTP {status}).") from None
            except ConnectionClosed as error:
                code = error.rcvd.code if error.rcvd else None
                reason = error.rcvd.reason if error.rcvd else ""
                if code in FINAL_CLOSE_CODES:
                    raise LinkError(
                        f"The site refused a '{self.last_sent}' message (code {code}). "
                        "This is a fault in the helper; it has stopped so it does not repeat it."
                    ) from None
                if code == 1008 and "unlink" in reason.lower():
                    raise LinkError("unlinked") from None
                if code == 1008 and "replaced" in reason.lower():
                    raise LinkError(
                        "Another helper connected for this PC, so this one has stopped."
                    ) from None
            except (OSError, InvalidHandshake, TimeoutError):
                pass
            if time.monotonic() - started > 30:
                delay = 2.0  # it had been working: start the waiting over
            if until is not None and time.monotonic() >= until:
                break
            wait = delay + random.uniform(0, 1)
            self.say(f"Not connected to the site. Trying again in {wait:.0f} s.")
            self.sleep(wait)
            delay = min(60.0, delay * 2)


# --------------------------------------------------------------------------------------
# A run's history without reading all of it
# --------------------------------------------------------------------------------------

WHOLE_FILE_BYTES = 8_000_000


@dataclass(frozen=True, slots=True)
class History:
    laps: tuple[tuple[int, float], ...]  # (training lap, seconds) of finished laps
    champions: tuple[tuple[int, float], ...]  # (training lap, the champion's time after a test)

    @property
    def first_champion_s(self) -> float | None:
        return min(self.champions)[1] if self.champions else None


def nonfinish_score_ms(status: Any) -> float:
    """The score a run gives a lap it did not finish, from its ``status.json``: the larger of
    two minutes and its race's own limit, so a long map's laps over two minutes still count
    as finished. Without a usable value, the usual two minutes."""

    value = status.get("nonfinish_score_ms") if isinstance(status, dict) else None
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    ):
        return float(value)
    return float(NONFINISH_SCORE_MS)


def _take(
    line: bytes,
    laps: list[tuple[int, float]],
    champions: list[tuple[int, float]],
    nonfinish_ms: float = NONFINISH_SCORE_MS,
) -> None:
    try:
        event = json.loads(line)
    except ValueError:
        return
    if not isinstance(event, dict):
        return
    kind = event.get("event")
    if kind == "training_episode":
        lap, finish = event.get("episode"), event.get("finish_time_ms")
        if isinstance(lap, int) and isinstance(finish, (int, float)) and finish > 0:
            laps.append((lap, finish / 1000))
    elif kind == "evaluation":
        lap = event.get("training_episode")
        promoted = event.get("decision") == "promote"
        mean = event.get("candidate_mean_ms" if promoted else "champion_mean_ms")
        times = event.get("candidate_ms" if promoted else "champion_ms") or ()
        if (
            isinstance(lap, int)
            and isinstance(mean, (int, float))
            and 0 < mean < nonfinish_ms
            and all(value is not None for value in times)
        ):
            champions.append((lap, mean / 1000))


def read_history(
    path: Path, samples: int = 16000, *, nonfinish_ms: float = NONFINISH_SCORE_MS
) -> History:
    """The laps and champion times of a run for its charts. A long run's event log is
    hundreds of megabytes: of such a file an evenly spread sample of lines is read, which
    is enough for a band and a step line and takes a moment instead of a minute. A test's
    mean counts as a champion's time below the run's own ``nonfinish_ms``
    (``nonfinish_score_ms``)."""

    laps: list[tuple[int, float]] = []
    champions: list[tuple[int, float]] = []
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size <= WHOLE_FILE_BYTES:
                for line in handle:
                    _take(line, laps, champions, nonfinish_ms)
            else:
                for index in range(samples):
                    handle.seek(int(size * (index + 0.5) / samples))
                    handle.readline()  # the rest of a line begun before this place
                    _take(handle.readline(), laps, champions, nonfinish_ms)
    except OSError:
        pass
    return History(tuple(laps), tuple(champions))
