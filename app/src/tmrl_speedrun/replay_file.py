"""A lap's inputs from one of the game's own replays (``.Replay.Gbx``).

Trackmania 2020 keeps a replay of every personal best in ``Documents/Trackmania/Replays/
Autosaves`` (``<player>_<map>_PersonalBest_TimeAttack.Replay.Gbx``), and the player can save
others. A replay holds the inputs the player drove with: steering from -127 to 127 and the
gas and brake keys, every 10 ms. This module reads them so that a map can be set up from a
lap the player drove, with no Openplanet plugin and no TICK recording: the inputs are
written as TICK input text and replayed in the simulator, and only the car's positions are
kept for the map's reward line (``track_builder``), as for a lap given as input text.

The file format, as GBX.NET (https://github.com/BigBang1112/gbx-net, MIT licence) documents
it: a header with the replay's map and time in an XML text, then a body packed with LZO1X.
In the body each ghost of the replay has a chunk 0x0309201D ("player input data") that can
be found by its id and the word PIKS that marks a skippable chunk. Its inputs are a bit
stream, one record per 10 ms. The LZO1X unpacking below is written here (the LZO library is
GPL); it is checked by the chunk sizes it must give back.
"""

from __future__ import annotations

import re
import struct
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

GBX_MAGIC = b"GBX"
REPLAY_CLASS = 0x03093000
INPUTS_CHUNK = struct.pack("<I", 0x0309201D) + b"PIKS"
# The input formats of Trackmania 2020 (PlayerInputData.EVersion): 11 has 33 bits of states,
# 12 (from July 2020) has 34.
INPUT_VERSIONS = {11: 33, 12: 34}
TICK_MS = 10
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_BODY_BYTES = 256 * 1024 * 1024
STEER_LIMIT = 127


class ReplayError(ValueError):
    """A replay that cannot be read, in words for the player."""


# Where the game keeps a replay of every personal best: None asks game_folders (Documents/
# Trackmania/Replays/Autosaves on Windows, the same inside the game's Wine folder on Linux).
AUTOSAVES: Path | None = None
PB_MARK = "_PersonalBest_"
REPLAY_SUFFIX = ".replay.gbx"
HEADER_READ_BYTES = 8 * 1024  # a replay's header usually fits in this (its text is under 1 kB)
HEADER_MAX_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ReplayHeader:
    """What a replay's header says: its map and its time."""

    map_uid: str
    map_name: str
    time_ms: int | None  # the replay's own time, when its header gives one


@dataclass(frozen=True, slots=True)
class ReplayLap:
    """What a replay says about the lap in it."""

    map_uid: str
    map_name: str
    time_ms: int | None  # the replay's own time, when its header gives one
    inputs: tuple[tuple[int, str, int], ...]  # (time in ms, "steer"/"accel"/"brake", value)
    respawns: int

    def input_text(self, *, seed: int = 1, note: str = "") -> str:
        """The inputs as TICK input text (what ``tickgym.InputText`` reads)."""

        lines = [f"# {line}" for line in note.splitlines() if line.strip()]
        lines.append(f"0 seed {seed}")
        lines += [f"{at_ms} {kind} {value}" for at_ms, kind, value in self.inputs]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------------------


def lzo1x_decompress(source: bytes, size: int) -> bytes:
    """Unpack LZO1X data that unpacks to ``size`` bytes (raises ReplayError otherwise)."""

    out = bytearray()
    ip = 0
    length = len(source)

    def byte() -> int:
        nonlocal ip
        if ip >= length:
            raise ReplayError("the replay's packed data ends too early")
        value = source[ip]
        ip += 1
        return value

    def literals(count: int) -> None:
        nonlocal ip
        if ip + count > length:
            raise ReplayError("the replay's packed data ends too early")
        out.extend(source[ip : ip + count])
        ip += count

    def copy(distance: int, count: int) -> None:
        start = len(out) - distance
        if start < 0 or distance <= 0:
            raise ReplayError("the replay's packed data points before its start")
        for index in range(count):  # may overlap what it writes: byte by byte
            out.append(out[start + index])

    def run_length(t: int, mask_base: int) -> int:
        if t:
            return t
        extra = 0
        while True:
            value = byte()
            if value:
                return extra + mask_base + value
            extra += 255

    state = 0  # literals copied right before: 0, 1 to 3, or 4 (a long literal run)
    t = source[0] if source else 0
    if t > 17:
        ip = 1
        count = t - 17
        literals(count)
        state = 4 if count >= 4 else count
    while True:
        t = byte()
        if t < 16:
            if state == 0:
                # A run of literals.
                count = run_length(t, 15) + 3
                literals(count)
                state = 4
                continue
            if state == 4:
                # A 3-byte match from up to 2 kB + 3 back, after a long literal run.
                distance = 1 + 0x800 + (t >> 2) + (byte() << 2)
                copy(distance, 3)
            else:
                # A 2-byte match, nearby.
                distance = 1 + (t >> 2) + (byte() << 2)
                copy(distance, 2)
            tail = t & 3
        elif t >= 64:
            distance = 1 + ((t >> 2) & 7) + (byte() << 3)
            copy(distance, (t >> 5) + 1)
            tail = t & 3
        elif t >= 32:
            count = run_length(t & 31, 31) + 2
            low, high = byte(), byte()
            distance = 1 + (low >> 2) + (high << 6)
            copy(distance, count)
            tail = low & 3
        else:  # 16 to 31
            count = run_length(t & 7, 7) + 2
            low, high = byte(), byte()
            distance = ((t & 8) << 11) + (low >> 2) + (high << 6)
            if distance == 0:
                break  # the end marker
            copy(distance + 0x4000, count)
            tail = low & 3
        literals(tail)
        state = tail
        if len(out) > size:
            break
    if len(out) != size:
        raise ReplayError(f"the replay unpacked to {len(out)} bytes, not {size}")
    return bytes(out)


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0

    def take(self, count: int) -> bytes:
        if count < 0 or self.at + count > len(self.data):
            raise ReplayError("the replay file ends too early")
        piece = self.data[self.at : self.at + count]
        self.at += count
        return piece

    def u32(self) -> int:
        return int(struct.unpack("<I", self.take(4))[0])

    def i32(self) -> int:
        return int(struct.unpack("<i", self.take(4))[0])

    def u16(self) -> int:
        return int(struct.unpack("<H", self.take(2))[0])


def read_parts(data: bytes) -> tuple[int, bytes, bytes]:
    """A Gbx file's class id, its header's user data and its unpacked body."""

    reader = _Reader(data)
    if reader.take(3) != GBX_MAGIC:
        raise ReplayError("this is not a Trackmania file (no GBX at its start)")
    version = reader.u16()
    if version < 6:
        raise ReplayError(f"this Gbx file is of an old kind (version {version})")
    kind = reader.take(4)  # binary, packed references, packed body, R or E
    if kind[0:1] != b"B":
        raise ReplayError("this Gbx file is not a binary one")
    class_id = reader.u32()
    user_data = reader.take(reader.u32())
    reader.u32()  # the number of nodes
    if reader.u32() != 0:
        raise ReplayError("this replay refers to other files, which is not supported")
    if kind[2:3] == b"C":
        size, packed = reader.u32(), reader.u32()
        if size > MAX_BODY_BYTES:
            raise ReplayError("the replay is too large")
        body = lzo1x_decompress(reader.take(packed), size)
    else:
        body = data[reader.at :]
    return class_id, user_data, body


_XML_UID = re.compile(rb'<(?:map|challenge)\s+uid="([^"]+)"(?:\s+name="([^"]*)")?')
_XML_BEST = re.compile(rb'<times\s+best="(-?\d+)"')


def header_of(user_data: bytes) -> ReplayHeader | None:
    """The map and time a replay's header text names; None when it names no map."""

    found = _XML_UID.search(user_data)
    if found is None:
        return None
    best = _XML_BEST.search(user_data)
    time_ms = int(best.group(1)) if best else 0
    return ReplayHeader(
        map_uid=found.group(1).decode("ascii", "replace"),
        map_name=(found.group(2) or b"").decode("utf-8", "replace"),
        time_ms=time_ms if time_ms > 0 else None,
    )


def read_header(path: Path) -> ReplayHeader | None:
    """A replay file's header only (fast: the packed body is not read). None for a file
    that is not a replay or cannot be read."""

    try:
        with Path(path).open("rb") as handle:
            data = handle.read(HEADER_READ_BYTES)
            reader = _Reader(data)
            if reader.take(3) != GBX_MAGIC or reader.u16() < 6:
                return None
            reader.take(4)
            if reader.u32() != REPLAY_CLASS:
                return None
            size = reader.u32()
            if size > HEADER_MAX_BYTES:
                return None
            if reader.at + size > len(data):  # a longer header: read the rest of it
                data += handle.read(reader.at + size - len(data))
                reader.data = data
            return header_of(reader.take(size))
    except (OSError, ReplayError, struct.error):
        return None


def is_replay_file(path: Path) -> bool:
    """Whether a file is a game replay (by its first bytes and class, not its name)."""

    return read_header(path) is not None


def autosaves_folder() -> Path | None:
    """The folder of the game's PB replays on this PC, if it is known."""

    if AUTOSAVES is not None:
        return AUTOSAVES
    from tmrl_speedrun.game_folders import game_folders

    return game_folders().autosaves


def recent_pb_replays(
    within_s: float, folder: Path | None = None, *, now: float | None = None
) -> list[tuple[Path, ReplayHeader, float]]:
    """The game's PB replays saved in the last ``within_s`` seconds, newest first, with
    their headers and when each was saved (seconds since the epoch). A first finish on a
    map is a PB too, so this is also "the maps the player finished lately"."""

    folder = autosaves_folder() if folder is None else folder
    if folder is None:
        return []
    since = (time.time() if now is None else now) - within_s
    found: list[tuple[Path, ReplayHeader, float]] = []
    try:
        paths = list(folder.iterdir())
    except OSError:
        return []
    for path in paths:
        if PB_MARK not in path.name or not path.name.lower().endswith(REPLAY_SUFFIX):
            continue
        try:
            saved = path.stat().st_mtime
        except OSError:
            continue
        if saved < since:
            continue
        header = read_header(path)
        if header is not None:
            found.append((path, header, saved))
    found.sort(key=lambda item: item[2], reverse=True)
    return found


def pb_times(folder: Path | None = None) -> dict[str, float]:
    """The player's personal best on each map, in seconds, by the map's id: the time in the
    header of the newest of the game's PB replays of that map. Only the headers are read
    (fast); a replay whose header gives no time is left out. Empty where the game's replays
    are not found."""

    folder = autosaves_folder() if folder is None else folder
    if folder is None:
        return {}
    newest: dict[str, tuple[float, float]] = {}
    try:
        paths = [
            path for path in folder.iterdir()
            if PB_MARK in path.name and path.name.lower().endswith(REPLAY_SUFFIX)
        ]  # fmt: skip
    except OSError:
        return {}
    for path in paths:
        header = read_header(path)
        if header is None or not header.time_ms or not header.map_uid:
            continue
        try:
            saved = path.stat().st_mtime
        except OSError:
            continue
        if header.map_uid not in newest or saved > newest[header.map_uid][0]:
            newest[header.map_uid] = (saved, header.time_ms / 1000)
    return {uid: seconds for uid, (_saved, seconds) in newest.items()}


def find_pb_replay(
    map_uid: str, folder: Path | None = None
) -> tuple[Path, ReplayHeader] | None:
    """The game's saved replay of the player's personal best on a map (the newest, if the
    folder holds more than one), found by the map's id in each replay's header."""

    folder = autosaves_folder() if folder is None else folder
    if folder is None:
        return None
    try:
        names = [
            path for path in folder.iterdir()
            if PB_MARK in path.name and path.name.lower().endswith(REPLAY_SUFFIX)
        ]  # fmt: skip
    except OSError:
        return None
    best: tuple[float, Path, ReplayHeader] | None = None
    for path in names:
        header = read_header(path)
        if header is None or header.map_uid != map_uid:
            continue
        with_time = (path.stat().st_mtime, path, header)
        if best is None or with_time[0] > best[0]:
            best = with_time
    return None if best is None else (best[1], best[2])


def _ghost_input_chunks(body: bytes) -> Iterator[bytes]:
    """The data of every ghost's input chunk in an unpacked body."""

    start = 0
    while True:
        found = body.find(INPUTS_CHUNK, start)
        if found < 0:
            return
        at = found + len(INPUTS_CHUNK)
        if at + 4 > len(body):
            return
        size = int(struct.unpack_from("<I", body, at)[0]) & 0x7FFFFFFF
        if at + 4 + size <= len(body):
            yield body[at + 4 : at + 4 + size]
        start = found + 1


class _Bits:
    """Bits taken from the lowest of each byte up (as the game writes them)."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0
        self.length = len(data) * 8

    def number(self, bits: int) -> int:
        if self.at + bits > self.length:
            raise IndexError
        value = 0
        for index in range(bits):
            position = self.at + index
            if self.data[position >> 3] >> (position & 7) & 1:
                value |= 1 << index
        self.at += bits
        return value

    def bit(self) -> bool:
        return bool(self.number(1))


def decode_inputs(
    data: bytes, ticks: int, version: int, start_ms: int = 0
) -> tuple[list[tuple[int, str, int]], int]:
    """A car's inputs from Trackmania 2020's input bits: (time, kind, value) whenever the
    steering, the gas or the brake changes, and how many respawns there were."""

    if version not in INPUT_VERSIONS:
        raise ReplayError(f"inputs of format {version} are not supported (only Trackmania 2020)")
    state_bits = INPUT_VERSIONS[version]
    bits = _Bits(data)
    started = 0  # 0 not yet, 1 a character, 2 a car
    changes: list[tuple[int, str, int]] = []
    last: dict[str, int] = {}
    respawns = 0
    for tick in range(ticks):
        at_ms = tick * TICK_MS + start_ms
        try:
            if not bits.bit():  # the states changed
                if bits.bit():  # only two of them
                    bits.number(2)
                else:
                    states = bits.number(state_bits)
                    if started == 0:
                        started = states & 3
                        if started == 3:
                            started = 2
                    if states >> 31 & 1 or states >> 33 & 1:
                        respawns += 1
            if not bits.bit():  # the mouse moved
                bits.number(32)
            if started == 2:
                if not bits.bit():  # the car's inputs changed
                    steer = bits.number(8)
                    steer = steer - 256 if steer >= 128 else steer
                    gas, brake = int(bits.bit()), int(bits.bit())
                    for kind, value in (("steer", steer), ("accel", gas), ("brake", brake)):
                        if last.get(kind) != value:
                            changes.append((at_ms, kind, value))
                            last[kind] = value
            elif started == 1 and not bits.bit():  # a character's inputs changed
                bits.number(8)
        except IndexError:
            break  # the game's own files sometimes end a few bits early
    if started != 2:
        raise ReplayError("the replay's inputs are not a car's")
    # What is left after the last record is padding: anything else means the bits were
    # not read the way they were written.
    while bits.at < bits.length:
        if bits.bit():
            raise ReplayError("the replay's inputs could not be read cleanly")
    return changes, respawns


def _inputs_of_chunk(chunk: bytes) -> tuple[list[tuple[int, str, int]], int] | None:
    reader = _Reader(chunk)
    chunk_version = reader.u32()
    count = reader.u32()
    if not 0 < count <= 16:
        return None
    reader_version = reader.u32()
    reader.u32()
    start_ms = 0
    if chunk_version >= 4:
        offset = reader.i32()
        start_ms = 0 if offset == -1 else offset
    ticks = reader.u32()
    data = reader.take(reader.u32())
    if ticks <= 0:
        return None
    return decode_inputs(data, ticks, reader_version, start_ms)


def race_inputs(changes: list[tuple[int, str, int]]) -> tuple[tuple[int, str, int], ...]:
    """The inputs from the race's start (time 0): what was held before the start is held
    at 0, and steering stays within the game's -127 to 127."""

    held: dict[str, int] = {}
    after: list[tuple[int, str, int]] = []
    for at_ms, kind, value in changes:
        if kind == "steer":
            value = max(-STEER_LIMIT, min(STEER_LIMIT, value))
        if at_ms <= 0:
            held[kind] = value
        else:
            after.append((at_ms, kind, value))
    first = [(0, kind, held[kind]) for kind in ("steer", "accel", "brake") if held.get(kind)]
    return tuple(first + after)


def read_replay(path: Path) -> ReplayLap:
    """The lap in a replay file: its map, time and inputs (the first ghost's)."""

    path = Path(path)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ReplayError("the file is too large for a replay")
        data = path.read_bytes()
    except OSError as exc:
        raise ReplayError(f"the replay could not be read: {exc}") from exc
    class_id, user_data, body = read_parts(data)
    if class_id != REPLAY_CLASS:
        raise ReplayError("this Gbx file is not a replay (a .Replay.Gbx file is needed)")
    header = header_of(user_data)
    if header is None:
        raise ReplayError("the replay does not say which map it is of")
    for chunk in _ghost_input_chunks(body):
        try:
            decoded = _inputs_of_chunk(chunk)
        except (ReplayError, struct.error):
            continue
        if decoded is None:
            continue
        changes, respawns = decoded
        return ReplayLap(
            map_uid=header.map_uid,
            map_name=header.map_name,
            time_ms=header.time_ms,
            inputs=race_inputs(changes),
            respawns=respawns,
        )
    raise ReplayError("no car's inputs were found in the replay")


def lap_for_map(path: Path, map_uid: str | None = None) -> ReplayLap:
    """A replay's lap, checked for making a map's reward line: of this map (when its id is
    given), driven in one go (no respawn), and with inputs in it."""

    lap = read_replay(path)
    if map_uid is not None and lap.map_uid != map_uid:
        raise ReplayError(
            f"this replay is of another map ({clean_name(lap.map_name) or lap.map_uid}), "
            "not of the map being added"
        )
    if lap.respawns:
        raise ReplayError(
            f"the lap in this replay has {lap.respawns} respawn"
            f"{'' if lap.respawns == 1 else 's'}; the reward line needs a lap driven in one go"
        )
    if not lap.inputs:
        raise ReplayError("the replay holds no inputs")
    return lap


_FORMAT_CODE = re.compile(r"\$(?:[0-9a-fA-F]{3}|[lhp]\[[^\]]*\]|.)")


def clean_name(name: str) -> str:
    """A map name without the game's colour and style codes ($o, $FFF and so on)."""

    return _FORMAT_CODE.sub("", name).strip()
