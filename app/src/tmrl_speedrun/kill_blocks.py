"""Kill blocks: boxes on a map that the player does not want the AI to drive through.

A kill block is the player's way to rule a route out. In headless training a car that
enters one has its race ended there, with the penalty of a crash, so the driver learns to
keep out and has to find and learn another way round by its own driving. Nothing here says
where to drive, only where not to.

A block is a box: its centre, how long, wide and high it is, and which way its length
points (a compass angle about the vertical axis, so a block can lie along a road that runs
at any angle). Blocks are kept in the track's record (``track.json``: ``"kill_blocks"``)
and apply the next time training on that map starts.

The game itself knows nothing of them: they exist only in training. The Openplanet plugin
``TMRLKillBlocks`` draws them in the game and lets the player drag and size them there; the
control panel keeps that plugin's file and the track's record the same (see the end of this
file).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_KILL_BLOCKS = 32
# Sizes a block may have, in metres: smaller than a car is no use, and a block as large as
# a map is a mistake.
MIN_SIZE_M = 2.0
MAX_SIZE_M = 2000.0
# A block placed at the car: this size, lying along the way the car faces, reaching this
# far under the car (so that the road the car stands on is inside it).
DEFAULT_LENGTH_M = 32.0
DEFAULT_WIDTH_M = 32.0
DEFAULT_HEIGHT_M = 16.0
UNDER_CAR_M = 3.0


class KillBlockError(ValueError):
    """A kill block's record is not usable."""


@dataclass(frozen=True, slots=True)
class KillBlock:
    """One box. ``heading_deg`` is the direction its length points, turning about the
    vertical (y) axis: 0 along +z, 90 along +x."""

    name: str
    center: tuple[float, float, float]
    length_m: float
    width_m: float
    height_m: float
    heading_deg: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise KillBlockError("a kill block needs a name")
        if len(self.center) != 3 or not all(_is_number(value) for value in self.center):
            raise KillBlockError(f"kill block '{self.name}': the centre must be three numbers")
        for label, value in (
            ("length", self.length_m), ("width", self.width_m), ("height", self.height_m),
        ):  # fmt: skip
            if not _is_number(value) or not MIN_SIZE_M <= value <= MAX_SIZE_M:
                raise KillBlockError(
                    f"kill block '{self.name}': the {label} must be from {MIN_SIZE_M:g} to "
                    f"{MAX_SIZE_M:g} m"
                )
        if not _is_number(self.heading_deg):
            raise KillBlockError(f"kill block '{self.name}': the direction must be a number")

    def contains(self, position: Sequence[float], margin: float = 0.0) -> bool:
        """Whether a point (x, y, z) is inside the box. ``margin`` widens the box by that
        much along its length and width (not its height), which is how a car's body is
        counted and not only its middle."""

        dx = float(position[0]) - self.center[0]
        dy = float(position[1]) - self.center[1]
        dz = float(position[2]) - self.center[2]
        if abs(dy) > self.height_m / 2:
            return False
        angle = math.radians(self.heading_deg)
        along = dx * math.sin(angle) + dz * math.cos(angle)
        across = dx * math.cos(angle) - dz * math.sin(angle)
        return abs(along) <= self.length_m / 2 + margin and abs(across) <= self.width_m / 2 + margin

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "center": [round(float(value), 3) for value in self.center],
            "length_m": round(float(self.length_m), 3),
            "width_m": round(float(self.width_m), 3),
            "height_m": round(float(self.height_m), 3),
            "heading_deg": round(float(self.heading_deg), 2),
        }

    @classmethod
    def from_json(cls, raw: Any) -> KillBlock:
        if not isinstance(raw, dict):
            raise KillBlockError("a kill block record must be an object")
        try:
            center = raw["center"]
            if not isinstance(center, (list, tuple)) or len(center) != 3:
                raise KillBlockError("a kill block's centre must be three numbers")
            return cls(
                name=str(raw["name"]),
                center=(_number(center[0]), _number(center[1]), _number(center[2])),
                length_m=_number(raw["length_m"]),
                width_m=_number(raw["width_m"]),
                height_m=_number(raw["height_m"]),
                heading_deg=_number(raw.get("heading_deg", 0.0)),
            )
        except KeyError as exc:
            raise KillBlockError(f"a kill block record has no {exc.args[0]!r}") from exc


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: Any) -> float:
    if not _is_number(value):
        raise KillBlockError(f"{value!r} is not a number")
    return float(value)


def kill_blocks_from_json(raw: Any) -> tuple[KillBlock, ...]:
    """A track record's ``kill_blocks`` entry (``None`` when it has none)."""

    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise KillBlockError("kill_blocks must be a list")
    if len(raw) > MAX_KILL_BLOCKS:
        raise KillBlockError(f"a map can have at most {MAX_KILL_BLOCKS} kill blocks")
    blocks = tuple(KillBlock.from_json(entry) for entry in raw)
    names = [block.name for block in blocks]
    if len(set(names)) != len(names):
        raise KillBlockError("two kill blocks have the same name")
    return blocks


# A car is more than its middle point: its body reaches about this far to either side.
# A block counts as entered when the body touches it, which is what it looks like in the
# game. Only sideways and lengthways: a block that ends under a road does not reach up to
# the cars on it.
CAR_REACH_M = 1.2
# Between two looks at the car (a twentieth of a second apart in training) a fast car moves
# several metres, so the stretch between them is looked at too, in steps this long.
# (Measured 2026-11-14: a lap at 286 km/h, 4 m between looks, cut 0.8 m through a block's
# corner between two looks, was 0.17 m outside at the nearer one, and was not ended.)
SWEEP_STEP_M = 0.5
MAX_SWEEP_STEPS = 40


def block_entered(
    blocks: Iterable[KillBlock],
    position: Sequence[float],
    previous: Sequence[float] | None = None,
    margin: float = 0.0,
) -> KillBlock | None:
    """The first block the car is in, or ``None``. With ``previous`` (where the car was at
    the last look) the straight stretch from there to ``position`` is checked as well, so a
    block cannot be cut through between two looks. ``margin`` is the car's reach."""

    blocks = tuple(blocks)
    if not blocks:
        return None
    here = (float(position[0]), float(position[1]), float(position[2]))
    points = [here]
    if previous is not None:
        before = (float(previous[0]), float(previous[1]), float(previous[2]))
        steps = min(MAX_SWEEP_STEPS, math.ceil(math.dist(before, here) / SWEEP_STEP_M))
        # In the order driven, so the block reported is the first one reached.
        points = [
            tuple(a + (b - a) * step / steps for a, b in zip(before, here, strict=True))
            for step in range(1, steps)
        ] + [here]
    for point in points:
        for block in blocks:
            if block.contains(point, margin):
                return block
    return None


def heading_of(forward: Sequence[float]) -> float:
    """The compass angle (0 along +z, 90 along +x) a forward vector points, from 0 to 360."""

    return math.degrees(math.atan2(float(forward[0]), float(forward[2]))) % 360.0


def block_at_car(
    name: str,
    position: Sequence[float],
    forward: Sequence[float],
    *,
    length_m: float = DEFAULT_LENGTH_M,
    width_m: float = DEFAULT_WIDTH_M,
    height_m: float = DEFAULT_HEIGHT_M,
) -> KillBlock:
    """A block around where the car is, lying along the way it faces. It reaches a little
    under the car and the rest of its height above it."""

    return KillBlock(
        name=name,
        center=(
            float(position[0]),
            float(position[1]) - UNDER_CAR_M + height_m / 2,
            float(position[2]),
        ),
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        heading_deg=round(heading_of(forward), 1),
    )


def next_block_name(blocks: Iterable[KillBlock]) -> str:
    taken = {block.name for block in blocks}
    number = 1
    while f"Block {number}" in taken:
        number += 1
    return f"Block {number}"


def line_inside(block: KillBlock, points: Iterable[Sequence[float]]) -> int:
    """How many of a line's points lie inside the block. The reward line is the route the
    map's progress is measured along, so a block over it ends every race that follows it."""

    return sum(1 for point in points if block.contains(point))


def block_corners(block: KillBlock) -> list[tuple[float, float]]:
    """The four corners of a block seen from above, as (x, z), in drawing order."""

    angle = math.radians(block.heading_deg)
    along = (math.sin(angle) * block.length_m / 2, math.cos(angle) * block.length_m / 2)
    across = (math.cos(angle) * block.width_m / 2, -math.sin(angle) * block.width_m / 2)
    x, _y, z = block.center
    return [
        (x + sign_a * along[0] + sign_b * across[0], z + sign_a * along[1] + sign_b * across[1])
        for sign_a, sign_b in ((1, 1), (1, -1), (-1, -1), (-1, 1))
    ]


def read_line_points(path: Path) -> list[tuple[float, float, float]]:
    """The points (x, y, z) of a reward line file (its first three columns; lines that
    start with ``#`` are notes); empty when it cannot be read."""

    points: list[tuple[float, float, float]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return points
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split(",")
        try:
            points.append((float(cells[0]), float(cells[1]), float(cells[2])))
        except (ValueError, IndexError):
            continue
    return points


# --------------------------------------------------------------------------------------
# Where the car is in the game
# --------------------------------------------------------------------------------------


class CarPoseError(RuntimeError):
    """The car's position could not be read from the game."""


@dataclass(frozen=True, slots=True)
class CarPose:
    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    map_uid_fingerprint: int


def read_car_pose(*, client: Any | None = None, timeout_s: float = 3.0) -> CarPose:
    """Where the car is in the game right now and which way it faces, from the telemetry
    plugin. Only one program can read that telemetry at a time, so this must not be called
    while a live session or a lap recording is reading it."""

    from tmrl_speedrun.bridge.client import SocketTelemetryClient, TelemetryDisconnected
    from tmrl_speedrun.lap_recorder import BRIDGE_HOST, BRIDGE_PORT

    if client is None:
        client = SocketTelemetryClient(
            BRIDGE_HOST, BRIDGE_PORT, connect_timeout_s=1.0, read_timeout_s=1.0
        )
    deadline = time.monotonic() + timeout_s
    try:
        try:
            client.connect()
        except TelemetryDisconnected as exc:
            raise CarPoseError(
                "the game's telemetry plugin (TMRLSpeedrunBridge) is not answering: start "
                "the game and load the map"
            ) from exc
        while time.monotonic() < deadline:
            try:
                frame = client.read()
            except TimeoutError:
                continue
            except (TelemetryDisconnected, ValueError) as exc:
                raise CarPoseError("the game's telemetry stopped") from exc
            if frame.valid:
                x, y, z = frame.position
                fx, fy, fz = frame.forward
                return CarPose(
                    (float(x), float(y), float(z)),
                    (float(fx), float(fy), float(fz)),
                    int(frame.map_uid_fingerprint),
                )
        raise CarPoseError("the game sent no car position: be in a race on the map, not in a menu")
    finally:
        client.close()


# --------------------------------------------------------------------------------------
# For the editor in the control panel
# --------------------------------------------------------------------------------------

# What the editor shows for a block, in order: the field and its label.
FORM_FIELDS = (
    ("name", "Name"),
    ("x", "Centre X"),
    ("y", "Centre Y (height)"),
    ("z", "Centre Z"),
    ("length", "Length (m)"),
    ("width", "Width (m)"),
    ("height", "Height (m)"),
    ("heading", "Direction (degrees)"),
)


def form_values(block: KillBlock) -> dict[str, str]:
    """A block as the texts the editor shows."""

    return {
        "name": block.name,
        "x": f"{block.center[0]:.1f}",
        "y": f"{block.center[1]:.1f}",
        "z": f"{block.center[2]:.1f}",
        "length": f"{block.length_m:g}",
        "width": f"{block.width_m:g}",
        "height": f"{block.height_m:g}",
        "heading": f"{block.heading_deg:g}",
    }


def block_from_form(values: dict[str, str]) -> KillBlock:
    """The block the editor's texts describe; ``KillBlockError`` says what is wrong."""

    labels = dict(FORM_FIELDS)
    numbers: dict[str, float] = {}
    for field in ("x", "y", "z", "length", "width", "height", "heading"):
        text = str(values.get(field, "")).strip().replace(",", ".")
        try:
            numbers[field] = float(text)
        except ValueError:
            raise KillBlockError(f"{labels[field]}: '{text}' is not a number") from None
    return KillBlock(
        name=str(values.get("name", "")).strip(),
        center=(numbers["x"], numbers["y"], numbers["z"]),
        length_m=numbers["length"],
        width_m=numbers["width"],
        height_m=numbers["height"],
        heading_deg=numbers["heading"] % 360.0,
    )


def line_warnings(
    blocks: Iterable[KillBlock], line: Sequence[Sequence[float]], spacing_m: float = 4.0
) -> list[str]:
    """A warning for each block the map's reward line passes through. The line is the
    route progress is measured along (the lap the map was set up from), so a block over it
    ends every race that follows it."""

    warnings = []
    for block in blocks:
        inside = line_inside(block, line)
        if inside:
            warnings.append(
                f"'{block.name}' covers about {inside * spacing_m:.0f} m of the map's own "
                "line (the lap it was set up from): races that follow the line would end there."
            )
    return warnings


@dataclass(frozen=True, slots=True)
class PlanView:
    """Fits a set of (x, z) points into a drawing ``width`` by ``height`` pixels, seen from
    above with the same scale both ways: +x to the right, +z down."""

    min_x: float
    min_z: float
    scale: float
    offset_x: float
    offset_y: float

    @classmethod
    def fit(
        cls, points: Iterable[tuple[float, float]], width: float, height: float, margin: float = 24
    ) -> PlanView:
        found = list(points)
        xs, zs = zip(*found, strict=True) if found else ((0.0,), (0.0,))
        min_x, max_x, min_z, max_z = min(xs), max(xs), min(zs), max(zs)
        span_x, span_z = max(max_x - min_x, 1.0), max(max_z - min_z, 1.0)
        scale = min((width - 2 * margin) / span_x, (height - 2 * margin) / span_z)
        return cls(
            min_x,
            min_z,
            scale,
            (width - span_x * scale) / 2,
            (height - span_z * scale) / 2,
        )

    def place(self, x: float, z: float) -> tuple[float, float]:
        return (
            self.offset_x + (x - self.min_x) * self.scale,
            self.offset_y + (z - self.min_z) * self.scale,
        )

    def unplace(self, px: float, py: float) -> tuple[float, float]:
        """The map's (x, z) under a point of the drawing: ``place`` the other way round."""

        return (
            self.min_x + (px - self.offset_x) / self.scale,
            self.min_z + (py - self.offset_y) / self.scale,
        )


def block_on_map(
    name: str,
    x: float,
    z: float,
    path: Sequence[Sequence[float]],
    *,
    length_m: float = DEFAULT_LENGTH_M,
    width_m: float = DEFAULT_WIDTH_M,
    height_m: float = DEFAULT_HEIGHT_M,
) -> KillBlock | None:
    """A block at a spot picked on the map from above, with no car to read: its height and
    the way it lies come from the nearest point of ``path`` (the map's line, or a lap's
    path), so it sits on the road there and lies along it. None without a path of at least
    two points to take them from."""

    points = [tuple(float(value) for value in point[:3]) for point in path]
    if len(points) < 2:
        return None
    nearest = min(
        range(len(points)), key=lambda i: (points[i][0] - x) ** 2 + (points[i][2] - z) ** 2
    )
    before = points[max(nearest - 1, 0)]
    after = points[min(nearest + 1, len(points) - 1)]
    forward = (after[0] - before[0], 0.0, after[2] - before[2])
    if forward[0] == 0.0 and forward[2] == 0.0:
        forward = (0.0, 0.0, 1.0)
    return block_at_car(
        name, (x, points[nearest][1], z), forward,
        length_m=length_m, width_m=width_m, height_m=height_m,
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# The blocks as the game plugin shows them
# --------------------------------------------------------------------------------------

# The Openplanet plugin ``TMRLKillBlocks`` draws a map's blocks in the game and lets the
# player move and size them there. It keeps them in its storage folder, one file per map;
# the control panel keeps that file and the track's record the same, whichever of the two
# was changed last.
GAME_PLUGIN = "TMRLKillBlocks"


def openplanet_home() -> Path:
    """Openplanet's own folder (in the player's home on Windows, in the game's Wine folder on
    Linux); it is there once the game has run with Openplanet installed."""

    from tmrl_speedrun.game_folders import game_folders

    found = game_folders().openplanet
    return found if found is not None else Path.home() / "OpenplanetNext"


def game_file(map_uid: str, storage: Path | None = None) -> Path:
    """The file the game plugin keeps a map's blocks in."""

    root = storage or openplanet_home() / "PluginStorage" / GAME_PLUGIN
    return root / f"{map_uid}.json"


def read_game_blocks(path: Path) -> tuple[KillBlock, ...] | None:
    """The blocks in the game plugin's file; ``None`` when there is no usable file. A
    block the plugin wrote that is not usable (a size out of range) is left out, and two
    blocks with one name get different names."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entries = raw.get("blocks") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        return None
    blocks: list[KillBlock] = []
    taken: set[str] = set()
    for entry in entries[:MAX_KILL_BLOCKS]:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip() or next_block_name(blocks)
        base, number = name, 2
        while name in taken:
            name, number = f"{base} ({number})", number + 1
        try:
            block = KillBlock(
                name=name,
                center=(_number(entry["x"]), _number(entry["y"]), _number(entry["z"])),
                length_m=_number(entry["length_m"]),
                width_m=_number(entry["width_m"]),
                height_m=_number(entry["height_m"]),
                heading_deg=_number(entry.get("heading_deg", 0.0)) % 360.0,
            )
        except (KeyError, KillBlockError):
            continue
        taken.add(name)
        blocks.append(block)
    return tuple(blocks)


def write_game_blocks(path: Path, map_uid: str, blocks: Iterable[KillBlock]) -> None:
    """Write the game plugin's file for a map."""

    record = {
        "schema_version": 1,
        "map_uid": map_uid,
        "blocks": [
            {
                "name": block.name,
                "x": round(block.center[0], 3),
                "y": round(block.center[1], 3),
                "z": round(block.center[2], 3),
                "length_m": round(block.length_m, 3),
                "width_m": round(block.width_m, 3),
                "height_m": round(block.height_m, 3),
                "heading_deg": round(block.heading_deg, 2),
            }
            for block in blocks
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(path)


def same_blocks(first: Sequence[KillBlock], second: Sequence[KillBlock]) -> bool:
    """Whether two lists are the same blocks, to the centimetre (the game keeps numbers
    less exactly than the record does)."""

    if len(first) != len(second):
        return False
    for a, b in zip(first, second, strict=True):
        numbers_a = (*a.center, a.length_m, a.width_m, a.height_m, a.heading_deg)
        numbers_b = (*b.center, b.length_m, b.width_m, b.height_m, b.heading_deg)
        if a.name != b.name or any(
            abs(x - y) > 0.02 for x, y in zip(numbers_a, numbers_b, strict=True)
        ):
            return False
    return True


def same_place(first: KillBlock, second: KillBlock) -> bool:
    """Whether two blocks cover the same box, to the centimetre, whatever they are called."""

    numbers_a = (*first.center, first.length_m, first.width_m, first.height_m, first.heading_deg)
    numbers_b = (
        *second.center, second.length_m, second.width_m, second.height_m, second.heading_deg
    )  # fmt: skip
    return all(abs(x - y) <= 0.02 for x, y in zip(numbers_a, numbers_b, strict=True))


def laps_still_allowed(recorded: Sequence[KillBlock], current: Sequence[KillBlock]) -> bool:
    """Whether every lap driven under ``recorded`` is still a lap under ``current``.

    True when each block there is now was there then, in the same place and size. Taking a
    block away allows every old lap; a new, moved or resized block may lie on one.
    """

    return all(any(same_place(block, old) for old in recorded) for block in current)


def block_on_path(
    blocks: Sequence[KillBlock], path: Sequence[tuple[float, float, float]]
) -> KillBlock | None:
    """The first block a driven path passes through (counting the car's body), or None."""

    previous: tuple[float, float, float] | None = None
    for position in path:
        block = block_entered(blocks, position, previous=previous, margin=CAR_REACH_M)
        if block is not None:
            return block
        previous = position
    return None


def sync_with_game(
    blocks: Sequence[KillBlock],
    record_changed_at: float,
    path: Path,
    map_uid: str,
    *,
    write: bool = True,
) -> tuple[str, tuple[KillBlock, ...]]:
    """Make the game plugin's file and a track's blocks the same.

    ``blocks`` are the track's and ``record_changed_at`` when its record was last written.
    Returns what happened and the blocks that now hold: ``"same"``, ``"to_game"`` (the
    file was written from the track's) or ``"from_game"`` (the file is newer: the caller
    must put the returned blocks in the track's record). With ``write`` off the file is
    only read (a PC without Openplanet gets no folder of Openplanet's made for it).
    """

    blocks = tuple(blocks)
    in_game = read_game_blocks(path)
    if in_game is None:
        if blocks and write:
            write_game_blocks(path, map_uid, blocks)
            return "to_game", blocks
        return "same", blocks
    if same_blocks(blocks, in_game):
        return "same", blocks
    try:
        game_changed_at = path.stat().st_mtime
    except OSError:
        game_changed_at = 0.0
    if game_changed_at > record_changed_at:
        return "from_game", in_game
    if not write:
        return "same", blocks
    write_game_blocks(path, map_uid, blocks)
    return "to_game", blocks
