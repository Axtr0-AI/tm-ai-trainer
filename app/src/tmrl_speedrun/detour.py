"""A kill block placed by rule on a lap's own approach to its slowest corner.

A league settles on a way round the map in its first minutes and then only polishes it
(2026-11-24, City Hopping: a cut across the first hairpin, 0.7 s slower over the lap than
the sweep round it, and no run left it by itself in 105 minutes). The cut costs its time
where the car has to slow down for it. So the rule looks at nothing but the driver's own
lap:

1. a corner is a dip in the lap's speed: a lowest point that is at least ``min_dip_kmh``
   under the fastest point within ``window_s`` on both sides;
2. corners are ranked by the time the dip costs (the time through it less the time the
   same stretch takes at the speed the car had going in or coming out, the lower one);
3. the box lies along the lap's path from where the car starts to slow to ``share`` of
   the way (in time) to its slowest point, centred on the path and pointing along it.

A fourth step is a choice (``boxes_to_try``): the box may be asked to spare the reward
line, that is, to be the largest box on that approach which ends the lap's own way but
not a car that drives the line.

The driver's own approach to its slowest corner is closed, and nothing else: no line, no
route and no input is given. A league that trains on with the box either finds another
way through, or finishes no lap and the box is dropped. A kill block is not among a
driver's inputs, so a lap that finishes is the same lap with the box taken away: what a
trial hands on is a driver, not a block.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.kill_blocks import CAR_REACH_M, KillBlock, block_entered, read_line_points
from tmrl_speedrun.tracks import MAX_TRACK_ID_LENGTH, valid_track_id

# A league's best-lap path has one row for each twentieth of a second.
PATH_STEP_S = 0.05
MIN_BOX_LENGTH_M = 2.0
# A box that has to spare the reward line is tried at these parts of its share and of its
# width, and the largest that does is taken.
SPARING_PARTS = (1.0, 0.7, 0.5)
LINE_RULES = ("ignore", "first", "only")


class DetourError(ValueError):
    """The rule cannot be applied to this lap or this track."""


@dataclass(frozen=True, slots=True)
class Corner:
    """One dip in a lap's speed; the numbers are rows of the lap's path."""

    lost_s: float
    slowest: int
    start: int
    end: int

    def describe(self, step_s: float = PATH_STEP_S) -> str:
        return (
            f"slows from {self.start * step_s:.2f} s, slowest at {self.slowest * step_s:.2f} s, "
            f"costs {self.lost_s:.2f} s"
        )


def read_path(path: Path) -> np.ndarray:
    """A lap's path (x, y, z a row) as a league writes it to ``best-lap-path.csv``."""

    rows = [
        line.split(",")[:3]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    try:
        points = np.asarray(rows, dtype=float)
    except ValueError as exc:
        raise DetourError(f"{path} is not a lap path: {exc}") from exc
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 40:
        raise DetourError(f"{path} holds no lap path (three numbers a row, 2 s or more)")
    return points


def lap_corners(
    points: np.ndarray,
    *,
    step_s: float = PATH_STEP_S,
    window_s: float = 1.5,
    min_dip_kmh: float = 8.0,
    skip_s: float = 0.8,
) -> list[Corner]:
    """The lap's corners, the costliest first. The first ``skip_s`` are left out (the
    start from standstill is not a corner), and two corners are never closer in time than
    ``window_s``."""

    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    speed = np.convolve(step, np.ones(5) / 5, mode="same") / step_s
    span = int(window_s / step_s)
    found: list[Corner] = []
    for i in range(int(skip_s / step_s), len(speed) - 5):
        lo, hi = max(0, i - span), min(len(speed), i + span + 1)
        if speed[i] > speed[lo:hi].min() + 1e-9:
            continue
        shoulder = min(speed[lo : i + 1].max(), speed[i:hi].max())
        if shoulder - speed[i] < min_dip_kmh / 3.6:
            continue
        a = i
        while a > lo and speed[a - 1] < shoulder:
            a -= 1
        b = i
        while b < hi - 1 and speed[b + 1] < shoulder:
            b += 1
        lost = (b - a + 1) * step_s - float(step[a : b + 1].sum()) / shoulder
        found.append(Corner(lost_s=float(lost), slowest=i, start=a, end=b))
    found.sort(key=lambda corner: corner.lost_s, reverse=True)
    kept: list[Corner] = []
    for corner in found:
        if all(abs(corner.slowest - other.slowest) > span for other in kept):
            kept.append(corner)
    return kept


def block_on_approach(
    points: np.ndarray,
    corner: Corner,
    *,
    name: str,
    share: float = 0.5,
    width_m: float = 16.0,
    height_m: float = 24.0,
) -> KillBlock:
    """The box across the lap's approach to ``corner``. Its direction is written from 0 to
    360, the way the game's own file is read: a negative direction is the same box but
    compares as a changed one."""

    if not 0.0 < share <= 1.0:
        raise DetourError("share must be over 0 and at most 1")
    stop = corner.start + max(1, round((corner.slowest - corner.start) * share))
    stop = min(stop, len(points) - 1)
    first, last = points[corner.start], points[stop]
    length = max(MIN_BOX_LENGTH_M, float(np.linalg.norm((last - first)[[0, 2]])))
    heading = math.degrees(math.atan2(last[0] - first[0], last[2] - first[2])) % 360.0
    centre = (first + last) / 2
    return KillBlock(
        name=name,
        center=(round(float(centre[0]), 3), round(float(centre[1]), 3), round(float(centre[2]), 3)),
        length_m=round(length, 3),
        width_m=float(width_m),
        height_m=float(height_m),
        heading_deg=round(heading, 2) % 360.0,
    )


def path_enters(block: KillBlock, points: np.ndarray | Sequence[Sequence[float]]) -> bool:
    """Whether a car that drove this path would have been ended by the box (counted the
    way a race counts it: the car's reach, and the stretch between two looks)."""

    previous = None
    for point in points:
        if block_entered((block,), point, previous, CAR_REACH_M) is not None:
            return True
        previous = point
    return False


@dataclass(frozen=True, slots=True)
class BoxToTry:
    """A corner and the box to try on it. ``spares_line`` is whether a car that drives the
    reward line would get past the box (``None``: the track has no line to judge by)."""

    corner: Corner
    block: KillBlock
    spares_line: bool | None


def sparing_block(
    points: np.ndarray,
    corner: Corner,
    line: np.ndarray,
    *,
    name: str,
    share: float = 0.5,
    width_m: float = 16.0,
    height_m: float = 24.0,
) -> KillBlock | None:
    """The largest box on the approach to ``corner`` that ends the lap's own way but not a
    car driving the reward line. The share and the width are each tried whole, at 0.7 and
    at half (``SPARING_PARTS``). ``None`` when every size ends a car on the line: the
    corner is on the line's own way, and there is nothing the line knows to go round to."""

    best: KillBlock | None = None
    for share_part in SPARING_PARTS:
        for width_part in SPARING_PARTS:
            block = block_on_approach(
                points, corner, name=name, share=share * share_part,
                width_m=width_m * width_part, height_m=height_m,
            )  # fmt: skip
            if not path_enters(block, points) or path_enters(block, line):
                continue
            if best is None or block.length_m * block.width_m > best.length_m * best.width_m:
                best = block
    return best


def boxes_to_try(
    points: np.ndarray,
    line: np.ndarray | None,
    *,
    name: str,
    share: float = 0.5,
    width_m: float = 16.0,
    height_m: float = 24.0,
    line_rule: str = "ignore",
) -> list[BoxToTry]:
    """The lap's corners in the order they are tried, each with its box.

    ``"ignore"``: the costliest corner first, each with the box as asked for (the rule as
    first built); whether the box spares the line is only reported. ``"first"``: corners
    that have a box sparing the reward line come first (the costliest first, each with
    that box, see ``sparing_block``), then the others with the box as asked for.
    ``"only"``: only the former.

    Why the line counts: the reward pays for the way the line goes. A box that ends a car
    on the line closes the one way the driver is paid to take; and a driver whose own way
    lies close to a better one loses both to a box sized for its own (City Hopping,
    2026-11-24: an in-between line, 0.6 s slower than the sweep, whose box as first built
    ended the sweep's laps too; a box that spares the line did not). A line that itself
    takes a slow way is no guide: there ``"first"`` still gets to the boxes on it."""

    if line_rule not in LINE_RULES:
        raise DetourError(f"line rule must be one of {', '.join(LINE_RULES)}")
    known = line if line is not None and len(line) >= 2 else None
    if line_rule == "only" and known is None:
        raise DetourError("the track has no reward line to judge a box by")
    sparing: list[BoxToTry] = []
    others: list[BoxToTry] = []
    for corner in lap_corners(points):
        asked = block_on_approach(
            points, corner, name=name, share=share, width_m=width_m, height_m=height_m
        )
        if known is None:
            others.append(BoxToTry(corner, asked, None))
        elif line_rule == "ignore":
            others.append(BoxToTry(corner, asked, not path_enters(asked, known)))
        else:
            small = sparing_block(
                points, corner, known, name=name, share=share, width_m=width_m, height_m=height_m
            )
            if small is not None:
                sparing.append(BoxToTry(corner, small, True))
            elif line_rule == "first":
                others.append(BoxToTry(corner, asked, False))
    return sparing + others


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def trial_track_id(base_id: str, queue: str, entry: str, number: int) -> str:
    """The id of a trial's copy of a track: the base track, the queue, the entry and the
    trial's number, as a track id may be written and no longer than one may be. The queue,
    the entry and the number are what tells two copies apart, so the base track's name is
    cut first; if that is not enough, the rest is cut and a short hash added."""

    tail = _slug(f"{queue}-{entry}-d{number}")
    head = _slug(base_id)[: max(MAX_TRACK_ID_LENGTH - len(tail) - 1, 0)].strip("-")
    if head and len(tail) + len(head) + 1 <= MAX_TRACK_ID_LENGTH:
        return f"{head}-{tail}"
    if len(tail) <= MAX_TRACK_ID_LENGTH:
        return tail
    digest = hashlib.sha1(tail.encode("utf-8")).hexdigest()[:8]
    return f"{tail[: MAX_TRACK_ID_LENGTH - 9].strip('-')}-{digest}"


def detour_track(
    tracks_root: Path, base_id: str, new_id: str, block: KillBlock, *, note: str
) -> dict[str, Any]:
    """Make a copy of a track (its record and its line file) with one more kill block; the
    base track's own blocks are kept. Refuses when the copy exists. Returns the record."""

    if not valid_track_id(new_id):
        raise DetourError(f"'{new_id}' is not a track id (a league would refuse it)")
    target = tracks_root / new_id
    if target.exists():
        raise DetourError(f"track '{new_id}' is there already")
    try:
        record = json.loads((tracks_root / base_id / "track.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DetourError(f"cannot read track '{base_id}': {exc}") from exc
    line = Path(str(record["centerline"])).name
    if not (tracks_root / base_id / line).is_file():
        raise DetourError(f"track '{base_id}' has no line file {line}")
    blocks = list(record.get("kill_blocks") or [])
    if any(str(old.get("name")) == block.name for old in blocks):
        raise DetourError(f"track '{base_id}' has a kill block named '{block.name}' already")
    target.mkdir(parents=True)
    shutil.copyfile(tracks_root / base_id / line, target / line)
    record["id"] = new_id
    record["name"] = f"{record.get('name', base_id)} ({note})"
    record["centerline"] = f"tracks/{new_id}/{line}"
    record["kill_blocks"] = [*blocks, block.to_json()]
    (target / "track.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def line_points_inside(block: KillBlock, line: np.ndarray) -> int:
    """How many points of a reward line lie in the box. Not a veto, a fact to report: a
    box on the line itself closes the way the line goes, and the driver has to find one
    the line does not know."""

    return sum(1 for point in line if block.contains(point, CAR_REACH_M))


def track_line(tracks_root: Path, track_id: str) -> np.ndarray | None:
    """A track's reward line (x, y, z a row), or ``None`` when it cannot be read."""

    try:
        record = json.loads((tracks_root / track_id / "track.json").read_text(encoding="utf-8"))
        name = Path(str(record["centerline"])).name
    except (OSError, ValueError, KeyError):
        return None
    points = read_line_points(tracks_root / track_id / name)
    return np.asarray(points, dtype=float) if points else None


def box_and_line(block: KillBlock, line: np.ndarray | None) -> dict[str, Any]:
    """Where the box lies against the reward line: how many of the line's points are in
    it, and how far its middle is from the line (on the map, heights left out). On City
    Hopping the box that worked was 20 m from the line with none of its points inside:
    the driver had left the line's way there. Reported with every trial, to learn whether
    that tells a box worth trying from one that only closes the road."""

    if line is None or len(line) == 0:
        return {}
    gap = np.linalg.norm(line[:, [0, 2]] - np.asarray(block.center)[[0, 2]], axis=1).min()
    return {
        "points_inside": line_points_inside(block, line),
        "centre_to_line_m": round(float(gap), 1),
    }


# ----------------------------------------------------------------------------------------
# A box where the lap leaves the map's line (Hilly Descent, 2026-11-29: the AI's cut jump
# went up to 29 m from the player's line; the player's box on it, 24 x 38 m in the middle of
# the cut and sparing the line, took the league from 18.237 s to 18.030 s, past the
# player's PB). The rule: on the ground, as far from the line as the stretch goes, the
# largest box that the line misses with room to spare, lying along the lap. A review (same
# day) proposed the earliest point after the turn-off instead; a box there is small, as the
# line is near, and is passed by turning off a little later; the boxes that moved a driver
# (City Hopping, Hilly Descent) were large ones.
# ----------------------------------------------------------------------------------------

DEPARTURE_OFF_M = 15.0  # a stretch this far from the line ...
DEPARTURE_MIN_S = 0.5  # ... for this long is a way of the lap's own
DEPARTURE_CLEARANCE_M = 2.0  # room between the box and the line, past the car's reach
# (length, width) tried in turn, the largest first; length runs along the lap.
DEPARTURE_SIZES_M = (
    (15.0, 40.0),
    (15.0, 32.0),
    (15.0, 24.0),
    (15.0, 16.0),
    (10.5, 11.2),
    (7.5, 8.0),
)
DEPARTURE_HEIGHT_M = 12.0
# A car in the air falls: its height's second difference from row to row is -g dt^2.
FALL_PER_ROW = -9.81 * PATH_STEP_S**2
AIR_TOLERANCE = 0.008


@dataclass(frozen=True, slots=True)
class LineDeparture:
    """A stretch of a lap away from the map's line (rows of the lap) and the box for it
    (``None`` when no box fits off the line)."""

    start: int
    end: int
    worst: int
    worst_m: float
    block: KillBlock | None

    def describe(self, step_s: float = PATH_STEP_S) -> str:
        return (
            f"off the line {self.start * step_s:.1f}-{self.end * step_s:.1f} s, "
            f"up to {self.worst_m:.0f} m"
        )


def line_distances(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Each point's distance from the line seen from above (the line's segments)."""

    a, b = line[:-1][:, [0, 2]], line[1:][:, [0, 2]]
    d = b - a
    lengths = np.maximum((d * d).sum(axis=1), 1e-12)
    out = np.empty(len(points))
    for row, point in enumerate(points[:, [0, 2]]):
        t = np.clip(((point - a) * d).sum(axis=1) / lengths, 0.0, 1.0)
        out[row] = np.sqrt((((a + t[:, None] * d) - point) ** 2).sum(axis=1)).min()
    return out


def airborne(points: np.ndarray, row: int) -> bool:
    """Whether the car is in the air at ``row``: its height falls as a thrown thing does
    over the rows around it."""

    if row < 3 or row + 3 >= len(points):
        return False
    y = points[row - 3 : row + 4, 1]
    second = y[2:] - 2 * y[1:-1] + y[:-2]
    return bool(np.all(np.abs(second - FALL_PER_ROW) < AIR_TOLERANCE))


def box_at(
    points: np.ndarray, row: int, *, name: str, length_m: float, width_m: float, height_m: float
) -> KillBlock:
    """A box centred on the lap at ``row``, lying along the way the lap goes there."""

    ahead = points[min(row + 3, len(points) - 1)]
    behind = points[max(row - 3, 0)]
    heading = math.degrees(math.atan2(ahead[0] - behind[0], ahead[2] - behind[2])) % 360.0
    centre = points[row]
    return KillBlock(
        name=name,
        center=(round(float(centre[0]), 3), round(float(centre[1]), 3), round(float(centre[2]), 3)),
        length_m=round(length_m, 3),
        width_m=round(width_m, 3),
        height_m=float(height_m),
        heading_deg=round(heading, 2) % 360.0,
    )


def departure_box(
    points: np.ndarray, line: np.ndarray, rows: Sequence[int], *, name: str
) -> KillBlock | None:
    """The box for a stretch away from the line: for each size (``DEPARTURE_SIZES_M``, the
    largest first) the first of ``rows`` (the furthest from the line first) on the ground
    where it fits. It fits when the lap drives into it and the line misses it by
    ``DEPARTURE_CLEARANCE_M`` more than a car's reach."""

    room = DEPARTURE_CLEARANCE_M
    grounded = [row for row in rows if not airborne(points, row)]
    for length, width in DEPARTURE_SIZES_M:
        for row in grounded:
            block = box_at(
                points, row, name=name, length_m=length, width_m=width,
                height_m=DEPARTURE_HEIGHT_M,
            )  # fmt: skip
            wider = KillBlock(
                name=name, center=block.center, length_m=block.length_m + 2 * room,
                width_m=block.width_m + 2 * room, height_m=block.height_m + 2 * room,
                heading_deg=block.heading_deg,
            )  # fmt: skip
            if path_enters(block, points) and not path_enters(wider, line):
                return block
    return None


def line_departures(
    points: np.ndarray,
    line: np.ndarray | None,
    *,
    name: str = "Detour block",
    off_m: float = DEPARTURE_OFF_M,
    min_s: float = DEPARTURE_MIN_S,
) -> list[LineDeparture]:
    """The stretches where the lap goes its own way, more than ``off_m`` from the line for
    ``min_s`` or longer, each with the box that would close it and spare the line
    (``departure_box``)."""

    if line is None or len(line) < 2:
        raise DetourError("the track has no reward line to compare the lap with")
    distances = line_distances(points, line)
    found: list[LineDeparture] = []
    start: int | None = None
    for row, distance in enumerate([*distances.tolist(), 0.0]):
        if distance > off_m and start is None:
            start = row
        elif distance <= off_m and start is not None:
            end = row - 1
            if (end - start + 1) * PATH_STEP_S >= min_s:
                # Furthest from the line first; among rows as far (to 0.1 m), the middle of
                # the stretch first: at its ends the lap still turns, and a box lies crooked.
                rows = sorted(
                    range(start, end + 1),
                    key=lambda at: (-round(float(distances[at]), 1), abs(2 * at - start - end)),
                )
                worst = rows[0]
                block = departure_box(points, line, rows, name=name)
                found.append(LineDeparture(start, end, worst, float(distances[worst]), block))
            start = None
    return found
