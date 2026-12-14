"""A finished lap as the control panel draws it: where the car went and how fast.

A run keeps the path of its fastest lap, one row (x, y, z) per decision
(``best-lap-path.csv``). Speed is not stored: it is worked out from how far apart the rows
are. Nothing here draws; the panel's widgets do, from what these functions return.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from tmrl_speedrun.forever_monitor import DECISION_PERIOD_S
from tmrl_speedrun.kill_blocks import read_line_points

Point = tuple[float, float, float]

# Positions are stored to the centimetre, which is 0.7 km/h from one row to the next;
# averaging this many rows takes that jitter out without moving a corner.
SMOOTH_ROWS = 5
# A slow point is a dip at least this far below the fastest point near it.
SLOW_DROP_KMH = 8.0
SLOW_WINDOW_S = 1.5
SLOW_AFTER_S = 0.8  # the standing start is not a corner
SLOW_APART_S = 1.0
# Slow to fast: one colour family that gets lighter with speed, so a dark stretch of the
# line is a slow one on the panel's dark background.
SPEED_RAMP = ("#b5391b", "#e8662a", "#ff9a4a", "#ffc97a", "#fff1cf")
SPEED_STEPS = 14


@dataclass(frozen=True, slots=True)
class SlowPoint:
    index: int
    time_s: float
    speed_kmh: float
    drop_kmh: float  # below the fastest point within the window either side


@dataclass(frozen=True, slots=True)
class LapPicture:
    """One lap: its points and the speed at each."""

    points: tuple[Point, ...]
    speeds_kmh: tuple[float, ...]
    period_s: float = DECISION_PERIOD_S

    @property
    def seconds(self) -> float:
        return (len(self.points) - 1) * self.period_s

    @property
    def length_m(self) -> float:
        return sum(math.dist(a, b) for a, b in pairwise(self.points))

    @property
    def top_kmh(self) -> float:
        return max(self.speeds_kmh)

    @property
    def slowest_kmh(self) -> float:
        """The slowest the car gets once it is under way."""

        after = round(SLOW_AFTER_S / self.period_s)
        moving = self.speeds_kmh[after:] or self.speeds_kmh
        return min(moving)

    def speed_trace(self) -> list[tuple[float, float]]:
        """(seconds into the lap, km/h) for a chart."""

        return [(index * self.period_s, speed) for index, speed in enumerate(self.speeds_kmh)]

    def slow_points(self, limit: int = 4) -> list[SlowPoint]:
        """The lap's slow points, the deepest dips first, at most ``limit`` of them and no
        two within a second of each other."""

        speeds = self.speeds_kmh
        window = max(1, round(SLOW_WINDOW_S / self.period_s))
        first = round(SLOW_AFTER_S / self.period_s)
        found: list[SlowPoint] = []
        for index in range(max(first, 1), len(speeds) - 1):
            here = speeds[index]
            if here > speeds[index - 1] or here >= speeds[index + 1]:
                continue  # not the bottom of a dip
            near = speeds[max(0, index - window) : index + window + 1]
            if here > min(near):
                continue  # a deeper point is close by
            drop = max(near) - here
            if drop >= SLOW_DROP_KMH:
                found.append(SlowPoint(index, index * self.period_s, here, drop))
        found.sort(key=lambda point: -point.drop_kmh)
        kept: list[SlowPoint] = []
        for point in found:
            if all(abs(point.time_s - other.time_s) >= SLOW_APART_S for other in kept):
                kept.append(point)
            if len(kept) >= limit:
                break
        return sorted(kept, key=lambda point: point.index)


def lap_speeds(points: Sequence[Point], period_s: float = DECISION_PERIOD_S) -> list[float]:
    """Speed in km/h at each point, smoothed over ``SMOOTH_ROWS`` rows."""

    if len(points) < 2:
        return [0.0] * len(points)
    raw = [math.dist(a, b) / period_s * 3.6 for a, b in pairwise(points)]
    # A lap's last row is where the race ended: the finish, crossed partway through the last
    # step (or the same place written once more). That step's time is not known, so the
    # speed before it holds there; else the smoothing drags the line down at the finish.
    if len(raw) > 1 and raw[-1] < raw[-2]:
        raw[-1] = raw[-2]
    raw.insert(0, raw[0])
    half = SMOOTH_ROWS // 2
    smooth = []
    for index in range(len(raw)):
        near = raw[max(0, index - half) : index + half + 1]
        smooth.append(sum(near) / len(near))
    return smooth


def lap_picture(points: Sequence[Point], period_s: float = DECISION_PERIOD_S) -> LapPicture | None:
    """The picture of a lap from its points; ``None`` for fewer than two."""

    if len(points) < 2:
        return None
    return LapPicture(tuple(points), tuple(lap_speeds(points, period_s)), period_s)


def read_lap(path: Path, period_s: float = DECISION_PERIOD_S) -> LapPicture | None:
    """The lap in a path file; ``None`` when there is none to read."""

    return lap_picture(read_line_points(path), period_s)


def ramp_colour(fraction: float, stops: Sequence[str] = SPEED_RAMP) -> str:
    """The colour ``fraction`` of the way (0 to 1) along a run of ``#rrggbb`` stops."""

    fraction = min(1.0, max(0.0, fraction))
    place = fraction * (len(stops) - 1)
    low = min(int(place), len(stops) - 2)
    share = place - low
    a, b = stops[low], stops[low + 1]
    parts = [
        round(int(a[at : at + 2], 16) * (1 - share) + int(b[at : at + 2], 16) * share)
        for at in (1, 3, 5)
    ]
    return "#" + "".join(f"{part:02x}" for part in parts)


def speed_step(speed: float, low: float, high: float, steps: int = SPEED_STEPS) -> int:
    """Which of ``steps`` equal bands between ``low`` and ``high`` a speed falls in."""

    if high <= low:
        return steps - 1
    return min(steps - 1, max(0, int((speed - low) / (high - low) * steps)))


def coloured_stretches(
    speeds: Sequence[float], low: float, high: float, steps: int = SPEED_STEPS
) -> list[tuple[int, int, int]]:
    """The lap cut into stretches of one colour: (first point, last point, step), each
    stretch ending on the point the next begins on, so the drawn line has no gaps."""

    stretches: list[tuple[int, int, int]] = []
    if len(speeds) < 2:
        return stretches
    start = 0
    current = speed_step(speeds[1], low, high, steps)
    for index in range(2, len(speeds)):
        step = speed_step(speeds[index], low, high, steps)
        if step != current:
            stretches.append((start, index - 1, current))
            start, current = index - 1, step
    stretches.append((start, len(speeds) - 1, current))
    return stretches


def race_time(seconds: float, digits: int = 3) -> str:
    """A time as Trackmania writes it: minutes, then seconds and their fraction, so
    0:15.471, 8:14.013, and past an hour 1:02:03.456. ``digits`` is the fraction's length;
    the panel shows lap times so, while a gap between two times stays in seconds."""

    scale = 10**digits
    total = round(seconds * scale)
    sign = "-" if total < 0 else ""
    whole, fraction = divmod(abs(total), scale)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    tail = f".{fraction:0{digits}d}" if digits > 0 else ""
    if hours:
        return f"{sign}{hours}:{minutes:02d}:{secs:02d}{tail}"
    return f"{sign}{minutes}:{secs:02d}{tail}"


# Where a lap leaves the map's line: further than this from it (seen from above) for at
# least this long. On Hilly Descent (2026-11-29) the AI's slow cut at the start went up to
# 29 m from the line for about 1.5 s; its laps on the line's own way stayed within 10 m.
OFF_LINE_M = 15.0
OFF_LINE_MIN_S = 0.5


@dataclass(frozen=True, slots=True)
class Departure:
    """A stretch of a lap away from the map's line; the numbers are rows of the lap."""

    start: int
    end: int
    worst: int
    worst_m: float


# Lap points measured against the line at once: a block of points times every segment of
# the line, a few megabytes even for a 10-lap race (about 7,000 segments).
DISTANCE_BLOCK = 256


def line_distances(points: Sequence[Point], line: Sequence[Point]) -> list[float]:
    """How far each point is from the line, seen from above (metres; heights are left out,
    as the line is the lap the map was set up from and a jump flies over it).

    Worked out with numpy, a block of points at a time, in 32-bit numbers around the line's
    middle (under a millimetre off): done point by point in Python, a 10-lap race (Sanded
    Scree, 10,631 points against 6,966) took the panel two minutes; this takes about one
    second."""

    if len(line) < 2:
        return [0.0 for _ in points]
    if not len(points):
        return []
    flat = np.asarray(line, dtype=np.float64)[:, [0, 2]]
    middle = flat.mean(axis=0)
    flat -= middle
    a, d = flat[:-1], flat[1:] - flat[:-1]
    lengths = (d * d).sum(axis=1)
    usable = lengths > 0  # a segment of no length: t is 0, the distance to its point
    inverse = np.where(usable, 1.0 / np.where(usable, lengths, 1.0), 0.0).astype(np.float32)
    ax, az = a[:, 0].astype(np.float32), a[:, 1].astype(np.float32)
    dx, dz = d[:, 0].astype(np.float32), d[:, 1].astype(np.float32)
    where = np.asarray(points, dtype=np.float64)[:, [0, 2]] - middle
    px, pz = where[:, 0].astype(np.float32), where[:, 1].astype(np.float32)
    out = np.empty(len(where))
    for first in range(0, len(where), DISTANCE_BLOCK):
        rx = px[first : first + DISTANCE_BLOCK, None] - ax
        rz = pz[first : first + DISTANCE_BLOCK, None] - az
        t = np.clip((rx * dx + rz * dz) * inverse, 0.0, 1.0)
        rx -= t * dx
        rz -= t * dz
        out[first : first + DISTANCE_BLOCK] = np.sqrt((rx * rx + rz * rz).min(axis=1))
    return out.tolist()


def line_departures(
    lap: LapPicture,
    line: Sequence[Point],
    *,
    off_m: float = OFF_LINE_M,
    min_s: float = OFF_LINE_MIN_S,
    distances: Sequence[float] | None = None,
) -> list[Departure]:
    """The stretches where the lap goes its own way, away from the map's line: a cut, or a
    route of its own. Such a way may be faster or slower than the line's; a slower one is
    where a kill block can close it (one that spares the line). ``distances``: the lap's
    line_distances when the caller has them already."""

    if distances is None:
        distances = line_distances(lap.points, line)
    found: list[Departure] = []
    start: int | None = None
    for index, distance in enumerate([*distances, 0.0]):
        if distance > off_m and start is None:
            start = index
        elif distance <= off_m and start is not None:
            end = index - 1
            if (end - start + 1) * lap.period_s >= min_s:
                worst = max(range(start, end + 1), key=lambda at: distances[at])
                found.append(Departure(start, end, worst, distances[worst]))
            start = None
    return found
