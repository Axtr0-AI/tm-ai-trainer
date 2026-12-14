"""Lap-relative race inputs for maps of several laps (``observation.race_inputs = "lap_v1"``).

On a multi-lap map the reward line is the whole race (G - Sanded Scree: 10 laps, 27.8 km),
and the driver's race inputs used to be race-wide: progress over the race, the distance
left, checkpoints out of the race's, and the lap number. The same corner on lap 3 and on
lap 8 then looks like two places, and what the driver learns at a corner on one lap only
partly carries over to the others (review of 2026-12-04, item 5).

With "lap_v1" those four inputs say where the car is in its lap instead:

- ``progress``: how far into a lap the car is, counted back from the lap line (the end of
  the lap it is on) and scaled by a whole lap's length. Counted back from the line, one spot
  of the road reads the same on every lap, also on lap 1, which starts off the lap line
  (its first metres read below 0, as they lie further from the line than a lap's length).
- ``remaining``: the distance to the lap line, as a share of a lap.
- ``checkpoint``: the checkpoints taken in this lap out of a lap's (the simulator counts
  the lap line as one, so a lap of 9 checkpoints counts 10).
- ``lap``: 1 on the race's last lap, else 0: crossing the line ends the race only there.

The race clock stays as it was (``race_time``): moving obstacles go by the race's time,
and it is the only input that tells the driver where they are.

On a map of one lap all of it is one lap, and the inputs are the race-wide ones but for
``lap``, which is 1 throughout.

Where the laps end is read from the line itself: the line ends on the finish, which on a
multi-lap map is the lap line, and every earlier lap ends where the line passes that same
spot going the same way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tmrl_speedrun.progress import Centerline

# A pass of the line's own end: closer than this (sideways and in height) ...
LAP_LINE_NEAR_M = 6.0
# ... going the same way (within this angle of the line's last direction) ...
LAP_LINE_HEADING_DEG = 35.0
# ... and at least this far along the line from the last pass (no lap is shorter).
LAP_MIN_LENGTH_M = 150.0
# On a line with checkpoint numbers a lap ends where its number steps at the lap line, found
# this close to the pass. The numbers step this far after the trigger
# (``track_builder.CHECKPOINT_MARK_AFTER_M``): the lap ends that much earlier.
LAP_LINE_LABEL_M = 60.0
LABEL_AFTER_M = 8.0


@dataclass(frozen=True, slots=True)
class LapLayout:
    """Where each lap ends along the line, in metres from its start; the last is the end of
    the race (the finish)."""

    ends_m: tuple[float, ...]
    checkpoints_per_lap: int  # 0: the line's checkpoint labels do not split into laps

    @property
    def laps(self) -> int:
        return len(self.ends_m)

    @property
    def lap_length_m(self) -> float:
        """A whole lap's length: lap 2's (lap 1 starts off the lap line), or the race's."""

        if self.laps >= 2:
            return self.ends_m[1] - self.ends_m[0]
        return self.ends_m[0]

    def lap_of(self, arc_m: float) -> int:
        """The lap (0 for the first) a point this far along the line lies in."""

        return min(int(np.searchsorted(self.ends_m, arc_m, side="right")), self.laps - 1)

    def inputs(self, arc_m: float, checkpoint_count: int) -> tuple[float, float, float, float]:
        """(progress, remaining, checkpoint, last lap) for a car this far along the line
        that has taken this many checkpoints."""

        lap = self.lap_of(arc_m)
        length = max(self.lap_length_m, 1.0)
        to_line = max(0.0, self.ends_m[lap] - arc_m)
        per_lap = self.checkpoints_per_lap
        taken = (checkpoint_count % per_lap) / per_lap if per_lap else 0.0
        last = 1.0 if lap == self.laps - 1 else 0.0
        return 1.0 - to_line / length, to_line / length, taken, last


def _passes_of_the_end(centerline: Centerline) -> list[float]:
    """Where the line passes its own end going the same way, before the race's end: one
    arc length (the closest point) per pass."""

    points = centerline.points
    total = centerline.total_length_m
    end = points[-1]
    heading = centerline.tangents[-1]
    starts = points[:-1]
    segments = centerline.segments
    lengths = centerline.lengths
    along = np.clip(np.einsum("ij,ij->i", end - starts, segments) / lengths**2, 0.0, 1.0)
    distance = np.linalg.norm(starts + along[:, None] * segments - end, axis=1)
    aligned = centerline.tangents @ heading >= math.cos(math.radians(LAP_LINE_HEADING_DEG))
    arcs = centerline.cumulative[:-1] + along * lengths
    passes: list[float] = []
    best: tuple[float, float] | None = None  # (distance, arc) of the pass being looked at
    for index in np.flatnonzero((distance <= LAP_LINE_NEAR_M) & aligned):
        arc = float(arcs[index])
        if total - arc < LAP_MIN_LENGTH_M:
            break  # the race's own end
        if best is not None and arc - best[1] > LAP_MIN_LENGTH_M:
            passes.append(best[1])
            best = None
        if best is None or distance[index] < best[0]:
            best = (float(distance[index]), arc)
    if best is not None:
        passes.append(best[1])
    return passes


def _label_step_near(centerline: Centerline, arc_m: float) -> float | None:
    """Where the line's checkpoint number steps closest to ``arc_m`` (less the numbers'
    lag behind the trigger), or ``None`` when none steps within ``LAP_LINE_LABEL_M``."""

    steps = np.flatnonzero(np.diff(centerline.checkpoints)) + 1
    if not len(steps):
        return None
    crossings = centerline.cumulative[steps] - LABEL_AFTER_M
    nearest = int(np.argmin(np.abs(crossings - arc_m)))
    crossing = float(crossings[nearest])
    return crossing if abs(crossing - arc_m) <= LAP_LINE_LABEL_M else None


def lap_layout(centerline: Centerline) -> LapLayout:
    """Find where the laps of a line end (see the module's notes)."""

    total = centerline.total_length_m
    passes = _passes_of_the_end(centerline)
    marked = centerline.checkpoint_count > 0
    ends: list[float] = []
    offsets: list[float] = []
    for arc in passes:
        if marked:
            crossing = _label_step_near(centerline, arc)
            if crossing is None:
                continue  # passes the spot, but no lap ends there (no number steps)
            offsets.append(arc - crossing)
            arc = crossing
        ends.append(arc)
    if ends:
        # The start may pass the lap line's spot before lap 1 really begins: a "lap" much
        # shorter than the others is no lap.
        typical = float(np.median(np.diff([*ends, total])))
        ends = [arc for arc in ends if arc >= 0.5 * typical]
    # The line ends inside the finish, past its trigger by as much as the passes lie past
    # the lap line's.
    finish = total - (float(np.median(offsets)) if offsets and ends else 0.0)
    ends.append(max(finish, ends[-1] + 1.0) if ends else total)
    laps = len(ends)
    labels = centerline.checkpoint_count
    per_lap = labels // laps if labels >= laps and labels % laps == 0 else 0
    return LapLayout(ends_m=tuple(ends), checkpoints_per_lap=per_lap)


# A recipe with lap-relative inputs is its race-wide twin's name with this before ".toml".
LAP_RECIPE_SUFFIX = "-lap"


def lap_recipe(config: str) -> str:
    """The lap-relative twin of a recipe's name (``x.toml`` -> ``x-lap.toml``)."""

    if config.endswith(f"{LAP_RECIPE_SUFFIX}.toml"):
        return config
    return config.removesuffix(".toml") + f"{LAP_RECIPE_SUFFIX}.toml"


def line_laps(path: Path) -> int:
    """How many laps the race of a reward line has (1 when the file cannot be read)."""

    try:
        return lap_layout(Centerline.from_csv(path)).laps
    except (OSError, ValueError):
        return 1
