"""A reward line a league grows from its own driving, for a map nobody has driven.

A track's reward line is normally made from one finished lap (``track_builder``). An
*explore* track starts with no lap at all: its line is a short stub ahead of the start,
and it grows. Whenever a car gets further than the line reaches, the path that car drove
becomes the line (the *trail*) for every car of the league. What counts as further is
decided by what the map itself reports, never by a person:

1. a finished race beats an unfinished one, and a clearly faster finish a slower one;
2. more checkpoints taken beat fewer;
3. with the same checkpoints, the race that got nearer to a checkpoint it has not taken
   (to the finish, once it has them all). The map file says where its checkpoints and
   its finish are (``Targets``), though not in which order they come.

The first design (2026-11-22) ranked rule 3 by road driven after the last checkpoint. Its
first league showed what that is worth: the cars drove past the first bend onto a
platform, off its edge, and the trail became twelve kilometres of falling. So:

- a trail ends where the car was nearest to its next target, on the ground. A run-off, a
  platform or a wrong turn that leads away from the target never becomes the trail;
- metres through the air are not ground. A leap counts when the car lands, and by the
  ground it covered, not by its height. A car that stays in the air past the trail's end
  has fallen, and its race ends as a failure;
- where the road has to lead away from the target for a while, the trail stands still.
  The longer it does, the longer a race may go on past its end (``frontier_seconds``),
  paid for new ground, until a car comes nearer again or takes a checkpoint.

Past the end of the trail there is no road to measure progress on. There the environment
(``explore_environment``) pays for ground the car has not been on in this race and for
coming nearer to the target, for a while, and then ends the race. So that the driver can
see which way the target lies, the cars measure there on a straight pointer from the
trail's end to it (``pointer_toward``, the third design): a guess made from where the map
puts its checkpoints, which pays like line for reaching further along it on the ground.

The fourth design (2026-11-23) no longer trusts the straight distance. The third design's
league took two checkpoints in its first 75 seconds and then stood for 44 minutes: the
road behind the second checkpoint first leads a hundred metres away from the third and up
a banked bend, and a trail that may only come nearer never follows it; the pointer sent
the cars across a flat into a slope instead. And every race passed the second checkpoint
two to seven metres outside its edge, because the trail had taken it at the very edge and
nothing asked a car to take it too. So now:

- the trail is only the way to the last checkpoint any car has taken. It ends a moment
  after that checkpoint and is replaced only by a race with more checkpoints, or a
  finished one;
- beyond it the league keeps many *ways* at once (``find_ways``, ``file_ways``): for
  every patch of ground a car has reached with that many checkpoints (a cell of
  ``WAY_CELL_M``), the line of the first race that got there, or of a clearly quicker
  one. Most races drive to one of these patches, more often to one that was seldom
  driven to and that has unknown ground around it (``way_weights``), and explore from
  its end. This is the idea of Go-Explore (Ecoffet et al.): first return, then explore;
- a race whose line took a checkpoint must take it too: a car that is ``MISSED_M`` past
  the place without it has its race ended as a failure;
- the pointer is kept as one guess among others: a share of the races have it added to
  the end of their line (``POINTER_SHARE``), and only those are paid for coming nearer.

Nothing here is a person's driving. The stub comes from the map's own start position and
every later point from where one of the league's cars was.

This module is the bookkeeping only (no simulator): what a race is worth, the line made
from it, and the files the cars share. A trail lives in its track's folder::

    tracks/<id>/centerline.csv   the line as it stands (what every car's config names)
    tracks/<id>/trail.json       what that line is worth and who drove it
    tracks/<id>/trail-log.jsonl  every adoption, for the record
    tracks/<id>/ways.json        the ways beyond the trail: per cell, whose line and how far
    tracks/<id>/ways/L<n>/*.npy  those lines (one file per race that found ground)
    tracks/<id>/ways-log.jsonl   every filing, for the record
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.lap_recorder import FinishZone
from tmrl_speedrun.progress import Centerline, CenterlineError
from tmrl_speedrun.track_builder import (
    LINE_SPACING_M,
    build_reward_line,
    finish_gate_reached,
    well_inside_finish,
    write_reward_line,
)
from tmrl_speedrun.tracks import (
    CENTERLINE_FILE,
    NUMBERED_LINE_CHECKPOINT_TOLERANCE,
    TRACK_FILE,
    Track,
    TrackError,
    valid_track_id,
    write_track,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

EXPLORE_SOURCE = "explore_v1"
TRAIL_FILE = "trail.json"
TRAIL_LOG_FILE = "trail-log.jsonl"
TRAIL_LOCK_FILE = "trail.lock"

# The stub a trail starts as: straight ahead of the start position.
SEED_LENGTH_M = 24.0
# How long a race goes on past the end of the trail before it is ended (not as a failure).
# A trail that has stood still gets longer races: so much more for every so long it stood.
FRONTIER_S = 6.0
FRONTIER_MORE_S = 2.0
FRONTIER_MORE_EVERY_S = 30.0
FRONTIER_MAX_S = 30.0
# Past the trail's end a car that has been in the air this long has fallen.
AIR_FALL_S = 4.0
# Ground counts as new when the car is this far from everywhere it drove through more
# than a few seconds ago in this race. Driving in circles is not new ground; a hairpin
# whose two lanes are further apart than this is.
NEW_GROUND_RADIUS_M = 10.0
NEW_GROUND_AGE_S = 4.0
# Standing at the start is not "having driven through" the start.
DRIVEN_THROUGH_MPS = 2.0
# A tail ends a moment before the car last went well, so that it does not lead into the
# wall the car hit.
GOING_WELL_MPS = 8.0
TAIL_TRIM_S = 1.0
# How much better a race has to be to replace the trail: every replacement moves the line
# under all cars, so small gains are not worth it.
TAIL_GAIN_M = 10.0
FINISH_GAIN = 0.01
# Past its end a trail is measured on a straight pointer to its next target (third design,
# 2026-11-23). The second design's league stood for 29 of its 35 minutes at a trail 32 m
# short of the first checkpoint, a gate up a ramp round a bend: its cars drove on for a
# hundred metres and more past the trail's end, but not toward the gate, because nothing a
# driver sees says where a checkpoint is. A line does: the driver reads the line ahead of
# it. The pointer runs this far into the target, and is left out where the trail ends
# nearer to the target than the least.
POINTER_INTO_M = 8.0
POINTER_LEAST_M = 2.0
# It aims this far in from the sides of the target's box where the box is wide enough
# (on the real map the nearest point of a 31 m gate was its corner, and a car that follows
# a line to a corner brushes past).
POINTER_INSIDE_M = 6.0
# This share of a car's races leaves the trail early: they measure on its first part only,
# cut somewhere after its last checkpoint, and on a pointer from there. A trail grows
# toward its target by the straight distance, and that can lead it to a place from which
# there is no way on: on the real map, to under the first gate, when the ramp up to the
# gate begins 25 m further back. Cars that leave the trail only at its end are led to
# that place every race.
EARLY_SHARE = 0.3
# Kept for looking at afterwards: every line as it was adopted, and some of each car's
# races (how they ended and where).
LINES_FOLDER = "lines"
RACES_FOLDER = "races"
# The fourth design (see the module text): many ways kept at once.
WAYS_ON = True
WAYS_FILE = "ways.json"
WAYS_FOLDER = "ways"
WAYS_LOG_FILE = "ways-log.jsonl"
# A patch of ground: this wide and long (x, z) and this high (y), so that a bridge and the
# road under it are two patches. A road is one or two patches across.
WAY_CELL_M = (12.0, 6.0, 12.0)
# The share of a car's races that drive to one of the ways (the others drive the trail),
# and the share of all races that have the pointer added to the end of their line.
WAY_SHARE = 0.8
POINTER_SHARE = 0.25
# In this design the trail ends this long after its last checkpoint; the ground beyond
# belongs to the ways.
TRAIL_TAIL_S = 1.0
# A way is a line of at least this many points, and one way replaces another to the same
# patch only when it gets there in this share of the decisions or fewer.
WAY_LEAST_POINTS = 5
WAY_QUICKER = 0.8
# A race is over when its car is this far past where its line took a checkpoint and has
# not taken it (or, on a line that ends sooner, this long past the line's end).
MISSED_M = 25.0
MISSED_S = 0.5
# Past the end of its line a car is paid this many metres of line for every patch it
# reaches that no car has reached before (with as many checkpoints as it has).
NEW_CELL_M = 10.0
# An explore track's own rules. Its line is a car's path, jumps included, so the fall rule
# is looser than a driven-lap track's was; the two bonuses are what tell a car that a
# checkpoint or the finish is worth reaching, wherever beside the trail it is.
EXPLORE_FALL_BELOW_M = 15.0
# How long a race lasts. Up to download 0.5 it was 60 s, for good: a no-lap track never gets
# a lap of its own to set a limit from, and a track's limit beats the panel's "Longest
# race". On a map whose best lap is near a minute no race could ever finish, and self-found
# first laps were 1.2 to 2.3 times the map's best (code check of 2026-11-27, item 5). It was
# then made 120 s (EXPLORE_TIMEOUT_S), and no more, because a longer limit is not free on
# short maps: only some races that go nowhere are ended sooner, past the trail's end by the
# time allowed there (``frontier_seconds``), and anywhere by the stuck rule, which needs the
# car to make no progress AND be slow. A car that keeps its speed without getting anywhere
# (circling or rocking near the start, or driving back and forth on the trail) is ended
# only by the limit, and a fresh league's cars have sat near the start for whole races
# (docs/MAPS.md).
# But on a map whose way round takes more than about two minutes no race could ever reach
# the finish. So a track made now has a far higher limit, EXPLORE_CAP_S, in its record (the
# gym's own limit, and what a test lap that does not finish scores: forever_training's
# ``nonfinish_score_ms``, worse than any finish), and each car ends its races itself at a
# limit that grows with the line it drives (``race_limit_s``): 120 s while that line takes
# under about a minute, as before, and longer as the trail does, with no step by anyone.
# Tracks made before keep the limit they were made with (60 or 120 s, and no limit of the
# cars' own): the limit is part of every run's config, and a run whose config changed
# refuses to resume.
EXPLORE_TIMEOUT_S = 120.0
EXPLORE_CAP_S = 600.0
# A race may last this many times as long as its line took the race that laid it, plus the
# time allowed past the line's end, plus this much (and never less than EXPLORE_TIMEOUT_S):
# a car slower than the trail still gets to its end and beyond.
RACE_LIMIT_SLACK = 1.5
RACE_LIMIT_MARGIN_S = 30.0
# A trail recorded before its race's time was (or the stub) is taken to be driven this fast.
UNTIMED_TRAIL_MPS = 10.0
EXPLORE_REWARD = (("checkpoint", 5.0), ("finish", 10.0), ("new_max_progress_per_m", 0.1))


@dataclass(frozen=True, slots=True)
class TrailKey:
    """What a race is worth as a trail."""

    finished: bool = False
    checkpoints: int = 0
    tail_m: float = 0.0  # line after the last checkpoint taken (unfinished races)
    finish_ms: int | None = None
    # How far the line's end is from the nearest target not yet taken (unfinished races);
    # infinite where the map's targets are not known.
    gap_m: float = math.inf

    def __post_init__(self) -> None:
        if self.finished != (self.finish_ms is not None):
            raise ValueError("a finished race has a finish time, an unfinished one has none")

    def beats(self, other: TrailKey, *, by_gap: bool = True) -> bool:
        """Whether a race worth this should replace a trail worth ``other``. Without
        ``by_gap`` (the fourth design) only more checkpoints or a finish do: the ground
        beyond the last checkpoint belongs to the ways."""

        if self.finished != other.finished:
            return self.finished
        if self.finished:
            assert self.finish_ms is not None and other.finish_ms is not None
            return self.finish_ms <= other.finish_ms * (1.0 - FINISH_GAIN)
        if self.checkpoints != other.checkpoints:
            return self.checkpoints > other.checkpoints
        if not by_gap:
            return False
        if math.isfinite(self.gap_m) and math.isfinite(other.gap_m):
            return self.gap_m <= other.gap_m - TAIL_GAIN_M
        # The stub, or a map whose targets are not known: by the road driven.
        return self.tail_m >= other.tail_m + TAIL_GAIN_M

    def describe(self) -> str:
        if self.finished:
            assert self.finish_ms is not None
            return f"a finished lap of {self.finish_ms / 1000:.3f} s"
        gates = f"{self.checkpoints} checkpoint{'' if self.checkpoints == 1 else 's'}"
        if math.isfinite(self.gap_m):
            return f"{gates}, {self.tail_m:.0f} m beyond, {self.gap_m:.0f} m from the next"
        return f"{gates} and {self.tail_m:.0f} m beyond"

    def to_json(self) -> dict[str, Any]:
        return {
            "finished": self.finished,
            "checkpoints": self.checkpoints,
            "tail_m": round(self.tail_m, 3),
            "finish_ms": self.finish_ms,
            "gap_m": round(self.gap_m, 3) if math.isfinite(self.gap_m) else None,
        }

    @classmethod
    def from_json(cls, raw: Any) -> TrailKey:
        if not isinstance(raw, dict):
            raise ValueError("a trail's worth must be an object")
        finish = raw.get("finish_ms")
        gap = raw.get("gap_m")
        return cls(
            finished=bool(raw.get("finished", False)),
            checkpoints=int(raw.get("checkpoints", 0)),
            tail_m=float(raw.get("tail_m", 0.0)),
            finish_ms=None if finish is None else int(finish),
            gap_m=math.inf if gap is None else float(gap),
        )


@dataclass(frozen=True, slots=True)
class Targets:
    """Where the map itself puts its checkpoints and its finish: for every group of linked
    triggers, the boxes around its blocks. Their order is not known, and not needed."""

    checkpoints: tuple[tuple[FloatArray, FloatArray], ...]  # per group: lows, highs (B, 3)
    finish: tuple[FloatArray, FloatArray] | None = None
    # The groups in the order the road takes them, where something knows it (a scan of
    # the map's ground: ``order.json`` in the track's folder). ``None``: not known.
    order: tuple[int, ...] | None = None
    # The map's own ids of each group's triggers, so that the simulator's word on which
    # waypoints a race has passed can be used (``None``: not known).
    ids: tuple[tuple[int, ...], ...] | None = None

    @staticmethod
    def _to(boxes: tuple[FloatArray, FloatArray], position: Any) -> float:
        lows, highs = boxes
        point = np.asarray(position, dtype=np.float64)
        outside = np.maximum(np.maximum(lows - point, point - highs), 0.0)
        return float(np.sqrt(np.einsum("ij,ij->i", outside, outside).min()))

    @staticmethod
    def _nearest(
        boxes: tuple[FloatArray, FloatArray], position: Any, *, inside_m: float = 0.0
    ) -> tuple[float, FloatArray]:
        """How far the boxes are from ``position``, and the point of the nearest box that
        is nearest to it while lying ``inside_m`` in from the box's sides (less on a side
        too short for that): somewhere to aim for that is not the very edge of a gate."""

        lows, highs = boxes
        point = np.asarray(position, dtype=np.float64)
        apart = np.clip(point, lows, highs) - point
        squared = np.einsum("ij,ij->i", apart, apart)
        best = int(squared.argmin())
        margin = np.minimum(max(0.0, inside_m), (highs[best] - lows[best]) * 0.4)
        aim = np.clip(point, lows[best] + margin, highs[best] - margin)
        return float(np.sqrt(squared[best])), aim

    def to_checkpoint(self, group: int, position: Any) -> float:
        return self._to(self.checkpoints[group], position)

    def to_finish(self, position: Any) -> float:
        return math.inf if self.finish is None else self._to(self.finish, position)


class Compass:
    """One race's view of the targets: which checkpoints it has taken, and how far the
    car is from the nearest one it has not (from the finish once it has them all).

    Where the road's order of the checkpoints is known (``Targets.order``), the next one
    in that order is the one looked at, and a race that takes another one first is
    ``out_of_order``. On Vacanza (2026-11-25) cars that drove off the upper road at the
    start fell onto the LAST checkpoint, 40 m below. That race became the league's trail,
    and the other checkpoints cannot be reached from down there: three stuck leagues of
    five. (Found in the leagues' records; checked.)"""

    def __init__(self, targets: Targets) -> None:
        self.targets = targets
        self.taken = [False] * len(targets.checkpoints)
        self.count = 0  # checkpoints the race had taken at the last look
        self.sequence: list[int] = []  # the groups in the order this race took them
        self.out_of_order = False

    def reset(self) -> None:
        self.taken = [False] * len(self.targets.checkpoints)
        self.count = 0
        self.sequence = []
        self.out_of_order = False

    def _next_in_order(self) -> int | None:
        """The group the road takes next, while this race has kept to a known order."""

        order = self.targets.order
        if order is None or self.out_of_order or len(self.sequence) >= len(order):
            return None
        return order[len(self.sequence)]

    def _newly_taken(self, waiting: list[int], position: Any, taken_ids: Any) -> int:
        """Which of the waiting groups the car has just taken: one the simulator says
        it has passed, where that was asked; else the nearest (a guess that is wrong
        where two checkpoints lie close together)."""

        ids = self.targets.ids
        if taken_ids is not None and ids is not None:
            said = [group for group in waiting if any(i in taken_ids for i in ids[group])]
            if said:
                waiting = said
        return min(waiting, key=lambda group: self.targets.to_checkpoint(group, position))

    def look(self, position: Any, checkpoints_taken: int, taken_ids: Any = None) -> float:
        """The gap at ``position``. Call it at every decision with the race's count: a
        count that rose means the car is at one of the checkpoints it had not taken.
        ``taken_ids``: the ids of the waypoints the simulator says the race has passed
        (``Gym.checkpoints``), when the caller has asked."""

        if checkpoints_taken < self.count:
            self.reset()  # a new lap counts from nothing again
        for _ in range(checkpoints_taken - self.count):
            waiting = [group for group, done in enumerate(self.taken) if not done]
            if not waiting:
                if not self.taken:
                    break
                self.taken = [False] * len(self.taken)  # a new lap: all of them again
                self.sequence = []
                waiting = list(range(len(self.taken)))
            nearest = self._newly_taken(waiting, position, taken_ids)
            expected = self._next_in_order()
            if expected is not None and nearest != expected:
                self.out_of_order = True
            self.taken[nearest] = True
            self.sequence.append(nearest)
        self.count = checkpoints_taken
        waiting = [group for group, done in enumerate(self.taken) if not done]
        if not waiting:
            return self.targets.to_finish(position)
        ahead = self._next_in_order()
        if ahead is not None and not self.taken[ahead]:
            return self.targets.to_checkpoint(ahead, position)
        return min(self.targets.to_checkpoint(group, position) for group in waiting)

    def aim(self, position: Any) -> FloatArray | None:
        """The point of the next target (in the road's order where that is known, else the
        nearest not yet taken; the finish once all are) that is nearest to ``position``;
        ``None`` where the map shows no such target."""

        waiting = [group for group, done in enumerate(self.taken) if not done]
        ahead = self._next_in_order()
        if ahead is not None and not self.taken[ahead]:
            boxes = [self.targets.checkpoints[ahead]]
        elif waiting:
            boxes = [self.targets.checkpoints[group] for group in waiting]
        elif self.targets.finish is not None:
            boxes = [self.targets.finish]
        else:
            return None
        found = [Targets._nearest(box, position, inside_m=POINTER_INSIDE_M) for box in boxes]
        return min(found, key=lambda pair: pair[0])[1]


ORDER_FILE = "order.json"
# How long a league whose trail has not moved keeps to a known order before its cars may
# take whatever checkpoint they come to: the order is a scan's reading of the map, and it
# may be wrong. Once the trail itself shows the order to be wrong, the order is not kept
# to again while that trail (or a longer one built on it) stands (``trail_disproves_order``).
ORDER_PATIENCE_S = 360.0
# Where a trail's checkpoints are judged from its line alone (a trail laid before this was
# recorded, ``TrailState.sequence``), a checkpoint that fits the road's known order is
# taken to be the one the line took wherever it lies no more than this much further from
# the line than the nearest one: the line is smoothed over 12 m, and two checkpoints can
# lie close together. A doubt is decided for the order.
ORDER_DOUBT_M = 8.0


def read_order(folder: Path, targets: Targets | None) -> Targets | None:
    """``targets`` with the road's order of its checkpoints, from ``order.json`` in the
    track's folder: a list of points, one in or near each checkpoint, in the order the
    road takes them. Unchanged when there is no such file or it does not name every group
    exactly once."""

    if targets is None or not targets.checkpoints:
        return targets
    try:
        raw = json.loads((folder / ORDER_FILE).read_text(encoding="utf-8"))
        points = [np.asarray(point, dtype=np.float64) for point in raw["checkpoints"]]
    except (OSError, ValueError, KeyError, TypeError):
        return targets
    groups = range(len(targets.checkpoints))
    try:
        order = tuple(
            min(groups, key=lambda group: targets.to_checkpoint(group, point)) for point in points
        )
    except ValueError:
        return targets
    if sorted(order) != list(groups):
        return targets
    return Targets(
        checkpoints=targets.checkpoints, finish=targets.finish, order=order, ids=targets.ids
    )


def line_sequence(points: Any, labels: Any, targets: Targets) -> list[int]:
    """The checkpoint groups a line took, in the order it took them, as far as its first
    lap goes, judged from the line alone: at every point where its count rises, the
    nearest group it had not taken yet. Where the road's order is known, a group that
    fits it (one the order puts after every group the line had taken) and lies no more
    than ``ORDER_DOUBT_M`` further away is taken instead: the line is smoothed, and a
    count that rises by two at once is judged at one point."""

    points = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(points) != len(labels):
        raise ValueError("a line needs one checkpoint label per point")
    groups = len(targets.checkpoints)
    place = (
        None
        if targets.order is None
        else {group: index for index, group in enumerate(targets.order)}
    )
    sequence: list[int] = []
    if not len(labels):
        return sequence
    # Only where the count rises is anything taken.
    rises = np.concatenate(([0], np.flatnonzero(np.diff(labels) > 0) + 1))
    for index in rises:
        point = points[int(index)]
        while len(sequence) < min(int(labels[int(index)]), groups):
            waiting = [group for group in range(groups) if group not in sequence]
            gaps = {group: targets.to_checkpoint(group, point) for group in waiting}
            chosen = min(waiting, key=gaps.__getitem__)
            if place is not None:
                furthest = max((place.get(group, -1) for group in sequence), default=-1)
                fitting = [
                    group
                    for group in waiting
                    if place.get(group, -1) > furthest
                    and gaps[group] <= gaps[chosen] + ORDER_DOUBT_M
                ]
                if fitting:
                    chosen = min(fitting, key=place.__getitem__)
            sequence.append(chosen)
        if len(sequence) >= groups:
            break
    return sequence


def order_disproven(sequence: Any, order: Any) -> bool:
    """Whether checkpoints taken in ``sequence`` (groups, in the order taken) show that the
    road does not hold a car to ``order``: one was taken AFTER a group that the order puts
    later than it.

    Skipping ahead disproves nothing. A car that falls or cuts onto a later checkpoint
    and goes on from there is exactly what a correct order exists to stop: on Vacanza
    (2026-11-25) cars fell onto the LAST checkpoint, 40 m below, and could reach no other
    from there. Only a car that then still gets to a checkpoint it skipped shows that the
    skip was no dead end, and that the order file has the road's order wrong."""

    if order is None:
        return False
    place = {int(group): index for index, group in enumerate(order)}
    furthest = -1
    for group in sequence:
        where = place.get(int(group))
        if where is None:
            continue
        if where < furthest:
            return True
        furthest = where
    return False


def trail_disproves_order(
    points: Any, labels: Any, targets: Targets | None, *, sequence: Any = None
) -> bool:
    """Whether a trail (its line's ``points`` and checkpoint ``labels``) shows the road's
    known order (``Targets.order``) to be wrong (``order_disproven``); False where no order
    is known.

    The groups the trail took are the ones its race recorded (``sequence``,
    ``TrailState.sequence``: judged by its car with the simulator's word on which it
    passed, where it could ask), when they fit the line; else they are judged from the
    line (``line_sequence``, which decides a doubt for the order).

    Why it matters (code check of 2026-11-27, item 24): a league that has stood still for
    ``ORDER_PATIENCE_S`` lets the order go, and the race that then gets further becomes
    the trail. Up to download 0.5 the order was kept to again as soon as the trail had
    moved, so where the order file was wrong every race that followed the trail through
    its checkpoint was ended with a failure's penalty, after every checkpoint anew. A
    trail that shows the order wrong now keeps it let go. A trail that only skipped ahead
    (a possible dead end) does not: there the order is kept to again, as before, and
    pushes the cars off it. So a wrong order file still costs a wait of
    ``ORDER_PATIENCE_S`` at each checkpoint from the first one it has out of place until
    the trail gets back to one it skipped, which it must before it can finish a lap; from
    then on the order stays let go."""

    if targets is None or targets.order is None or not targets.checkpoints:
        return False
    labels = np.asarray(labels, dtype=np.int64)
    groups = len(targets.checkpoints)
    taken: list[int] | None = None
    if sequence is not None and len(labels):
        recorded = [int(group) for group in sequence]
        if (
            len(recorded) == int(labels[-1])
            and len(recorded) <= groups
            and len(set(recorded)) == len(recorded)
            and all(0 <= group < groups for group in recorded)
        ):
            taken = recorded
    if taken is None:
        taken = line_sequence(points, labels, targets)
    return order_disproven(taken, targets.order)


def pointer_toward(points: Any, labels: Any, targets: Targets) -> FloatArray | None:
    """The points of a straight line from a trail's end to its next target: the nearest
    one a race along the trail has not taken (the trail's own last point is not among
    them). ``None`` where the map shows no such target or the trail ends at it.

    It is a guess at the way, made from where the map puts its checkpoints, not a road:
    it may cross a wall or a gap. The cars are told which way the target lies; the trail
    itself still grows only from what a car drove.
    """

    points = np.asarray(points, dtype=np.float64)
    compass = Compass(targets)
    for point, label in zip(points, np.asarray(labels, dtype=np.int64), strict=True):
        compass.look(point, int(label))
    aim = compass.aim(points[-1])
    if aim is None:
        return None
    reach = aim - points[-1]
    gap = float(np.linalg.norm(reach))
    if not gap >= POINTER_LEAST_M:
        return None
    length = gap + POINTER_INTO_M
    marks = np.arange(LINE_SPACING_M, length + 1e-9, LINE_SPACING_M)
    if not len(marks) or marks[-1] < length - 0.5:
        marks = np.append(marks, length)
    return points[-1] + marks[:, None] * (reach / gap)


def frontier_seconds(stood_still_s: float) -> float:
    """How long a race may go on past the end of a trail that last grew this long ago."""

    more = FRONTIER_MORE_S * math.floor(max(0.0, stood_still_s) / FRONTIER_MORE_EVERY_S)
    return min(FRONTIER_MAX_S, FRONTIER_S + more)


def race_limit_s(line_s: float, frontier_s: float, cap_s: float) -> float | None:
    """When a car of a no-lap league ends a race itself (``None``: it leaves that to the
    gym's own limit ``cap_s``). ``line_s`` is how long the line the race drives (the trail,
    or a way) took the race that laid it, and ``frontier_s`` the time allowed past its end.

    A track made before EXPLORE_CAP_S keeps its own limit of 120 s or less, and the cars
    set none of their own. Otherwise a race may last ``RACE_LIMIT_SLACK`` times its line,
    the time past its end and ``RACE_LIMIT_MARGIN_S`` more, never under EXPLORE_TIMEOUT_S:
    on a short map 120 s, as before; on a long one the limit grows as the trail does, up to
    the gym's own (so a finished lap is always shorter than that, which a lap that does not
    finish scores in a test)."""

    if not cap_s > EXPLORE_TIMEOUT_S:
        return None
    limit = max(
        EXPLORE_TIMEOUT_S,
        RACE_LIMIT_SLACK * max(0.0, line_s) + max(0.0, frontier_s) + RACE_LIMIT_MARGIN_S,
    )
    return None if limit >= cap_s else limit


def trail_seconds(state: TrailState | None, length_m: float) -> float:
    """How long the trail took the race that laid it: as recorded, or for a trail recorded
    without it (or the stub), its length at UNTIMED_TRAIL_MPS."""

    if state is not None and state.race_s is not None:
        return state.race_s
    return max(0.0, length_m) / UNTIMED_TRAIL_MPS


@dataclass(frozen=True, slots=True)
class Drive:
    """One race as its environment saw it: the start and the state after every decision."""

    positions: FloatArray  # (N, 3) metres
    checkpoints: IntArray  # (N,) checkpoints taken so far
    speeds: FloatArray  # (N,) m/s
    period_s: float
    finish_ms: int | None = None
    grounded: BoolArray | None = None  # (N,) a wheel on the ground; None = all the way
    gaps: FloatArray | None = None  # (N,) metres to the nearest target not yet taken


@dataclass(frozen=True, slots=True)
class Candidate:
    """A race made into a line, and what it is worth."""

    key: TrailKey
    points: FloatArray
    labels: IntArray
    # How long the race took to the line's end (its finish time for a finished lap).
    race_s: float | None = None


@dataclass(frozen=True, slots=True)
class TrailState:
    """The trail as it stands (``trail.json``)."""

    version: int  # 0 is the stub
    key: TrailKey
    length_m: float
    by: str  # the car whose race it is
    at_utc: str
    # The checkpoint groups its race took, in the order taken, as its car judged them
    # (``Compass.sequence``: with the simulator's word on which it passed, where it could
    # ask), for ``trail_disproves_order``. ``None`` for a trail laid before this was
    # recorded, the stub, or a race that went round more than once.
    sequence: tuple[int, ...] | None = None
    # How long its line took the race that laid it, for the cars' own race limit
    # (``race_limit_s``). ``None`` for a trail laid before this was recorded, and the stub.
    race_s: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "version": self.version,
            "worth": self.key.to_json(),
            "length_m": round(self.length_m, 3),
            "by": self.by,
            "at_utc": self.at_utc,
            **({} if self.sequence is None else {"sequence": list(self.sequence)}),
            **({} if self.race_s is None else {"race_s": round(self.race_s, 3)}),
        }

    @classmethod
    def from_json(cls, raw: Any) -> TrailState:
        if not isinstance(raw, dict):
            raise ValueError("a trail record must be an object")
        race_s = raw.get("race_s")
        return cls(
            version=int(raw["version"]),
            key=TrailKey.from_json(raw.get("worth")),
            length_m=float(raw.get("length_m", 0.0)),
            by=str(raw.get("by", "")),
            at_utc=str(raw.get("at_utc", "")),
            sequence=_groups_from(raw.get("sequence")),
            race_s=(
                float(race_s)
                if isinstance(race_s, (int, float))
                and not isinstance(race_s, bool)
                and math.isfinite(race_s)
                and race_s >= 0
                else None
            ),
        )


def _groups_from(raw: Any) -> tuple[int, ...] | None:
    """A recorded list of checkpoint groups; ``None`` where there is none, or it is not a
    list of whole numbers (a help only: the trail is still read without it)."""

    if not isinstance(raw, list) or not all(
        isinstance(group, int) and not isinstance(group, bool) and group >= 0 for group in raw
    ):
        return None
    return tuple(raw)


# --------------------------------------------------------------------------------------
# What a race is worth
# --------------------------------------------------------------------------------------


def new_ground(
    positions: FloatArray,
    speeds: FloatArray,
    index: int,
    *,
    period_s: float,
    radius_m: float = NEW_GROUND_RADIUS_M,
    age_s: float = NEW_GROUND_AGE_S,
) -> bool:
    """Whether the car at ``positions[index]`` is on ground it has not driven through
    earlier in this race (more than ``age_s`` ago)."""

    last_old = index - max(1, round(age_s / period_s))
    if last_old < 0:
        return True
    driven = speeds[: last_old + 1] >= DRIVEN_THROUGH_MPS
    if not driven.any():
        return True
    gaps = positions[: last_old + 1][driven] - positions[index]
    return bool(np.einsum("ij,ij->i", gaps, gaps).min() >= radius_m * radius_m)


def usable_end(drive: Drive) -> int | None:
    """The last sample of an unfinished race that belongs on a trail; ``None`` if the car
    never got going.

    Everything up to the last checkpoint the race took is kept: the map vouches for it.
    The tail after that ends a moment before the car last went well on the ground, on the
    ground (a line must not end in the air, and a fall is not road), and before it came
    back onto its own path.
    """

    grounded = (
        np.ones(len(drive.speeds), dtype=np.bool_) if drive.grounded is None else drive.grounded
    )
    going = np.flatnonzero((drive.speeds >= GOING_WELL_MPS) & grounded)
    if not len(going):
        return None
    first = int(np.argmax(drive.checkpoints == drive.checkpoints[-1]))
    end = int(going[-1]) - max(1, round(TAIL_TRIM_S / drive.period_s))
    while end > first and not grounded[end]:
        end -= 1
    for index in range(first + 1, end + 1):
        if not new_ground(drive.positions, drive.speeds, index, period_s=drive.period_s):
            end = index - 1
            break
    return max(end, first)


def nearest_end(drive: Drive, end: int) -> int:
    """Where between its last checkpoint and ``end`` the car was nearest to its next
    target, on the ground: there the trail ends. ``end`` itself where gaps are not known."""

    if drive.gaps is None:
        return end
    first = int(np.argmax(drive.checkpoints == drive.checkpoints[-1]))
    best = first
    for index in range(first + 1, end + 1):
        if drive.grounded is not None and not drive.grounded[index]:
            continue
        if drive.gaps[index] < drive.gaps[best]:
            best = index
    return best if math.isfinite(float(drive.gaps[best])) else end


def build_candidate(
    drive: Drive, *, finish_zone: FinishZone | None = None, tail_s: float | None = None
) -> Candidate | None:
    """The line a race would make and what it is worth; ``None`` if it makes no line.

    With ``tail_s`` (the fourth design) an unfinished race's line ends that long after
    its last checkpoint, on the ground, instead of where the car was nearest to its next
    target."""

    positions = np.asarray(drive.positions, dtype=np.float64)
    checkpoints = np.asarray(drive.checkpoints, dtype=np.int64)
    if len(positions) < 2:
        return None
    try:
        if drive.finish_ms is not None:
            # As a track made from a finished lap: the line ends inside the finish it
            # reached and runs on through it.
            gate = None if finish_zone is None else finish_gate_reached(finish_zone, positions[-1])
            keeps_crossing = (
                gate is not None
                and finish_zone is not None
                and well_inside_finish(finish_zone, gate, positions[-1])
            )
            points, labels = build_reward_line(
                positions,
                checkpoints,
                finish_gate=gate,
                finish_target=positions[-1] if keeps_crossing else None,
            )
            key = TrailKey(True, int(checkpoints.max()), 0.0, int(drive.finish_ms))
            race_s = round(int(drive.finish_ms) / 1000, 3)
        else:
            end = usable_end(drive)
            if end is None:
                return None
            if tail_s is None:
                end = nearest_end(drive, end)
            else:
                cut = int(np.argmax(checkpoints == checkpoints[-1]))
                cut += max(1, round(tail_s / drive.period_s))
                while cut < end and drive.grounded is not None and not drive.grounded[cut]:
                    cut += 1
                end = min(end, cut)
            points, labels = build_reward_line(
                positions[: end + 1], checkpoints[: end + 1], runout_m=0.0
            )
            taken = int(labels[-1])
            steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
            along = np.concatenate(([0.0], np.cumsum(steps)))
            tail_m = float(along[-1] - along[int(np.argmax(labels == taken))])
            gap_m = math.inf if drive.gaps is None else float(drive.gaps[end])
            key = TrailKey(False, taken, tail_m, None, gap_m)
            race_s = round(end * drive.period_s, 3)  # sample ``end`` came after ``end`` decisions
        Centerline(points, labels)  # the same checks a car's environment will make
    except (TrackError, CenterlineError):
        return None
    return Candidate(key, points, labels, race_s)


# --------------------------------------------------------------------------------------
# The shared files
# --------------------------------------------------------------------------------------


def stamp(folder: Path) -> int | None:
    """Changes whenever the trail does (cheap enough to look at before every race)."""

    try:
        return (folder / TRAIL_FILE).stat().st_mtime_ns
    except OSError:
        return None


def read_state(folder: Path) -> TrailState | None:
    try:
        return TrailState.from_json(json.loads((folder / TRAIL_FILE).read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _replace(source: Path, target: Path) -> None:
    """Put ``source`` in ``target``'s place. On Windows that fails while another process
    has the target open, which a reader only ever has for a moment."""

    for _attempt in range(80):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            time.sleep(0.025)
    os.replace(source, target)


def _write_json(path: Path, record: dict[str, Any]) -> None:
    scratch = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    scratch.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    _replace(scratch, path)


class _Lock:
    """One adopter at a time. A car never waits long for it: a race that is not weighed
    now is followed by another in a few seconds."""

    def __init__(self, path: Path, *, wait_s: float = 2.0, stale_s: float = 15.0) -> None:
        self.path, self.wait_s, self.stale_s = path, wait_s, stale_s
        self.held = False

    def __enter__(self) -> bool:
        deadline = time.monotonic() + self.wait_s
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                self.held = True
                return True
            except (FileExistsError, PermissionError):
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_s:
                        self.path.unlink(missing_ok=True)  # its holder died
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.02)

    def __exit__(self, *_: object) -> None:
        if self.held:
            with contextlib.suppress(OSError):
                self.path.unlink(missing_ok=True)
            self.held = False


def adopt(
    folder: Path,
    candidate: Candidate,
    *,
    map_uid: str,
    map_sha256: str,
    by: str,
    ways: bool = False,
    sequence: Any = None,
) -> TrailState | None:
    """Make ``candidate`` the trail if it still beats the one that stands; the new state,
    or ``None`` when it does not (another car got further meanwhile). With ``ways`` (the
    fourth design) only more checkpoints or a finish beat a trail, and the ways begin
    anew from the new trail. ``sequence``: the checkpoint groups the race took, in order
    (``TrailState.sequence``)."""

    with _Lock(folder / TRAIL_LOCK_FILE) as held:
        if not held:
            return None
        current = read_state(folder)
        if current is not None and not candidate.key.beats(current.key, by_gap=not ways):
            return None
        scratch = folder / f"{CENTERLINE_FILE}.{os.getpid()}.tmp"
        write_reward_line(
            scratch,
            candidate.points,
            candidate.labels,
            map_uid=map_uid,
            map_sha256=map_sha256,
            spacing_m=LINE_SPACING_M,
            lap_sha256="0" * 64,
            source_kind=EXPLORE_SOURCE,
        )
        # The line first, then its record: a car looks for a change in the record, and by
        # then the line it names is there.
        _replace(scratch, folder / CENTERLINE_FILE)
        steps = np.linalg.norm(np.diff(candidate.points, axis=0), axis=1)
        state = TrailState(
            version=0 if current is None else current.version + 1,
            key=candidate.key,
            length_m=float(steps.sum()),
            by=by,
            at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            sequence=None if sequence is None else tuple(int(group) for group in sequence),
            race_s=candidate.race_s,
        )
        _write_json(folder / TRAIL_FILE, state.to_json())
        with (folder / TRAIL_LOG_FILE).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(state.to_json() | {"unix_s": round(time.time(), 1)}) + "\n")
        with contextlib.suppress(OSError):  # a copy for the record only
            kept = folder / LINES_FOLDER
            kept.mkdir(exist_ok=True)
            shutil.copyfile(folder / CENTERLINE_FILE, kept / f"v{state.version:03d}.csv")
        if ways:
            _write_ways(folder, Ways(level_of(state.key), {}))
        return state


# --------------------------------------------------------------------------------------
# The ways beyond the trail (the fourth design)
# --------------------------------------------------------------------------------------


def cell_of(position: Any) -> tuple[int, int, int]:
    """The patch of ground a position lies in."""

    x, y, z = (
        math.floor(float(value) / size) for value, size in zip(position, WAY_CELL_M, strict=True)
    )
    return int(x), int(y), int(z)


def cell_name(cell: tuple[int, int, int]) -> str:
    return f"{cell[0]}_{cell[1]}_{cell[2]}"


def cell_from(name: str) -> tuple[int, int, int]:
    x, y, z = name.split("_")
    return int(x), int(y), int(z)


def level_of(key: TrailKey) -> int:
    """The checkpoints every way beyond a trail worth ``key`` has taken; -1 for a
    finished trail, which has no ways."""

    return -1 if key.finished else key.checkpoints


@dataclass(frozen=True, slots=True)
class Ways:
    """The ways as their file has them: for every patch of ground reached with ``level``
    checkpoints, the file of the line that leads there, how many of its points do, and
    how many decisions the race needed to get there."""

    level: int
    cells: Mapping[str, tuple[str, int, int]]


def ways_stamp(folder: Path) -> int | None:
    """Changes whenever the ways do (cheap enough to look at before every race)."""

    try:
        return (folder / WAYS_FILE).stat().st_mtime_ns
    except OSError:
        return None


def read_ways(folder: Path) -> Ways | None:
    try:
        raw = json.loads((folder / WAYS_FILE).read_text(encoding="utf-8"))
        cells = {
            str(name): (str(entry[0]), int(entry[1]), int(entry[2]))
            for name, entry in raw["cells"].items()
        }
        return Ways(int(raw["level"]), cells)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def _write_ways(folder: Path, ways: Ways) -> None:
    path = folder / WAYS_FILE
    record = {
        "schema_version": 1,
        "level": ways.level,
        "cells": {name: list(entry) for name, entry in ways.cells.items()},
    }
    scratch = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    scratch.write_text(json.dumps(record) + "\n", encoding="utf-8", newline="\n")
    _replace(scratch, path)


def find_ways(
    drive: Drive, known: Mapping[str, tuple[str, int, int]]
) -> tuple[FloatArray, dict[str, tuple[int, int]]] | None:
    """What an unfinished race adds to the ways: its line as rows of x, y, z and
    checkpoint label, and for every patch of ground it reached after its last checkpoint
    that is not ``known`` (or that it reached clearly quicker than the known way does),
    how many of the line's points lead there and how many decisions it took. ``None``
    when it adds nothing.

    A patch counts where the car was on the ground and going well, and only up to where
    the race's path still belongs on a line (``usable_end``): not the last second before
    a wall, not the air, not ground it had driven through already.
    """

    positions = np.asarray(drive.positions, dtype=np.float64)
    checkpoints = np.asarray(drive.checkpoints, dtype=np.int64)
    if drive.finish_ms is not None or len(positions) < 2:
        return None
    grounded = np.ones(len(positions), dtype=np.bool_) if drive.grounded is None else drive.grounded
    first = int(np.argmax(checkpoints == checkpoints[-1]))
    # First what is cheap: is any patch of this race new, or reached clearly quicker?
    going = np.flatnonzero((np.asarray(drive.speeds) >= GOING_WELL_MPS) & grounded)
    going = going[going >= first]
    if not len(going):
        return None
    patches = np.floor(positions[going] / np.asarray(WAY_CELL_M)).astype(np.int64)
    _, firsts = np.unique(patches, axis=0, return_index=True)
    reached: dict[str, int] = {}
    for at in firsts:  # the first time the race was in each patch
        index = int(going[at])
        name = cell_name((int(patches[at, 0]), int(patches[at, 1]), int(patches[at, 2])))
        had = known.get(name)
        if had is None or index <= had[2] * WAY_QUICKER:
            reached[name] = index
    if not reached:
        return None
    end = usable_end(drive)
    if end is None:
        return None
    try:
        points, labels = build_reward_line(
            positions[: end + 1], checkpoints[: end + 1], runout_m=0.0
        )
        Centerline(points, labels)  # the same checks a car's environment will make
    except (TrackError, CenterlineError):
        return None
    steps = np.linalg.norm(np.diff(positions[: end + 1], axis=0), axis=1)
    travelled = np.concatenate(([0.0], np.cumsum(steps)))
    if not travelled[-1] > 0.0:
        return None
    level = int(checkpoints[-1])
    found: dict[str, tuple[int, int]] = {}
    for name, index in reached.items():
        if index > end:
            continue
        keep = math.ceil(float(travelled[index] / travelled[-1]) * (len(points) - 1)) + 1
        keep = min(keep, len(points))
        if keep < WAY_LEAST_POINTS or int(labels[keep - 1]) != level:
            continue
        found[name] = (keep, index)
    if not found:
        return None
    return np.column_stack((points, labels.astype(np.float64))), found


def file_ways(
    folder: Path,
    *,
    level: int,
    line: FloatArray,
    found: Mapping[str, tuple[int, int]],
    by: str,
    tag: str,
) -> int:
    """Add what a race found (``find_ways``) to the ways, if they are still of the race's
    level; how many patches got a way or a quicker one."""

    with _Lock(folder / TRAIL_LOCK_FILE, wait_s=0.3) as held:
        if not held:
            return 0  # the ground will be found again
        state = read_state(folder)
        if state is None or level_of(state.key) != level:
            return 0
        ways = read_ways(folder)
        cells = dict(ways.cells) if ways is not None and ways.level == level else {}
        fresh = {
            name: entry
            for name, entry in found.items()
            if name not in cells or entry[1] <= cells[name][2] * WAY_QUICKER
        }
        if not fresh:
            return 0
        relative = f"L{level}/{tag}.npy"
        target = folder / WAYS_FOLDER / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        scratch = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        with scratch.open("wb") as handle:
            np.save(handle, np.asarray(line, dtype=np.float64))
        _replace(scratch, target)
        new = sum(1 for name in fresh if name not in cells)
        for name, (keep, steps) in fresh.items():
            cells[name] = (relative, int(keep), int(steps))
        _write_ways(folder, Ways(level, cells))
        with contextlib.suppress(OSError):  # for the record only
            far = max(fresh, key=lambda name: fresh[name][0])
            record = {
                "unix_s": round(time.time(), 1),
                "level": level,
                "by": by,
                "file": relative,
                "new": new,
                "quicker": len(fresh) - new,
                "cells": len(cells),
                "far": [round(float(value), 1) for value in line[fresh[far][0] - 1, :3]],
            }
            with (folder / WAYS_LOG_FILE).open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record) + "\n")
        return len(fresh)


def load_way(folder: Path, file: str) -> FloatArray:
    """The rows (x, y, z, checkpoint label) of one race's line among the ways."""

    rows = np.load(folder / WAYS_FOLDER / file)
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError(f"{file} is not a way's line")
    return np.asarray(rows, dtype=np.float64)


def way_weights(cells: Mapping[str, Any]) -> tuple[list[str], FloatArray]:
    """The patches that have a way, and for each how much unknown ground lies around it:
    one, and one more for each of its eight neighbours (at any height) no car has
    reached. A race drives to a patch with odds of this over one more than the times the
    car has driven to it before."""

    names = list(cells)
    where = [cell_from(name) for name in names]
    columns = {(x, z) for x, _y, z in where}
    around = [(dx, dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz]
    weights = [
        1.0 + sum((x + dx, z + dz) not in columns for dx, dz in around) for x, _y, z in where
    ]
    return names, np.asarray(weights, dtype=np.float64)


# --------------------------------------------------------------------------------------
# A new explore track
# --------------------------------------------------------------------------------------


def seed_line(
    start: Any, forward: Any, *, length_m: float = SEED_LENGTH_M
) -> tuple[FloatArray, IntArray]:
    """The stub a trail starts as: straight ahead of where the map puts the car."""

    origin = np.asarray(start, dtype=np.float64)
    heading = np.asarray(forward, dtype=np.float64)
    norm = float(np.linalg.norm(heading))
    if origin.shape != (3,) or heading.shape != (3,) or not norm > 1e-6:
        raise TrackError("a trail needs the start's position and the way the car faces")
    marks = np.arange(0.0, length_m + 1e-9, LINE_SPACING_M)
    points = origin + marks[:, None] * (heading / norm)
    return points, np.zeros(len(points), dtype=np.int64)


def add_explore_track(
    *,
    tracks_root: Path,
    project_root: Path,
    map_path: Path,
    map_uid: str,
    map_sha256: str,
    start: Any,
    forward: Any,
    track_id: str,
    name: str | None = None,
    downloaded: bool = False,
) -> Track:
    """Create ``tracks/<id>`` for a map from nothing but where its start is."""

    map_path = map_path.expanduser().resolve()
    if not valid_track_id(track_id):
        raise TrackError(f"track id {track_id!r} must be lowercase letters, digits and hyphens")
    folder = tracks_root / track_id
    if (folder / TRACK_FILE).exists() or (folder / CENTERLINE_FILE).exists():
        raise TrackError(f"track '{track_id}' already exists; choose another --id.")
    points, labels = seed_line(start, forward)
    line_path = folder / CENTERLINE_FILE
    write_reward_line(
        line_path,
        points,
        labels,
        map_uid=map_uid,
        map_sha256=map_sha256,
        spacing_m=LINE_SPACING_M,
        lap_sha256="0" * 64,
        source_kind=EXPLORE_SOURCE,
    )
    state = TrailState(
        version=0,
        key=TrailKey(),
        length_m=SEED_LENGTH_M,
        by="",
        at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    _write_json(folder / TRAIL_FILE, state.to_json())
    _write_ways(folder, Ways(0, {}))
    track = Track(
        id=track_id,
        name=name or map_path.name.removesuffix(".Map.Gbx"),
        map_path=map_path,
        map_uid=map_uid,
        centerline=line_path.resolve().relative_to(project_root.resolve()).as_posix(),
        length_m=SEED_LENGTH_M,
        # The gym's limit: far above any race on a short map, which the cars end themselves
        # (``race_limit_s``), so that one on a long map can reach the finish.
        episode_timeout_s=EXPLORE_CAP_S,
        source=EXPLORE_SOURCE,
        downloaded=downloaded,
        fall_below_m=EXPLORE_FALL_BELOW_M,
        reward=EXPLORE_REWARD,
        # A trail carries the checkpoint count of the race it was made from.
        checkpoint_regression_tolerance=NUMBERED_LINE_CHECKPOINT_TOLERANCE,
    )
    write_track(tracks_root, track)
    return track


def is_explore(track: Track | None) -> bool:
    return track is not None and track.source == EXPLORE_SOURCE
