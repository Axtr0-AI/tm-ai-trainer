"""Make a track's reward line from one driven lap.

The lap comes as a TICK input file. It is replayed in a headless gym, which gives the car's
exact position on every tick in the same coordinates training uses. Only those positions
are kept: the line says where the road goes, never how fast or with which inputs it was
driven. The reward measures progress along it, and the driver sees the next points of it,
so the lap should follow the middle of the road at any speed, not a racing line.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.config import ProgressConfig
from tmrl_speedrun.lap_recorder import FINISH_REACH_M, FinishGate, FinishZone, finish_gates
from tmrl_speedrun.progress import Centerline, OrderedProgressTracker
from tmrl_speedrun.protocol import map_uid_fingerprint
from tmrl_speedrun.tick_maps import open_gym_map
from tmrl_speedrun.tracks import (
    CENTERLINE_FILE,
    NUMBERED_LINE_CHECKPOINT_TOLERANCE,
    TRACK_FILE,
    Track,
    TrackError,
    track_id_from_name,
    valid_track_id,
    write_track,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

LINE_SPACING_M = 4.0  # as the TMRL-TRAIN line
LINE_SMOOTHING_M = 12.0  # averages out the small wobbles of a hand-driven lap
SOURCE_KIND = "tick_input_replay"
LIVE_SOURCE_KIND = "live_telemetry_lap"
# The line runs on straight past the finish, so progress keeps counting until the car is
# through the finish trigger wherever it crosses, not only where the reference lap did.
FINISH_RUNOUT_M = 30.0
# A line made from a lap is where a car really was, so a car far under it has left the
# route and its race ends (``Track.fall_below_m``). Up to download 0.5 a new track got 6 m,
# about two car lengths, and that blocked many maps: the owner had to raise it by hand on 4
# of 7 lap-made maps (on Bathroom Plunge 998 of 1,000 laps ended "fallen"; Puzzle Wood Box
# and Niflheim were blocked too; 25 m freed all three, and Two Taps needed 12 m). A download
# user has no setting for it and no message saying why a league never finishes (code check
# of 2026-11-27, item 6). So a new track gets at least this much ...
DRIVEN_LAP_FALL_BELOW_M = 25.0
# ... and more where its own line drops further within a short stretch: the largest drop
# within this many metres across the ground (about the furthest the progress search
# follows a car in one decision), plus a margin of two car lengths. A car that drops
# sooner than the lap did there is that far under the line it is measured against, and
# still on the route. Only tracks made from now on get it; a track keeps the value it was
# made with, because its runs were trained with it.
FALL_DROP_REACH_M = 24.0
FALL_BELOW_MARGIN_M = 6.0
FALL_DROP_LOOK_POINTS = 128  # how many points ahead of each a drop is looked for
# ... but never more than this. Only 25 m was ever tried in a league (and it freed Bathroom
# Plunge, whose line drops about 42 m, Puzzle Wood Box and Niflheim), and the shipped
# recipes count a car more than 30 m from the line as off the track anyway
# (``progress.max_lateral_distance_m``). A looser rule (the owner's lines would give 42 to
# 54 m) would let a car that fell 30-50 m anywhere on the map go on, charged by the second,
# until the stuck rule ends it. A larger value is for a person to set by hand.
FALL_BELOW_MOST_M = 30.0
# What ``add_track_from_trace`` is given to set the fall rule from the line itself.
FALL_BELOW_FROM_LINE: Literal["from_line"] = "from_line"
# How much of a line's end is moved over to end in the middle of the finish trigger.
FINISH_APPROACH_M = 100.0
# A lap that crossed the finish this far inside it, to both sides, keeps its own crossing
# as the line's end.
FINISH_INSIDE_M = 5.0
# A lap is replayed for at most this long after its last input before it counts as
# unfinished: 60 s. It was 10 s until the code check of 2026-11-27 (item 111), which cut
# off and refused a lap held at full throttle for its last 10 s or more; a PB read from the
# game's replay (``read_lap_inputs``) often ends like that, since the replay keeps only the
# input changes. A lap that finishes stops at once, so only a lap that would have been
# refused is replayed longer.
REPLAY_TAIL_TICKS = 6_000
MAX_REPLAY_TICKS = 180_000  # 30 minutes
DECISION_TICKS = 5
# The run's time limit: this many times the reference lap, never under the floor.
TIMEOUT_FACTOR = 2.0
TIMEOUT_FLOOR_S = 60.0
MIN_FINAL_PROGRESS = 0.98


# Checkpoint marks on a line made from the player's lap (``strict_checkpoints``). The progress
# search lets a car with k checkpoints use line segments labelled up to k + 1 (and k - tol up
# to k + 1 + tol), so with labels that only count the lap's checkpoints a car could go round
# one checkpoint, or with the tolerance of 1 every other one, and still be paid to the end
# (5 - Mania Plastic Park, 2026-11-30: cars went round 2 of 4 and never finished). A strict
# line is labelled one higher (1 before the first checkpoint, j + 1 after checkpoint j),
# each step this far past where the lap took the checkpoint, and its tolerance is 0: a car
# that goes round any checkpoint is paid no further than just past it; one that takes a
# checkpoint earlier than the lap did, or whose count comes a moment late, is still followed.
CHECKPOINT_MARK_AFTER_M = 8.0
MARKED_LINE_CHECKPOINT_TOLERANCE = 0
# A recorded position this close to a checkpoint's trigger box counts as going through it
# (the game's position packets are some metres apart at speed; segments between them are
# tested too).
CHECKPOINT_BOX_MARGIN_M = 1.0


def _segment_meets_box(a: FloatArray, b: FloatArray, low: FloatArray, high: FloatArray) -> bool:
    """Whether the straight move from ``a`` to ``b`` passes through the box (slab test)."""

    direction = b - a
    enter, leave = 0.0, 1.0
    for axis in range(3):
        if abs(direction[axis]) < 1e-12:
            if a[axis] < low[axis] or a[axis] > high[axis]:
                return False
            continue
        t1 = (low[axis] - a[axis]) / direction[axis]
        t2 = (high[axis] - a[axis]) / direction[axis]
        enter, leave = max(enter, min(t1, t2)), min(leave, max(t1, t2))
        if enter > leave:
            return False
    return True


def checkpoint_counts(
    positions: Any, checkpoints: Sequence[Any], *, margin_m: float = CHECKPOINT_BOX_MARGIN_M
) -> IntArray | None:
    """How many of the map's checkpoints a recorded lap had gone through at each of its
    positions, from the checkpoints' trigger boxes (``lap_recorder.read_checkpoints``):
    each counts from the first move that passes through one of its boxes. ``None`` when the
    lap did not go through every checkpoint (then its line can carry no marks)."""

    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        return None
    entries: list[int] = []
    for checkpoint in checkpoints:
        lows = np.asarray(checkpoint.lows, dtype=np.float64) - margin_m
        highs = np.asarray(checkpoint.highs, dtype=np.float64) + margin_m
        entry = next(
            (
                index
                for index in range(1, len(points))
                if any(
                    _segment_meets_box(points[index - 1], points[index], low, high)
                    for low, high in zip(lows, highs, strict=True)
                )
            ),
            None,
        )
        if entry is None:
            return None
        entries.append(entry)
    counts = np.zeros(len(points), dtype=np.int64)
    for entry in entries:
        counts[entry:] += 1
    return counts


# The reward values a map added from a lap gets on top of its recipe's (review of
# 2026-12-04, item 7): the rest of the line is paid at the finish, so that on a wide finish
# the fastest laps are not ranked by where they crossed; and a step may be paid for up to
# 25 m of the line, not 12, so that a cut across a tight loop is paid in full (Sanded
# Scree's U-turn jumped 19.8 m in a step). Maps added before keep what they were made with.
NEW_TRACK_REWARD: tuple[tuple[str, float], ...] = (
    ("finish_rest_of_line", 1.0),
    ("max_progress_delta_m", 25.0),
)
def whole_race_from_one_lap(
    positions: Any,
    *,
    lap_end: int,
    rejoin: int,
    laps: int,
    checkpoints: Sequence[Any] = (),
) -> tuple[FloatArray, IntArray]:
    """A multi-lap race's path and checkpoint counts from one recorded lap
    (``lap_recorder.RecordedLap`` with ``race_laps`` above 1).

    ``positions`` are lap 1 up to the lap line (``[: lap_end + 1]``), then lap 2 until the
    car was back on lap 1's road at ``positions[rejoin]``. Every further lap is that way
    from the line back onto lap 1's road, then lap 1 on from there to the line: the start
    can lie off the lap line, and lap 2 leaves the line by another way than lap 1 left the
    start.

    The counts (from the checkpoints' trigger boxes, as ``checkpoint_counts``) go on from
    lap to lap, and the lap line counts as one more: the simulator's
    ``race.checkpoints_taken`` does so (G - Sanded Scree, 2026-12-03: 9 checkpoints, 10
    after lap 1, 20 after lap 2). All zero, as for a lap with no marks, when no checkpoints
    are given or a lap's way misses one."""

    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise TrackError("a lap needs one xyz position per sample")
    if not 0 < lap_end < len(points) or not 0 <= rejoin <= lap_end:
        raise TrackError("the lap's end and where lap 2 rejoined it must lie within the lap")
    if laps < 2:
        raise TrackError("a race of one lap is its lap; there is nothing to repeat")
    first = points[: lap_end + 1]
    loop = np.concatenate([points[lap_end + 1 :], first[rejoin:]])
    first_counts = checkpoint_counts(first, checkpoints) if len(checkpoints) else None
    loop_counts = checkpoint_counts(loop, checkpoints) if len(checkpoints) else None
    path = np.concatenate([first] + [loop] * (laps - 1))
    if first_counts is None or loop_counts is None:
        return path, np.zeros(len(path), dtype=np.int64)
    counts = [first_counts]
    base = int(first_counts[-1])
    for _lap in range(1, laps):
        base += 1  # the lap line
        counts.append(loop_counts + base)
        base += int(loop_counts[-1])
    return path, np.concatenate(counts)


def marked_labels(
    points: Any, labels: Any, *, after_m: float = CHECKPOINT_MARK_AFTER_M
) -> IntArray:
    """A strict line's labels from a lap's own ("how many checkpoints when it was here"):
    one higher, each step moved ``after_m`` further along the line."""

    points = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    behind = np.searchsorted(along, along - after_m, side="right") - 1
    return labels[np.clip(behind, 0, len(labels) - 1)] + 1


@dataclass(frozen=True, slots=True)
class LapTrace:
    """A replayed lap: the car's position and checkpoint count before and after every tick."""

    map_uid: str
    positions: FloatArray  # (N, 3) metres
    checkpoints: IntArray  # (N,) checkpoints taken so far
    finish_ms: int | None
    # The map's finish triggers, read from the map while the lap was replayed on it
    # (``replay_lap``); ``None`` when not read or the map shows none.
    finish_zone: FinishZone | None = None


@dataclass(frozen=True, slots=True)
class LineCheck:
    """How the lap the line was made from scores on that line."""

    final_progress: float
    furthest_from_line_m: float
    rejected_jumps: int
    backward_steps: int
    samples: int

    @property
    def ok(self) -> bool:
        return self.final_progress >= MIN_FINAL_PROGRESS and self.rejected_jumps == 0


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_lap_inputs(
    path: Path, *, map_path: Path | None = None, log: Callable[[str], None] = print
) -> tuple[Any, ...]:
    """The actions of a TICK input file, or of the lap in one of the game's replays
    (``.Replay.Gbx``; it must be of the map at ``map_path`` and driven with no respawn)."""

    try:
        import tickgym
    except ImportError as exc:
        raise TrackError("tickgym is not installed; run: pip install tickgym") from exc
    from tmrl_speedrun.replay_file import ReplayError, clean_name, is_replay_file, lap_for_map

    if is_replay_file(path):
        from tmrl_speedrun.game_map import map_identity

        identity = map_identity(map_path) if map_path is not None else None
        try:
            lap = lap_for_map(path, identity[0] if identity else None)
        except ReplayError as exc:
            raise TrackError(f"the replay cannot be used: {exc}") from exc
        time_words = "" if lap.time_ms is None else f" of {lap.time_ms / 1000:.3f} s"
        log(
            f"Read the replay's lap{time_words} on {clean_name(lap.map_name) or lap.map_uid} "
            f"({len(lap.inputs)} input changes). Only the car's positions will be kept."
        )
        try:
            return tuple(tickgym.InputText.parse(lap.input_text()))
        except ValueError as exc:
            raise TrackError(f"the replay's inputs could not be used: {exc}") from exc
    try:
        return tuple(tickgym.InputText.read(path))
    except OSError as exc:
        raise TrackError(f"cannot read the lap's input file {path}: {exc}") from exc
    except ValueError as exc:
        raise TrackError(f"{path} is not a TICK input file: {exc}") from exc


def replay_lap(map_path: Path, actions: Sequence[Any], *, client: Any | None = None) -> LapTrace:
    """Drive ``actions`` in a headless gym and record where the car is on every tick."""

    try:
        import tickgym
    except ImportError as exc:
        raise TrackError("tickgym is not installed; run: pip install tickgym") from exc
    if not map_path.is_file():
        raise TrackError(f"map file not found: {map_path}")
    seed_kind = tickgym.InputActionKind.SEED
    seed = next((int(action.value) for action in actions if action.kind == seed_kind), 1)
    by_tick: dict[int, list[Any]] = {}
    for action in actions:
        if action.kind != seed_kind:
            by_tick.setdefault(max(0, int(action.tick)), []).append(action)
    if not by_tick:
        raise TrackError("the lap's input file holds no inputs")
    last_input_tick = max(by_tick)
    try:
        session = open_gym_map(client or tickgym.Client(), map_path)
    except tickgym.TickError as exc:
        hint = " Start TICK and try again." if exc.code == "unreachable" else ""
        raise TrackError(f"TICK could not open the map: {exc.message}.{hint}") from exc
    positions: list[tuple[float, ...]] = []
    checkpoints: list[int] = []
    try:
        gym: Any = session.connect(tickgym.TelemetryGroup.RACE | tickgym.TelemetryGroup.VEHICLE)
        try:
            sample: Any = gym.reset(seed=seed)
            while True:
                positions.append(tuple(float(value) for value in sample.vehicle.position))
                checkpoints.append(int(sample.race.checkpoints_taken))
                tick = int(gym.next_tick)
                if (
                    sample.finished
                    or tick > last_input_tick + REPLAY_TAIL_TICKS
                    or tick > MAX_REPLAY_TICKS
                ):
                    break
                sample = gym.step(1, [at_tick(action, tick) for action in by_tick.get(tick, ())])
            finish_ms = int(sample.race.race_time_ms) if sample.finished else None
            map_uid = str(gym.map.map_uid)
            # The map is open here anyway: its finish triggers, so that the line made from
            # this lap ends inside the finish and runs on through it, as a lap captured in
            # the game does (code check of 2026-11-27, item 7).
            finish_zone = map_finish_zone(gym.map)
        finally:
            gym.close()
    finally:
        session.close()
    return LapTrace(
        map_uid=map_uid,
        positions=np.asarray(positions, dtype=np.float64),
        checkpoints=np.asarray(checkpoints, dtype=np.int64),
        finish_ms=finish_ms,
        finish_zone=finish_zone,
    )


def map_finish_zone(info: Any) -> FinishZone | None:
    """A map's finish triggers, from what a gym says about its map (``gym.map``); ``None``
    when it shows none. A help only: a map whose triggers cannot be read still makes a
    line, which then ends where the lap ended (as before this was read)."""

    try:
        import tickgym
    except ImportError:
        return None
    try:
        ends = (tickgym.WaypointKind.FINISH, tickgym.WaypointKind.MULTILAP)
        vertices: list[Any] = []
        triangles: list[Any] = []
        for waypoint in getattr(info, "waypoints", None) or ():
            if waypoint.kind in ends and len(waypoint.triangles):
                offset = sum(len(block) for block in vertices)
                vertices.append(np.asarray(waypoint.vertices, dtype=np.float64))
                triangles.append(np.asarray(waypoint.triangles, dtype=np.int64) + offset)
        if not vertices:
            return None
        laps = max(1, int(getattr(info, "lap_count", 1)))
        return FinishZone(np.concatenate(vertices), np.concatenate(triangles), crossings=laps)
    except (AttributeError, TypeError, ValueError):
        return None


def at_tick(action: Any, tick: int) -> Any:
    """The action at ``tick`` (an input before the race start is applied at its first tick)."""

    return action if int(action.tick) == tick else type(action)(tick, action.kind, action.value)


def build_reward_line(
    positions: FloatArray,
    checkpoints: IntArray,
    *,
    spacing_m: float = LINE_SPACING_M,
    smoothing_m: float = LINE_SMOOTHING_M,
    runout_m: float = FINISH_RUNOUT_M,
    finish_gate: FinishGate | None = None,
    approach_m: float = FINISH_APPROACH_M,
    finish_target: Any | None = None,
) -> tuple[FloatArray, IntArray]:
    """Evenly spaced, lightly smoothed points along a driven path, with checkpoint labels.

    A point's label is how many checkpoints the lap had taken when it was there. The last
    ``runout_m`` continue straight on from where the lap ended.

    With ``finish_gate`` (the finish trigger the lap went through), the line's last
    ``approach_m`` are moved over, gradually, so that it ends in the middle of that trigger,
    and the run-out goes on through the trigger instead of straight on. A lap may clip a
    finish at its very edge, or reach it off a wall; a line that copied that would lead a
    car past the finish rather than into it. With ``finish_target`` the line ends at that
    point instead of the trigger's middle: a lap that crossed a wide finish well inside it
    keeps its own crossing (see ``well_inside_finish``).
    """

    positions = np.asarray(positions, dtype=np.float64)
    checkpoints = np.asarray(checkpoints, dtype=np.int64)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) != len(checkpoints):
        raise TrackError("a lap needs one xyz position and one checkpoint count per sample")
    if not np.isfinite(positions).all():
        raise TrackError("the lap holds a position that is not a number")
    if spacing_m <= 0 or smoothing_m < 0:
        raise TrackError("line spacing must be positive and smoothing not negative")
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    # Standing still (the start) adds samples but no road.
    keep = np.concatenate(([True], steps > 1e-4))
    positions, checkpoints = positions[keep], np.maximum.accumulate(checkpoints[keep])
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    travelled = np.concatenate(([0.0], np.cumsum(steps)))
    length = float(travelled[-1])
    if length < 4 * spacing_m:
        raise TrackError(f"the lap only covers {length:.1f} m, too short for a reward line")
    count = max(2, math.ceil(length / spacing_m)) + 1
    marks = np.linspace(0.0, length, count)
    points = np.column_stack([np.interp(marks, travelled, positions[:, axis]) for axis in range(3)])
    window = round(smoothing_m / spacing_m)
    window += 1 - window % 2  # odd, so a point stays in the middle of its window
    if window >= 3 and len(points) > window:
        half = window // 2
        head, tail = np.repeat(points[:1], half, 0), np.repeat(points[-1:], half, 0)
        padded = np.concatenate((head, points, tail))
        kernel = np.ones(window) / window
        smooth = np.column_stack(
            [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)]
        )
        # The start and the finish stay exactly where the car was.
        smooth[0], smooth[-1] = points[0], points[-1]
        points = smooth
    labels = checkpoints[np.searchsorted(travelled, marks, side="right") - 1]
    heading = points[-1] - points[-2]
    heading /= np.linalg.norm(heading)
    if finish_gate is not None:
        points, heading = steer_to_gate(
            points, heading, finish_gate, approach_m, target=finish_target
        )
    if runout_m > 0:
        # Whole steps, then one that lands exactly on the run-out's end.
        steps_out = np.append(np.arange(spacing_m, runout_m - 1e-6, spacing_m), runout_m)
        points = np.concatenate((points, points[-1] + steps_out[:, None] * heading))
        labels = np.concatenate((labels, np.repeat(labels[-1], len(steps_out))))
    return points, labels.astype(np.int64)


def finish_gate_reached(zone: FinishZone, last_position: Any) -> FinishGate | None:
    """The finish trigger a lap ended at: of a map's finishes, the one whose surface is
    nearest its end (the one it went through); of triggers equally near, the one whose
    middle is nearest.

    Until the code check of 2026-11-27 (item 114) the nearest middle alone decided. On a
    map with finish triggers of different sizes that could pick a small trigger beside the
    one the lap went through, and the line's end was then led into a trigger the lap never
    touched. Where a map has one finish, or the lap ended nearest the middle of the trigger
    it went through, the choice is the same as before. The line grown without a lap
    (``trail``) picks its finish here too.
    """

    end = np.asarray(last_position, dtype=np.float64)
    x, y, z = end.tolist()
    best: tuple[tuple[float, float], FinishGate] | None = None
    for gate, own in _finish_triggers(zone):
        # To the centimetre, so that a lap ending on the seam of two triggers side by side
        # is decided by their middles, as before.
        key = (round(own.distance((x, y, z)), 2), float(np.linalg.norm(gate.centre - end)))
        if best is None or key < best[0]:
            best = (key, gate)
    return None if best is None else best[1]


def _finish_triggers(zone: FinishZone) -> list[tuple[FinishGate, FinishZone]]:
    """Each separate trigger of a finish zone (as ``finish_gates`` finds them: triangles
    that share a corner are one trigger), with its own triangles."""

    parent = list(range(len(zone.vertices)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    rows = zone.triangles.tolist()
    for a, b, c in rows:
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    groups: dict[int, list[int]] = {}
    for row, (a, _b, _c) in enumerate(rows):
        groups.setdefault(root(a), []).append(row)
    triggers = []
    for members in groups.values():
        own = FinishZone(zone.vertices, zone.triangles[members], crossings=zone.crossings)
        # One trigger's triangles make one gate, the same one ``finish_gates`` gives for it
        # among the others (the same corners).
        triggers += [(gate, own) for gate in finish_gates(own)]
    return triggers


def well_inside_finish(
    zone: FinishZone, gate: FinishGate, end: Any, margin_m: float = FINISH_INSIDE_M
) -> bool:
    """Whether a lap crossed the finish at least ``margin_m`` inside it, to both sides.

    A finish can be several triggers side by side, far wider than the road a lap came
    in on (Fall 2026 - 01: three, 96 m across, the road arriving at an angle). The
    middle of the trigger the lap reached is then just some point of a wall, and a line
    led there asks for a longer way than the lap drove. Such a lap keeps its own
    crossing; only one that clipped the finish near its edge is led to a trigger's middle.
    """

    normal = np.asarray(gate.normal, dtype=np.float64)
    side = np.cross(normal, np.array([0.0, 1.0, 0.0]))
    length = float(np.linalg.norm(side))
    if length < 1e-6:
        return False  # a trigger lying flat has no sideways to speak of
    side /= length
    end = np.asarray(end, dtype=np.float64)
    x, y, z = end.tolist()
    reach = max(FINISH_REACH_M, zone.distance((x, y, z))) + 0.5
    for sign in (-1.0, 1.0):
        x, y, z = (end + sign * margin_m * side).tolist()
        if zone.distance((x, y, z)) > reach:
            return False
    return True


def steer_to_gate(
    points: FloatArray,
    heading: FloatArray,
    gate: FinishGate,
    approach_m: float,
    *,
    target: Any | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Move a line's end into the middle of a finish trigger (or to ``target``); returns
    the line and the direction through the trigger that a run-out should take.

    The move grows smoothly from nothing ``approach_m`` before the end to the whole
    distance at the end, over a longer stretch when the trigger's middle is far from where
    the lap ended, so the line keeps the shape of the road it follows.
    """

    points = np.array(points, dtype=np.float64)
    aim = gate.centre if target is None else target
    move = np.asarray(aim, dtype=np.float64) - points[-1]
    back = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points[::-1], axis=0), axis=1))))
    back = back[::-1]  # how far along the line each point is from its end
    reach = max(approach_m, 6.0 * float(np.linalg.norm(move)))
    share = np.clip(1.0 - back / reach, 0.0, 1.0)
    share = share * share * (3.0 - 2.0 * share)  # eases in and out
    points += share[:, None] * move
    normal = np.asarray(gate.normal, dtype=np.float64)
    facing = float(np.dot(normal, heading))
    if abs(facing) < 0.05:
        # The lap ran along the trigger's face: it came from the side that the stretch
        # before the end was on.
        before = points[int(np.argmax(back <= reach / 4))]
        facing = float(np.dot(normal, gate.centre - before))
    return points, (normal if facing >= 0 else -normal)


def write_reward_line(
    path: Path,
    points: FloatArray,
    labels: IntArray,
    *,
    map_uid: str,
    map_sha256: str,
    spacing_m: float,
    lap_sha256: str,
    source_kind: str = SOURCE_KIND,
) -> None:
    lines = [
        "# format=tmrl-centerline-v1",
        f"# source_kind={source_kind}",
        "# contains_driven_trajectory=true",
        "# contains_speed_or_inputs=false",
        f"# map_uid={map_uid}",
        f"# map_uid_fingerprint={map_uid_fingerprint(map_uid)}",
        f"# map_sha256={map_sha256}",
        f"# lap_inputs_sha256={lap_sha256}",
        f"# sample_spacing_m={spacing_m:.6f}",
        "# x,y,z,checkpoint",
    ]
    lines += [
        f"{x:.6f},{y:.6f},{z:.6f},{int(label)}"
        for (x, y, z), label in zip(points.tolist(), labels.tolist(), strict=True)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def check_reward_line(
    centerline: Centerline,
    trace: LapTrace,
    progress: ProgressConfig,
    *,
    runout_m: float = FINISH_RUNOUT_M,
) -> LineCheck:
    """Follow the lap along its own line the way training does, one decision at a time."""

    tracker = OrderedProgressTracker(centerline, progress)
    driven_m = centerline.total_length_m - runout_m
    furthest, rejected, backward, samples = 0.0, 0, 0, 0
    final = 0.0
    indices = list(range(0, len(trace.positions), DECISION_TICKS))
    if indices[-1] != len(trace.positions) - 1:
        indices.append(len(trace.positions) - 1)
    for index in indices:
        x, y, z = trace.positions[index].tolist()
        projection = tracker.update((x, y, z), int(trace.checkpoints[index]))
        samples += 1
        rejected += bool(projection.jump_rejected)
        backward += projection.delta_m < -0.5
        furthest = max(furthest, float(projection.lateral_distance_m))
        # Measured against the driven part: the run-out past the finish is extra.
        final = float(projection.arc_length_m) / max(driven_m, 1e-9)
    return LineCheck(min(final, 1.0), furthest, rejected, backward, samples)


def episode_timeout_for(reference_time_s: float) -> float:
    """A time limit that leaves a learning driver room: rounded up to ten seconds."""

    return max(TIMEOUT_FLOOR_S, math.ceil(reference_time_s * TIMEOUT_FACTOR / 10.0) * 10.0)


def line_drop_m(points: Any, *, reach_m: float = FALL_DROP_REACH_M) -> float:
    """The most a line drops within ``reach_m`` across the ground: for every point, how
    far below it the line comes before it is ``reach_m`` away from it on the map (seen from
    above). A sheer drop counts in full; a long gentle slope does not."""

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        return 0.0
    flat = points[:, [0, 2]]
    worst = 0.0
    for index in range(len(points) - 1):
        ahead = slice(index + 1, min(len(points), index + 1 + FALL_DROP_LOOK_POINTS))
        away = np.linalg.norm(flat[ahead] - flat[index], axis=1)
        beyond = np.flatnonzero(away > reach_m)
        near = len(away) if not len(beyond) else int(beyond[0])
        if near:
            heights = points[ahead, 1][:near]
            worst = max(worst, float(points[index, 1] - heights.min()))
    return worst


def fall_below_for(points: Any) -> tuple[float, float]:
    """The fall rule for a new track whose line is ``points``, and the line's own largest
    drop it was set from: that drop plus ``FALL_BELOW_MARGIN_M``, in whole metres, but no
    less than ``DRIVEN_LAP_FALL_BELOW_M`` and no more than ``FALL_BELOW_MOST_M``."""

    drop = line_drop_m(points)
    rule = min(
        FALL_BELOW_MOST_M,
        max(DRIVEN_LAP_FALL_BELOW_M, math.ceil(drop + FALL_BELOW_MARGIN_M)),
    )
    return float(rule), drop


def add_track(
    *,
    tracks_root: Path,
    project_root: Path,
    map_path: Path,
    lap_inputs_path: Path,
    progress: ProgressConfig,
    track_id: str | None = None,
    name: str | None = None,
    pb_seconds: float | None = None,
    client: Any | None = None,
    actions: Sequence[Any] | None = None,
    log: Callable[[str], None] = print,
) -> Track:
    """Create ``tracks/<id>`` for a map from one lap driven on it; returns the new track."""

    map_path = map_path.expanduser().resolve()
    chosen_id = track_id or track_id_from_name(name or map_path.name)
    # Checked before the lap is replayed, so a bad name costs nothing.
    if not valid_track_id(chosen_id):
        raise TrackError(f"track id {chosen_id!r} must be lowercase letters, digits and hyphens")
    if (tracks_root / chosen_id / TRACK_FILE).exists():
        raise TrackError(
            f"track '{chosen_id}' already exists. Its runs depend on its reward line, so it "
            "is not replaced; choose another --id."
        )
    if actions is None:
        actions = read_lap_inputs(lap_inputs_path, map_path=map_path, log=log)
    log(f"Replaying the lap on {map_path.name} in a headless gym ...")
    trace = replay_lap(map_path, actions, client=client)
    if trace.finish_ms is None:
        raise TrackError(
            "the lap in the input file does not reach the finish on this map, so it cannot "
            "define the route. Check that the file belongs to this map."
        )
    return add_track_from_trace(
        trace,
        tracks_root=tracks_root,
        project_root=project_root,
        map_path=map_path,
        progress=progress,
        track_id=track_id,
        name=name,
        pb_seconds=pb_seconds,
        source_kind=SOURCE_KIND,
        lap_sha256=sha256_of(lap_inputs_path) if lap_inputs_path.is_file() else "0" * 64,
        finish_zone=trace.finish_zone,
        # These laps made a line without the finish until the code check of 2026-11-27
        # (item 7): one that made a track then still makes one.
        plain_end_if_unfollowed=True,
        # The player's own lap (a TICK input file or a game replay): every checkpoint counts.
        strict_checkpoints=True,
        log=log,
    )


def add_track_from_trace(
    trace: LapTrace,
    *,
    tracks_root: Path,
    project_root: Path,
    map_path: Path,
    progress: ProgressConfig,
    track_id: str | None = None,
    name: str | None = None,
    pb_seconds: float | None = None,
    source_kind: str = LIVE_SOURCE_KIND,
    lap_sha256: str = "0" * 64,
    downloaded: bool = False,
    finish_zone: FinishZone | None = None,
    fall_below_m: float | Literal["from_line"] | None = FALL_BELOW_FROM_LINE,
    plain_end_if_unfollowed: bool = False,
    strict_checkpoints: bool = False,
    log: Callable[[str], None] = print,
) -> Track:
    """Create ``tracks/<id>`` from a finished lap's positions, however they were obtained.

    ``downloaded`` marks a map the game downloaded, which has leaderboards online. With
    ``finish_zone`` (the map's finish triggers) the line ends in the middle of the trigger
    the lap reached and runs on through it (see ``build_reward_line``). A lap that does
    not follow such a line closely enough is refused, unless ``plain_end_if_unfollowed``:
    then the line ends where the lap ended and runs straight on, as it did before the
    finish was read for that kind of lap (a replay or an input file, ``add_track``). A lap
    captured in the game and a map scan always had the finish, and stay refused, so that
    the panel offers to record again. ``fall_below_m``: how far under the line a car's race
    ends; by default set from the line itself (``fall_below_for``), ``None`` for no such
    rule.

    A line that carries checkpoint numbers (the lap's own count, as a lap replayed in the
    simulator or a map scan has) gets ``NUMBERED_LINE_CHECKPOINT_TOLERANCE``, so that a car
    that takes a checkpoint earlier than the lap did is still followed. With
    ``strict_checkpoints`` (a line from the player's own lap) it is marked instead so that
    a car that goes round any checkpoint is not paid past it (``marked_labels``,
    ``MARKED_LINE_CHECKPOINT_TOLERANCE``); such a car never gets a finish.
    """

    map_path = map_path.expanduser().resolve()
    track_id = track_id or track_id_from_name(name or map_path.name)
    if not valid_track_id(track_id):
        raise TrackError(f"track id {track_id!r} must be lowercase letters, digits and hyphens")
    folder = tracks_root / track_id
    if (folder / TRACK_FILE).exists() or (folder / CENTERLINE_FILE).exists():
        raise TrackError(
            f"track '{track_id}' already exists. Its runs depend on its reward line, so it "
            "is not replaced; choose another --id."
        )
    if pb_seconds is not None and not pb_seconds > 0:
        raise TrackError("the PB must be a positive number of seconds")
    if trace.finish_ms is None or trace.finish_ms <= 0:
        raise TrackError("the lap did not reach the finish, so it cannot define the route")
    if isinstance(fall_below_m, str) and fall_below_m != FALL_BELOW_FROM_LINE:
        raise TrackError(f"fall_below_m is metres or {FALL_BELOW_FROM_LINE!r}")
    gate = None if finish_zone is None else finish_gate_reached(finish_zone, trace.positions[-1])
    keeps_crossing = (
        gate is not None
        and finish_zone is not None
        and well_inside_finish(finish_zone, gate, trace.positions[-1])
    )
    points, labels = build_reward_line(
        trace.positions,
        trace.checkpoints,
        finish_gate=gate,
        finish_target=trace.positions[-1] if keeps_crossing else None,
    )
    if keeps_crossing:
        log(
            "The line ends where the lap crossed the finish (at least "
            f"{FINISH_INSIDE_M:g} m inside it to both sides) and runs on through it."
        )
    elif gate is not None:
        log(
            f"The line ends in the middle of the finish it reached, a trigger about "
            f"{2 * gate.radius_m:.0f} m across; the lap itself ended "
            f"{float(np.linalg.norm(gate.centre - trace.positions[-1])):.1f} m from its middle."
        )
    numbered = int(labels.max(initial=0)) > 0
    strict = strict_checkpoints and numbered
    tolerance = (
        (MARKED_LINE_CHECKPOINT_TOLERANCE if strict else NUMBERED_LINE_CHECKPOINT_TOLERANCE)
        if numbered
        else None
    )
    if tolerance is not None:
        # The lap is checked on its line the way its runs will measure it.
        progress = dataclasses.replace(progress, checkpoint_regression_tolerance=tolerance)
    line_path = folder / CENTERLINE_FILE
    map_sha256 = sha256_of(map_path)

    def write_and_check(points: FloatArray, labels: IntArray) -> tuple[Centerline, LineCheck]:
        write_reward_line(
            line_path,
            points,
            marked_labels(points, labels) if strict else labels,
            map_uid=trace.map_uid,
            map_sha256=map_sha256,
            spacing_m=LINE_SPACING_M,
            lap_sha256=lap_sha256,
            source_kind=source_kind,
        )
        centerline = Centerline.from_csv(line_path)
        return centerline, check_reward_line(centerline, trace, progress)

    try:
        centerline, check = write_and_check(points, labels)
        if not check.ok and plain_end_if_unfollowed and gate is not None and not keeps_crossing:
            # Led into the finish's middle, the line can run on further than the lap went:
            # a lap that clipped a finish beside the road ends short of the line's end. A
            # lap that made a line before the finish was read (a replay or an input file,
            # until the code check of 2026-11-27) still makes one, ending where it ended.
            plain_points, plain_labels = build_reward_line(trace.positions, trace.checkpoints)
            plain_line, plain_check = write_and_check(plain_points, plain_labels)
            if plain_check.ok:
                log(
                    "Led into the middle of the finish, the line did not follow the lap "
                    f"closely enough (the lap reached {check.final_progress:.0%} of it); it "
                    "ends where the lap ended instead and runs straight on."
                )
                points, labels, centerline, check = (
                    plain_points, plain_labels, plain_line, plain_check
                )  # fmt: skip
        if not check.ok:
            raise TrackError(
                f"the reward line does not follow its own lap (reached "
                f"{check.final_progress:.0%}, {check.rejected_jumps} rejected jumps); "
                "the route may cross itself too tightly for the progress search"
            )
        drop_m: float | None = None
        fall_rule: float | None
        if isinstance(fall_below_m, str):
            fall_rule, drop_m = fall_below_for(points)
        else:
            fall_rule = fall_below_m
        reference_time_s = trace.finish_ms / 1000
        track = Track(
            id=track_id,
            name=name or map_path.name.removesuffix(".Map.Gbx"),
            map_path=map_path,
            map_uid=trace.map_uid,
            centerline=line_path.resolve().relative_to(project_root.resolve()).as_posix(),
            length_m=round(centerline.total_length_m - FINISH_RUNOUT_M, 3),
            pb_seconds=pb_seconds if pb_seconds is not None else reference_time_s,
            episode_timeout_s=episode_timeout_for(reference_time_s),
            reference_time_s=reference_time_s,
            source=source_kind,
            downloaded=downloaded,
            fall_below_m=fall_rule,
            reward=NEW_TRACK_REWARD,
            checkpoint_regression_tolerance=tolerance,
        )
        write_track(tracks_root, track)
    except BaseException:
        # A half-made track would block its id; nothing depends on it yet.
        line_path.unlink(missing_ok=True)
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
        raise
    gates = int(labels.max(initial=0))
    log(
        f"Track '{track.id}': {track.length_m:.0f} m of road, "
        f"{gates} checkpoint{'' if gates == 1 else 's'}, reference lap "
        f"{reference_time_s:.3f} s, episodes limited to {track.episode_timeout_s:.0f} s."
    )
    log(
        f"The lap stays within {check.furthest_from_line_m:.1f} m of the smoothed line and "
        f"reaches {check.final_progress:.1%} of the way to the finish."
    )
    if track.fall_below_m is None:
        log("A car under the line is not stopped: this track has no fall rule.")
    else:
        why = (
            ""
            if drop_m is None
            else f" (the line itself drops up to {drop_m:.0f} m within "
            f"{FALL_DROP_REACH_M:.0f} m; a new track gets that plus "
            f"{FALL_BELOW_MARGIN_M:.0f} m, from {DRIVEN_LAP_FALL_BELOW_M:.0f} to "
            f"{FALL_BELOW_MOST_M:.0f} m)"
        )
        log(
            f"A car more than {track.fall_below_m:.0f} m under the line has left the route: "
            f"its race ends there{why}."
        )
    if strict:
        log(
            "The line carries checkpoint numbers: a car that goes round a checkpoint is paid "
            "no further than just past it, and one that takes a checkpoint earlier than the "
            "lap did is still followed along it."
        )
    elif tolerance is not None:
        log(
            "The line carries checkpoint numbers, so a car that takes a checkpoint earlier "
            "than the lap did is still followed along it."
        )
    return track
