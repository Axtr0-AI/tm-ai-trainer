"""Record one clean lap the player drives in the game, as positions only.

The control panel uses this to set up a map nobody has trained on: while the player drives a
lap down the middle of the road, the game's telemetry is read and the car's positions are
kept. Speed and inputs are never stored. The lap becomes the map's reward line
(``track_builder.add_track_from_trace``).

A lap counts when it was seen from its start, had no respawn or teleport, and ended at the
finish. The game normally reports the finish itself; with TICK attached the race can go on
past the line, so the finish trigger's shape (from a gym on the same map) is used as well.

On a multi-lap map one lap is enough (the owner, 2026-12-03, on a ten-lap map: "i dont
really want to drive the entire thing"): the recording ends at the first crossing of the lap
line, or a little later where the start is not on the lap line. Lap 2 then leaves the line
by another way than lap 1 left the start, so the recording goes on into lap 2 until the car
is back on the road lap 1 took. The line repeats that loop for every further lap
(``track_builder.whole_race_from_one_lap``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.tick_maps import open_gym_map
from tmrl_speedrun.tracks import TrackError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# A lap is only used when recording began within this much of its start.
START_GRACE_MS = 1_500
MIN_LAP_MS = 5_000
# The car's position is its middle; its nose reaches the trigger a little earlier.
FINISH_REACH_M = 2.5
# After a crossing the car must get this far from the line before another one counts.
FINISH_CLEAR_M = 25.0
# Further than this between two packets is a respawn or reset, not driving.
MAX_STEP_M = 30.0
# On a multi-lap map, past the lap line: the car is back on lap 1's road once it is this
# close to where lap 1 went (in lap 1's first half), after driving this far past the line.
REJOIN_M = 3.0
REJOIN_AFTER_M = 5.0
# ... and if it is not back on it this long after the line, the recording ends anyway and
# the loop joins lap 1 where it comes nearest.
REJOIN_GIVE_UP_MS = 60_000
BRIDGE_HOST = "127.0.0.1"
BRIDGE_PORT = 8477


@dataclass(frozen=True, slots=True)
class FinishZone:
    """The finish trigger of a map as triangles, and how many crossings end the race."""

    vertices: FloatArray  # (N, 3)
    triangles: IntArray  # (M, 3) indices into vertices
    crossings: int = 1

    def distance(self, point: tuple[float, float, float]) -> float:
        """Shortest distance from a point to the trigger's surface, in metres."""

        p = np.asarray(point, dtype=np.float64)
        a = self.vertices[self.triangles[:, 0]]
        b = self.vertices[self.triangles[:, 1]]
        c = self.vertices[self.triangles[:, 2]]
        return float(np.sqrt(_point_triangle_distance_sq(p, a, b, c).min()))

    def reached_between(
        self,
        previous: tuple[float, float, float],
        current: tuple[float, float, float],
        *,
        reach_m: float = FINISH_REACH_M,
    ) -> float | None:
        """Where on the way from ``previous`` to ``current`` the car reaches the trigger:
        0 to 1, or ``None`` if it does not. A fast car covers metres between two readings,
        so the way between them is checked every half metre."""

        start = np.asarray(previous, dtype=np.float64)
        way = np.asarray(current, dtype=np.float64) - start
        pieces = max(1, math.ceil(float(np.linalg.norm(way)) / 0.5))
        for piece in range(1, pieces + 1):
            fraction = piece / pieces
            x, y, z = (start + fraction * way).tolist()
            if self.distance((x, y, z)) <= reach_m:
                return fraction
        return None


@dataclass(frozen=True, slots=True)
class FinishGate:
    """One finish trigger of a map: where its middle is, which way it faces, how big it is."""

    centre: FloatArray  # (3,)
    normal: FloatArray  # (3,) unit vector across the trigger's thin side
    radius_m: float


def finish_gates(zone: FinishZone) -> list[FinishGate]:
    """The separate triggers a finish zone is made of. A map can have several finishes;
    triangles that share a corner belong to the same one."""

    parent = list(range(len(zone.vertices)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b, c in zone.triangles.tolist():
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    used = sorted({int(index) for index in zone.triangles.ravel().tolist()})
    groups: dict[int, list[int]] = {}
    for index in used:
        groups.setdefault(root(index), []).append(index)
    gates = []
    for members in groups.values():
        corners = zone.vertices[members]
        centre = corners.mean(axis=0)
        # The direction the corners spread least in is the one through the trigger.
        _, _, axes = np.linalg.svd(corners - centre, full_matrices=False)
        radius = float(np.linalg.norm(corners - centre, axis=1).max())
        gates.append(FinishGate(centre, axes[-1] / np.linalg.norm(axes[-1]), radius))
    return gates


class FinishWatch:
    """Counts a car's crossings of the finish trigger and says when the race is over."""

    def __init__(self, zone: FinishZone) -> None:
        self.zone = zone
        self.crossings = 0
        self._near = False
        self._previous: tuple[float, float, float] | None = None

    def restart(self, position: tuple[float, float, float] | None = None) -> None:
        self.crossings = 0
        self._near = False
        self._previous = position

    def update(self, position: tuple[float, float, float], *, counting: bool) -> float | None:
        """Take the car's next position. Returns where between the last position and this
        one the race-ending crossing happened (0 to 1), else ``None``. Nothing counts while
        ``counting`` is false, which keeps a start beside the finish from ending the race."""

        previous, self._previous = self._previous, position
        if previous is None or not counting:
            return None
        if self._near:
            if self.zone.distance(position) > FINISH_CLEAR_M:
                self._near = False
            return None
        fraction = self.zone.reached_between(previous, position)
        if fraction is None:
            return None
        self._near = True
        self.crossings += 1
        return fraction if self.crossings >= self.zone.crossings else None


class FinishAtLine:
    """A live environment that ends the lap when the car reaches the finish trigger.

    The game normally ends a lap itself. With TICK attached it can let the car drive on past
    the line, and then nothing tells the driver to stop: it keeps steering and accelerating
    until it hits something. This wrapper watches the car's position against the trigger's
    shape, releases the controls at the crossing and reports the lap as finished, timed at
    the crossing. Everything else is the wrapped environment's.
    """

    def __init__(self, environment: Any, zone: FinishZone, *, min_lap_ms: int = MIN_LAP_MS) -> None:
        self._environment = environment
        self._watch = FinishWatch(zone)
        self._min_lap_ms = min_lap_ms
        self._previous_time_ms = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._environment, name)

    def reset(self, **options: Any) -> Any:
        result = self._environment.reset(**options)
        self._watch.restart(_position(result.frame))
        self._previous_time_ms = int(result.frame.race_time_ms)
        return result

    def step(self, requested: Any) -> Any:
        result = self._environment.step(requested)
        time_ms = int(result.frame.race_time_ms)
        previous_time_ms, self._previous_time_ms = self._previous_time_ms, time_ms
        fraction = self._watch.update(_position(result.frame), counting=time_ms >= self._min_lap_ms)
        if result.terminated or result.truncated or fraction is None:
            return result  # the game ended the lap itself, or it goes on
        self._environment.neutral()
        finish_ms = round(previous_time_ms + fraction * (time_ms - previous_time_ms))
        frame = dataclasses.replace(result.frame, finished=True, end_time_ms=finish_ms)
        return dataclasses.replace(
            result, frame=frame, terminated=True, truncated=False, reason="finish"
        )


def _position(frame: Any) -> tuple[float, float, float]:
    return (float(frame.position[0]), float(frame.position[1]), float(frame.position[2]))


def _point_triangle_distance_sq(
    p: FloatArray, a: FloatArray, b: FloatArray, c: FloatArray
) -> FloatArray:
    """Squared distance from ``p`` to each triangle (a, b, c): the face when the point is
    over it, else the nearest edge."""

    ab, ac, ap = b - a, c - a, p - a
    normal = np.cross(ab, ac)
    area_sq = np.einsum("ij,ij->i", normal, normal)
    safe = np.where(area_sq > 1e-12, area_sq, 1.0)
    # Barycentric coordinates of the projection onto the triangle's plane.
    v = np.einsum("ij,ij->i", np.cross(ap, ac), normal) / safe
    w = np.einsum("ij,ij->i", np.cross(ab, ap), normal) / safe
    inside = (area_sq > 1e-12) & (v >= 0) & (w >= 0) & (v + w <= 1)
    plane = np.einsum("ij,ij->i", ap, normal) ** 2 / safe
    edges = np.minimum(
        np.minimum(_point_segment_distance_sq(p, a, b), _point_segment_distance_sq(p, b, c)),
        _point_segment_distance_sq(p, c, a),
    )
    result: FloatArray = np.where(inside, plane, edges)
    return result


def _point_segment_distance_sq(p: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    ab = b - a
    length_sq = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.where(length_sq > 0, length_sq, 1.0), 0, 1)
    nearest = a + t[:, None] * ab
    result: FloatArray = np.einsum("ij,ij->i", p - nearest, p - nearest)
    return result


@dataclass(frozen=True, slots=True)
class RecordedLap:
    positions: FloatArray  # (N, 3), one per telemetry packet
    time_ms: int
    # How many laps the race has. 1: ``positions`` are the whole race. More: they are lap 1
    # up to the lap line (``positions[: lap_end + 1]``) and then lap 2 until the car was back
    # on lap 1's road, at ``positions[rejoin]`` (see ``track_builder.whole_race_from_one_lap``).
    race_laps: int = 1
    lap_end: int | None = None
    rejoin: int | None = None


class LapRecorder:
    """Turns a stream of telemetry frames into one clean lap. Feed frames to ``add``."""

    def __init__(
        self,
        map_fingerprint: int,
        finish: FinishZone | None = None,
        *,
        min_lap_ms: int = MIN_LAP_MS,
    ) -> None:
        self.map_fingerprint = map_fingerprint
        self.finish = finish
        self.min_lap_ms = min_lap_ms
        self.status = "waiting for the game"
        self._points: list[tuple[float, float, float]] = []
        self._usable = False
        self._last_time: int | None = None
        self._race: tuple[int, int] | None = None
        self._respawns = 0
        # A multi-lap race ends only after its last lap; the recording ends at the first
        # crossing of the lap line (and a little into lap 2), so the watch counts one.
        self.race_laps = 1 if finish is None else max(1, int(finish.crossings))
        one_lap = (
            finish
            if finish is None or self.race_laps == 1
            else dataclasses.replace(finish, crossings=1)
        )
        self._watch = None if one_lap is None else FinishWatch(one_lap)
        # Past the lap line: where lap 1 ended, its time, and how far the car went since.
        self._lap_end: int | None = None
        self._lap_time_ms = 0
        self._past_line_m = 0.0

    @property
    def _crossings(self) -> int:
        return 0 if self._watch is None else self._watch.crossings

    def add(self, frame: Any) -> RecordedLap | None:
        """Take one frame; returns the lap on the frame that completes a clean one."""

        if not frame.valid or frame.map_uid_fingerprint != self.map_fingerprint:
            self.status = "waiting for a race on this map"
            return None
        time_ms = int(frame.race_time_ms)
        race = (int(frame.session_id), int(frame.start_time_ms))
        if self._last_time is None or race != self._race or time_ms < self._last_time - 200:
            self._begin(frame, time_ms, race)
        self._last_time = time_ms
        if not self._usable:
            return None
        position = (float(frame.position[0]), float(frame.position[1]), float(frame.position[2]))
        respawns = int(frame.respawns)
        if respawns < self._respawns:
            self._respawns = respawns  # the game cleared its count for the new race
        elif respawns > self._respawns:
            self._spoil("you respawned; restart the race and drive the whole lap")
            return None
        if self._points and math.dist(position, self._points[-1]) > MAX_STEP_M:
            if time_ms > START_GRACE_MS:
                self._spoil("the car jumped; restart the race and drive the whole lap")
                return None
            # At a restart the game sets the new race's clock a few packets before it puts
            # the car back on the start line. That move is the restart itself, and a car
            # cannot drive this far in a lap's first moments: the lap begins where it lands.
            self._points = []
        if self._lap_end is not None and self._points:
            self._past_line_m += math.dist(position, self._points[-1])
        self._points.append(position)
        if self._lap_end is not None and not frame.finished:
            return self._into_lap_two(position, time_ms)
        self.status = "recording your lap"
        if not self._finished(frame, position):
            return None
        if time_ms < self.min_lap_ms or len(self._points) < 10:
            self._spoil("that was too short to be a lap; restart and try again")
            return None
        if self.race_laps > 1 and not frame.finished:
            # Lap 1 is done; the recording goes on until the car is back on lap 1's road.
            self._lap_end = len(self._points) - 1
            self._lap_time_ms = time_ms
            self._past_line_m = 0.0
            self.status = (
                "lap 1 recorded: keep driving into lap 2 for a moment, until you are back on "
                "the road you started on"
            )
            return None
        end_ms = int(frame.end_time_ms)
        # The race's own finish: whatever was recorded is the whole race.
        return self._done(
            RecordedLap(
                positions=np.asarray(self._points, dtype=np.float64),
                time_ms=end_ms if frame.finished and end_ms > 0 else time_ms,
            )
        )

    def _into_lap_two(
        self, position: tuple[float, float, float], time_ms: int
    ) -> RecordedLap | None:
        """Past the lap line of a multi-lap race: the lap once the car is back on lap 1's road
        (or has been away from it too long), else ``None``."""

        assert self._lap_end is not None
        # Only lap 1's first half: its end is the way to the lap line, which the car has
        # just driven and which lap 2 drives again at its end.
        first_half = np.asarray(self._points[: max(1, (self._lap_end + 1) // 2)])
        distances = np.linalg.norm(first_half - np.asarray(position), axis=1)
        nearest = int(np.argmin(distances))
        back = self._past_line_m >= REJOIN_AFTER_M and float(distances[nearest]) <= REJOIN_M
        if not back and time_ms - self._lap_time_ms < REJOIN_GIVE_UP_MS:
            return None
        return self._done(
            RecordedLap(
                positions=np.asarray(self._points, dtype=np.float64),
                time_ms=self._lap_time_ms,
                race_laps=self.race_laps,
                lap_end=self._lap_end,
                rejoin=nearest,
            )
        )

    def _done(self, lap: RecordedLap) -> RecordedLap:
        self._usable = False
        self._lap_end = None
        self.status = "lap recorded"
        return lap

    def _begin(self, frame: Any, time_ms: int, race: tuple[int, int]) -> None:
        self._points = []
        self._race = race
        self._respawns = int(frame.respawns)
        self._lap_end = None
        if self._watch is not None:
            self._watch.restart()
        # Only a lap seen from its start gives the whole route.
        self._usable = time_ms <= START_GRACE_MS and not frame.finished
        if not self._usable:
            self.status = "restart the race, then drive one full lap down the middle"

    def _spoil(self, why: str) -> None:
        self._usable = False
        self._lap_end = None
        self.status = why

    def _finished(self, frame: Any, position: tuple[float, float, float]) -> bool:
        if frame.finished:
            return True
        if self._watch is None:
            return False
        counting = int(frame.race_time_ms) >= self.min_lap_ms
        return self._watch.update(position, counting=counting) is not None


def read_finish_zone(map_path: Path, *, client: Any | None = None) -> tuple[str, FinishZone | None]:
    """(map UID, finish trigger) from a gym on the map; the zone is ``None`` if it has none."""

    try:
        import tickgym
    except ImportError as exc:
        raise TrackError("tickgym is not installed; run: pip install tickgym") from exc
    try:
        session = open_gym_map(client or tickgym.Client(), map_path)
    except tickgym.TickError as exc:
        raise TrackError(f"TICK could not open the map: {exc.message}") from exc
    try:
        gym: Any = session.connect(tickgym.TelemetryGroup.RACE)
        try:
            info = gym.map
            ends = (tickgym.WaypointKind.FINISH, tickgym.WaypointKind.MULTILAP)
            vertices: list[Any] = []
            triangles: list[Any] = []
            for waypoint in info.waypoints:
                if waypoint.kind in ends and len(waypoint.triangles):
                    offset = sum(len(block) for block in vertices)
                    vertices.append(np.asarray(waypoint.vertices, dtype=np.float64))
                    triangles.append(np.asarray(waypoint.triangles, dtype=np.int64) + offset)
            uid = str(info.map_uid)
            laps = max(1, int(info.lap_count))
        finally:
            gym.close()
    finally:
        session.close()
    if not vertices:
        return uid, None
    return uid, FinishZone(np.concatenate(vertices), np.concatenate(triangles), crossings=laps)


@dataclass(frozen=True, slots=True)
class CheckpointBoxes:
    """One checkpoint of a map: a box round each of its triggers. Triggers linked into one
    checkpoint can lie apart, and the space between them is not the checkpoint, so each
    keeps its own box (as tools/map_line.py's targets)."""

    lows: FloatArray  # (B, 3)
    highs: FloatArray  # (B, 3)


def read_checkpoints(map_path: Path, *, client: Any | None = None) -> list[CheckpointBoxes]:
    """The map's checkpoints (not its finish), from a gym on the map, in no particular
    order; empty when it has none. A lap that went through them gives their order."""

    try:
        import tickgym
    except ImportError as exc:
        raise TrackError("tickgym is not installed; run: pip install tickgym") from exc
    try:
        session = open_gym_map(client or tickgym.Client(), map_path)
    except tickgym.TickError as exc:
        raise TrackError(f"TICK could not open the map: {exc.message}") from exc
    groups: dict[int, list[FloatArray]] = {}
    try:
        gym: Any = session.connect(tickgym.TelemetryGroup.RACE)
        try:
            for waypoint in gym.map.waypoints:
                if waypoint.kind != tickgym.WaypointKind.CHECKPOINT:
                    continue
                vertices = np.asarray(waypoint.vertices, dtype=np.float64)
                if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
                    continue
                group = waypoint.group_id
                # A checkpoint that is linked to no other is a group of its own.
                key = int(group) if group is not None else -1 - int(waypoint.id)
                groups.setdefault(key, []).append(vertices)
        finally:
            gym.close()
    finally:
        session.close()
    return [
        CheckpointBoxes(
            np.stack([block.min(axis=0) for block in blocks]),
            np.stack([block.max(axis=0) for block in blocks]),
        )
        for _key, blocks in sorted(groups.items())
    ]


class LiveLapCapture(threading.Thread):
    """Reads the game's telemetry until one clean lap is recorded, or until stopped.

    Only one program can read the bridge plugin's telemetry at a time, so this must not run
    while a live training or play session needs it.
    """

    def __init__(
        self,
        recorder: LapRecorder,
        on_lap: Callable[[RecordedLap], None],
        on_status: Callable[[str], None],
        *,
        client: Any | None = None,
        retry_s: float = 2.0,
        trace_path: Path | None = None,
    ) -> None:
        super().__init__(name="live-lap-capture", daemon=True)
        self.recorder = recorder
        self.on_lap = on_lap
        self.on_status = on_status
        self._client = client
        self._retry_s = retry_s
        self._trace_path = trace_path
        self._stop_requested = threading.Event()

    def stop(self) -> None:
        self._stop_requested.set()
        client = self._client
        if client is not None:
            client.close()  # ends a read that is waiting for a packet

    def run(self) -> None:
        from tmrl_speedrun.bridge.client import SocketTelemetryClient, TelemetryDisconnected

        if self._client is None:
            self._client = SocketTelemetryClient(
                BRIDGE_HOST, BRIDGE_PORT, connect_timeout_s=1.0, read_timeout_s=1.0
            )
        client = self._client
        shown = ""
        trace = CaptureTrace(self._trace_path)

        def show(text: str) -> None:
            nonlocal shown
            if text != shown:
                shown = text
                trace.note(text)
                self.on_status(text)

        try:
            while not self._stop_requested.is_set():
                try:
                    client.connect()
                except TelemetryDisconnected:
                    show("the game's telemetry plugin (TMRLSpeedrunBridge) is not answering")
                    self._stop_requested.wait(self._retry_s)
                    continue
                while not self._stop_requested.is_set():
                    try:
                        frame = client.read()
                    except TimeoutError:
                        show("waiting for a race on this map")
                        continue
                    except (TelemetryDisconnected, ValueError):
                        break
                    trace.frame(frame)
                    lap = self.recorder.add(frame)
                    show(self.recorder.status)
                    if lap is not None:
                        self.on_lap(lap)
                        return
        finally:
            trace.close()
            client.close()


TRACE_COLUMNS = (
    "sequence", "valid", "race_time_ms", "start_time_ms", "end_time_ms", "session_id",
    "x", "y", "z", "respawns", "finished", "race_state", "map_uid_fingerprint",
)  # fmt: skip
TRACE_MAX_FRAMES = 400_000


class CaptureTrace:
    """What a recording attempt saw, kept in a file so a lap that was not accepted can be
    explained afterwards: one line per telemetry packet (time, position and race state, no
    inputs or speed) and one ``#`` line whenever the recorder's message changes. Each
    attempt replaces the file. With no path nothing is written."""

    def __init__(self, path: Path | None) -> None:
        self._handle: Any | None = None
        self._frames = 0
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = path.open("w", encoding="utf-8", newline="\n")
            self._handle.write(",".join(TRACE_COLUMNS) + "\n")
        except OSError:
            self._handle = None  # a trace is a help, never a reason to fail

    def note(self, text: str) -> None:
        self._write(f"# after {self._frames} packets: {text}\n", flush=True)

    def frame(self, frame: Any) -> None:
        if self._handle is None or self._frames >= TRACE_MAX_FRAMES:
            return
        self._frames += 1
        x, y, z = (float(value) for value in frame.position)
        self._write(
            f"{int(frame.sequence)},{int(bool(frame.valid))},{int(frame.race_time_ms)},"
            f"{int(frame.start_time_ms)},{int(frame.end_time_ms)},{int(frame.session_id)},"
            f"{x:.3f},{y:.3f},{z:.3f},{int(frame.respawns)},{int(bool(frame.finished))},"
            f"{int(frame.race_state)},{int(frame.map_uid_fingerprint)}\n",
            flush=self._frames % 200 == 0,
        )

    def _write(self, text: str, *, flush: bool) -> None:
        if self._handle is None:
            return
        try:
            self._handle.write(text)
            if flush:
                self._handle.flush()
        except (OSError, ValueError):
            self._handle = None

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            with contextlib.suppress(OSError, ValueError):
                handle.close()
