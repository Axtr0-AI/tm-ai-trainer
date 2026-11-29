"""A headless car on a map nobody has driven: its reward line is a trail the league grows.

``trail.py`` explains the idea and keeps the files. This is the car's side of it, a
``TickGymEnvironment`` that

- looks before every race whether the trail has grown, and if so measures progress and
  builds its observations on the new line;
- past the end of the trail, where there is no line, pays for ground the car has not been
  on in this race and for coming nearer to the next checkpoint (the finish, once it has
  them all), for a while, and then ends the race the way a time limit does (not as a
  failure, so the learner still counts on what would have come). Metres through the air
  are paid when the car lands, by the ground they covered; a car that does not land has
  fallen, and that race ends as a failure;
- weighs every race it ends against the trail, and makes it the trail if it got nearer.

With the ways on (the fourth design, ``trail.WAYS_ON``) the trail is only the way to the
last checkpoint any car has taken, and this car

- drives most of its races to one of the league's ways instead (a patch of ground some
  car has reached beyond the trail), and explores from that way's end;
- adds the ground its own races reach to the ways;
- has its race ended, as a failure, when it passes a checkpoint its line took without
  taking it;
- has the pointer added to the end of its line in some races only, and is paid for
  coming nearer to the target only in those.

On the trail itself everything is the shared pipeline's, unchanged: the same progress
reward, the same observation, the same stuck rule. So the driver that comes out of an
explore league is an ordinary driver, and the lap it finishes is an ordinary lap that
``track-add`` makes into an ordinary track.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun import trail
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.environment import EnvironmentStep, ResetResult, _Pipeline
from tmrl_speedrun.kill_blocks import KillBlock
from tmrl_speedrun.lap_recorder import FinishZone
from tmrl_speedrun.progress import Centerline, CenterlineError
from tmrl_speedrun.tick_maps import open_gym_map
from tmrl_speedrun.tickgym_environment import (
    COMPARE_CHECKPOINTS,
    TickGymEnvironment,
    TickGymError,
    TickGymSettings,
    rotation_axes,
)
from tmrl_speedrun.track_builder import sha256_of
from tmrl_speedrun.types import Action

# For the record (``tracks/<id>/races/<car>.jsonl``): every so many of a car's races, and
# every race that became the trail; every so many of those lines with the path driven.
RACE_LOG_EVERY = 10
RACE_LOG_PATH_EVERY = 10


def finish_zone_of(info: Any) -> FinishZone | None:
    """A map's finish triggers, from what a gym says about its map."""

    try:
        import tickgym
    except ImportError:
        return None
    ends = (tickgym.WaypointKind.FINISH, tickgym.WaypointKind.MULTILAP)
    vertices: list[Any] = []
    triangles: list[Any] = []
    for waypoint in getattr(info, "waypoints", ()):
        if waypoint.kind in ends and len(waypoint.triangles):
            offset = sum(len(block) for block in vertices)
            vertices.append(np.asarray(waypoint.vertices, dtype=np.float64))
            triangles.append(np.asarray(waypoint.triangles, dtype=np.int64) + offset)
    if not vertices:
        return None
    laps = max(1, int(getattr(info, "lap_count", 1)))
    return FinishZone(np.concatenate(vertices), np.concatenate(triangles), crossings=laps)


def targets_of(info: Any) -> trail.Targets | None:
    """Where a map's checkpoints and finish are, from what a gym says about its map;
    ``None`` when it says nothing."""

    try:
        import tickgym
    except ImportError:
        return None
    ends = (tickgym.WaypointKind.FINISH, tickgym.WaypointKind.MULTILAP)
    groups: dict[int, list[tuple[Any, Any]]] = {}
    ids: dict[int, list[int]] = {}
    finish: list[tuple[Any, Any]] = []
    for waypoint in getattr(info, "waypoints", ()):
        vertices = np.asarray(waypoint.vertices, dtype=np.float64)
        if vertices.ndim != 2 or not len(vertices):
            continue
        box = (vertices.min(axis=0), vertices.max(axis=0))
        if waypoint.kind in ends:
            finish.append(box)
        elif waypoint.kind == tickgym.WaypointKind.CHECKPOINT:
            groups.setdefault(int(waypoint.group_id), []).append(box)
            ids.setdefault(int(waypoint.group_id), []).append(int(waypoint.id))
    if not groups and not finish:
        return None

    def stacked(boxes: list[tuple[Any, Any]]) -> tuple[Any, Any]:
        return np.stack([low for low, _ in boxes]), np.stack([high for _, high in boxes])

    return trail.Targets(
        checkpoints=tuple(stacked(groups[group]) for group in sorted(groups)),
        finish=stacked(finish) if finish else None,
        ids=tuple(tuple(ids[group]) for group in sorted(groups)),
    )


def read_start(map_path: Path, *, client: Any | None = None) -> tuple[str, Any, Any]:
    """(map UID, where the car starts, the way it faces) from a gym on the map."""

    try:
        import tickgym
    except ImportError as exc:
        raise TickGymError("tickgym is not installed; run: pip install tickgym") from exc
    try:
        session = open_gym_map(client or tickgym.Client(), map_path)
    except tickgym.TickError as exc:
        hint = " Start TICK and try again." if exc.code == "unreachable" else ""
        raise TickGymError(f"TICK could not open the map: {exc.message}.{hint}") from exc
    try:
        gym: Any = session.connect(tickgym.TelemetryGroup.RACE | tickgym.TelemetryGroup.VEHICLE)
        try:
            sample = gym.reset(seed=1)
            position = tuple(float(value) for value in sample.vehicle.position)
            _left, _up, forward = rotation_axes(sample.vehicle.rotation)
            return str(gym.map.map_uid), position, forward
        finally:
            gym.close()
    finally:
        session.close()


class ExploreEnvironment(TickGymEnvironment):
    """One car of an explore league (see the module text)."""

    def __init__(
        self,
        config: ProjectConfig,
        settings: TickGymSettings,
        *,
        car: str = "",
        client: Any | None = None,
        best_lap_dir: Path | None = None,
        fall_below_m: float | None = None,
        kill_blocks: Sequence[KillBlock] = (),
        log: Callable[[str], None] = print,
        early_share: float | None = None,
        ways: bool | None = None,
        way_share: float | None = None,
        pointer_share: float | None = None,
    ) -> None:
        # The base class's fall rule would end every race that goes down a slope past the
        # end of the trail (it measures against the trail's last point there). This class
        # applies the rule itself, on the trail only.
        super().__init__(
            config,
            settings,
            client=client,
            best_lap_dir=best_lap_dir,
            fall_below_m=None,
            kill_blocks=kill_blocks,
            log=log,
        )
        if fall_below_m is not None and not fall_below_m > 0:
            raise ValueError("fall_below_m must be positive")
        self.early_share = trail.EARLY_SHARE if early_share is None else float(early_share)
        if not 0.0 <= self.early_share <= 1.0:
            raise ValueError("early_share is a share between 0 and 1")
        self.ways_on = trail.WAYS_ON if ways is None else bool(ways)
        self.way_share = trail.WAY_SHARE if way_share is None else float(way_share)
        self.pointer_share = trail.POINTER_SHARE if pointer_share is None else float(pointer_share)
        if not (0.0 <= self.way_share <= 1.0 and 0.0 <= self.pointer_share <= 1.0):
            raise ValueError("way_share and pointer_share are shares between 0 and 1")
        self.car = car
        self.trail_dir = Path(config.progress.centerline_path).parent
        self.trail_fall_below_m = fall_below_m
        self.frontier_limit_steps = max(1, round(trail.FRONTIER_S / self.period_s))
        # When this car ends the race being driven (``trail.race_limit_s``): ``None`` on a
        # track made before EXPLORE_CAP_S, whose gym limit of 120 s or less is the one.
        self.race_limit_ms: int | None = None
        self._limit_said_s: float | None = None
        self.air_limit_steps = max(1, round(trail.AIR_FALL_S / self.period_s))
        self.missed_grace_steps = max(1, round(trail.MISSED_S / self.period_s))
        self.adopted = 0  # trails this car has laid
        self._trail_stamp = trail.stamp(self.trail_dir)
        self._trail_state = trail.read_state(self.trail_dir)
        self._finish_zone: FinishZone | None = None
        self._map_uid = ""
        self._map_sha256: str | None = None
        room = int(config.episode.timeout_s / self.period_s) + 64
        self._positions = np.zeros((room, 3), dtype=np.float64)
        self._checkpoints = np.zeros(room, dtype=np.int64)
        self._speeds = np.zeros(room, dtype=np.float64)
        self._grounded = np.ones(room, dtype=np.bool_)
        self._gaps = np.full(room, math.inf, dtype=np.float64)
        self._count = 0
        self._at_end = False
        self._frontier_steps = 0
        self._compass: trail.Compass | None = None
        self._on_ground = True  # at the last look
        self._gap = math.inf  # at the last look
        self._air_steps = 0  # looks in a row with no wheel on the ground
        self._air_from: Any = None  # where the car last had a wheel on the ground
        self._nearest = math.inf  # the smallest gap of this race past the trail's end
        self._nearest_count = -1  # ... while it had taken this many checkpoints
        # The trail as its file has it. The cars measure on it and, past its end, on a
        # straight pointer to its next target (``trail.pointer_toward``).
        self._trail_line = self.centerline  # the whole trail
        self._trail_length_m = self.centerline.total_length_m  # what this race measures on
        self._whole: tuple[Any, ...] | None = None  # all of it: line, pipeline, gates, pointer
        self._early = False  # this race measures on the first part of the trail only
        self._rng = np.random.default_rng()
        self._races = 0
        self._logged = 0
        self._paid_ground_m = 0.0  # this race, past the trail's end
        self._paid_nearer_m = 0.0
        # Where along the line this race measures on the line took each checkpoint, and
        # whether a pointer was added to its end.
        self._gates = np.zeros(0, dtype=np.float64)
        self._pointing = False
        # The ways (the fourth design), as their file had them when this car last looked.
        self._ways: trail.Ways | None = None
        self._ways_stamp: int | None = None
        self._way_names: list[str] = []
        self._way_weights = np.zeros(0, dtype=np.float64)
        self._chosen: dict[str, int] = {}  # how often this car has driven to each patch
        self._way_files: dict[str, Any] = {}  # lines read from the ways' files
        self._way = ""  # the patch this race drives to; "" on the trail
        self._race_cells: set[str] = set()  # patches this race has been paid for
        self._paid_cells = 0
        self._gates = self._gates_of(self.centerline)
        # Whether this race began from a later start is the base class's ``_delayed_start``
        # (set by ``delay_start``, cleared by ``reset``).
        self._born_s = time.time()
        self._keep_order = True
        # Whether the trail as it stands shows the road's known order of the checkpoints
        # to be wrong (``trail.trail_disproves_order``). While it does, the order is not
        # kept to.
        self._order_disproven = False

    # ----------------------------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------------------------

    def start(self) -> None:
        if self._gym is not None:
            return
        super().start()
        info = self._require_gym().map
        self._map_uid = str(info.map_uid)
        self._finish_zone = finish_zone_of(info)
        targets = trail.read_order(self.trail_dir, targets_of(info))
        self._compass = None if targets is None else trail.Compass(targets)
        if targets is not None and targets.order is not None:
            self.log(
                "The road's order of the checkpoints is known (order.json): a race that "
                "takes another checkpoint first is ended and does not become the trail."
            )
        if self._compass is not None:
            self._measure_on(self._trail_line)  # now that the targets are known
        self._check_trail_order()

    def _check_trail_order(self) -> None:
        """Note whether the trail as it stands shows the road's known order of the
        checkpoints to be wrong, and say so when that changes."""

        targets = None if self._compass is None else self._compass.targets
        if targets is None or targets.order is None:
            self._order_disproven = False
            return
        line = self._trail_line
        state = self._trail_state
        disproven = trail.trail_disproves_order(
            line.points,
            line.checkpoints,
            targets,
            sequence=None if state is None else state.sequence,
        )
        if disproven != self._order_disproven:
            self.log(
                "The trail took a checkpoint after one that order.json puts later, so the "
                "order file has the road's order wrong: it is not kept to while this trail, "
                "or a longer one built on it, stands."
                if disproven
                else "The trail as it now stands does not go against order.json: a race "
                "that takes another checkpoint first is ended again."
            )
        self._order_disproven = disproven

    def reset(
        self,
        *,
        perform_restart: bool = True,
        timeout_s: float = 10.0,
        restart_intent: str | None = None,
    ) -> ResetResult:
        self._take_up_trail()
        if self.ways_on:
            self._take_up_ways()
            self._choose_line()
        else:
            self._early_or_whole()
        result = super().reset(
            perform_restart=perform_restart, timeout_s=timeout_s, restart_intent=restart_intent
        )
        self._begin(result)
        return result

    def delay_start(self, ticks: int) -> ResetResult:
        result = super().delay_start(ticks)
        # A test lap starts late (a start variant, ``ForeverTrainer._drive_lap``): its first
        # ticks are driven with the controls let go, which no driver chose. Such a race
        # (the base class's ``_delayed_start``, until the next reset) neither becomes the
        # trail nor adds ways (``_weigh``, ``_file_ways``), as a race taken up at a saved
        # point does not: the trail and the ways are what the other cars follow, and no
        # input forced on a car may shape them. Nor is it kept as the fastest lap.
        self._begin(result)
        return result

    def _take_up_trail(self) -> None:
        """Measure on the trail as it now stands, if it has changed since the last race."""

        stamp = trail.stamp(self.trail_dir)
        if stamp == self._trail_stamp:
            return
        try:
            centerline = Centerline.from_csv(self.config.progress.centerline_path)
        except ValueError:
            return  # caught mid-change; the next race looks again
        self._trail_stamp = stamp
        self._trail_state = trail.read_state(self.trail_dir)
        self._measure_on(centerline)
        self._check_trail_order()

    def _measure_on(self, trail_line: Centerline, *, keep: int | None = None) -> None:
        """Measure progress and build observations on the trail and, past its end, on a
        straight pointer to its next target (none for a finished trail, or on a map that
        does not show its targets). With ``keep``, on the trail's first ``keep`` points
        only, and on a pointer from there."""

        driven = trail_line
        if keep is not None:
            driven = Centerline(
                trail_line.points[:keep],
                trail_line.checkpoints[:keep],
                identity=trail_line.identity,
            )
        self._set_line(driven, pointer=True)
        self._trail_line = trail_line
        self._early = keep is not None
        if keep is None:
            self._whole = (self.centerline, self.pipeline, self._gates, self._pointing)

    @staticmethod
    def _gates_of(driven: Centerline) -> Any:
        """Where along a line it took each of its checkpoints (metres from its start)."""

        labels = driven.checkpoints
        return np.asarray(
            [
                driven.cumulative[int(np.argmax(labels >= count))]
                for count in range(1, int(labels[-1]) + 1)
            ],
            dtype=np.float64,
        )

    def _set_line(self, driven: Centerline, *, pointer: bool) -> None:
        """Measure this car's progress and build its observations on ``driven`` (the trail,
        a part of it, or one of the ways) and, with ``pointer``, past its end on a straight
        pointer to its next target (none after a finished lap, or on a map that does not
        show its targets)."""

        line = driven
        pointing = False
        state = self._trail_state
        if pointer and self._compass is not None and not (state is not None and state.key.finished):
            ahead = trail.pointer_toward(driven.points, driven.checkpoints, self._compass.targets)
            if ahead is not None:
                labels = np.full(len(ahead), driven.checkpoints[-1], dtype=np.int64)
                try:
                    line = Centerline(
                        np.vstack((driven.points, ahead)),
                        np.concatenate((driven.checkpoints, labels)),
                        identity=driven.identity,
                    )
                    pointing = True
                except CenterlineError:
                    line = driven
        self._trail_length_m = driven.total_length_m
        self.centerline = line
        self.pipeline = _Pipeline(self.config, line)
        self._gates = self._gates_of(driven)
        self._pointing = pointing

    def _take_up_ways(self) -> None:
        """Read the ways as they now stand, if they have changed since the last race."""

        stamp = trail.ways_stamp(self.trail_dir)
        if stamp == self._ways_stamp:
            return
        found = trail.read_ways(self.trail_dir)
        if found is None and stamp is not None:
            return  # caught mid-change; the next race looks again
        self._ways_stamp = stamp
        if found is None or self._ways is None or found.level != self._ways.level:
            self._chosen = {}
            self._way_files = {}
        self._ways = found
        if found is None:
            self._way_names, self._way_weights = [], np.zeros(0, dtype=np.float64)
        else:
            self._way_names, self._way_weights = trail.way_weights(found.cells)

    def _choose_line(self) -> None:
        """What this race measures on: mostly one of the ways (a patch picked by how
        seldom this car has driven to it and how much unknown ground lies around it),
        otherwise the trail; and for a share of the races a pointer past its end."""

        state = self._trail_state
        finished = state is not None and state.key.finished
        level = 0 if state is None else trail.level_of(state.key)
        driven = self._trail_line
        self._way = ""
        ways = self._ways
        if (
            not finished
            and ways is not None
            and ways.level == level
            and self._way_names
            and self._rng.random() < self.way_share
        ):
            counts = np.asarray(
                [self._chosen.get(name, 0) for name in self._way_names], dtype=np.float64
            )
            odds = self._way_weights / (1.0 + counts)
            name = self._way_names[int(self._rng.choice(len(odds), p=odds / odds.sum()))]
            line = self._way_line(name)
            if line is not None:
                driven, self._way = line, name
                self._chosen[name] = self._chosen.get(name, 0) + 1
        pointer = not finished and self._rng.random() < self.pointer_share
        try:
            self._set_line(driven, pointer=pointer)
        except CenterlineError:
            self._way = ""
            self._set_line(self._trail_line, pointer=False)

    def _way_line(self, name: str) -> Centerline | None:
        """The line that leads to a patch, from the ways' files."""

        assert self._ways is not None
        try:
            file, keep, _steps = self._ways.cells[name]
            rows = self._way_files.get(file)
            if rows is None:
                rows = trail.load_way(self.trail_dir, file)
                if len(self._way_files) >= 64:
                    self._way_files.clear()
                self._way_files[file] = rows
            return Centerline(
                rows[:keep, :3],
                rows[:keep, 3].astype(np.int64),
                identity=self._trail_line.identity,
            )
        except (OSError, ValueError, KeyError):  # CenterlineError is a ValueError
            return None

    def _early_or_whole(self) -> None:
        """Some races leave the trail early (``trail.EARLY_SHARE``): they measure on its
        first part only, cut at a point after its last checkpoint picked at random, and on
        a pointer from there. The others measure on all of it."""

        keep = None
        state = self._trail_state
        if (
            self._compass is not None
            and self.early_share > 0.0
            and not (state is not None and state.key.finished)
            and self._rng.random() < self.early_share
        ):
            labels = self._trail_line.checkpoints
            least = max(int(np.argmax(labels == labels[-1])) + 1, 2)
            if len(labels) > least:
                keep = int(self._rng.integers(least, len(labels)))
        if keep is not None:
            try:
                self._measure_on(self._trail_line, keep=keep)
            except CenterlineError:
                keep = None
        if keep is None and self._early:
            if self._whole is None:
                self._measure_on(self._trail_line)
            else:
                self.centerline, self.pipeline, self._gates, self._pointing = self._whole
                self._trail_length_m = self._trail_line.total_length_m
                self._early = False

    def _begin(self, result: ResetResult) -> None:
        self._count = 0
        self._paid_ground_m = 0.0
        self._paid_nearer_m = 0.0
        self._paid_cells = 0
        self._race_cells = set()
        if self._compass is not None:
            self._compass.reset()
        self._air_steps = 0
        self._air_from = None
        self._nearest, self._nearest_count = math.inf, -1
        self._note(result.frame)
        self._at_end = False
        self._frontier_steps = 0
        # A trail that has stood still gets longer races past its end (with the ways on:
        # a league that has found no new ground for a while).
        stood_still_s = 0.0
        stamps = [self._trail_stamp, self._ways_stamp if self.ways_on else None]
        latest = max((stamp for stamp in stamps if stamp is not None), default=None)
        if latest is not None:
            stood_still_s = time.time() - latest / 1e9
        self.frontier_limit_steps = max(
            1, round(trail.frontier_seconds(stood_still_s) / self.period_s)
        )
        self._set_race_limit()
        # A known order of the checkpoints is kept to, unless the trail itself has not
        # moved for a long time while this car was driving (the order may be wrong) ...
        moved_s = max(self._born_s, (self._trail_stamp or 0) / 1e9)
        self._keep_order = time.time() - moved_s < trail.ORDER_PATIENCE_S
        # ... or the trail shows it to be wrong: it took a checkpoint after one the order
        # puts later. Such a trail was laid while the order was let go, and every car
        # follows it: kept to again as soon as the trail moved (as it was up to download
        # 0.5), the order ended every race that took the trail's own checkpoint, with a
        # failure's penalty, until the league had stood still for another six minutes,
        # and so again after every checkpoint, teaching the driver to avoid the right gate.
        # A trail that only skipped ahead, as a fall onto a later checkpoint does, shows
        # nothing of the kind and may be a dead end: the order is kept to again once it
        # has moved, as before, so that the cars are pushed off it
        # (``trail.trail_disproves_order``).
        if self._order_disproven:
            self._keep_order = False
        # And only until the league has a finished lap. The order is there so that the
        # search does not commit to a dead end; once a whole route exists, a lap that
        # takes the checkpoints another way is legal and may be the faster one.
        standing = self._trail_state
        if standing is not None and standing.key.finished:
            self._keep_order = False

    def _set_race_limit(self) -> None:
        """When this race is ended for time (``trail.race_limit_s``): from how long the line
        it drives took the race that laid it (a way's decisions, or the trail's recorded
        time), and the time allowed past that line's end."""

        line_s = trail.trail_seconds(self._trail_state, self._trail_line.total_length_m)
        ways = self._ways
        if self._way and ways is not None and self._way in ways.cells:
            line_s = int(ways.cells[self._way][2]) * self.period_s
        limit_s = trail.race_limit_s(
            line_s,
            self.frontier_limit_steps * self.period_s,
            float(self.config.episode.timeout_s),
        )
        self.race_limit_ms = None if limit_s is None else round(limit_s * 1000)
        if limit_s is not None and limit_s > trail.EXPLORE_TIMEOUT_S:
            shown = 10.0 * math.ceil(limit_s / 10.0)
            if shown != self._limit_said_s:
                self._limit_said_s = shown
                self.log(
                    f"Races on this line last up to about {shown:.0f} s: it took {line_s:.0f} s "
                    "to drive, and the time past its end is added (the track's own limit is "
                    f"{self.config.episode.timeout_s:.0f} s)."
                )

    def _taken_ids(self) -> set[int] | None:
        """The ids of the waypoints the simulator says this race has passed; ``None``
        when it cannot be asked (the compass then goes by the nearest checkpoint)."""

        try:
            passed = self._require_gym().checkpoints()
            return {int(entry.waypoint_id) for entry in passed if entry.taken}
        except Exception:
            return None

    def _note(self, frame: Any) -> None:
        self._on_ground = int(frame.wheels_contact_count) > 0
        count = int(frame.checkpoint_count)
        taken_ids = None
        if self._compass is not None and count > self._compass.count:
            taken_ids = self._taken_ids()  # only asked when the count has risen
        self._gap = (
            math.inf
            if self._compass is None
            else self._compass.look(frame.position, count, taken_ids)
        )
        if self._count < len(self._positions):
            self._positions[self._count] = frame.position
            self._checkpoints[self._count] = int(frame.checkpoint_count)
            self._speeds[self._count] = float(frame.speed_mps)
            self._grounded[self._count] = self._on_ground
            self._gaps[self._count] = self._gap
            self._count += 1

    # ----------------------------------------------------------------------------------
    # Driving
    # ----------------------------------------------------------------------------------

    def step(self, requested: Action) -> EnvironmentStep:
        before = self._previous_position
        was_at_end = self._at_end
        result = super().step(requested)
        self._note(result.frame)
        in_air = self._air_steps  # looks in the air before this one
        self._air_steps = 0 if self._on_ground else in_air + 1
        # "At the end" is everything past the trail a car drove: its pointer, and beyond.
        # Once past the end of its line a car stays "past the end" for the rest of the
        # race, also when the road beyond turns back alongside the line and the car's place
        # on the line falls back under the line's length. Else the shared rule against
        # driving backwards ends it after two seconds of a turn the road asks for: the one
        # league that stood 40 minutes at three checkpoints (2026-11-25) had most of its
        # races end as "sustained_backward" at 96-98 % of the line (from its race records).
        self._at_end = was_at_end or result.projection.arc_length_m >= self._trail_length_m - 1e-6
        ended = result.terminated or result.truncated
        if (
            not ended
            and self._keep_order
            and self._compass is not None
            and self._compass.out_of_order
        ):
            # A checkpoint out of the road's order: nothing reached from here helps.
            result = self._wrong_checkpoint(result)
            ended = True
        if not ended and len(self._gates):
            # A checkpoint this race's line took has to be taken by the car too.
            behind = result.projection.arc_length_m - trail.MISSED_M
            due = int(np.searchsorted(self._gates, behind, side="right"))
            if self._at_end and self._frontier_steps >= self.missed_grace_steps:
                due = len(self._gates)  # a line may end right behind its checkpoint
            if int(result.frame.checkpoint_count) < due:
                result = self._missed_checkpoint(result)
                ended = True
        if self._at_end:
            # The shared rule against driving backwards measures against the trail's last
            # stretch here, and the road beyond may well turn back on it.
            self.pipeline.episodes.backward_since_ns = None
            self._frontier_steps += 1
            if not was_at_end and not self._on_ground:
                self._air_from = result.frame.position  # a leap over the trail's end
            result = self._frontier_pay(result, before, was_at_end, in_air)
            if not ended and not self._on_ground:
                if self._air_steps >= self.air_limit_steps:
                    result = self._fell_past_trail(result)
            elif not ended and self._frontier_steps >= self.frontier_limit_steps:
                # Only on the ground: a race that ends in the air is a fall, never time.
                result = self._frontier_time_up(result)
        elif (
            not ended
            and self.trail_fall_below_m is not None
            and result.projection.vertical_offset_m < -self.trail_fall_below_m
        ):
            result = self._fell_below_route(result)
        if (
            self.race_limit_ms is not None
            and not (result.terminated or result.truncated)
            and int(result.frame.race_time_ms) >= self.race_limit_ms
        ):
            result = self._race_time_up(result)
        if self._on_ground:
            self._air_from = result.frame.position
        if result.terminated or result.truncated:
            self._terminal_sealed = True
            laid = self.adopted
            self._weigh(result)
            filed = self._file_ways(result)
            self._log_race(result, grew=self.adopted > laid, filed=filed)
            # A race ended by this class's own rules is looked at here (the base class looked
            # at those it ended itself).
            self._note_furthest(result)
        return result

    def _furthest_record(self, result: EnvironmentStep) -> dict[str, Any]:
        """How far a race that did not finish got on a no-lap map: its trail grows and changes
        under the cars, so by the checkpoints taken first, then the metres along the line
        the race drove on (the trail, a part of it, or a way), with that line named."""

        record = super()._furthest_record(result)
        state = self._trail_state
        record["compare"] = COMPARE_CHECKPOINTS
        record["line"] = {
            "kind": f"the way to patch {self._way}" if self._way else "the trail",
            "trail_version": 0 if state is None else state.version,
            "length_m": round(float(self.centerline.total_length_m), 1),
        }
        return record

    def _log_race(self, result: EnvironmentStep, *, grew: bool, filed: int = 0) -> None:
        """For the record only: how some of this car's races ended and where."""

        self._races += 1
        # Every race the order rule ended is kept, so that it can be counted afterwards.
        wrong = bool(result.info.get("wrong_checkpoint"))
        if not grew and not wrong and self._races % RACE_LOG_EVERY:
            return
        try:
            count = self._count
            grounded = self._grounded[:count]
            gaps = self._gaps[:count]
            on_ground = gaps[grounded & np.isfinite(gaps)]
            info = result.info
            record: dict[str, Any] = {
                "t": round(time.time(), 1),
                "race": self._races,
                "reason": result.reason,
                "how": "time_up" if info.get("frontier_time_up")
                else "wrong" if info.get("wrong_checkpoint")
                else "missed" if info.get("missed_checkpoint")
                else "fell_past" if info.get("fell_past_trail")
                else "fell_below" if info.get("fell_below_route")
                else "",
                "way": self._way,
                "pointer": self._pointing,
                "filed": filed,
                "new_cells": self._paid_cells,
                "steps": count - 1,
                "cps": int(self._checkpoints[count - 1]),
                "trail_m": round(self._trail_length_m, 1),
                "whole_m": round(self._trail_line.total_length_m, 1),
                "line_m": round(self.pipeline.centerline.total_length_m, 1),
                "arc_m": round(float(result.projection.max_arc_length_m), 1),
                "past_end_steps": self._frontier_steps,
                "air_steps": int((~grounded).sum()),
                "end": [round(float(value), 1) for value in self._positions[count - 1]],
                "gap_end": round(float(gaps[-1]), 1) if math.isfinite(float(gaps[-1])) else None,
                "gap_least": round(float(on_ground.min()), 1) if len(on_ground) else None,
                "ground_m": round(self._paid_ground_m, 1),
                "nearer_m": round(self._paid_nearer_m, 1),
                "grew": grew,
            }  # fmt: skip
            self._logged += 1
            if grew or self._logged % RACE_LOG_PATH_EVERY == 0:
                record["path"] = [
                    [round(float(value), 1) for value in point]
                    for point in self._positions[:count:10]
                ]
            folder = self.trail_dir / trail.RACES_FOLDER
            folder.mkdir(exist_ok=True)
            name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.car) or "car"
            with (folder / f"{name}.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record) + "\n")
        except Exception:  # a record must never stop training
            pass

    def _frontier_pay(
        self, result: EnvironmentStep, before: Any, was_at_end: bool, in_air: int
    ) -> EnvironmentStep:
        """Past the trail's end: no penalty for being far from a line that is not there,
        the pay of a new metre of line for every metre of new ground, and the same for
        every metre the car comes nearer to its next target than it has been in this race
        out here. Only on the ground: a leap of ``in_air`` looks is paid when it lands,
        by the ground between where it left and where it came down."""

        if result.terminated and result.reason == "stuck":
            return result  # a kill block or a standstill: that step earns nothing
        # The trainer's race-clock correction charges the off-line penalty again from
        # the projection unless it is told that this step's was waived.
        result.info["off_track_waived"] = True
        components = dict(result.reward_components)
        changed = False
        if components.get("off_track", 0.0) != 0.0:
            components["off_track"] = 0.0
            changed = True
        # The pointer is a guess at the way, not a road. Going back along it costs
        # nothing (the road may well lead away from the target for a while); only
        # reaching further along it than before in this race pays; and nothing is paid in
        # the air (a leap off a ledge toward the target is not the way there).
        if components.get("backward", 0.0) != 0.0:
            components["backward"] = 0.0
            changed = True
        seen = result.projection
        further = seen.delta_m > 0.0 and seen.arc_length_m >= seen.max_arc_length_m - 1e-9
        if not (further and self._on_ground):
            for name in ("progress", "new_max_progress"):
                if components.get(name, 0.0) != 0.0:
                    components[name] = 0.0
                    changed = True
        reward = self.config.reward
        per_m = float(reward.progress_per_m) + float(reward.new_max_progress_per_m)
        most = float(reward.max_progress_delta_m) * (in_air + 1)
        position = result.frame.position
        if was_at_end and before is not None and self._on_ground:
            if in_air and self._air_from is not None:
                driven = math.hypot(
                    position[0] - self._air_from[0], position[2] - self._air_from[2]
                )
            else:
                driven = math.dist(position, before)
            if driven > 0.0 and trail.new_ground(
                self._positions[: self._count],
                self._speeds[: self._count],
                self._count - 1,
                period_s=self.period_s,
            ):
                metres = min(driven, most)
                components["new_max_progress"] = (
                    components.get("new_max_progress", 0.0) + metres * per_m
                )
                result.info["frontier_m"] = metres
                self._paid_ground_m += metres
                changed = True
        if (
            self.ways_on
            and self._on_ground
            and float(result.frame.speed_mps) >= trail.GOING_WELL_MPS
        ):
            # A patch of ground no car has reached before (with as many checkpoints as
            # this one has) pays once more, on top of its metres.
            name = trail.cell_name(trail.cell_of(position))
            if name not in self._race_cells:
                self._race_cells.add(name)
                ways = self._ways
                known = (
                    ways is not None
                    and ways.level == int(result.frame.checkpoint_count)
                    and name in ways.cells
                )
                if not known:
                    components["new_max_progress"] = (
                        components.get("new_max_progress", 0.0) + trail.NEW_CELL_M * per_m
                    )
                    result.info["new_cell"] = name
                    self._paid_cells += 1
                    changed = True
        # Coming nearer to the target is paid where the car was shown the way to it: with
        # the ways on, only in the races that have the pointer.
        if (self._pointing or not self.ways_on) and self._on_ground and math.isfinite(self._gap):
            count = int(result.frame.checkpoint_count)
            if count != self._nearest_count:
                # Out here for the first time in this race, or at a new target: from
                # here on. (Not again on coming back out: nothing is paid twice.)
                self._nearest, self._nearest_count = self._gap, count
            elif self._gap < self._nearest:
                nearer = min(self._nearest - self._gap, most)
                components["new_max_progress"] = (
                    components.get("new_max_progress", 0.0) + nearer * per_m
                )
                result.info["nearer_m"] = nearer
                self._paid_nearer_m += nearer
                self._nearest = self._gap
                changed = True
        if not changed:
            return result
        return dataclasses.replace(
            result, reward=float(sum(components.values())), reward_components=components
        )

    def _fell_past_trail(self, result: EnvironmentStep) -> EnvironmentStep:
        """End the race of a car that left the ground past the trail's end and did not
        come down: as a car that fell below the route (the same penalty, a failure)."""

        result = self._fell_below_route(result)
        result.info["fell_past_trail"] = True
        return result

    def _missed_checkpoint(self, result: EnvironmentStep) -> EnvironmentStep:
        """End the race of a car that drove past a checkpoint its line took without
        taking it: as a car that fell below the route (the same penalty, a failure). A
        lap does not count without its checkpoints, and no ground reached without them
        is of use to the league."""

        result = self._fell_below_route(result)
        result.info["missed_checkpoint"] = True
        return result

    def _wrong_checkpoint(self, result: EnvironmentStep) -> EnvironmentStep:
        """End the race of a car that took a checkpoint out of the road's known order:
        as a car that fell below the route (the same penalty, a failure). It is not
        weighed for the trail and its ground is not filed."""

        result = self._fell_below_route(result)
        result.info["wrong_checkpoint"] = True
        return result

    def _frontier_time_up(self, result: EnvironmentStep) -> EnvironmentStep:
        """End a race that has had its time past the trail's end, as a time limit does."""

        result.info["needs_reset"] = True
        result.info["frontier_time_up"] = True
        return dataclasses.replace(
            result, terminated=False, truncated=True, reason="episode_timeout"
        )

    def _race_time_up(self, result: EnvironmentStep) -> EnvironmentStep:
        """End a race that has had its time (``race_limit_ms``), as the gym's limit would:
        on a short map at 120 s, as the track's own limit did before."""

        result.info["needs_reset"] = True
        result.info["race_time_up"] = True
        return dataclasses.replace(
            result, terminated=False, truncated=True, reason="episode_timeout"
        )

    # ----------------------------------------------------------------------------------
    # The trail
    # ----------------------------------------------------------------------------------

    def _weigh(self, result: EnvironmentStep) -> None:
        """Make the race that just ended the trail, if it got further than the trail."""

        # Not a race taken up at a saved point, nor one from a later start (``delay_start``).
        if self._from_saved_point or self._delayed_start or self._count < 2:
            return
        if result.info.get("wrong_checkpoint"):
            return
        try:
            finished = result.reason == "finish"
            standing = self._trail_state
            if standing is not None and not finished:
                # Cheap, and true of nearly every race once the trail is long.
                if standing.key.finished:
                    return
                taken = int(self._checkpoints[self._count - 1])
                if taken < standing.key.checkpoints:
                    return
                if self.ways_on and taken == standing.key.checkpoints:
                    return  # the ground beyond the trail belongs to the ways
            drive = trail.Drive(
                positions=self._positions[: self._count].copy(),
                checkpoints=self._checkpoints[: self._count].copy(),
                speeds=self._speeds[: self._count].copy(),
                period_s=self.period_s,
                finish_ms=int(result.frame.race_time_ms) if finished else None,
                grounded=self._grounded[: self._count].copy(),
                gaps=None if self._compass is None else self._gaps[: self._count].copy(),
            )
            candidate = trail.build_candidate(
                drive,
                finish_zone=self._finish_zone,
                tail_s=trail.TRAIL_TAIL_S if self.ways_on else None,
            )
            if candidate is None:
                return
            if standing is not None and not candidate.key.beats(
                standing.key, by_gap=not self.ways_on
            ):
                return
            if self._map_sha256 is None:
                self._map_sha256 = sha256_of(Path(self.settings.map_path))
            # Which checkpoints the race took, in order, as this car judged them (with the
            # simulator's word where it could ask): kept with the trail, so that every car
            # judges the trail against a known order as the race was judged, not by a guess
            # from the smoothed line. Not kept for a race that went round more than once.
            sequence = None
            if self._compass is not None and len(self._compass.sequence) == int(
                candidate.labels[-1]
            ):
                sequence = tuple(self._compass.sequence)
            state = trail.adopt(
                self.trail_dir,
                candidate,
                map_uid=self._map_uid,
                map_sha256=self._map_sha256,
                by=self.car,
                ways=self.ways_on,
                sequence=sequence,
            )
            if state is not None:
                self.adopted += 1
                self.log(
                    f"Trail {state.version}: {state.key.describe()}, "
                    f"{state.length_m:.0f} m of line, from this car's race."
                )
        except Exception as exc:  # the trail must never stop training
            self.log(f"could not weigh this race for the trail: {type(exc).__name__}: {exc}")

    def _file_ways(self, result: EnvironmentStep) -> int:
        """Add the ground the race that just ended reached to the league's ways; how many
        patches got a way (or a quicker one) from it."""

        # Not a race taken up at a saved point, nor one from a later start (``delay_start``).
        if not self.ways_on or self._from_saved_point or self._delayed_start or self._count < 2:
            return 0
        if result.reason == "finish" or result.info.get("wrong_checkpoint"):
            return 0
        try:
            count = self._count
            level = int(self._checkpoints[count - 1])
            # The trail as it stands now (this race may just have become it).
            standing = trail.read_state(self.trail_dir)
            if standing is None or trail.level_of(standing.key) != level:
                return 0
            ways = self._ways
            known = ways.cells if ways is not None and ways.level == level else {}
            drive = trail.Drive(
                positions=self._positions[:count],
                checkpoints=self._checkpoints[:count],
                speeds=self._speeds[:count],
                period_s=self.period_s,
                grounded=self._grounded[:count],
            )
            found = trail.find_ways(drive, known)
            if found is None:
                return 0
            line, cells = found
            name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.car) or "car"
            return trail.file_ways(
                self.trail_dir,
                level=level,
                line=line,
                found=cells,
                by=self.car,
                tag=f"{name}-{self._races + 1:06d}",
            )
        except Exception as exc:  # the ways must never stop training
            self.log(f"could not add this race to the ways: {type(exc).__name__}: {exc}")
            return 0
