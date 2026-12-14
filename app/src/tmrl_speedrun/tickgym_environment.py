"""Headless Trackmania through TICK's tickgym, behind the live environment's interface.

The forever trainer drives a ``LiveEnvironment``. This module provides one whose car runs in
a tickgym gym instead of the visible game: no window, no gamepad and no real-time clock.
Each step holds one action for a fixed number of 10 ms physics ticks and reads the car back.

Progress, observation, reward and episode rules are the shared pipeline's, unchanged. A gym
sample is translated into the ``TelemetryFrame`` layout the Openplanet bridge sends, so a
policy trained in the live game sees the same quantities here. The translation was checked
against 100,000 live rows of the v3-steer16 replay (2026-11-12):

- Axes: the game's frame is right-handed with X left, Y up, Z forward, so the bridge's
  left/up/forward vectors are the columns of the gym's rotation.
- Steering: negative is left in both. The live game applies a rescaled 3 % stick dead zone
  and truncates to its 127 steering levels; ``live_gamepad_v1`` reproduces that (99.8 % of
  steady live rows match exactly), ``direct_v1`` rounds to the nearest level.
  ``live_gamepad_v2`` is v1 with full lock reachable: the driver's steering comes out of a
  tanh and almost never reaches 1.0 exactly, so under v1 level 127 was never driven (the
  Sanded Scree champion steered at 126 on 9.5 % of its decisions, at 127 on none; review of
  2026-12-04). Under v2 a steering of 0.995 or more is full lock, in the simulator and, in
  live play, as a full stick (``FullLockSteering``). New runs take v2; a run keeps the
  mapping it was made with.
- Engine RPM is not in the physics state a gym publishes. It is rebuilt from gear and speed
  with a per-gear linear fit of the live feed. The v3 champion's steering moves by 0.005 on
  average and 1.1 % of its pedal choices change with the rebuilt value.
- The bridge's touching-ground and in-air flags were never set in live play, so they stay
  false here. Respawns never happen: the trainer restarts the race instead.

Timing is exact: frame receive stamps are derived from the race clock, so every time-based
rule (reward time, timeouts, stuck detection) runs on game time at any simulation speed.

A lap is exactly repeatable, but its time is not a steady measure of the driver: the
v2-fast champion's lap moved between 52.71 s and 53.50 s when its start was delayed by 0 to
7 ticks, and by as much with weight noise of one part in ten thousand. ``delay_start`` gives
champion tests several such starts so that no single lucky lap decides them.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.control.base import ActionRateLimiter
from tmrl_speedrun.environment import EnvironmentStep, ResetResult, _Pipeline
from tmrl_speedrun.forever_files import atomic_json, replace_file
from tmrl_speedrun.kill_blocks import CAR_REACH_M, KillBlock, block_entered
from tmrl_speedrun.networks import NETWORKS
from tmrl_speedrun.progress import Centerline, validate_live_map_binding
from tmrl_speedrun.protocol import map_uid_fingerprint
from tmrl_speedrun.sight import SIGHTS, scan_features, sight_dimension, sight_lidar
from tmrl_speedrun.tick_maps import open_gym_map
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame

TICK_MS = 10
STEER_LEVELS = 127
LIVE_GAMEPAD_STEERING = "live_gamepad_v1"
DIRECT_STEERING = "direct_v1"
FULL_LOCK_STEERING = "live_gamepad_v2"
STEERING_MAPPINGS = (FULL_LOCK_STEERING, LIVE_GAMEPAD_STEERING, DIRECT_STEERING)
# What a new run gets.
DEFAULT_STEERING = FULL_LOCK_STEERING
# Under live_gamepad_v2, a steering at least this far over is full lock.
FULL_LOCK_FROM = 0.995
LIVE_GAMEPAD_DEAD_ZONE = 0.03
# gear: (rpm per m/s, rpm at standstill), fitted on the live feed. Gears outside the fit
# use the nearest fitted gear.
ENGINE_RPM_FIT: dict[int, tuple[float, float]] = {
    1: (349.891, 259.2),
    2: (184.243, 1312.8),
    3: (139.568, 1122.1),
    4: (105.154, 436.6),
}
ENGINE_RPM_MAX = 11_000.0
BACKEND_KEY = "backend"
BACKEND_TICKGYM = "tickgym"
BACKEND_LIVE = "live"
BEST_LAP_INPUTS_FILE = "best-lap-inputs.txt"
BEST_LAP_RECORD_FILE = "best-lap.json"
# Where the car was at each decision of that lap (x,y,z per line): the control panel
# draws it on its map of the track.
BEST_LAP_PATH_FILE = "best-lap-path.csv"
# The furthest a car got in a race that did not finish, before it ever finished a lap
# (``_note_furthest``): its inputs, its path and a record written last, as for the fastest
# lap, so that the run can be watched in TICK while no car finishes yet.
FURTHEST_RUN_INPUTS_FILE = "furthest-run-inputs.txt"
FURTHEST_RUN_RECORD_FILE = "furthest-run.json"
FURTHEST_RUN_PATH_FILE = "furthest-run-path.csv"
# How two furthest runs are compared (the record's "compare"): on a fixed line (a track made
# from a driven lap) by the share of it reached; on a no-lap map, whose trail grows and
# changes under the cars, by the checkpoints taken, then the metres along the race's line.
COMPARE_SHARE = "share_of_line"
COMPARE_CHECKPOINTS = "checkpoints_then_metres"


def furthest_key(record: Any) -> tuple[str, tuple[float, ...]] | None:
    """How far a furthest run's record says it got, as (how it is compared, what is
    compared); ``None`` for a record that is not one. Two records compare only when they
    are compared the same way."""

    if not isinstance(record, dict):
        return None
    values: list[float] = []
    by_checkpoints = record.get("compare") == COMPARE_CHECKPOINTS
    for name in ("checkpoints", "line_m") if by_checkpoints else ("share",):
        value = record.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value):
            return None
        values.append(float(value))
    return str(record.get("compare")), tuple(values)


def further_than(new: Any, old: Any) -> bool:
    """Whether the run recorded ``new`` got further than ``old`` (any run beats none, or
    one compared another way)."""

    new_key, old_key = furthest_key(new), furthest_key(old)
    if new_key is None:
        return False
    return old_key is None or old_key[0] != new_key[0] or new_key[1] > old_key[1]


def ended_by(result: Any) -> str:
    """Why a race that did not finish ended, in a few words."""

    info = result.info
    if info.get("kill_block"):
        return f"kill block '{info['kill_block']}'"
    for flag, words in (
        ("missed_checkpoint", "a checkpoint missed"),
        ("wrong_checkpoint", "a checkpoint out of order"),
        ("fell_past_trail", "a fall past the trail's end"),
        ("fell_below_route", "a fall below the route"),
        ("frontier_time_up", "its time past the trail's end"),
        ("race_time_up", "its time"),
    ):
        if info.get(flag):
            return words
    return {
        "episode_timeout": "its time",
        "stuck": "stuck",
        "sustained_backward": "driving backwards",
    }.get(str(result.reason), str(result.reason or "the race's end"))


# tickgym's HeldInput and UI-sequence values, kept local so importing this module does not
# require tickgym.
_HELD_ACCELERATE = 1
_HELD_BRAKE = 2
_UI_PLAYING = 1
_UI_FINISH = 11
_SPAWNED = 2
# Receive stamps restart from a separate hour for every race, so no rule can mistake two
# races for one continuous stretch of time.
_EPISODE_STAMP_NS = 3_600_000_000_000


class TickGymError(RuntimeError):
    """The gym cannot be used as configured."""


@dataclass(frozen=True, slots=True)
class TickGymSettings:
    """Where the gym comes from and how actions map onto it. Recorded in the run file."""

    map_path: Path
    seed: int = 1
    steering: str = LIVE_GAMEPAD_STEERING
    origin: str | None = None
    # What the driver sees of the road around it besides its reward line (sight.py);
    # ``None`` is nothing. A run keeps what it was created with.
    sight: str | None = None
    # The driver's and critics' network (networks.py); ``None`` is the plain layers. It is
    # kept here, next to the sight, because every place that builds a driver for a run
    # reads this record.
    network: str | None = None

    def __post_init__(self) -> None:
        if self.network is not None and self.network not in NETWORKS:
            raise ValueError(f"network must be one of {', '.join(NETWORKS)}")
        if self.sight is not None and self.sight not in SIGHTS:
            raise ValueError(f"sight must be one of {', '.join(SIGHTS)}")
        if self.steering not in STEERING_MAPPINGS:
            raise ValueError(f"steering must be one of {', '.join(STEERING_MAPPINGS)}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

    def to_json(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "kind": BACKEND_TICKGYM,
            "map_path": str(self.map_path),
            "seed": self.seed,
            "steering": self.steering,
        }
        if self.origin is not None:
            record["origin"] = self.origin
        if self.sight is not None:
            record["sight"] = self.sight
        if self.network is not None:
            record["network"] = self.network
        return record

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> TickGymSettings:
        if raw.get("kind") != BACKEND_TICKGYM or not isinstance(raw.get("map_path"), str):
            raise ValueError("not a tickgym backend record")
        origin = raw.get("origin")
        sight = raw.get("sight")
        network = raw.get("network")
        return cls(
            map_path=Path(raw["map_path"]),
            seed=int(raw.get("seed", 1)),
            steering=str(raw.get("steering", LIVE_GAMEPAD_STEERING)),
            origin=origin if isinstance(origin, str) else None,
            sight=sight if isinstance(sight, str) else None,
            network=network if isinstance(network, str) else None,
        )


def read_run_backend(run_file: Path) -> TickGymSettings | None:
    """The tickgym backend recorded in a run file; ``None`` means the live game."""

    try:
        raw = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    backend = raw.get(BACKEND_KEY) if isinstance(raw, dict) else None
    if not isinstance(backend, dict):
        return None
    try:
        return TickGymSettings.from_json(backend)
    except (TypeError, ValueError) as exc:
        raise TickGymError(f"{run_file.name} records an invalid backend: {exc}") from exc


def record_run_backend(run_file: Path, settings: TickGymSettings) -> None:
    """Add the backend to an existing run file, keeping everything else in it."""

    try:
        raw = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TickGymError(f"cannot read {run_file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise TickGymError(f"{run_file} is not a run record")
    raw[BACKEND_KEY] = settings.to_json()
    atomic_json(run_file, raw)


@dataclass(frozen=True, slots=True)
class GymFrame(TelemetryFrame):
    """A gym sample in the bridge's frame layout.

    A gym has no countdown or UI sequence. Its sample before the first race tick (race time
    -10 ms) is already the state the first action applies to, so it counts as active.
    """

    @property
    def race_phase(self) -> RacePhase:
        if not self.valid:
            return RacePhase.UNAVAILABLE
        return RacePhase.FINISHED if self.finished else RacePhase.ACTIVE


def steer_level(steering: float, mapping: str) -> int:
    """The gym steering level (-127 full left to 127 full right) for a policy steering."""

    magnitude = min(1.0, abs(float(steering)))
    if mapping == FULL_LOCK_STEERING:
        if magnitude >= FULL_LOCK_FROM:
            level = STEER_LEVELS
        else:
            magnitude = max(
                0.0, (magnitude - LIVE_GAMEPAD_DEAD_ZONE) / (1.0 - LIVE_GAMEPAD_DEAD_ZONE)
            )
            level = math.floor(magnitude * STEER_LEVELS + 1e-9)
    elif mapping == LIVE_GAMEPAD_STEERING:
        magnitude = max(0.0, (magnitude - LIVE_GAMEPAD_DEAD_ZONE) / (1.0 - LIVE_GAMEPAD_DEAD_ZONE))
        level = math.floor(magnitude * STEER_LEVELS + 1e-9)
    elif mapping == DIRECT_STEERING:
        level = round(magnitude * STEER_LEVELS)
    else:
        raise ValueError(f"unknown steering mapping {mapping!r}")
    return -level if steering < 0 else level


class FullLockSteering:
    """A live game environment that drives a live_gamepad_v2 driver as the simulator does:
    a steering of ``FULL_LOCK_FROM`` or more becomes a full stick (the game's level 127).
    Everything else is the wrapped environment's."""

    def __init__(self, environment: Any) -> None:
        self._environment = environment

    def __getattr__(self, name: str) -> Any:
        return getattr(self._environment, name)

    def step(self, requested: Action) -> Any:
        if abs(requested.steering) >= FULL_LOCK_FROM:
            requested = dataclasses.replace(
                requested, steering=math.copysign(1.0, requested.steering)
            )
        return self._environment.step(requested)


def estimate_engine_rpm(gear: int, speed_mps: float) -> float:
    """Engine RPM as the live feed reports it, rebuilt from gear and speed."""

    nearest = min(ENGINE_RPM_FIT, key=lambda fitted: abs(fitted - int(gear)))
    slope, intercept = ENGINE_RPM_FIT[nearest]
    return min(ENGINE_RPM_MAX, max(0.0, slope * float(speed_mps) + intercept))


def rotation_axes(
    quaternion: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """The car's left, up and forward unit vectors from a gym (x, y, z, w) rotation."""

    x, y, z, w = (float(value) for value in quaternion)
    left = (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w))
    up = (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w))
    forward = (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
    return left, up, forward


def _vec3(values: Any) -> tuple[float, float, float]:
    x, y, z = (float(value) for value in values)
    return (x, y, z)


@dataclass(frozen=True, slots=True, eq=False)
class SavedPoint:
    """A moment of a race that can be gone back to: the simulator's own save of it and
    everything this environment keeps beside the simulator (how far the car has come, the
    observation history, the timers), as they were at that moment."""

    snapshot: Any
    pipeline: Any
    limiter: Any
    episode: int
    decisions: int
    distance_m: float
    previous_position: tuple[float, float, float] | None
    start: ResetResult  # what the driver sees there


class TickGymEnvironment:
    """One car on one map in a tickgym gym, stepped at the config's decision rate."""

    def __init__(
        self,
        config: ProjectConfig,
        settings: TickGymSettings,
        *,
        centerline: Centerline | None = None,
        client: Any | None = None,
        best_lap_dir: Path | None = None,
        fall_below_m: float | None = None,
        kill_blocks: Sequence[KillBlock] = (),
        log: Callable[[str], None] = print,
    ) -> None:
        if fall_below_m is not None and not fall_below_m > 0:
            raise ValueError("fall_below_m must be positive")
        self.config = config
        self.settings = settings
        # A car this far under the route has fallen off it (see ``step``). ``None``: no rule.
        self.fall_below_m = fall_below_m
        # Boxes the player placed where the AI must not drive: a car inside one has its
        # race ended (see ``step``).
        self.kill_blocks = tuple(kill_blocks)
        self.centerline = centerline or Centerline.from_csv(config.progress.centerline_path)
        self.pipeline = _Pipeline(config, self.centerline)
        ticks = 1000.0 / (config.action.frequency_hz * TICK_MS)
        if abs(ticks - round(ticks)) > 1e-9 or round(ticks) < 1:
            raise TickGymError(
                f"{config.action.frequency_hz} decisions per second is not a whole number of "
                f"{TICK_MS} ms ticks"
            )
        self.ticks_per_step = round(ticks)
        self.period_s = self.ticks_per_step * TICK_MS / 1000.0
        self.limiter = ActionRateLimiter(
            config.action.steering_rate_limit_per_s,
            config.action.pedal_rate_limit_per_s,
            mutually_exclusive_pedals=config.action.mutually_exclusive_pedals,
            pedal_mode=config.action.pedal_mode,
            pedal_activation_threshold=config.action.pedal_activation_threshold,
        )
        self.log = log
        self.best_lap_dir = best_lap_dir
        self._client = client
        self._session: Any | None = None
        self._gym: Any | None = None
        self._map_fingerprint = 0
        self._session_id = 0
        self._episode = 0  # stamps the frames of the race being driven
        self._episodes_started = 0
        self._from_saved_point = False
        # Whether this race began from a later start (``delay_start``): a champion's test lap
        # whose first ticks were driven with the controls let go. Its time holds that wait,
        # and no driver chose those ticks, so it is never kept as the fastest lap.
        self._delayed_start = False
        self._sequence = 0
        self._distance_m = 0.0
        self._previous_position: tuple[float, float, float] | None = None
        self._terminal_sealed = True
        self._decisions = 0
        self._path: list[tuple[float, float, float]] = []  # where this race has been
        self._best_lap_ms = self._read_best_lap_ms()
        # The furthest this race got along its line (``_note_furthest``), and the furthest run
        # kept so far (its record), and the race last looked at for it.
        self._race_furthest_m = 0.0
        self._furthest: dict[str, Any] | None = self._read_kept(FURTHEST_RUN_RECORD_FILE)
        self._furthest_seen = 0

    @property
    def observation_dim(self) -> int:
        return self.pipeline.observations.spec.dimension + sight_dimension(self.settings.sight)

    def _with_sight(self, sample: Any, result: Any) -> Any:
        """Add what the rays saw to the observation of a reset or a step."""

        if self.settings.sight is None:
            return result
        seen = scan_features(self.settings.sight, sample.lidar)
        observation = np.concatenate((np.asarray(result.observation, dtype=np.float32), seen))
        return dataclasses.replace(result, observation=observation)

    @property
    def tick_ms(self) -> int:
        return TICK_MS

    # ----------------------------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------------------------

    def start(self) -> None:
        if self._gym is not None:
            return
        try:
            import tickgym
        except ImportError as exc:
            raise TickGymError("tickgym is not installed; run: pip install tickgym") from exc
        map_path = Path(self.settings.map_path)
        if not map_path.is_file():
            raise TickGymError(f"map file not found: {map_path}")
        client = self._client
        if client is None:
            client = (
                tickgym.Client()
                if self.settings.origin is None
                else tickgym.Client(self.settings.origin)
            )
        try:
            session = open_gym_map(client, map_path)
        except tickgym.TickError as exc:
            hint = (
                " Start TICK (version 3.0 or newer) and try again."
                if exc.code == "unreachable"
                else ""
            )
            raise TickGymError(f"TICK could not open the map: {exc.message}.{hint}") from exc
        groups = (
            tickgym.TelemetryGroup.RACE
            | tickgym.TelemetryGroup.VEHICLE
            | tickgym.TelemetryGroup.DRIVETRAIN
            | tickgym.TelemetryGroup.WHEELS
        )
        lidar = None
        if self.settings.sight is not None:
            # The rays are cast with every sample, so sight costs no extra round trip.
            groups |= tickgym.TelemetryGroup.LIDAR
            lidar = sight_lidar(self.settings.sight)
        try:
            gym = session.connect(groups) if lidar is None else session.connect(groups, lidar)
        except BaseException:
            session.close()
            raise
        self._session, self._gym = session, gym
        self._session_id = int(session.id) & 0xFFFFFFFF
        self._map_fingerprint = map_uid_fingerprint(gym.map.map_uid)
        try:
            validate_live_map_binding(self.config.progress, self.centerline, self._map_fingerprint)
        except BaseException:
            self.close()
            raise
        self.log(
            f"tickgym gym {gym.id} on map {gym.map.map_uid} (TICK {gym.info.server_version}); "
            f"{self.ticks_per_step} ticks per decision, steering {self.settings.steering}"
        )

    def close(self) -> None:
        gym, session = self._gym, self._session
        self._gym = self._session = None
        self._terminal_sealed = True
        for resource in (gym, session):
            if resource is None:
                continue
            try:
                resource.close()
            except Exception as exc:  # the server may already have dropped it
                self.log(f"closing tickgym resource failed: {type(exc).__name__}: {exc}")

    def neutral(self) -> None:
        """Nothing to release: a gym only moves while a step is being simulated."""

    def __enter__(self) -> TickGymEnvironment:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ----------------------------------------------------------------------------------
    # Driving
    # ----------------------------------------------------------------------------------

    def reset(
        self,
        *,
        perform_restart: bool = True,
        timeout_s: float = 10.0,
        restart_intent: str | None = None,
    ) -> ResetResult:
        """Start a new race. A gym restart is instant, so every reset is a real restart."""

        del perform_restart, timeout_s, restart_intent
        gym = self._require_gym()
        sample = gym.reset(seed=self.settings.seed)
        self._episodes_started += 1
        self._episode = self._episodes_started
        self._from_saved_point = False
        self._delayed_start = False
        self._distance_m = 0.0
        self._previous_position = None
        self.limiter.reset()
        self._terminal_sealed = False
        self._decisions = 0
        self._path = []
        self._race_furthest_m = 0.0
        return self._with_sight(sample, self.pipeline.reset(self._frame(sample)))

    def delay_start(self, ticks: int) -> ResetResult:
        """Let ``ticks`` ticks pass with no input before this race's first decision.

        Only directly after a reset. The delayed race is as repeatable as the standard one;
        it is a different, equally fair start for comparing two drivers.
        """

        gym = self._require_gym()
        if self._terminal_sealed or self._decisions:
            raise RuntimeError("a start can only be delayed directly after a reset")
        if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 0:
            raise ValueError("ticks must be a non-negative integer")
        if ticks == 0:
            raise ValueError("a start delay of 0 ticks is the standard start; just drive")
        sample = gym.step(ticks, steer=0, accelerate=False, brake=False)
        self._delayed_start = True  # until the next reset
        return self._with_sight(sample, self.pipeline.reset(self._frame(sample)))

    def step(self, requested: Action) -> EnvironmentStep:
        gym = self._require_gym()
        if self._terminal_sealed:
            raise RuntimeError("the race is over; reset before stepping")
        action = self.limiter.apply(requested, self.period_s)
        level = steer_level(action.steering, self.settings.steering)
        self._decisions += 1
        sample = gym.step(
            self.ticks_per_step,
            steer=level,
            accelerate=action.throttle >= 0.5,
            brake=action.brake >= 0.5,
        )
        before = self._previous_position  # where the car was at the last look
        result = self._with_sight(sample, self.pipeline.transition(self._frame(sample), action))
        self._path.append(result.frame.position)
        result.info["race_tick"] = int(sample.race_tick)
        result.info["steer_level"] = level
        if (
            self.fall_below_m is not None
            and not (result.terminated or result.truncated)
            and result.projection.vertical_offset_m < -self.fall_below_m
        ):
            result = self._fell_below_route(result)
        if self.kill_blocks and not (result.terminated or result.truncated):
            # The car's body counts, and so does the stretch driven since the last look.
            block = block_entered(
                self.kill_blocks, result.frame.position, previous=before, margin=CAR_REACH_M
            )
            if block is not None:
                result = self._entered_kill_block(result, block)
        if result.reason == "finish" and self.config.reward.finish_rest_of_line > 0:
            result = self._paid_to_the_end(result)
        if not (result.info.get("fell_below_route") or result.info.get("kill_block")):
            # The furthest along the line this race got (a car that fell under the line is
            # not credited with the stretch above it, nor one inside a kill block).
            self._race_furthest_m = max(
                self._race_furthest_m, float(result.projection.max_arc_length_m)
            )
        if result.terminated or result.truncated:
            self._terminal_sealed = True
            # A race continued from a saved point is not a lap driven from the start, and one
            # from a later start (``delay_start``) began with ticks no driver chose.
            if result.reason == "finish" and not self._from_saved_point and not self._delayed_start:
                self._keep_best_lap(int(result.frame.race_time_ms))
            else:
                self._note_furthest(result)
        return result

    # ----------------------------------------------------------------------------------
    # Saved points
    # ----------------------------------------------------------------------------------

    def save_point(self, last: ResetResult | EnvironmentStep) -> SavedPoint:
        """Save the race as it stands, so it can be driven on from here again later.
        ``last`` is what the latest reset or step returned. The simulator holds a limited
        number of saves (``tickgym.SnapshotLimitError`` when full): ``discard_point`` frees
        one."""

        gym = self._require_gym()
        if self._terminal_sealed:
            raise RuntimeError("the race is over; there is nothing to save")
        return SavedPoint(
            snapshot=gym.snapshot(),
            pipeline=self.pipeline.preview_transition(),
            limiter=copy.deepcopy(self.limiter),
            episode=self._episode,
            decisions=self._decisions,
            distance_m=self._distance_m,
            previous_position=self._previous_position,
            start=ResetResult(last.observation, last.frame, last.projection),
        )

    def restore_point(self, point: SavedPoint) -> ResetResult:
        """Put the race back at a saved point; the next step drives on from there. The
        point stays saved and can be restored again."""

        gym = self._require_gym()
        gym.restore(point.snapshot)
        # Copies, so that driving on leaves the saved state as it was.
        self.pipeline = point.pipeline.preview_transition()
        self.limiter = copy.deepcopy(point.limiter)
        self._episode = point.episode
        self._decisions = point.decisions
        self._distance_m = point.distance_m
        self._previous_position = point.previous_position
        self._terminal_sealed = False
        self._from_saved_point = True
        return point.start

    def discard_point(self, point: SavedPoint) -> None:
        """Let the simulator forget a saved point."""

        gym = self._gym
        if gym is not None:
            gym.discard(point.snapshot)

    def _fell_below_route(self, result: EnvironmentStep) -> EnvironmentStep:
        """End the race for a car that is far under the route.

        Progress is measured along the route's line, wherever beside or under it the car
        is. A car that drops off the road and comes to rest under the line would otherwise
        be credited with the stretch above it, up to the whole lap for one lying under the
        finish. The race ends there as a stuck car's does (same penalty, and the same shape
        the trainer accepts for a restart), and the step that took it there earns no
        progress.
        """

        components = dict(result.reward_components)
        components["progress"] = 0.0
        components["new_max_progress"] = 0.0
        components["stuck"] = float(self.config.reward.stuck)
        result.info["needs_reset"] = True
        result.info["fell_below_route"] = True
        return dataclasses.replace(
            result,
            reward=float(sum(components.values())),
            terminated=True,
            truncated=False,
            reason="stuck",
            reward_components=components,
        )

    def _paid_to_the_end(self, result: EnvironmentStep) -> EnvironmentStep:
        """A race that finished is paid for the rest of the line past where it crossed
        (``reward.finish_rest_of_line``): every finished race is then paid the whole line,
        and among them only the time counts, not where on a wide finish they crossed."""

        reward = self.config.reward
        rest = max(0.0, self.centerline.total_length_m - float(result.projection.max_arc_length_m))
        if rest <= 0.0:
            return result
        components = dict(result.reward_components)
        top_up = reward.finish_rest_of_line * reward.progress_per_m * rest
        components["finish"] = float(components.get("finish", 0.0)) + top_up
        result.info["finish_rest_of_line_m"] = rest
        return dataclasses.replace(
            result, reward=float(result.reward) + top_up, reward_components=components
        )

    def _entered_kill_block(self, result: EnvironmentStep, block: KillBlock) -> EnvironmentStep:
        """End the race for a car inside a box the player placed.

        The race ends there as a stuck car's does (same penalty, and the same shape the
        trainer accepts for a restart), and the step that took it in earns no progress, so
        that nothing is gained by driving into a block.
        """

        components = dict(result.reward_components)
        components["progress"] = 0.0
        components["new_max_progress"] = 0.0
        components["stuck"] = float(self.config.reward.stuck)
        result.info["needs_reset"] = True
        result.info["kill_block"] = block.name
        return dataclasses.replace(
            result,
            reward=float(sum(components.values())),
            terminated=True,
            truncated=False,
            reason="stuck",
            reward_components=components,
        )

    def export_lap(self, path: Path) -> int | None:
        """Write the current race's inputs as TICK input text; returns the finish time."""

        import tickgym

        record = self._require_gym().export()
        tickgym.InputText.write(path, record.actions)
        return None if record.finish_ms is None else int(record.finish_ms)

    # ----------------------------------------------------------------------------------
    # Internals
    # ----------------------------------------------------------------------------------

    def _require_gym(self) -> Any:
        if self._gym is None:
            raise RuntimeError("the tickgym environment is not started")
        return self._gym

    def _frame(self, sample: Any) -> GymFrame:
        race, vehicle, drivetrain, wheels = (
            sample.race,
            sample.vehicle,
            sample.drivetrain,
            sample.wheels,
        )
        position = _vec3(vehicle.position)
        if self._previous_position is not None:
            self._distance_m += math.dist(position, self._previous_position)
        self._previous_position = position
        left, up, forward = rotation_axes(vehicle.rotation)
        race_time_ms = int(race.race_time_ms)
        finished = bool(sample.finished)
        gear = int(drivetrain.gear)
        speed = float(vehicle.speed)
        held = int(drivetrain.held)
        self._sequence += 1
        return GymFrame(
            protocol="v1",
            sequence=self._sequence,
            plugin_time_ms=max(0, race_time_ms),
            session_id=self._session_id,
            valid=True,
            race_time_ms=race_time_ms,
            position=position,
            velocity=_vec3(vehicle.linear_velocity),
            left=left,
            up=up,
            forward=forward,
            speed_mps=speed,
            distance_m=self._distance_m,
            input_steer=int(drivetrain.steer) / STEER_LEVELS,
            input_gas=float(bool(held & _HELD_ACCELERATE)),
            input_brake=float(bool(held & _HELD_BRAKE)),
            engine_rpm=estimate_engine_rpm(gear, speed),
            gear=gear,
            wheels_contact_count=sum(bool(value) for value in wheels.contact),
            wheels_skidding_count=sum(bool(value) for value in wheels.slipping),
            checkpoint_count=int(race.checkpoints_taken),
            lap=int(race.lap),
            respawns=0,
            finished=finished,
            race_state=_UI_FINISH if finished else _UI_PLAYING,
            is_touching_ground=False,
            is_in_air=False,
            is_in_water=bool(vehicle.in_water),
            is_in_offzone=False,
            start_time_ms=self._episode,
            end_time_ms=race_time_ms if finished else -1,
            lap_time_ms=int(race.lap_time_ms),
            skidding_duration_ms=0,
            skidding_distance_m=0.0,
            flying_duration_ms=0,
            flying_distance_m=0.0,
            spawn_status=_SPAWNED,
            map_uid_fingerprint=self._map_fingerprint,
            received_monotonic_ns=(
                self._episode * _EPISODE_STAMP_NS + (race_time_ms + TICK_MS) * 1_000_000
            ),
        )

    def _read_best_lap_ms(self) -> int | None:
        if self.best_lap_dir is None:
            return None
        try:
            raw = json.loads((self.best_lap_dir / BEST_LAP_RECORD_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        value = raw.get("finish_ms") if isinstance(raw, dict) else None
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None

    def _keep_best_lap(self, finish_ms: int) -> None:
        """Keep the fastest lap's inputs as a TICK input file, to watch in the real game."""

        if self.best_lap_dir is None or (
            self._best_lap_ms is not None and finish_ms >= self._best_lap_ms
        ):
            return
        try:
            self._write_kept_run(
                BEST_LAP_INPUTS_FILE,
                BEST_LAP_PATH_FILE,
                BEST_LAP_RECORD_FILE,
                {"finish_ms": finish_ms},
            )
        except Exception as exc:  # keeping a souvenir must never stop training
            self.log(f"could not save the best lap's inputs: {type(exc).__name__}: {exc}")
            return
        self._best_lap_ms = finish_ms

    def _write_kept_run(
        self, inputs_name: str, path_name: str, record_name: str, record: dict[str, Any]
    ) -> None:
        """Keep the race just driven in ``best_lap_dir``: its inputs as a TICK input file, the
        car's path, and ``record`` (with what the inputs export to, the seed and the map).
        Each written whole under a name of its own first, then put in place: a reader (the
        Maps page, the league copying it) sees the old file or the new one, never a part.
        The record comes last, as it says which race the other two are."""

        folder = self.best_lap_dir
        assert folder is not None
        inputs, path = folder / inputs_name, folder / path_name
        scratch_inputs = folder / f".{inputs.name}.{os.getpid()}.tmp"
        scratch_path = folder / f".{path.name}.{os.getpid()}.tmp"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            exported = self.export_lap(scratch_inputs)
            lines = ["# x,y,z", *(f"{x:.2f},{y:.2f},{z:.2f}" for x, y, z in self._path), ""]
            scratch_path.write_text("\n".join(lines), encoding="utf-8")
            replace_file(scratch_inputs, inputs)
            replace_file(scratch_path, path)
            atomic_json(
                folder / record_name,
                {
                    **record,
                    "exported_finish_ms": exported,
                    "inputs": inputs_name,
                    "seed": self.settings.seed,
                    "map_path": str(self.settings.map_path),
                },
            )
        except BaseException:
            for scratch in (scratch_inputs, scratch_path):
                with contextlib.suppress(OSError):
                    scratch.unlink(missing_ok=True)
            raise

    def _read_kept(self, name: str) -> dict[str, Any] | None:
        """A record the car keeps in ``best_lap_dir`` (``None`` when it has none)."""

        if self.best_lap_dir is None:
            return None
        try:
            raw = json.loads((self.best_lap_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    def _note_furthest(self, result: EnvironmentStep) -> None:
        """Keep the race that just ended without finishing when it got further than any
        before it (``further_than``), with its inputs, its path and a record last, as the
        fastest lap is kept: so that, while no car finishes yet, the furthest one can be
        watched in TICK. Only a race from the real start that a driver drove from its first
        tick (not one taken up at a saved point, nor one from a later start), and only
        until the car has finished a lap: from then on its fastest lap is what counts. Only
        a new furthest is written, so this costs nothing in nearly every race."""

        if (
            self.best_lap_dir is None
            or self._furthest_seen == self._episode
            or result.reason == "finish"
            or self._from_saved_point
            or self._delayed_start
            or self._best_lap_ms is not None
        ):
            return
        self._furthest_seen = self._episode  # looked at once (a subclass may end it later)
        record = self._furthest_record(result)
        if not further_than(record, self._furthest):
            return
        try:
            self._write_kept_run(
                FURTHEST_RUN_INPUTS_FILE, FURTHEST_RUN_PATH_FILE, FURTHEST_RUN_RECORD_FILE, record
            )
        except Exception as exc:  # keeping a souvenir must never stop training
            self.log(f"could not save the furthest run's inputs: {type(exc).__name__}: {exc}")
            return
        self._furthest = record

    def _furthest_record(self, result: EnvironmentStep) -> dict[str, Any]:
        """How far a race that did not finish got, measured on the line it was driven on:
        on a track's fixed line, by the share of it reached."""

        length = float(self.centerline.total_length_m)
        reached = min(self._race_furthest_m, length)
        return {
            "compare": COMPARE_SHARE,
            "share": round(reached / length, 4) if length > 0 else 0.0,
            "line_m": round(reached, 1),
            "checkpoints": int(result.frame.checkpoint_count),
            "race_ms": int(result.frame.race_time_ms),
            "reason": str(result.reason),
            "ended_by": ended_by(result),
            "line": {"kind": "the track's line", "length_m": round(length, 1)},
        }
