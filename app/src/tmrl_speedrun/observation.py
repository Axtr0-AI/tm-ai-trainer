"""Modular, fixed-normalization observation construction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.config import ObservationConfig
from tmrl_speedrun.lap_inputs import LapLayout, lap_layout
from tmrl_speedrun.progress import Centerline, Projection
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame


class ObservationTimebaseError(ValueError):
    """A race-time observation cannot prove a valid same-race derivative."""


@dataclass(frozen=True, slots=True)
class ObservationSpec:
    names: tuple[str, ...]

    @property
    def dimension(self) -> int:
        return len(self.names)


class ObservationBuilder:
    def __init__(
        self, config: ObservationConfig, centerline: Centerline, *,
        preview_prefix_only: bool = False,
    ) -> None:
        if type(preview_prefix_only) is not bool or (
            preview_prefix_only != (config.geometry_preview != "disabled")
        ):
            raise ValueError(
                "geometry-preview config requires an explicit preview factory; "
                "plain ObservationBuilder must not silently return the legacy prefix"
            )
        self.config = config
        self.centerline = centerline
        self._history: deque[NDArray[np.float32]] = deque(maxlen=config.history_length)
        self._previous_velocity: np.ndarray | None = None
        self._previous_receive_ns: int | None = None
        self._previous_race_frame: TelemetryFrame | None = None
        self._base_names = self._make_base_names()
        # Where the laps end, for lap-relative race inputs (lap_v1); found once per line.
        self._laps: LapLayout | None = (
            lap_layout(centerline) if config.race_inputs == "lap_v1" else None
        )
        names: list[str] = []
        for age in reversed(range(config.history_length)):
            prefix = "now" if age == 0 else f"t-{age}"
            names.extend(f"{prefix}/{name}" for name in self._base_names)
        self.spec = ObservationSpec(tuple(names))

    def reset(self) -> None:
        self._history.clear()
        self._previous_velocity = None
        self._previous_receive_ns = None
        self._previous_race_frame = None

    def _make_base_names(self) -> tuple[str, ...]:
        names: list[str] = ["valid", "legacy_protocol"]
        if self.config.include_kinematics:
            names += [
                "velocity_left",
                "velocity_up",
                "velocity_forward",
                "speed",
                "acceleration_left",
                "acceleration_up",
                "acceleration_forward",
            ]
        if self.config.include_orientation:
            names += [
                "forward_world_x",
                "forward_world_y",
                "forward_world_z",
                "up_world_x",
                "up_world_y",
                "up_world_z",
            ]
        if self.config.include_dynamics:
            names += [
                "input_steer",
                "input_gas",
                "input_brake",
                "rpm",
                "gear",
                "wheel_contacts",
                "wheel_skids",
                "touching_ground",
                "in_air",
                "in_water",
            ]
        if self.config.include_progress:
            names += [
                "progress",
                "remaining",
                "signed_lateral",
                "vertical_offset",
                "track_tangent_left",
                "track_tangent_up",
                "track_tangent_forward",
            ]
            for distance in self.config.lookahead_m:
                label = f"lookahead_{distance:g}m"
                names += [f"{label}_left", f"{label}_up", f"{label}_forward"]
        if self.config.include_race:
            names += [
                "race_time",
                "checkpoint",
                "lap",
                "respawns",
                "finished",
                "offzone",
            ]
        if self.config.include_previous_actions:
            names += ["previous_steering", "previous_throttle", "previous_brake"]
        return tuple(names)

    @staticmethod
    def _basis(frame: TelemetryFrame) -> np.ndarray:
        return np.asarray((frame.left, frame.up, frame.forward), dtype=np.float64)

    def _race_time_delta(self, frame: TelemetryFrame) -> float | None:
        """Validate before mutation; never substitute host delivery time for race time."""

        if (type(frame.protocol) is not str or frame.protocol != "v1"
                or frame.valid is not True or type(frame.finished) is not bool):
            raise ObservationTimebaseError("race_time_v1 requires valid rich v1 telemetry")
        for name, minimum, maximum in (
            ("sequence", 0, 0xFFFFFFFF), ("session_id", 0, 0xFFFFFFFF),
            ("map_uid_fingerprint", 0, 0xFFFFFF), ("start_time_ms", 0, 0x7FFFFFFF),
            ("race_time_ms", 1, 86_400_000), ("respawns", 0, None),
            ("receive_generation", 0, None), ("race_state", 0, 11),
            ("spawn_status", 0, 2),
        ):
            value = getattr(frame, name)
            if type(value) is not int or value < minimum or (
                maximum is not None and value > maximum
            ):
                raise ObservationTimebaseError(f"race_time_v1 invalid integer {name}")
        if frame.race_phase not in {RacePhase.ACTIVE, RacePhase.FINISHED} or (
            frame.finished and frame.race_state != 11
        ):
            raise ObservationTimebaseError("race_time_v1 requires ACTIVE or valid FINISHED state")
        for name in ("velocity", "left", "up", "forward"):
            vector = getattr(frame, name)
            if not isinstance(vector, tuple) or len(vector) != 3 or any(
                isinstance(value, bool) or not isinstance(value, Real) for value in vector
            ):
                raise ObservationTimebaseError(f"race_time_v1 invalid vector {name}")
            try:
                finite = np.isfinite(np.asarray(vector, dtype=np.float64)).all()
            except (TypeError, ValueError, OverflowError) as exc:
                raise ObservationTimebaseError(f"race_time_v1 invalid vector {name}") from exc
            if not finite:
                raise ObservationTimebaseError(f"race_time_v1 non-finite vector {name}")

        previous = self._previous_race_frame
        if previous is None:
            if frame.race_phase is not RacePhase.ACTIVE:
                raise ObservationTimebaseError("race_time_v1 initial baseline must be ACTIVE")
            return None
        if previous.race_phase is not RacePhase.ACTIVE:
            raise ObservationTimebaseError("race_time_v1 requires reset after FINISHED")
        for name in ("protocol", "session_id", "map_uid_fingerprint", "start_time_ms",
                     "respawns", "receive_generation"):
            if getattr(frame, name) != getattr(previous, name):
                raise ObservationTimebaseError(f"race_time_v1 same-race boundary changed {name}")
        if frame.sequence <= previous.sequence:
            raise ObservationTimebaseError("race_time_v1 sequence did not advance")
        dt_ms = frame.race_time_ms - previous.race_time_ms
        if not 1 <= dt_ms <= 500:
            raise ObservationTimebaseError("race_time_v1 race-time delta must be in [1, 500] ms")
        return dt_ms / 1000.0

    def build(
        self,
        frame: TelemetryFrame,
        projection: Projection,
        previous_action: Action,
    ) -> NDArray[np.float32]:
        race_dt = (
            self._race_time_delta(frame)
            if self.config.acceleration_timebase == "race_time_v1" else None
        )
        basis = self._basis(frame)
        velocity = np.asarray(frame.velocity, dtype=np.float64)
        if self.config.acceleration_timebase == "race_time_v1":
            with np.errstate(over="ignore", invalid="ignore"):
                local_velocity = basis @ velocity
            if not np.isfinite(local_velocity).all():
                raise ObservationTimebaseError("race_time_v1 non-finite local velocity")
        else:
            local_velocity = basis @ velocity
        acceleration = np.zeros(3, dtype=np.float64)
        if self.config.acceleration_timebase == "race_time_v1":
            if race_dt is not None and self._previous_velocity is not None:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    acceleration = basis @ ((velocity - self._previous_velocity) / race_dt)
                if not np.isfinite(acceleration).all():
                    raise ObservationTimebaseError("race_time_v1 non-finite acceleration")
        elif self._previous_velocity is not None and self._previous_receive_ns is not None:
            dt = (frame.received_monotonic_ns - self._previous_receive_ns) / 1e9
            if 0.001 <= dt <= 0.5:
                acceleration = basis @ ((velocity - self._previous_velocity) / dt)
        self._previous_velocity = velocity
        self._previous_receive_ns = frame.received_monotonic_ns
        if self.config.acceleration_timebase == "race_time_v1":
            self._previous_race_frame = frame

        values: list[float] = [float(frame.valid), float(frame.protocol == "legacy_tmrl")]
        if self.config.include_kinematics:
            values += [*(local_velocity / 100.0), frame.speed_mps / 100.0, *(acceleration / 50.0)]
        if self.config.include_orientation:
            values += [*frame.forward, *frame.up]
        if self.config.include_dynamics:
            values += [
                frame.input_steer,
                frame.input_gas,
                frame.input_brake,
                frame.engine_rpm / 12000.0,
                frame.gear / 6.0,
                frame.wheels_contact_count / 4.0,
                frame.wheels_skidding_count / 4.0,
                float(frame.is_touching_ground),
                float(frame.is_in_air),
                float(frame.is_in_water),
            ]
        lap_values = (
            None
            if self._laps is None
            else self._laps.inputs(projection.arc_length_m, frame.checkpoint_count)
        )
        if self.config.include_progress:
            tangent_local = basis @ np.asarray(projection.tangent)
            values += [
                projection.progress_fraction if lap_values is None else lap_values[0],
                1.0 - projection.progress_fraction if lap_values is None else lap_values[1],
                projection.signed_lateral_m / 20.0,
                projection.vertical_offset_m / 10.0,
                *tangent_local,
            ]
            position = np.asarray(frame.position)
            for distance in self.config.lookahead_m:
                point, _, _ = self.centerline.sample(projection.arc_length_m + distance)
                local_delta = basis @ (point - position)
                values += [*(local_delta / max(distance, 1.0))]
        if self.config.include_race and lap_values is not None:
            # Lap-relative (lap_v1): checkpoints this lap and a last-lap flag. The race
            # clock stays: moving obstacles go by it.
            values += [
                frame.race_time_ms / 120000.0,
                lap_values[2],
                lap_values[3],
                frame.respawns / 10.0,
                float(frame.finished),
                float(frame.is_in_offzone),
            ]
        elif self.config.include_race:
            values += [
                frame.race_time_ms / 120000.0,
                frame.checkpoint_count / max(1, self.centerline.checkpoint_count),
                frame.lap / 10.0,
                frame.respawns / 10.0,
                float(frame.finished),
                float(frame.is_in_offzone),
            ]
        if self.config.include_previous_actions:
            values += list(previous_action.as_tuple())

        base = np.asarray(values, dtype=np.float32)
        if len(base) != len(self._base_names):
            raise AssertionError(
                f"observation has {len(base)} values but {len(self._base_names)} names"
            )
        np.clip(base, -5.0, 5.0, out=base)
        if not self._history:
            for _ in range(self.config.history_length):
                self._history.append(base.copy())
        else:
            self._history.append(base)
        result = np.concatenate(tuple(self._history), dtype=np.float32)
        if len(result) != self.spec.dimension:
            raise AssertionError("observation history dimension changed")
        return result

