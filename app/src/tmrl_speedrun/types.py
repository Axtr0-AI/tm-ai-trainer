"""Shared immutable data types used at the environment boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

Vec3 = tuple[float, float, float]


class RacePhase(IntEnum):
    """Conservative lifecycle classification derived from public telemetry.

    These values are Python-side states, not Trackmania's ``EUISequence`` values.  In
    particular, a frame is only ``ACTIVE`` when the rich vehicle/entity packet is valid, the
    UI sequence is ``Playing``, and the race timer is positive. Unknown UI combinations
    remain ``TRANSITION`` rather than being guessed. New identity-aware bridge frames also
    require the effective spawned signal corrected with ``Post == CarDriver``; older v1
    frames retain their backward-compatible classification.
    """

    UNAVAILABLE = 0
    COUNTDOWN = 1
    ACTIVE = 2
    FINISHED = 3
    TRANSITION = 4


@dataclass(frozen=True, slots=True)
class Action:
    """Canonical policy action.

    Steering is in [-1, 1]. Throttle and brake are in [0, 1]. The canonical order used
    by replay and neural networks is ``(steering, throttle, brake)``.
    """

    steering: float
    throttle: float
    brake: float

    def clipped(self, mutually_exclusive_pedals: bool = True) -> Action:
        steer = min(1.0, max(-1.0, float(self.steering)))
        throttle = min(1.0, max(0.0, float(self.throttle)))
        brake = min(1.0, max(0.0, float(self.brake)))
        if mutually_exclusive_pedals and throttle > 0 and brake > 0:
            if throttle >= brake:
                throttle -= brake
                brake = 0.0
            else:
                brake -= throttle
                throttle = 0.0
        return Action(steer, throttle, brake)

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.steering, self.throttle, self.brake)

    @classmethod
    def neutral(cls) -> Action:
        return cls(0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class TelemetryFrame:
    protocol: str
    sequence: int
    plugin_time_ms: int
    session_id: int
    valid: bool
    race_time_ms: int
    position: Vec3
    velocity: Vec3
    left: Vec3
    up: Vec3
    forward: Vec3
    speed_mps: float
    distance_m: float
    input_steer: float
    input_gas: float
    input_brake: float
    engine_rpm: float
    gear: int
    wheels_contact_count: int
    wheels_skidding_count: int
    checkpoint_count: int
    lap: int
    respawns: int
    finished: bool
    race_state: int
    is_touching_ground: bool
    is_in_air: bool
    is_in_water: bool
    is_in_offzone: bool
    start_time_ms: int
    end_time_ms: int
    lap_time_ms: int
    skidding_duration_ms: int
    skidding_distance_m: float
    flying_duration_ms: int
    flying_distance_m: float
    spawn_status: int
    map_uid_fingerprint: int
    received_monotonic_ns: int = field(compare=False)
    # Local transport provenance assigned by ``TelemetryPump``. It is deliberately absent
    # from the wire protocol and equality so a cached frame can never be relabeled with a
    # newer socket generation after reconnect.
    receive_generation: int = field(default=0, compare=False)

    @property
    def race_phase(self) -> RacePhase:
        """Return the lifecycle phase supported by the observed public fields.

        ``race_state`` is Openplanet's current ``EUISequence`` (``Playing == 1`` and
        ``Finish == 11``); ``spawn_status`` is ``CSmScriptPlayer::ESpawnStatus``.  No
        semantics are assigned to the other UI sequence values here.
        """

        if not self.valid:
            return RacePhase.UNAVAILABLE
        if self.finished:
            return RacePhase.FINISHED
        # v0.1.2 sent a stale raw SpawnStatus of NotSpawned. A zero map fingerprint identifies
        # that backward-compatible producer, whose valid entity/VehicleState packet can still
        # be classified. v0.1.3 corrects spawn status with Post == CarDriver, so new identity-
        # aware packets must report Spawned before they are considered active.
        if self.race_state == 1:
            if self.race_time_ms > 0:
                if self.map_uid_fingerprint != 0 and self.spawn_status != 2:
                    return RacePhase.TRANSITION
                return RacePhase.ACTIVE
            return RacePhase.COUNTDOWN
        return RacePhase.TRANSITION

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "sequence": self.sequence,
            "plugin_time_ms": self.plugin_time_ms,
            "session_id": self.session_id,
            "valid": self.valid,
            "race_time_ms": self.race_time_ms,
            "position": self.position,
            "velocity": self.velocity,
            "left": self.left,
            "up": self.up,
            "forward": self.forward,
            "speed_mps": self.speed_mps,
            "speed_kph": self.speed_mps * 3.6,
            "distance_m": self.distance_m,
            "input_steer": self.input_steer,
            "input_gas": self.input_gas,
            "input_brake": self.input_brake,
            "engine_rpm": self.engine_rpm,
            "gear": self.gear,
            "wheels_contact_count": self.wheels_contact_count,
            "wheels_skidding_count": self.wheels_skidding_count,
            "checkpoint_count": self.checkpoint_count,
            "lap": self.lap,
            "respawns": self.respawns,
            "finished": self.finished,
            "race_state": self.race_state,
            "is_touching_ground": self.is_touching_ground,
            "is_in_air": self.is_in_air,
            "is_in_water": self.is_in_water,
            "is_in_offzone": self.is_in_offzone,
            "start_time_ms": self.start_time_ms,
            "end_time_ms": self.end_time_ms,
            "lap_time_ms": self.lap_time_ms,
            "skidding_duration_ms": self.skidding_duration_ms,
            "skidding_distance_m": self.skidding_distance_m,
            "flying_duration_ms": self.flying_duration_ms,
            "flying_distance_m": self.flying_distance_m,
            "spawn_status": self.spawn_status,
            "map_uid_fingerprint": self.map_uid_fingerprint,
            "race_phase": self.race_phase.name.lower(),
            "received_monotonic_ns": self.received_monotonic_ns,
        }
