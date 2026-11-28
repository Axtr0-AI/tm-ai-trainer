"""Small deterministic physics surrogate used only for integration tests and diagnostics."""

from __future__ import annotations

import math
import time

from tmrl_speedrun.types import Action, TelemetryFrame


class MockTrackmania:
    def __init__(self, *, dt_s: float = 0.05, seed: int = 0) -> None:
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        self.dt_s = dt_s
        self.seed = seed
        self.session_id = (seed ^ 0x51A7E) & 0xFFFFFFFF
        self.reset()

    def reset(self) -> TelemetryFrame:
        self.x = 0.0
        self.z = 0.0
        self.heading = 0.0
        self.speed = 0.0
        self.elapsed_s = 0.0
        self._episode_start_ns = time.monotonic_ns()
        self.sequence = 0
        self.respawns = getattr(self, "respawns", -1) + 1
        self.last_action = Action.neutral()
        return self._frame()

    def step(self, action: Action) -> TelemetryFrame:
        action = action.clipped()
        dt = self.dt_s
        drag = 0.015 * self.speed * self.speed
        acceleration = 12.0 * action.throttle - 22.0 * action.brake - drag
        self.speed = max(0.0, self.speed + acceleration * dt)
        steering_authority = min(1.0, self.speed / 8.0)
        self.heading += action.steering * steering_authority * 1.2 * dt
        self.x += math.cos(self.heading) * self.speed * dt
        self.z += math.sin(self.heading) * self.speed * dt
        self.elapsed_s += dt
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        self.last_action = action
        return self._frame()

    def _frame(self) -> TelemetryFrame:
        forward = (math.cos(self.heading), 0.0, math.sin(self.heading))
        left = (math.sin(self.heading), 0.0, -math.cos(self.heading))
        velocity = (
            forward[0] * self.speed,
            forward[1] * self.speed,
            forward[2] * self.speed,
        )
        # These thresholds correspond to the placeholder centerline and are deliberately
        # simple. Serious reward/progress tests use OrderedProgressTracker independently.
        checkpoint = 0
        if self.x >= 30:
            checkpoint = 1
        if self.x >= 60:
            checkpoint = 2
        if self.x >= 90:
            checkpoint = 3
        finished = self.x >= 90 and abs(self.z - 30) < 20
        now_ns = self._episode_start_ns + round(self.elapsed_s * 1_000_000_000)
        return TelemetryFrame(
            protocol="mock",
            sequence=self.sequence,
            plugin_time_ms=round(self.elapsed_s * 1000),
            session_id=self.session_id,
            valid=True,
            race_time_ms=round(self.elapsed_s * 1000),
            position=(self.x, 0.0, self.z),
            velocity=velocity,
            left=left,
            up=(0.0, 1.0, 0.0),
            forward=forward,
            speed_mps=self.speed,
            distance_m=math.hypot(self.x, self.z),
            input_steer=self.last_action.steering,
            input_gas=self.last_action.throttle,
            # The policy action is analog and remains analog in the mock physics above. The
            # real Openplanet bridge exposes InputIsBraking, so telemetry carries
            # only its boolean activation state in a float32 wire slot.
            input_brake=float(self.last_action.brake > 0.0),
            engine_rpm=1000.0 + 500.0 * self.speed,
            gear=min(6, 1 + int(self.speed // 12)),
            wheels_contact_count=4,
            wheels_skidding_count=int(abs(self.last_action.steering) > 0.8 and self.speed > 15),
            checkpoint_count=checkpoint,
            lap=0,
            respawns=self.respawns,
            finished=finished,
            race_state=11 if finished else 1,
            is_touching_ground=True,
            is_in_air=False,
            is_in_water=False,
            is_in_offzone=abs(self.z) > 50,
            start_time_ms=0,
            end_time_ms=round(self.elapsed_s * 1000) if finished else -1,
            lap_time_ms=round(self.elapsed_s * 1000),
            skidding_duration_ms=0,
            skidding_distance_m=0.0,
            flying_duration_ms=0,
            flying_distance_m=0.0,
            spawn_status=2,
            map_uid_fingerprint=1,
            received_monotonic_ns=now_ns,
        )
