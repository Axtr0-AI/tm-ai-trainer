"""Sight: what a headless driver sees of the road around it, from the simulator's rays.

Without it a driver knows the road only as nine points of its reward line ahead. That
tells it where the line goes, not how much road lies to either side of it, so nothing it
learns about one bend says anything about the next, and it has no reason to leave the
line it happened to find (on Fall 2026 - 01 every driver held the outer wall of a long
bend at full lock with 20 m of road free on the inside).

With sight the simulator casts a fixed set of rays from the car on every decision and the
driver gets, added after its usual inputs:

- level rays, fanned from straight left to straight right: how far the nearest wall or
  other standing thing is in each direction (far and nothing both read as open);
- rays looking down from above the car at spots on the road ahead and to the sides:
  whether there is ground about where a flat road would be, and whether that ground is
  the same material as the ground just ahead of the car (a border, a ramp or a pad is
  another).

Only the simulator has these rays: a driver with sight cannot be driven in the live game,
its laps are replayed there from their inputs. Nothing here knows any map, and a run
keeps the sight it was created with (its networks are sized for it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Level rays: degrees from straight ahead, positive to the left.
LEVEL_AZIMUTHS = (-90.0, -60.0, -40.0, -25.0, -12.0, 0.0, 12.0, 25.0, 40.0, 60.0, 90.0)
LEVEL_RANGE_M = 200.0
LEVEL_ORIGIN = (0.0, 0.5, 0.0)
# A distance d reads as d / (d + this): fine steps near the car, coarse far away.
LEVEL_SCALE_M = 20.0
# Ground spots on a flat road: metres ahead, and metres to the side (positive left).
GROUND_AHEAD_M = (12.0, 30.0, 60.0)
GROUND_SIDE_M = (-20.0, -12.0, -6.0, 0.0, 6.0, 12.0, 20.0)
# The eye those rays look down from, above the car's origin.
GROUND_EYE_M = 3.0
# A ray that meets something between these shares of the flat-road distance has found
# ground about where a road would be: nearer is a rise or a wall, further a drop.
GROUND_NEAR, GROUND_FAR = 0.4, 1.8
# The spot the other spots' material is compared with: straight ahead, nearest.
REFERENCE_SPOT = (0.0, GROUND_AHEAD_M[0])


@dataclass(frozen=True, slots=True)
class SightSpec:
    """One kind of sight: its rays and how many numbers it adds to the driver's inputs."""

    name: str
    level: tuple[float, ...]
    spots: tuple[tuple[float, float], ...]  # (side, ahead)

    @property
    def rays(self) -> int:
        return len(self.level) + len(self.spots)

    @property
    def dimension(self) -> int:
        # A distance per level ray; ground and same-material per spot.
        return len(self.level) + 2 * len(self.spots)


SIGHTS: dict[str, SightSpec] = {
    "rays-v1": SightSpec(
        name="rays-v1",
        level=LEVEL_AZIMUTHS,
        spots=tuple((side, ahead) for ahead in GROUND_AHEAD_M for side in GROUND_SIDE_M),
    ),
}


def sight_spec(name: str | None) -> SightSpec | None:
    if name is None:
        return None
    try:
        return SIGHTS[name]
    except KeyError:
        raise ValueError(f"sight must be one of {', '.join(SIGHTS)}, not {name!r}") from None


def sight_dimension(name: str | None) -> int:
    """How many inputs a kind of sight adds (0 for none)."""

    spec = sight_spec(name)
    return 0 if spec is None else spec.dimension


def _flat_distance(side: float, ahead: float) -> float:
    return math.sqrt(side * side + GROUND_EYE_M * GROUND_EYE_M + ahead * ahead)


def sight_lidar(name: str) -> Any:
    """The simulator's rays for a kind of sight (a ``tickgym.Lidar``)."""

    import tickgym

    spec = sight_spec(name)
    assert spec is not None
    rays = [tickgym.Ray.at(azimuth, 0.0, LEVEL_RANGE_M, LEVEL_ORIGIN) for azimuth in spec.level]
    for side, ahead in spec.spots:
        length = _flat_distance(side, ahead)
        # The car frame is X right, Y up, Z forward; a positive side is to the left.
        direction = (-side / length, -GROUND_EYE_M / length, ahead / length)
        rays.append(tickgym.Ray((0.0, GROUND_EYE_M, 0.0), direction, GROUND_FAR * length))
    return tickgym.Lidar(tuple(rays))


def sight_features(name: str, hit: Any, distance: Any, material: Any) -> NDArray[np.float32]:
    """The numbers a scan adds to the driver's inputs: one entry per ray came in, in the
    order of ``sight_lidar``."""

    spec = sight_spec(name)
    assert spec is not None
    hit = np.asarray(hit, dtype=bool).reshape(-1)
    distance = np.asarray(distance, dtype=np.float64).reshape(-1)
    material = np.asarray(material, dtype=np.int64).reshape(-1)
    if not (len(hit) == len(distance) == len(material) == spec.rays):
        raise ValueError(f"a {name} scan has {spec.rays} rays, not {len(hit)}")
    count = len(spec.level)
    near = np.clip(distance[:count], 0.0, LEVEL_RANGE_M)
    level = np.where(hit[:count], near / (near + LEVEL_SCALE_M), 1.0)
    flat = np.array([_flat_distance(side, ahead) for side, ahead in spec.spots])
    spot_distance = distance[count:]
    ground = (
        hit[count:] & (spot_distance >= GROUND_NEAR * flat) & (spot_distance <= GROUND_FAR * flat)
    )
    reference = spec.spots.index(REFERENCE_SPOT)
    same = ground & ground[reference] & (material[count:] == material[count:][reference])
    return np.concatenate((level, ground, same)).astype(np.float32)


def scan_features(name: str, scan: Any) -> NDArray[np.float32]:
    """``sight_features`` of a simulator scan (``Telemetry.lidar``)."""

    return sight_features(name, scan.hit, scan.distance, scan.material_id)
