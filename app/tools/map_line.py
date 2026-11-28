"""A reward line from the map itself: scan the ground with the simulator's rays and plan the
short way from the start through the checkpoints to the finish.

No lap is driven by anybody and nothing is searched by driving. The simulator can cast rays
from any point of a map; this tool walks the ground outward from the start, cell by cell
(a ray straight down per cell, a level ray between neighbours for walls), joins what it
finds into a graph, and takes the cheapest path through every checkpoint's trigger to the
finish. Road that looks like the road under the start, the checkpoints and the finish is
cheap, other ground costs more, the edge of the road costs a little, and a gap that has to
be jumped costs a lot. The path is written as a track exactly as a driven lap's positions
would be (``track_builder.add_track_from_trace``), so everything after that is unchanged:
the line says where the route goes, and the AI learns all of the driving itself.

    python tools/map_line.py scan --map FILE --name NAME          (scan, plan, picture)
    python tools/map_line.py scan --map FILE --name NAME --add-track ID   (and make a track)

Untested idea of 2026-11-25: a map with loops, wall rides, moving parts or long blind jumps
is beyond it, and the picture it writes is there to be looked at before any training.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

OUT_ROOT = PROJECT_ROOT / "runs" / "map-lines"
CELL_M = 4.0
UP_M = 3.0  # a neighbouring cell's ground is looked for from this far above ...
DOWN_M = 14.0  # ... to this far below; a drop of up to this much can be driven off
RISE_PER_M = 0.8  # the steepest climb between two cells that counts as drivable
SAME_M = 1.5  # two hits in one cell closer than this in height are one piece of ground
EYE_M = 1.0  # the height of the level ray that looks for a wall between two cells
MARGIN_M = 160.0  # how far outside the box of start, checkpoints and finish is scanned
PROBE_CELLS = 12  # how far across a gap a landing is looked for
PROBE_UP_M, PROBE_DOWN_M = 12.0, 80.0
# A metre across a gap costs this many metres of road: a gap is only what the rays could
# not rule out, so it is used where no road goes. A route that needs none had the same
# checkpoint order as a driven lap on all three maps checked (Vacanza, City Hopping,
# Niflheim, 2026-11-25); the two routes that needed a jump (Puzzle Wood Box, Fall 2026 -
# 01) had another order. So only a route with no jump is trusted for the order.
JUMP_COST = 12.0
OFF_ROAD_COST = 5.0  # a metre on ground unlike the road under start, checkpoints, finish
# What a metre costs in the road's outermost cell and in the one next to it. Further in it
# costs 1, so the middle of any road three cells wide or more is the cheap place to be.
EDGE_COSTS = (1.5, 1.15)
EDGE_CELLS = len(EDGE_COSTS)
MAX_NODES = 400_000
AIR_BELOW_M = 90.0  # how far under a trigger that hangs in the air its ground is looked for
# Up to this many checkpoints every order is weighed (up to 7 by trying each one, above
# that by keeping the cheapest way to every set of checkpoints taken, which is exact and
# takes about a second at 15). With more, the route's order is only a guess (the nearest
# checkpoint next), and it is never saved as the road's order: until the code check of
# 2026-11-27 (item 23) a map with more than 7 took the map's own listing as the order and
# saved it, and on an 8-checkpoint straight road that order began with the last one.
ORDER_SEARCH_MOST = 15
SPEED_M_S = 30.0  # only for the made-up "reference lap" that sets the time limit
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


@dataclass(slots=True)
class Surface:
    """The ground found: one node per piece of ground in a cell, and who leads to whom."""

    xyz: list[tuple[float, float, float]] = field(default_factory=list)
    material: list[int] = field(default_factory=list)
    cells: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    edges: list[dict[int, float]] = field(default_factory=list)  # neighbour -> cost factor
    rays: int = 0

    def add(self, cell: tuple[int, int], y: float, material: int) -> tuple[int, bool]:
        for node in self.cells.get(cell, ()):
            if abs(self.xyz[node][1] - y) <= SAME_M:
                return node, False
        self.xyz.append(((cell[0] + 0.5) * CELL_M, y, (cell[1] + 0.5) * CELL_M))
        self.material.append(int(material))
        self.edges.append({})
        self.cells.setdefault(cell, []).append(len(self.xyz) - 1)
        return len(self.xyz) - 1, True

    def below(self, cell: tuple[int, int], y: float) -> int | None:
        """The highest known ground in the cell that a car at height y could get onto."""

        best = None
        for node in self.cells.get(cell, ()):
            height = self.xyz[node][1]
            if y - DOWN_M <= height <= y + UP_M and (best is None or height > self.xyz[best][1]):
                best = node
        return best


def scan(cast: Any, start: tuple[float, float, float], box: tuple[float, ...], log: Any) -> Surface:
    """Walk the ground outward from the start. ``cast(rays)`` returns hit, distance,
    material and point arrays for rays given as (origin, direction, range)."""

    surface = Surface()
    hit, _distance, material, point = cast(
        [((start[0], start[1] + 2.0, start[2]), (0, -1, 0), 30.0)]
    )
    if not hit[0]:
        raise SystemExit("no ground under the start position")
    first_cell = (math.floor(start[0] / CELL_M), math.floor(start[2] / CELL_M))
    frontier = [surface.add(first_cell, float(point[0][1]), int(material[0]))[0]]
    asked: set[tuple[int, int, int]] = set()
    judged: set[tuple[int, int]] = set()
    low_x, high_x, low_z, high_z = box

    def inside(cell: tuple[int, int]) -> bool:
        x, z = (cell[0] + 0.5) * CELL_M, (cell[1] + 0.5) * CELL_M
        return low_x <= x <= high_x and low_z <= z <= high_z

    while frontier and len(surface.xyz) < MAX_NODES:
        # 1. Straight down into every neighbouring cell not yet looked at from this height.
        wanted = []
        for node in frontier:
            x, y, z = surface.xyz[node]
            cell = (math.floor(x / CELL_M), math.floor(z / CELL_M))
            for dx, dz in DIRS:
                other = (cell[0] + dx, cell[1] + dz)
                key = (other[0], other[1], math.floor(y / 4.0))
                if key in asked or not inside(other) or surface.below(other, y) is not None:
                    continue
                asked.add(key)
                wanted.append((node, other, dx, dz))
        rays = [
            (((other[0] + 0.5) * CELL_M, surface.xyz[node][1] + UP_M, (other[1] + 0.5) * CELL_M),
             (0, -1, 0), UP_M + DOWN_M)
            for node, other, _dx, _dz in wanted
        ]  # fmt: skip
        hit, _distance, material, point = cast(rays)
        fresh: list[int] = []
        gaps = []
        for index, (node, other, dx, dz) in enumerate(wanted):
            if hit[index]:
                made, new = surface.add(other, float(point[index][1]), int(material[index]))
                if new:
                    fresh.append(made)
            else:
                gaps.append((node, other, dx, dz))
        # 2. Across a gap: the nearest landing straight on, if there is one.
        probes = [
            (node, (other[0] + dx * (k - 1), other[1] + dz * (k - 1)))
            for node, other, dx, dz in gaps
            for k in range(1, PROBE_CELLS + 1)  # from the first missing cell itself
        ]
        probes = [(node, cell) for node, cell in probes if inside(cell)]
        rays = [
            (((cell[0] + 0.5) * CELL_M, surface.xyz[node][1] + PROBE_UP_M,
              (cell[1] + 0.5) * CELL_M),
             (0, -1, 0), PROBE_UP_M + PROBE_DOWN_M)
            for node, cell in probes
        ]  # fmt: skip
        hit, _distance, material, point = cast(rays)
        landed: set[tuple[int, int, int]] = set()
        for index, (node, cell) in enumerate(probes):
            x, _y, z = surface.xyz[node]
            origin = (math.floor(x / CELL_M), math.floor(z / CELL_M))
            way = (np.sign(cell[0] - origin[0]), np.sign(cell[1] - origin[1]))
            if not hit[index] or (node, int(way[0]), int(way[1])) in landed:
                continue
            landed.add((node, int(way[0]), int(way[1])))
            made, new = surface.add(cell, float(point[index][1]), int(material[index]))
            if new:
                fresh.append(made)
            surface.edges[node].setdefault(made, JUMP_COST)
        # 3. Which neighbours can be driven to: not too steep, and no wall in between.
        pairs = []
        for node in frontier:
            x, y, z = surface.xyz[node]
            cell = (math.floor(x / CELL_M), math.floor(z / CELL_M))
            for dx, dz in DIRS:
                other = surface.below((cell[0] + dx, cell[1] + dz), y)
                if other is None or (min(node, other), max(node, other)) in judged:
                    continue
                judged.add((min(node, other), max(node, other)))
                pairs.append((node, other))
        rays = []
        for a, b in pairs:
            ax, ay, az = surface.xyz[a]
            bx, by, bz = surface.xyz[b]
            way = np.array([bx - ax, by - ay, bz - az])
            length = float(np.linalg.norm(way))
            rays.append(((ax, ay + EYE_M, az), tuple(way / length), length))
        hit, distance, _material, _point = cast(rays)
        for index, (a, b) in enumerate(pairs):
            ay, by = surface.xyz[a][1], surface.xyz[b][1]
            flat = math.hypot(
                surface.xyz[b][0] - surface.xyz[a][0], surface.xyz[b][2] - surface.xyz[a][2]
            )
            drop = abs(by - ay) > UP_M
            if hit[index] and distance[index] < rays[index][2] - 0.3 and not drop:
                continue  # a wall
            if by - ay <= RISE_PER_M * flat:
                surface.edges[a].setdefault(b, 1.0)
            if ay - by <= RISE_PER_M * flat:
                surface.edges[b].setdefault(a, 1.0)
        frontier = fresh
        if len(surface.xyz) % 5000 < len(fresh):
            log(f"  {len(surface.xyz)} pieces of ground so far, {surface.rays} rays")
    return surface


@dataclass(slots=True)
class Target:
    """A checkpoint (all the triggers of one group) or the finish: one box round each of its
    triggers. Not one box round all of them: the triggers of a group can lie far apart, and
    the space between them is not a checkpoint (found in a review, 2026-11-25: on Niflheim
    the one box round every finish trigger made the route "finish" 500 m early)."""

    kind: str  # "checkpoint" or "finish"
    lows: np.ndarray  # (B, 3)
    highs: np.ndarray  # (B, 3)
    nodes: list[int] = field(default_factory=list)
    # No ground lies inside its triggers: a car flies or falls through it, and its nodes
    # are the ground beneath (so where a route takes it is only roughly known).
    airborne: bool = False

    @property
    def centre(self) -> np.ndarray:
        return ((self.lows + self.highs) / 2.0).mean(axis=0)


def targets_of(waypoints: Any, finish_kinds: tuple[Any, ...], checkpoint_kind: Any) -> list[Target]:
    """One target per checkpoint group and one for the finish, each with its triggers' boxes."""

    groups: dict[tuple[str, int], list[np.ndarray]] = {}
    for waypoint in waypoints:
        if not len(waypoint.vertices):
            continue
        if waypoint.kind in finish_kinds:
            key = ("finish", 0)
        elif waypoint.kind == checkpoint_kind:
            group = waypoint.group_id
            # A checkpoint that is linked to no other is a group of its own.
            key = ("checkpoint", int(group) if group is not None else -1 - int(waypoint.id))
        else:
            continue
        groups.setdefault(key, []).append(np.asarray(waypoint.vertices, dtype=np.float64))
    out = []
    for (kind, _group), blocks in sorted(groups.items()):
        out.append(
            Target(
                kind,
                np.stack([block.min(axis=0) for block in blocks]),
                np.stack([block.max(axis=0) for block in blocks]),
            )
        )
    return out


def place_targets(surface: Surface, targets: list[Target]) -> None:
    half = CELL_M / 2.0 + 1.0
    xyz = np.asarray(surface.xyz)
    for target in targets:
        inside = np.zeros(len(xyz), dtype=bool)
        for low, high in zip(target.lows, target.highs, strict=True):
            inside |= (
                (xyz[:, 0] >= low[0] - half) & (xyz[:, 0] <= high[0] + half)
                & (xyz[:, 2] >= low[2] - half) & (xyz[:, 2] <= high[2] + half)
                & (xyz[:, 1] + 1.0 >= low[1] - 3.0) & (xyz[:, 1] + 1.0 <= high[1] + 3.0)
            )  # fmt: skip
        target.airborne = not bool(inside.any())
        if target.airborne:
            # A trigger in the air: the ground straight beneath it, however far down.
            for low, high in zip(target.lows, target.highs, strict=True):
                beneath = (
                    (xyz[:, 0] >= low[0] - half) & (xyz[:, 0] <= high[0] + half)
                    & (xyz[:, 2] >= low[2] - half) & (xyz[:, 2] <= high[2] + half)
                    & (xyz[:, 1] <= high[1]) & (xyz[:, 1] >= low[1] - AIR_BELOW_M)
                )  # fmt: skip
                inside |= beneath
        target.nodes = [int(node) for node in np.flatnonzero(inside)]


def road_materials(surface: Surface, targets: list[Target], start: int) -> set[int]:
    """What the road is made of: the ground under the start, and under most of each
    checkpoint's and the finish's trigger (a trigger's box may reach a cell beside the
    road, so one cell of grass in it must not make grass a road)."""

    road = {surface.material[start]}
    for target in targets:
        seen = [surface.material[node] for node in target.nodes]
        if seen:
            road.add(max(set(seen), key=seen.count))
    return road


def node_costs(surface: Surface, targets: list[Target], start: int) -> np.ndarray:
    """What a metre costs on each node: 1 on the road's own ground away from its edge."""

    road = road_materials(surface, targets, start)
    count = len(surface.xyz)
    on_road = np.array([surface.material[node] in road for node in range(count)])
    # The edge: a road node with fewer than eight two-way road neighbours.
    depth = np.full(count, EDGE_CELLS, dtype=np.int64)
    ring = []
    for node in range(count):
        both = sum(
            1 for other in surface.edges[node] if on_road[other] and node in surface.edges[other]
        )
        if on_road[node] and both < 8:
            depth[node] = 0
            ring.append(node)
    for level in range(1, EDGE_CELLS):
        after = []
        for node in ring:
            for other in surface.edges[node]:
                if on_road[other] and depth[other] > level:
                    depth[other] = level
                    after.append(other)
        ring = after
    cost = np.asarray([*EDGE_COSTS, 1.0])[depth]
    return np.where(on_road, cost, OFF_ROAD_COST)


def shortest(surface: Surface, cost: np.ndarray, source: int) -> tuple[np.ndarray, np.ndarray]:
    xyz = surface.xyz
    best = np.full(len(xyz), np.inf)
    before = np.full(len(xyz), -1, dtype=np.int64)
    best[source] = 0.0
    heap = [(0.0, source)]
    while heap:
        so_far, node = heapq.heappop(heap)
        if so_far > best[node]:
            continue
        ax, ay, az = xyz[node]
        for other, factor in surface.edges[node].items():
            bx, by, bz = xyz[other]
            step = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2)
            total = so_far + step * factor * (cost[node] + cost[other]) / 2.0
            if total < best[other]:
                best[other] = total
                before[other] = node
                heapq.heappush(heap, (total, other))
    return best, before


def cheapest_order(between: np.ndarray) -> tuple[tuple[int, ...] | None, float]:
    """The cheapest order to take every checkpoint in, and what it costs, exactly: for
    every set of checkpoints and the one taken last, the cheapest way from the start
    (Held and Karp's method; 2^n sets, so for up to ``ORDER_SEARCH_MOST`` checkpoints).

    ``between[a, b]`` is the cost from stop ``a`` to stop ``b``: stop 0 is the start,
    stops 1 to n the checkpoints, stop n + 1 the finish (a row for every stop but the
    finish). The way between two stops may differ each way (a drop is driven down only).
    ``(None, inf)`` when no order gets through."""

    count = between.shape[1] - 2
    if count <= 0:
        return (), float(between[0, -1])
    full = 1 << count
    best = np.full((full, count), np.inf)
    came = np.full((full, count), -1, dtype=np.int64)
    for last in range(count):
        best[1 << last, last] = between[0, last + 1]
    legs = between[1:, 1 : count + 1]  # [i, j]: from checkpoint i to checkpoint j
    bits = np.arange(count)
    for taken in range(1, full):
        members = bits[((taken >> bits) & 1) == 1]
        if len(members) < 2:
            continue
        before = taken ^ (1 << members)  # each member as the one taken last
        # [k, i]: the way to the others ending at i, then from i to members[k]
        options = best[before] + legs[:, members].T
        pick = options.argmin(axis=1)
        best[taken, members] = options[np.arange(len(members)), pick]
        came[taken, members] = pick
    ends = best[full - 1] + between[1:, count + 1]
    last = int(ends.argmin())
    total = float(ends[last])
    if not math.isfinite(total):
        return None, math.inf
    order, taken = [], full - 1
    while last >= 0:
        order.append(last)
        last, taken = int(came[taken, last]), taken ^ (1 << last)
    return tuple(reversed(order)), total


def nearest_first_order(between: np.ndarray) -> tuple[tuple[int, ...] | None, float]:
    """An order for too many checkpoints to weigh every one: from the start, always the
    cheapest one to reach next (rows and columns as for ``cheapest_order``). A guess only."""

    count = between.shape[1] - 2
    order: list[int] = []
    at, total = 0, 0.0
    waiting = list(range(count))
    while waiting:
        index = min(waiting, key=lambda other: between[at, other + 1])
        total += float(between[at, index + 1])
        order.append(index)
        waiting.remove(index)
        at = index + 1
    total += float(between[at, count + 1])
    if not math.isfinite(total):
        return None, math.inf
    return tuple(order), total


def order_is_searched(targets: list[Target]) -> bool:
    """Whether the route's checkpoint order was weighed against every other order (and
    so may be saved as the road's order), not guessed."""

    return sum(target.kind == "checkpoint" for target in targets) <= ORDER_SEARCH_MOST


def plan(
    surface: Surface, targets: list[Target], start: int, log: Any
) -> tuple[list[int], list[int]]:
    """The cheapest path from the start through every checkpoint (any order) to the finish.
    Returns the nodes of the path and, for each, how many checkpoints are behind it."""

    cost = node_costs(surface, targets, start)
    checkpoints = [target for target in targets if target.kind == "checkpoint"]
    finishes = [target for target in targets if target.kind == "finish"]
    if not finishes:
        raise SystemExit("the map has no finish trigger")
    for target in targets:
        if not target.nodes:
            raise SystemExit(
                f"no ground was found inside a {target.kind} trigger near "
                f"{np.round(target.centre, 0).tolist()}: the scan did not get there"
            )

    def middle(target: Target) -> int:
        xyz = np.asarray([surface.xyz[node] for node in target.nodes])
        return target.nodes[int(np.argmin(np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)))]

    stops = [start, *map(middle, checkpoints), middle(finishes[0])]
    reach = [shortest(surface, cost, stop)[0] for stop in stops[:-1]]
    count = len(checkpoints)
    # between[a, b]: the cost from stop a (0 the start, 1.. the checkpoints) to stop b.
    between = np.asarray([[row[stop] for stop in stops] for row in reach], dtype=np.float64)
    if count <= 7:
        best_order, best_total = None, math.inf
        for order in itertools.permutations(range(count)):
            at, total = 0, 0.0
            for index in order:
                total += between[at, index + 1]
                at = index + 1
            total += between[at, count + 1]
            if total < best_total:
                best_order, best_total = order, total
    elif count <= ORDER_SEARCH_MOST:
        best_order, best_total = cheapest_order(between)
    else:
        best_order, best_total = nearest_first_order(between)
        log(
            f"  {count} checkpoints are too many to weigh every order: the route takes the "
            "nearest one next, a guess that is not saved as the road's order"
        )
    if best_order is None or not math.isfinite(best_total):
        raise SystemExit("no way from the start through the checkpoints to the finish was found")
    log(
        f"  checkpoint order {[index + 1 for index in best_order]}, "
        f"cost {best_total:.0f} road metres"
    )
    path, labels, at = [start], [0], start
    legs = [*(checkpoints[index] for index in best_order), finishes[0]]
    for number, target in enumerate(legs):
        best, before = shortest(surface, cost, at)
        goal = min(target.nodes, key=lambda node: best[node])
        if not math.isfinite(best[goal]):
            raise SystemExit(f"no way to the {target.kind} that comes {number + 1}. on the path")
        leg = [goal]
        while leg[-1] != at:
            leg.append(int(before[leg[-1]]))
        leg.reverse()
        behind = min(number + 1, len(checkpoints))
        if len(leg) == 1:
            labels[-1] = behind
        else:
            path += leg[1:]
            labels += [number] * (len(leg) - 2) + [behind]
        at = goal
    return path, labels


def to_positions(
    surface: Surface, path: list[int], labels: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The path as a car's positions half a metre apart, smoothed over a few cells."""

    corners = np.asarray([surface.xyz[node] for node in path]) + np.array([0.0, 0.5, 0.0])
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))])
    at = np.arange(0.0, along[-1], 0.5)
    dense = np.stack([np.interp(at, along, corners[:, axis]) for axis in range(3)], axis=1)
    window = 41  # 20 m
    padded = np.concatenate([np.repeat(dense[:1], window // 2, axis=0), dense,
                             np.repeat(dense[-1:], window // 2, axis=0)])  # fmt: skip
    kernel = np.ones(window) / window
    smooth = np.stack(
        [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)], axis=1
    )
    counts = np.asarray(labels)[np.searchsorted(along, at, side="right") - 1]
    return smooth, counts.astype(np.int64)


def picture(surface: Surface, targets: list[Target], path: list[int], out: Path) -> None:
    from PIL import Image, ImageDraw

    xyz = np.asarray(surface.xyz)
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    scale = min(3.0, 1800.0 / max(high[0] - low[0] + 1.0, high[2] - low[2] + 1.0))
    size = (int((high[0] - low[0]) * scale) + 40, int((high[2] - low[2]) * scale) + 40)
    image = Image.new("RGB", size, (18, 20, 24))
    draw = ImageDraw.Draw(image)

    def at(x: float, z: float) -> tuple[float, float]:
        return 20 + (x - low[0]) * scale, 20 + (z - low[2]) * scale

    span = max(1.0, high[1] - low[1])
    road = road_materials(surface, targets, path[0] if path else 0)
    half = CELL_M * scale / 2.0
    for node in np.argsort(xyz[:, 1]):
        x, y, z = xyz[node]
        shade = int(70 + 150 * (y - low[1]) / span)
        colour = (
            (shade, shade, shade) if surface.material[node] in road else (40, shade // 2 + 30, 40)
        )
        px, pz = at(x, z)
        draw.rectangle([px - half, pz - half, px + half, pz + half], fill=colour)
    for target in targets:
        for low, high in zip(target.lows, target.highs, strict=True):
            a, b = at(low[0], low[2]), at(high[0], high[2])
            draw.rectangle(
                [*a, *b],
                outline=(90, 160, 255) if target.kind == "checkpoint" else (80, 230, 120),
                width=3,
            )
    if len(path) > 1:
        draw.line([at(xyz[node][0], xyz[node][2]) for node in path], fill=(255, 70, 60), width=3)
    first = path[0] if path else 0
    sx, sz = at(xyz[first][0], xyz[first][2])
    draw.ellipse([sx - 6, sz - 6, sx + 6, sz + 6], fill=(255, 220, 60))
    image.save(out)


def scan_map(map_path: Path, log: Any) -> tuple[str, Surface, list[Target]]:
    """Open the map in the simulator and scan its ground: (map UID, ground, targets with
    the ground inside each of them)."""

    import tickgym

    from tmrl_speedrun.tick_maps import open_gym_map

    session = open_gym_map(tickgym.Client(), map_path)
    try:
        gym: Any = session.connect(tickgym.TelemetryGroup.RACE)
        try:
            info = gym.map
            gym.reset()  # rays can only be cast in a race that has been set up
            uid = str(info.map_uid)
            start = tuple(float(value) for value in info.start_position)
            ends = (tickgym.WaypointKind.FINISH, tickgym.WaypointKind.MULTILAP)
            targets = targets_of(info.waypoints, ends, tickgym.WaypointKind.CHECKPOINT)
            corners = np.concatenate(
                [np.asarray([start]), *(t.lows for t in targets), *(t.highs for t in targets)]
            )
            box = (corners[:, 0].min() - MARGIN_M, corners[:, 0].max() + MARGIN_M,
                   corners[:, 2].min() - MARGIN_M, corners[:, 2].max() + MARGIN_M)  # fmt: skip
            counter = {"rays": 0}

            def cast(rays: list[Any]) -> tuple[Any, Any, Any, Any]:
                hits, distances, materials, points = [], [], [], []
                for first in range(0, len(rays), 2000):
                    part = [
                        tickgym.Ray(tuple(map(float, origin)), tuple(map(float, way)), float(far),
                                    tickgym.RayFrame.WORLD)
                        for origin, way, far in rays[first : first + 2000]
                    ]  # fmt: skip
                    seen = gym.raycast(part)
                    hits.append(np.asarray(seen.hit, dtype=bool))
                    distances.append(np.asarray(seen.distance, dtype=np.float64))
                    materials.append(np.asarray(seen.material_id, dtype=np.int64))
                    points.append(np.asarray(seen.point, dtype=np.float64).reshape(-1, 3))
                    counter["rays"] += len(part)
                if not hits:
                    return np.zeros(0, bool), np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 3))
                return (np.concatenate(hits), np.concatenate(distances),
                        np.concatenate(materials), np.concatenate(points))  # fmt: skip

            log(f"Scanning {map_path.name}: start {np.round(start, 1).tolist()}, "
                f"{sum(t.kind == 'checkpoint' for t in targets)} checkpoints")  # fmt: skip
            surface = scan(cast, start, box, log)
            surface.rays = counter["rays"]
        finally:
            gym.close()
    finally:
        session.close()
    place_targets(surface, targets)
    return uid, surface, targets


def checkpoint_order(positions: np.ndarray, counts: np.ndarray) -> list[list[float]]:
    """Where a route takes each checkpoint, in the order it takes them."""

    last = int(counts.max(initial=0))
    return [
        np.round(positions[int(np.argmax(counts >= k))], 1).tolist() for k in range(1, last + 1)
    ]


def write_order_for(map_path: Path, folder: Path, log: Any = print) -> bool:
    """Scan the map and, if a route through every checkpoint needs no jump, write the
    order it takes them in to ``folder/order.json`` (what a no-lap league keeps to). Never
    raises: a map the scan cannot read simply gets no order. True if the file was written."""

    try:
        _uid, surface, targets = scan_map(Path(map_path).expanduser().resolve(), lambda _text: None)
        path, labels = plan(surface, targets, 0, lambda _text: None)
        positions, counts = to_positions(surface, path, labels)
    except (SystemExit, Exception) as exc:  # the scan is a help, never a condition
        log(f"The map's ground could not be read for the checkpoints' order ({exc}).")
        return False
    jumps = sum(1 for a, b in itertools.pairwise(path) if surface.edges[a].get(b) == JUMP_COST)
    jumps += sum(1 for target in targets if target.airborne)
    order = checkpoint_order(positions, counts)
    searched = order_is_searched(targets)
    if jumps or not order or not searched:
        log(
            "The checkpoints' order was not taken from the map: "
            + (
                f"the way found needs {jumps} jump(s)"
                if jumps
                else "the map has no checkpoint"
                if not order
                else f"it has more than {ORDER_SEARCH_MOST} checkpoints, too many to weigh "
                "every order"
            )
            + "."
        )
        return False
    (Path(folder) / "order.json").write_text(
        json.dumps({"source": "map_scan_v1", "checkpoints": order}, indent=2), encoding="utf-8"
    )
    log(f"The checkpoints' order was read from the map's ground ({len(order)} checkpoints).")
    return True


def command_scan(args: argparse.Namespace) -> int:
    out = OUT_ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)
    map_path = Path(args.map).expanduser().resolve()
    began = time.time()
    uid, surface, targets = scan_map(map_path, lambda text: print(text, flush=True))
    print(
        f"  {len(surface.xyz)} pieces of ground, {surface.rays} rays, {time.time() - began:.1f} s"
    )
    # The ground as found, before any route: there to be looked at when no route is.
    picture(surface, targets, [], out / "ground.png")
    path, labels = plan(surface, targets, 0, print)
    if len(path) < 3:
        raise SystemExit("the route has no length: the start lies inside every trigger?")
    positions, counts = to_positions(surface, path, labels)
    length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    jumps = sum(1 for a, b in itertools.pairwise(path) if surface.edges[a].get(b) == JUMP_COST)
    in_air = sum(1 for target in targets if target.airborne)
    if in_air:
        print(f"  {in_air} trigger(s) hang in the air: placed on the ground beneath")
    jumps += in_air
    picture(surface, targets, path, out / "route.png")
    np.savez_compressed(out / "scan.npz", xyz=np.asarray(surface.xyz),
                        material=np.asarray(surface.material),
                        path=np.asarray(path), positions=positions, counts=counts)  # fmt: skip
    order = checkpoint_order(positions, counts)
    trusted = jumps == 0 and order_is_searched(targets)
    note = {"map": str(map_path), "map_uid": uid, "nodes": len(surface.xyz), "rays": surface.rays,
            "length_m": round(length, 1), "jumps": jumps, "checkpoints": len(order),
            "checkpoints_in_order": order, "order_trusted": trusted,
            "seconds": round(time.time() - began, 1)}  # fmt: skip
    (out / "route.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    (out / "order.json").unlink(missing_ok=True)
    if trusted and order:
        (out / "order.json").write_text(
            json.dumps({"source": "map_scan_v1", "checkpoints": order}, indent=2), encoding="utf-8"
        )
    print(
        f"Route: {length:.0f} m, {jumps} gap(s) to jump"
        + (
            ""
            if trusted
            else " (so its checkpoint order is not trusted)"
            if jumps
            else " (its checkpoint order is a guess, not trusted)"
        )
        + f", picture in {out / 'route.png'}"
    )
    if args.add_track:
        from train_forever import TRACK_CHECK_CONFIG, TRACKS_ROOT, load_config

        from tmrl_speedrun.lap_recorder import read_finish_zone
        from tmrl_speedrun.track_builder import (
            FALL_BELOW_FROM_LINE,
            LapTrace,
            add_track_from_trace,
        )

        _uid, zone = read_finish_zone(map_path)
        trace = LapTrace(uid, positions, counts, int(length / SPEED_M_S * 1000))
        track = add_track_from_trace(
            trace, tracks_root=TRACKS_ROOT, project_root=PROJECT_ROOT, map_path=map_path,
            progress=load_config(TRACK_CHECK_CONFIG).progress, track_id=args.add_track,
            name=args.track_name, source_kind="map_scan_v1", finish_zone=zone,
            fall_below_m=FALL_BELOW_FROM_LINE if args.fall_below is None else args.fall_below,
        )  # fmt: skip
        print(f"Track '{track.id}' made from the scan: {track.length_m:.0f} m.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scan_parser = commands.add_parser("scan")
    scan_parser.add_argument("--map", required=True, help="the .Map.Gbx file")
    scan_parser.add_argument("--name", required=True, help="folder under runs/map-lines")
    scan_parser.add_argument("--add-track", default=None, help="also make tracks/<this id>")
    scan_parser.add_argument("--track-name", default=None)
    scan_parser.add_argument(
        "--fall-below",
        type=float,
        default=None,
        help="metres under the line that end a race (default: set from the line's own "
        "drops, 25 to 30)",
    )
    args = parser.parse_args(argv)
    return command_scan(args)


if __name__ == "__main__":
    raise SystemExit(main())
