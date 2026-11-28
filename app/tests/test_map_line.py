"""The map scan and its route, on made-up ground (no simulator)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import map_line as ml

BOX = (-50.0, 400.0, -50.0, 400.0)


def world(slabs: list[tuple[float, float, float, float, float, int]], walls=()):
    """Ground as flat slabs (x0, x1, z0, z1, height, material); walls as (x, z0, z1) planes."""

    def cast(rays):
        count = len(rays)
        hit = np.zeros(count, dtype=bool)
        distance = np.zeros(count)
        material = np.zeros(count, dtype=np.int64)
        point = np.zeros((count, 3))
        for index, (origin, way, far) in enumerate(rays):
            if tuple(way) == (0, -1, 0):
                best = None
                for x0, x1, z0, z1, height, kind in slabs:
                    inside = x0 <= origin[0] <= x1 and z0 <= origin[2] <= z1
                    reached = inside and origin[1] - far <= height <= origin[1]
                    if reached and (best is None or height > best[0]):
                        best = (height, kind)
                if best is not None:
                    hit[index], distance[index] = True, origin[1] - best[0]
                    material[index] = best[1]
                    point[index] = (origin[0], best[0], origin[2])
                continue
            for x, z0, z1 in walls:  # a level ray: does it cross a wall plane?
                if way[0] == 0:
                    continue
                along = (x - origin[0]) / way[0]
                z = origin[2] + along * way[2]
                if 0 < along < far and z0 <= z <= z1:
                    hit[index], distance[index] = True, along
        return hit, distance, material, point

    return cast


def box(x0: float, x1: float, z0: float, z1: float, kind: str) -> ml.Target:
    return ml.Target(kind, np.array([[x0, 10.0, z0]]), np.array([[x1, 16.0, z1]]))


def route(slabs, targets, walls=()):
    surface = ml.scan(world(slabs, walls), (10.0, 10.5, 12.0), BOX, lambda _text: None)
    ml.place_targets(surface, targets)
    path, labels = ml.plan(surface, targets, 0, lambda _text: None)
    positions, counts = ml.to_positions(surface, path, labels)
    length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    return surface, path, labels, positions, counts, length


def test_an_l_shaped_road_is_followed_through_its_checkpoint_to_the_finish() -> None:
    slabs = [(0, 200, 0, 24, 10.0, 1), (176, 200, 0, 200, 10.0, 1)]
    targets = [box(100, 104, 0, 24, "checkpoint"), box(176, 200, 188, 192, "finish")]
    _surface, path, labels, positions, counts, length = route(slabs, targets)
    assert 300 < length < 380
    assert list(counts) == sorted(counts) and counts[0] == 0 and counts[-1] == 1
    assert len(path) == len(labels)
    # Every point of the line is over the road, and at a car's height above it.
    for x, y, z in positions[::20]:
        assert (0 <= x <= 200 and 0 <= z <= 24) or (176 <= x <= 200 and 0 <= z <= 200)
        assert 10.3 < y < 10.7
    # Away from the corner the line keeps off the road's edges.
    straight = positions[(positions[:, 0] > 40) & (positions[:, 0] < 140)]
    assert np.all((straight[:, 2] > 5) & (straight[:, 2] < 19))


def test_a_gap_is_jumped_only_where_the_road_stops() -> None:
    slabs = [(0, 60, 0, 24, 10.0, 1), (78, 160, 0, 24, 8.0, 1)]
    targets = [box(140, 144, 0, 24, "finish")]
    surface, path, _labels, _positions, _counts, length = route(slabs, targets)
    jumps = [(a, b) for a, b in itertools.pairwise(path) if surface.edges[a].get(b) == ml.JUMP_COST]
    assert len(jumps) == 1
    a, b = jumps[0]
    assert surface.xyz[a][0] < 60 and surface.xyz[b][0] >= 78
    assert 110 < length < 150


def test_the_road_is_kept_to_when_grass_would_be_shorter() -> None:
    road = [(0, 24, 0, 124, 10.0, 1), (0, 124, 100, 124, 10.0, 1), (100, 124, 0, 124, 10.0, 1)]
    grass = [(24, 100, 0, 100, 10.0, 2)]
    targets = [box(100, 124, 4, 8, "finish")]
    surface, path, *_rest, length = route(road + grass, targets)
    assert all(surface.material[node] == 1 for node in path)
    assert length > 250


def test_a_wall_across_the_road_is_not_driven_through() -> None:
    # Two lanes side by side, with a wall between them except at the far end.
    slabs = [(0, 120, 0, 48, 10.0, 1)]
    walls = [(60.0, 0.0, 30.0)]  # blocks going along x near z < 30
    targets = [box(100, 104, 0, 12, "finish")]
    surface, path, *_rest = route(slabs, targets, walls)
    crossing = [
        surface.xyz[b][2]
        for a, b in itertools.pairwise(path)
        if surface.xyz[a][0] < 60 <= surface.xyz[b][0]
    ]
    assert crossing and all(z > 30 for z in crossing)


def test_checkpoints_are_taken_in_the_order_that_is_shortest() -> None:
    slabs = [(0, 300, 0, 24, 10.0, 1)]
    far, near = box(200, 204, 0, 24, "checkpoint"), box(80, 84, 0, 24, "checkpoint")
    targets = [far, near, box(280, 284, 0, 24, "finish")]
    _surface, _path, _labels, positions, counts, length = route(slabs, targets)
    assert length < 300  # straight through, not out to the far one and back
    first = positions[np.argmax(counts >= 1)]
    assert 70 < first[0] < 95


def test_the_space_between_two_triggers_of_one_checkpoint_is_not_the_checkpoint() -> None:
    # One linked checkpoint with a trigger on each of two side roads; the main road runs
    # between them and must not count as having taken it.
    slabs = [(0, 300, 40, 64, 10.0, 1), (100, 124, 0, 104, 10.0, 1)]
    both = ml.Target(
        "checkpoint",
        np.array([[100.0, 10.0, 4.0], [100.0, 10.0, 96.0]]),
        np.array([[124.0, 16.0, 8.0], [124.0, 16.0, 100.0]]),
    )
    targets = [
        both,
        ml.Target("finish", np.array([[280.0, 10.0, 40.0]]), np.array([[284.0, 16.0, 64.0]])),
    ]
    surface = ml.scan(world(slabs), (10.0, 10.5, 52.0), BOX, lambda _text: None)
    ml.place_targets(surface, targets)
    zs = [surface.xyz[node][2] for node in both.nodes]
    assert zs and all(z < 14 or z > 90 for z in zs)  # nothing on the main road at z 40..64
    path, _labels = ml.plan(surface, targets, 0, lambda _text: None)
    assert (
        min(surface.xyz[node][2] for node in path) < 14
        or max(surface.xyz[node][2] for node in path) > 90
    )  # the route really goes out to one of the triggers


def test_a_deep_drop_right_at_the_edge_is_found() -> None:
    # The road ends at a cliff: the ground goes on 28 m lower, straight below the edge.
    slabs = [(0, 60, 0, 24, 40.0, 1), (60, 200, 0, 24, 12.0, 1)]
    targets = [ml.Target("finish", np.array([[180.0, 12.0, 0.0]]), np.array([[184.0, 18.0, 24.0]]))]
    surface = ml.scan(world(slabs), (10.0, 40.5, 12.0), BOX, lambda _text: None)
    ml.place_targets(surface, targets)
    path, _labels = ml.plan(surface, targets, 0, lambda _text: None)
    heights = [surface.xyz[node][1] for node in path]
    assert heights[0] == 40.0 and heights[-1] == 12.0


def test_a_trigger_in_the_air_is_placed_on_the_ground_beneath_it() -> None:
    # The road drops 28 m; the checkpoint hangs in the fall, 15 m above the lower road.
    slabs = [(0, 60, 0, 24, 40.0, 1), (60, 200, 0, 24, 12.0, 1)]
    hanging = ml.Target("checkpoint", np.array([[80.0, 27.0, 0.0]]), np.array([[84.0, 35.0, 24.0]]))
    on_road = ml.Target("finish", np.array([[180.0, 12.0, 0.0]]), np.array([[184.0, 18.0, 24.0]]))
    surface = ml.scan(world(slabs), (10.0, 40.5, 12.0), BOX, lambda _text: None)
    ml.place_targets(surface, [hanging, on_road])
    assert hanging.airborne and not on_road.airborne
    assert hanging.nodes and all(surface.xyz[node][1] == 12.0 for node in hanging.nodes)
    path, labels = ml.plan(surface, [hanging, on_road], 0, lambda _text: None)
    assert labels[-1] == 1 and surface.xyz[path[-1]][0] > 170
