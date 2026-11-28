"""Fail-closed TMRL-TRAIN construction validation and topology-derived centerlines.

The input is emitted by the read-only ``TMRLMapGeometryExtractor`` Openplanet plugin.
It contains map construction blocks and block-unit clips, never player, ghost, replay, or
driven trajectory data.  A center path is accepted only when those clips form one
unbranched start-to-finish chain containing every road block.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from tmrl_speedrun.progress import Centerline

GridCoord = tuple[int, int, int]
Point3 = tuple[float, float, float]
ConnectorKey = tuple[float, float, float]

TMRL_TRAIN_UID: Final = "OYmx2_int5k37dPa39ObFPziIL9"
TMRL_TRAIN_UID_FINGERPRINT: Final = 8_943_129
TMRL_TRAIN_SHA256: Final = (
    "e3499c05ee36fb368005a813d48e77c47fb7ce8efdcb4ccb7dda4c858af75175"
)
TMRL_TRAIN_BLOCK_COUNTS: Final[Mapping[str, int]] = {
    "RoadTechCurve1": 21,
    "RoadTechCurve2": 12,
    "RoadTechCurve3": 8,
    "RoadTechFinish": 1,
    "RoadTechStart": 1,
    "RoadTechStraight": 17,
}
# Serialization-order manifest obtained by parsing the exact SHA-bound Map.Gbx with
# GBX.NET 2.4.3. It is construction metadata, not a replay or driven line.
TMRL_TRAIN_BLOCK_MANIFEST: Final[
    tuple[tuple[str, GridCoord, int], ...]
] = (
    ("RoadTechStart", (15, 9, 19), 0),
    ("RoadTechStraight", (15, 9, 20), 0),
    ("RoadTechStraight", (15, 9, 21), 0),
    ("RoadTechCurve1", (15, 9, 22), 2),
    ("RoadTechCurve1", (16, 9, 22), 1),
    ("RoadTechCurve2", (18, 9, 19), 1),
    ("RoadTechCurve3", (22, 9, 16), 0),
    ("RoadTechCurve3", (22, 9, 19), 1),
    ("RoadTechCurve2", (20, 9, 21), 3),
    ("RoadTechCurve2", (19, 9, 23), 1),
    ("RoadTechCurve1", (18, 9, 24), 2),
    ("RoadTechStraight", (18, 9, 23), 2),
    ("RoadTechCurve2", (16, 9, 20), 3),
    ("RoadTechCurve1", (18, 9, 22), 0),
    ("RoadTechCurve1", (17, 9, 22), 3),
    ("RoadTechCurve3", (15, 9, 23), 1),
    ("RoadTechStraight", (14, 9, 25), 3),
    ("RoadTechStraight", (13, 9, 25), 3),
    ("RoadTechStraight", (12, 9, 25), 3),
    ("RoadTechStraight", (11, 9, 25), 3),
    ("RoadTechStraight", (10, 9, 25), 3),
    ("RoadTechCurve2", (8, 9, 24), 2),
    ("RoadTechCurve1", (11, 9, 21), 1),
    ("RoadTechCurve2", (11, 9, 19), 3),
    ("RoadTechCurve2", (13, 9, 18), 1),
    ("RoadTechCurve2", (14, 9, 16), 3),
    ("RoadTechCurve1", (17, 9, 18), 2),
    ("RoadTechCurve1", (18, 9, 18), 1),
    ("RoadTechStraight", (18, 9, 17), 0),
    ("RoadTechCurve2", (16, 9, 16), 0),
    ("RoadTechCurve3", (19, 9, 16), 3),
    ("RoadTechStraight", (18, 9, 16), 0),
    ("RoadTechCurve3", (16, 9, 13), 0),
    ("RoadTechCurve3", (13, 9, 13), 3),
    ("RoadTechCurve2", (12, 9, 16), 1),
    ("RoadTechStraight", (11, 9, 17), 1),
    ("RoadTechCurve2", (9, 9, 17), 3),
    ("RoadTechCurve3", (8, 9, 21), 3),
    ("RoadTechCurve1", (9, 9, 19), 1),
    ("RoadTechCurve1", (8, 9, 19), 2),
    ("RoadTechStraight", (8, 9, 18), 2),
    ("RoadTechStraight", (8, 9, 17), 2),
    ("RoadTechStraight", (8, 9, 16), 2),
    ("RoadTechStraight", (8, 9, 15), 2),
    ("RoadTechStraight", (8, 9, 14), 2),
    ("RoadTechCurve3", (8, 9, 11), 3),
    ("RoadTechCurve2", (11, 9, 11), 0),
    ("RoadTechCurve1", (12, 9, 13), 1),
    ("RoadTechStraight", (11, 9, 13), 1),
    ("RoadTechCurve1", (10, 9, 13), 3),
    ("RoadTechCurve1", (10, 9, 14), 1),
    ("RoadTechCurve1", (9, 9, 14), 3),
    ("RoadTechCurve1", (9, 9, 15), 2),
    ("RoadTechCurve1", (10, 9, 15), 0),
    ("RoadTechCurve1", (10, 9, 16), 2),
    ("RoadTechCurve1", (11, 9, 16), 1),
    ("RoadTechCurve1", (11, 9, 15), 3),
    ("RoadTechCurve1", (12, 9, 15), 1),
    ("RoadTechCurve1", (12, 9, 14), 0),
    ("RoadTechFinish", (11, 9, 14), 1),
)

_HORIZONTAL_SIDES: Final = ("north", "east", "south", "west")
_SIDE_INDEX: Final = {side: index for index, side in enumerate(_HORIZONTAL_SIDES)}
_OPPOSITE: Final = {"north": "south", "east": "west", "south": "north", "west": "east"}
_SIDE_STEP: Final = {
    "north": (0, 0, 1),
    "east": (1, 0, 0),
    "south": (0, 0, -1),
    "west": (-1, 0, 0),
}


class ConstructionError(ValueError):
    """Raised when construction cannot prove a safe ordered progress path."""


@dataclass(frozen=True, slots=True)
class InstanceUnit:
    absolute_offset: GridCoord
    clips_by_side: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class ConstructionBlock:
    serialization_index: int
    name: str
    coord: GridCoord
    direction_index: int
    is_ground: bool
    is_road: bool
    is_ghost: bool
    waypoint_type: str
    waypoint_tag: str
    waypoint_order: int
    variant_size: GridCoord
    instance_units: tuple[InstanceUnit, ...]


@dataclass(frozen=True, slots=True)
class Landmark:
    position: Point3
    tag: str
    order: int
    is_finish: bool
    is_multilap: bool
    has_waypoint: bool
    has_player_spawn: bool


@dataclass(frozen=True, slots=True)
class MapConstruction:
    map_uid: str
    map_uid_fingerprint: int
    expected_map_sha256: str
    map_name: str
    collection_name: str
    deco_base_height_offset: int
    block_grid_width_m: float
    block_grid_height_m: float
    blocks: tuple[ConstructionBlock, ...]
    landmarks: tuple[Landmark, ...]
    anchored_object_count: int


@dataclass(frozen=True, slots=True)
class _Connector:
    block_index: int
    side: str
    key: ConnectorKey
    clip_names: tuple[str, ...]


def _mapping(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ConstructionError(f"{where} must be a JSON object")
    return value


def _sequence(value: object, where: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise ConstructionError(f"{where} must be a JSON array")
    return value


def _string(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise ConstructionError(f"{where} must be a string")
    return value


def _int(value: object, where: str) -> int:
    if type(value) is not int:
        raise ConstructionError(f"{where} must be an integer")
    return value


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConstructionError(f"{where} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ConstructionError(f"{where} must be finite")
    return result


def _bool(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConstructionError(f"{where} must be boolean")
    return value


def _grid_coord(value: object, where: str) -> GridCoord:
    raw = _sequence(value, where)
    if len(raw) != 3:
        raise ConstructionError(f"{where} must contain three integers")
    return (_int(raw[0], where), _int(raw[1], where), _int(raw[2], where))


def _point3(value: object, where: str) -> Point3:
    raw = _sequence(value, where)
    if len(raw) != 3:
        raise ConstructionError(f"{where} must contain three numbers")
    return (_number(raw[0], where), _number(raw[1], where), _number(raw[2], where))


def _parse_unit(value: object, where: str) -> InstanceUnit:
    raw = _mapping(value, where)
    sides_raw = _mapping(raw.get("clips_by_side"), f"{where}.clips_by_side")
    sides: dict[str, tuple[str, ...]] = {}
    for side in _HORIZONTAL_SIDES:
        clips_raw = _sequence(sides_raw.get(side), f"{where}.clips_by_side.{side}")
        clips = tuple(_string(clip, f"{where}.clips_by_side.{side}[]") for clip in clips_raw)
        sides[side] = tuple(clip for clip in clips if clip)
    return InstanceUnit(
        absolute_offset=_grid_coord(raw.get("absolute_offset"), f"{where}.absolute_offset"),
        clips_by_side=sides,
    )


def _parse_block(value: object, where: str) -> ConstructionBlock:
    raw = _mapping(value, where)
    return ConstructionBlock(
        serialization_index=_int(raw.get("serialization_index"), f"{where}.serialization_index"),
        name=_string(raw.get("name"), f"{where}.name"),
        coord=_grid_coord(raw.get("coord"), f"{where}.coord"),
        direction_index=_int(raw.get("direction_index"), f"{where}.direction_index"),
        is_ground=_bool(raw.get("is_ground"), f"{where}.is_ground"),
        is_road=_bool(raw.get("is_road"), f"{where}.is_road"),
        is_ghost=_bool(raw.get("is_ghost"), f"{where}.is_ghost"),
        waypoint_type=_string(raw.get("waypoint_type"), f"{where}.waypoint_type"),
        waypoint_tag=_string(raw.get("waypoint_tag"), f"{where}.waypoint_tag"),
        waypoint_order=_int(raw.get("waypoint_order"), f"{where}.waypoint_order"),
        variant_size=_grid_coord(raw.get("variant_size"), f"{where}.variant_size"),
        instance_units=tuple(
            _parse_unit(unit, f"{where}.instance_units[{index}]")
            for index, unit in enumerate(
                _sequence(raw.get("instance_units"), f"{where}.instance_units")
            )
        ),
    )


def _parse_landmark(value: object, where: str) -> Landmark:
    raw = _mapping(value, where)
    return Landmark(
        position=_point3(raw.get("position"), f"{where}.position"),
        tag=_string(raw.get("tag"), f"{where}.tag"),
        order=_int(raw.get("order"), f"{where}.order"),
        is_finish=_bool(raw.get("is_finish"), f"{where}.is_finish"),
        is_multilap=_bool(raw.get("is_multilap"), f"{where}.is_multilap"),
        has_waypoint=_bool(raw.get("has_waypoint"), f"{where}.has_waypoint"),
        has_player_spawn=_bool(
            raw.get("has_player_spawn"), f"{where}.has_player_spawn"
        ),
    )


def load_construction(path: str | Path) -> MapConstruction:
    """Load an extractor JSON document with strict shape and provenance checks."""

    source = Path(path)
    try:
        document: object = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConstructionError(f"could not read construction export {source}: {exc}") from exc
    raw = _mapping(document, "root")
    if _int(raw.get("format_version"), "format_version") != 1:
        raise ConstructionError("unsupported construction format_version")
    if _string(raw.get("source_kind"), "source_kind") != "openplanet_root_map_construction":
        raise ConstructionError("construction source_kind is not Openplanet RootMap geometry")
    if _bool(raw.get("contains_driven_trajectory"), "contains_driven_trajectory"):
        raise ConstructionError("driven trajectory data is forbidden for progress geometry")

    blocks_raw = _sequence(raw.get("blocks"), "blocks")
    landmarks_raw = _sequence(raw.get("landmarks"), "landmarks")
    items_raw = _sequence(raw.get("anchored_objects"), "anchored_objects")
    construction = MapConstruction(
        map_uid=_string(raw.get("map_uid"), "map_uid"),
        map_uid_fingerprint=_int(raw.get("map_uid_fingerprint"), "map_uid_fingerprint"),
        expected_map_sha256=_string(
            raw.get("expected_map_sha256"), "expected_map_sha256"
        ).lower(),
        map_name=_string(raw.get("map_name"), "map_name"),
        collection_name=_string(raw.get("collection_name"), "collection_name"),
        deco_base_height_offset=_int(
            raw.get("deco_base_height_offset"), "deco_base_height_offset"
        ),
        block_grid_width_m=_number(raw.get("block_grid_width_m"), "block_grid_width_m"),
        block_grid_height_m=_number(raw.get("block_grid_height_m"), "block_grid_height_m"),
        blocks=tuple(
            _parse_block(block, f"blocks[{index}]")
            for index, block in enumerate(blocks_raw)
        ),
        landmarks=tuple(
            _parse_landmark(landmark, f"landmarks[{index}]")
            for index, landmark in enumerate(landmarks_raw)
        ),
        anchored_object_count=len(items_raw),
    )
    _validate_common(construction)
    return construction


def _validate_common(construction: MapConstruction) -> None:
    if not construction.blocks:
        raise ConstructionError("construction contains no blocks")
    indices = [block.serialization_index for block in construction.blocks]
    if len(set(indices)) != len(indices):
        raise ConstructionError("construction contains duplicate block serialization indices")
    if any(block.direction_index not in range(4) for block in construction.blocks):
        raise ConstructionError("block direction_index must be in [0, 3]")
    if construction.block_grid_width_m <= 0 or construction.block_grid_height_m <= 0:
        raise ConstructionError("block grid dimensions must be positive")
    for block in construction.blocks:
        if block.is_road and not block.instance_units:
            raise ConstructionError(f"road block {block.serialization_index} has no instance units")


def verify_tmrl_train_construction(
    construction: MapConstruction, map_path: str | Path | None = None
) -> None:
    """Bind construction to the exact installed TMRL-TRAIN and its known block inventory."""

    if construction.map_uid != TMRL_TRAIN_UID:
        raise ConstructionError(f"unexpected map UID: {construction.map_uid}")
    if construction.map_uid_fingerprint != TMRL_TRAIN_UID_FINGERPRINT:
        raise ConstructionError(
            f"unexpected map UID fingerprint: {construction.map_uid_fingerprint}"
        )
    if construction.expected_map_sha256 != TMRL_TRAIN_SHA256:
        raise ConstructionError("extractor was not bound to the verified TMRL-TRAIN SHA-256")
    if construction.map_name.casefold() != "tmrl-train":
        raise ConstructionError(f"unexpected map name: {construction.map_name}")
    if construction.anchored_object_count:
        raise ConstructionError("TMRL-TRAIN unexpectedly contains anchored objects")

    counts = Counter(block.name for block in construction.blocks)
    if counts != Counter(TMRL_TRAIN_BLOCK_COUNTS):
        raise ConstructionError(
            f"TMRL-TRAIN block inventory changed: {dict(sorted(counts.items()))}"
        )
    if [block.serialization_index for block in construction.blocks] != list(range(60)):
        raise ConstructionError("TMRL-TRAIN serialization indices must be exactly 0..59")
    actual_manifest = tuple(
        (block.name, block.coord, block.direction_index)
        for block in construction.blocks
    )
    if actual_manifest != TMRL_TRAIN_BLOCK_MANIFEST:
        mismatch = next(
            (
                index
                for index, (actual, expected) in enumerate(
                    zip(
                        actual_manifest,
                        TMRL_TRAIN_BLOCK_MANIFEST,
                        strict=True,
                    )
                )
                if actual != expected
            ),
            None,
        )
        raise ConstructionError(
            "TMRL-TRAIN construction manifest changed"
            + (f" at serialization index {mismatch}" if mismatch is not None else "")
        )
    if any(
        not block.is_ground or not block.is_road or block.is_ghost
        for block in construction.blocks
    ):
        raise ConstructionError("TMRL-TRAIN must contain only non-ghost ground road blocks")

    waypoint_counts = Counter(block.waypoint_type for block in construction.blocks)
    if waypoint_counts != Counter({"none": 58, "start": 1, "finish": 1}):
        raise ConstructionError(
            f"TMRL-TRAIN waypoint inventory changed: {dict(sorted(waypoint_counts.items()))}"
        )
    if construction.blocks[0].waypoint_type != "start":
        raise ConstructionError("TMRL-TRAIN serialization index 0 is not the start block")
    if construction.blocks[-1].waypoint_type != "finish":
        raise ConstructionError("TMRL-TRAIN serialization index 59 is not the finish block")

    start_landmarks = [
        landmark for landmark in construction.landmarks if landmark.has_player_spawn
    ]
    finish_landmarks = [landmark for landmark in construction.landmarks if landmark.is_finish]
    if len(start_landmarks) != 1 or len(finish_landmarks) != 1:
        raise ConstructionError(
            "TMRL-TRAIN requires exactly one runtime Spawn landmark and one Finish landmark"
        )

    if map_path is not None:
        actual = sha256_file(map_path)
        if actual != TMRL_TRAIN_SHA256:
            raise ConstructionError(
                f"installed map SHA-256 mismatch: expected {TMRL_TRAIN_SHA256}, got {actual}"
            )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    source = Path(path)
    try:
        with source.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise ConstructionError(f"could not hash map file {source}: {exc}") from exc
    return digest.hexdigest()


def _world_side(local_side: str, direction: int, rotation_sign: int) -> str:
    local_index = _SIDE_INDEX[local_side]
    return _HORIZONTAL_SIDES[(local_index + rotation_sign * direction) % 4]


def _connector_key(cell: GridCoord, world_side: str) -> ConnectorKey:
    step = _SIDE_STEP[world_side]
    # Doubled grid coordinates describe the center of a cell face exactly with integers.
    return (
        2 * cell[0] + 1 + step[0],
        2 * cell[1] + step[1],
        2 * cell[2] + 1 + step[2],
    )


def _connectors(
    blocks: Sequence[ConstructionBlock], rotation_sign: int
) -> dict[int, tuple[_Connector, ...]]:
    result: dict[int, tuple[_Connector, ...]] = {}
    for block in blocks:
        deduplicated: dict[tuple[ConnectorKey, str], _Connector] = {}
        for unit in block.instance_units:
            for local_side in _HORIZONTAL_SIDES:
                clip_names = unit.clips_by_side[local_side]
                if not clip_names:
                    continue
                world_side = _world_side(local_side, block.direction_index, rotation_sign)
                connector = _Connector(
                    block_index=block.serialization_index,
                    side=world_side,
                    key=_connector_key(unit.absolute_offset, world_side),
                    clip_names=clip_names,
                )
                deduplicated[(connector.key, connector.side)] = connector
        result[block.serialization_index] = tuple(deduplicated.values())
    return result


def _topology(
    blocks: Sequence[ConstructionBlock], rotation_sign: int
) -> tuple[
    dict[int, dict[int, _Connector]],
    dict[int, tuple[_Connector, ...]],
]:
    connectors = _connectors(blocks, rotation_sign)
    by_key: dict[ConnectorKey, list[_Connector]] = defaultdict(list)
    for block_connectors in connectors.values():
        for connector in block_connectors:
            by_key[connector.key].append(connector)

    adjacency: dict[int, dict[int, _Connector]] = defaultdict(dict)
    external: dict[int, list[_Connector]] = defaultdict(list)
    for key, matches in by_key.items():
        if len(matches) == 1:
            external[matches[0].block_index].append(matches[0])
            continue
        if len(matches) != 2:
            raise ConstructionError(f"connector {key} has {len(matches)} incident road blocks")
        first, second = matches
        if first.block_index == second.block_index:
            if _OPPOSITE[first.side] != second.side:
                raise ConstructionError(f"invalid internal connector pairing at {key}")
            continue
        if _OPPOSITE[first.side] != second.side:
            raise ConstructionError(f"invalid connector pairing at {key}")
        adjacency[first.block_index][second.block_index] = first
        adjacency[second.block_index][first.block_index] = second

    return dict(adjacency), {key: tuple(value) for key, value in external.items()}


def _roadtech_port_sides(block: ConstructionBlock) -> tuple[str, str]:
    if block.name in ("RoadTechStart", "RoadTechStraight", "RoadTechFinish"):
        return (
            ("north", "south")
            if block.direction_index in (0, 2)
            else ("east", "west")
        )
    if block.name.startswith("RoadTechCurve"):
        # TM2020 rotates RoadTech curve models counter-clockwise from the local
        # north/west corner represented by direction zero.
        return (
            _HORIZONTAL_SIDES[(-block.direction_index) % 4],
            _HORIZONTAL_SIDES[(-block.direction_index - 1) % 4],
        )
    raise ConstructionError(f"unsupported RoadTech model: {block.name}")


def _map_cell(block: ConstructionBlock, unit: InstanceUnit) -> GridCoord:
    return (
        block.coord[0] + unit.absolute_offset[0],
        block.coord[1] + unit.absolute_offset[1],
        block.coord[2] + unit.absolute_offset[2],
    )


def _edge_key(first_index: int, second_index: int) -> tuple[int, int]:
    return (
        (first_index, second_index)
        if first_index < second_index
        else (second_index, first_index)
    )


def _roadtech_model_topology(
    blocks: Sequence[ConstructionBlock],
) -> dict[int, dict[int, _Connector]]:
    """Build a fail-closed graph from RoadTech model ports and live occupied cells.

    Current TM2020 can expose invalid native ``BlockUnitModel`` pointers, so the read-only
    extractor deliberately does not dereference model clip buffers. The six exact models
    accepted by the SHA-bound manifest have deterministic port sides from their model type
    and direction. Stable ``BlockUnits[*].AbsoluteOffset`` cells then locate those port
    faces in the map without guessing from nearby scenery or driven data.

    Wider curves can physically touch across two adjacent candidate faces. The unique face
    assignment for which every model has straight or quarter-circle geometry is selected.
    A port matching zero or several different blocks fails closed (except the one external
    side of start and finish), as does an absent or ambiguous global face assignment.
    """

    owners: dict[GridCoord, int] = {}
    for block in blocks:
        for unit in block.instance_units:
            occupied_cell = _map_cell(block, unit)
            owner = owners.get(occupied_cell)
            if owner is not None and owner != block.serialization_index:
                raise ConstructionError(
                    f"occupied road cell {occupied_cell} belongs to blocks "
                    f"{owner} and {block.serialization_index}"
                )
            owners[occupied_cell] = block.serialization_index

    candidates_by_key: dict[ConnectorKey, list[_Connector]] = defaultdict(list)
    for block in blocks:
        cells = {_map_cell(block, unit) for unit in block.instance_units}
        port_sides = _roadtech_port_sides(block)
        for unit in block.instance_units:
            cell = _map_cell(block, unit)
            for side in port_sides:
                step = _SIDE_STEP[side]
                neighbor_cell = (
                    cell[0] + step[0],
                    cell[1] + step[1],
                    cell[2] + step[2],
                )
                if neighbor_cell in cells:
                    continue
                connector = _Connector(
                    block_index=block.serialization_index,
                    side=side,
                    key=_connector_key(cell, side),
                    clip_names=("roadtech_model_port",),
                )
                candidates_by_key[connector.key].append(connector)

    matched: dict[tuple[int, str], list[tuple[int, ConnectorKey]]] = defaultdict(list)
    for key, candidates in candidates_by_key.items():
        if len(candidates) == 1:
            continue
        if len(candidates) != 2:
            raise ConstructionError(f"RoadTech port face {key} has {len(candidates)} owners")
        first_candidate, second_candidate = candidates
        if (
            first_candidate.block_index == second_candidate.block_index
            or _OPPOSITE[first_candidate.side] != second_candidate.side
        ):
            raise ConstructionError(f"invalid RoadTech port pairing at {key}")
        matched[(first_candidate.block_index, first_candidate.side)].append(
            (second_candidate.block_index, key)
        )
        matched[(second_candidate.block_index, second_candidate.side)].append(
            (first_candidate.block_index, key)
        )

    edge_keys: dict[tuple[int, int], set[ConnectorKey]] = defaultdict(set)
    edge_sides: dict[tuple[int, int], dict[int, str]] = defaultdict(dict)
    provisional: dict[int, dict[int, _Connector]] = defaultdict(dict)
    for block in blocks:
        matched_side_count = 0
        for side in _roadtech_port_sides(block):
            matches = matched.get((block.serialization_index, side), [])
            if not matches:
                continue
            neighbors = {neighbor for neighbor, _key in matches}
            if len(neighbors) != 1:
                raise ConstructionError(
                    f"RoadTech block {block.serialization_index} port {side} matches "
                    f"multiple neighbors: {sorted(neighbors)}"
                )
            neighbor = next(iter(neighbors))
            edge = _edge_key(block.serialization_index, neighbor)
            keys = {key for _neighbor, key in matches}
            edge_keys[edge].update(keys)
            edge_sides[edge][block.serialization_index] = side
            provisional[block.serialization_index][neighbor] = _Connector(
                block_index=block.serialization_index,
                side=side,
                key=next(iter(keys)),
                clip_names=("roadtech_model_port_candidate",),
            )
            matched_side_count += 1
        expected = 1 if block.waypoint_type in ("start", "finish") else 2
        if matched_side_count != expected:
            raise ConstructionError(
                f"RoadTech block {block.serialization_index} has {matched_side_count} "
                f"matched model ports, expected {expected}"
            )

    ordered = _order_from_adjacency(blocks, provisional)
    route_edges: list[tuple[int, int]] = [
        _edge_key(first_block.serialization_index, second_block.serialization_index)
        for first_block, second_block in itertools.pairwise(ordered)
    ]
    if set(route_edges) != set(edge_keys):
        raise ConstructionError("RoadTech route and matched model-port edges disagree")

    options = [tuple(sorted(edge_keys[edge])) for edge in route_edges]
    valid_assignments: list[dict[tuple[int, int], ConnectorKey]] = []
    for selected in itertools.product(*options):
        assignment = dict(zip(route_edges, selected, strict=True))
        valid = True
        for route_index, block in enumerate(ordered):
            if route_index == 0 or route_index == len(ordered) - 1:
                continue
            previous = ordered[route_index - 1].serialization_index
            following = ordered[route_index + 1].serialization_index
            previous_edge = _edge_key(block.serialization_index, previous)
            following_edge = _edge_key(block.serialization_index, following)
            first_key = assignment[previous_edge]
            second_key = assignment[following_edge]
            delta_x = abs(first_key[0] - second_key[0])
            delta_z = abs(first_key[2] - second_key[2])
            if block.name.startswith("RoadTechCurve"):
                valid = (
                    first_key[1] == second_key[1]
                    and delta_x > 0
                    and math.isclose(delta_x, delta_z, abs_tol=1e-9)
                )
            elif block.direction_index in (0, 2):
                valid = math.isclose(delta_x, 0.0, abs_tol=1e-9) and delta_z > 0
            else:
                valid = math.isclose(delta_z, 0.0, abs_tol=1e-9) and delta_x > 0
            if not valid:
                break
        if valid:
            valid_assignments.append(assignment)

    if len(valid_assignments) != 1:
        raise ConstructionError(
            "RoadTech model-port face assignment is "
            + ("absent" if not valid_assignments else f"ambiguous ({len(valid_assignments)})")
        )
    assignment = valid_assignments[0]

    adjacency: dict[int, dict[int, _Connector]] = defaultdict(dict)
    for edge, key in assignment.items():
        first_index, second_index = edge
        for block_index, neighbor in (
            (first_index, second_index),
            (second_index, first_index),
        ):
            edge_side = edge_sides[edge].get(block_index)
            if edge_side is None:
                raise ConstructionError(f"RoadTech edge {edge} lacks a reciprocal model side")
            adjacency[block_index][neighbor] = _Connector(
                block_index=block_index,
                side=edge_side,
                key=key,
                clip_names=("roadtech_model_port_proven",),
            )
    return dict(adjacency)


def _order_from_adjacency(
    blocks: Sequence[ConstructionBlock],
    adjacency: Mapping[int, Mapping[int, _Connector]],
) -> list[ConstructionBlock]:
    by_index = {block.serialization_index: block for block in blocks}
    starts = [block for block in blocks if block.waypoint_type == "start"]
    finishes = [block for block in blocks if block.waypoint_type == "finish"]
    if len(starts) != 1 or len(finishes) != 1:
        raise ConstructionError("road topology requires one start and one finish block")
    start = starts[0]
    finish = finishes[0]

    for block in blocks:
        degree = len(adjacency.get(block.serialization_index, {}))
        expected = 1 if block in (start, finish) else 2
        if degree != expected:
            raise ConstructionError(
                "road block "
                f"{block.serialization_index} has graph degree {degree}, expected {expected}"
            )

    ordered = [start]
    previous: int | None = None
    current = start.serialization_index
    while current != finish.serialization_index:
        options = [neighbor for neighbor in adjacency[current] if neighbor != previous]
        if len(options) != 1:
            raise ConstructionError(f"road topology branches or terminates at block {current}")
        previous, current = current, options[0]
        if current not in by_index or any(
            block.serialization_index == current for block in ordered
        ):
            raise ConstructionError("road topology contains a cycle or unknown block")
        ordered.append(by_index[current])
    if len(ordered) != len(blocks):
        raise ConstructionError(
            f"start-finish route covers {len(ordered)} of {len(blocks)} road blocks"
        )
    return ordered


def _ordered_route(
    blocks: Sequence[ConstructionBlock], rotation_sign: int
) -> tuple[
    list[ConstructionBlock],
    dict[int, dict[int, _Connector]],
    dict[int, tuple[_Connector, ...]],
]:
    adjacency, external = _topology(blocks, rotation_sign)
    ordered = _order_from_adjacency(blocks, adjacency)
    start = ordered[0]
    finish = ordered[-1]
    for block in blocks:
        expected_external = 1 if block in (start, finish) else 0
        if len(external.get(block.serialization_index, ())) != expected_external:
            raise ConstructionError(
                f"road block {block.serialization_index} has an invalid external connector count"
            )
    return ordered, adjacency, external


def _connector_point(
    connector: _Connector, construction: MapConstruction
) -> Point3:
    return (
        connector.key[0] * construction.block_grid_width_m / 2.0,
        (connector.key[1] / 2.0 - construction.deco_base_height_offset)
        * construction.block_grid_height_m,
        connector.key[2] * construction.block_grid_width_m / 2.0,
    )


def _line_samples(start: Point3, end: Point3, spacing_m: float) -> list[Point3]:
    length = math.dist(start, end)
    count = max(1, math.ceil(length / spacing_m))
    return [
        (
            start[0] + (end[0] - start[0]) * step / count,
            start[1] + (end[1] - start[1]) * step / count,
            start[2] + (end[2] - start[2]) * step / count,
        )
        for step in range(1, count + 1)
    ]


def _curve_samples(
    start: Point3,
    end: Point3,
    start_side: str,
    end_side: str,
    spacing_m: float,
) -> list[Point3]:
    if start_side in ("north", "south") and end_side in ("east", "west"):
        center_x, center_z = end[0], start[2]
    elif start_side in ("east", "west") and end_side in ("north", "south"):
        center_x, center_z = start[0], end[2]
    else:
        raise ConstructionError("curve connectors are not perpendicular")

    radius_start = math.hypot(start[0] - center_x, start[2] - center_z)
    radius_end = math.hypot(end[0] - center_x, end[2] - center_z)
    if radius_start <= 0 or not math.isclose(radius_start, radius_end, abs_tol=1e-5):
        raise ConstructionError("curve connectors do not define a quarter circle")
    start_angle = math.atan2(start[2] - center_z, start[0] - center_x)
    end_angle = math.atan2(end[2] - center_z, end[0] - center_x)
    delta = (end_angle - start_angle + math.pi) % (2.0 * math.pi) - math.pi
    if not math.isclose(abs(delta), math.pi / 2.0, abs_tol=1e-5):
        raise ConstructionError("curve does not span exactly one quarter turn")
    count = max(2, math.ceil(radius_start * abs(delta) / spacing_m))
    return [
        (
            center_x + radius_start * math.cos(start_angle + delta * step / count),
            start[1] + (end[1] - start[1]) * step / count,
            center_z + radius_start * math.sin(start_angle + delta * step / count),
        )
        for step in range(1, count + 1)
    ]


def _build_for_rotation(
    construction: MapConstruction, spacing_m: float, rotation_sign: int
) -> Centerline:
    road_blocks = [block for block in construction.blocks if block.is_road]
    ordered, adjacency, external = _ordered_route(road_blocks, rotation_sign)
    start_landmark = next(
        landmark for landmark in construction.landmarks if landmark.has_player_spawn
    )
    finish_landmark = next(landmark for landmark in construction.landmarks if landmark.is_finish)

    points: list[Point3] = [start_landmark.position]
    checkpoint_labels: list[int] = [0]
    checkpoint = 0
    for route_index, block in enumerate(ordered):
        previous = ordered[route_index - 1].serialization_index if route_index else None
        following = (
            ordered[route_index + 1].serialization_index
            if route_index + 1 < len(ordered)
            else None
        )
        entry_connector = (
            adjacency[block.serialization_index][previous]
            if previous is not None
            else external[block.serialization_index][0]
        )
        exit_connector = (
            adjacency[block.serialization_index][following]
            if following is not None
            else external[block.serialization_index][0]
        )
        piece_start = (
            points[-1]
            if previous is None
            else _connector_point(entry_connector, construction)
        )
        piece_end = (
            finish_landmark.position
            if following is None
            else _connector_point(exit_connector, construction)
        )
        if math.dist(points[-1], piece_start) > 1e-4:
            raise ConstructionError(
                f"road pieces are discontinuous before block {block.serialization_index}"
            )
        if block.name.startswith("RoadTechCurve"):
            samples = _curve_samples(
                piece_start, piece_end, entry_connector.side, exit_connector.side, spacing_m
            )
        else:
            samples = _line_samples(piece_start, piece_end, spacing_m)
        points.extend(samples)
        checkpoint_labels.extend([checkpoint] * len(samples))
        if block.waypoint_type == "checkpoint":
            checkpoint += 1

    if len(points) < 2 or math.dist(points[-1], finish_landmark.position) > 1e-4:
        raise ConstructionError("derived route does not terminate at the finish landmark")
    return Centerline(np.asarray(points), np.asarray(checkpoint_labels, dtype=np.int64))


def _build_from_roadtech_models(
    construction: MapConstruction, spacing_m: float
) -> Centerline:
    road_blocks = [block for block in construction.blocks if block.is_road]
    adjacency = _roadtech_model_topology(road_blocks)
    ordered = _order_from_adjacency(road_blocks, adjacency)
    start_landmark = next(
        landmark for landmark in construction.landmarks if landmark.has_player_spawn
    )
    finish_landmark = next(
        landmark for landmark in construction.landmarks if landmark.is_finish
    )

    points: list[Point3] = [start_landmark.position]
    checkpoint_labels: list[int] = [0]
    checkpoint = 0
    for route_index, block in enumerate(ordered):
        previous = ordered[route_index - 1].serialization_index if route_index else None
        following = (
            ordered[route_index + 1].serialization_index
            if route_index + 1 < len(ordered)
            else None
        )
        entry_connector = (
            adjacency[block.serialization_index][previous]
            if previous is not None
            else None
        )
        exit_connector = (
            adjacency[block.serialization_index][following]
            if following is not None
            else None
        )
        piece_start = (
            start_landmark.position
            if entry_connector is None
            else _connector_point(entry_connector, construction)
        )
        piece_end = (
            finish_landmark.position
            if exit_connector is None
            else _connector_point(exit_connector, construction)
        )
        if math.dist(points[-1], piece_start) > 1e-4:
            raise ConstructionError(
                f"RoadTech model pieces are discontinuous before block "
                f"{block.serialization_index}"
            )
        if block.name.startswith("RoadTechCurve"):
            if entry_connector is None or exit_connector is None:
                raise ConstructionError("a curve cannot be the start or finish road block")
            try:
                samples = _curve_samples(
                    piece_start,
                    piece_end,
                    entry_connector.side,
                    exit_connector.side,
                    spacing_m,
                )
            except ConstructionError as exc:
                raise ConstructionError(
                    f"RoadTech curve block {block.serialization_index} ({block.name}) "
                    f"from {entry_connector.side} {piece_start} to "
                    f"{exit_connector.side} {piece_end}: {exc}"
                ) from exc
        else:
            samples = _line_samples(piece_start, piece_end, spacing_m)
        points.extend(samples)
        checkpoint_labels.extend([checkpoint] * len(samples))
        if block.waypoint_type == "checkpoint":
            checkpoint += 1

    if len(points) < 2 or math.dist(points[-1], finish_landmark.position) > 1e-4:
        raise ConstructionError("derived RoadTech route does not end at the finish")
    return Centerline(np.asarray(points), np.asarray(checkpoint_labels, dtype=np.int64))


def derive_centerline(construction: MapConstruction, spacing_m: float = 4.0) -> Centerline:
    """Derive the unique construction-topology path, rejecting ambiguity and branches.

    Openplanet exposes block-unit clip sides in block-model coordinates. Across game builds,
    the cardinal rotation convention can be represented with either sign. Both conventions
    are attempted, but the export is accepted only when they yield one unique valid path.
    """

    if not 0.5 <= spacing_m <= 16.0:
        raise ConstructionError("centerline sample spacing must be in [0.5, 16] metres")
    has_directional_clips = any(
        clip_names
        for block in construction.blocks
        for unit in block.instance_units
        for clip_names in unit.clips_by_side.values()
    )
    if not has_directional_clips:
        try:
            return _build_from_roadtech_models(construction, spacing_m)
        except StopIteration as exc:
            raise ConstructionError(
                "RoadTech construction lacks a unique start or finish landmark"
            ) from exc

    candidates: list[Centerline] = []
    errors: list[str] = []
    for rotation_sign in (-1, 1, 0):
        try:
            candidates.append(_build_for_rotation(construction, spacing_m, rotation_sign))
        except (ConstructionError, StopIteration) as exc:
            errors.append(f"rotation {rotation_sign}: {exc}")
    if not candidates:
        raise ConstructionError("no cardinal convention formed a valid route; " + "; ".join(errors))

    unique: list[Centerline] = []
    for candidate in candidates:
        if not any(
            candidate.points.shape == existing.points.shape
            and np.allclose(candidate.points, existing.points, atol=1e-6)
            for existing in unique
        ):
            unique.append(candidate)
    if len(unique) != 1:
        raise ConstructionError(
            f"cardinal rotation is ambiguous: {len(unique)} distinct valid routes"
        )
    return unique[0]


def centerline_rows(centerline: Centerline) -> list[str]:
    """Return deterministic CSV rows suitable for a checked-in map-derived centerline."""

    rows = ["# x,y,z,checkpoint"]
    rows.extend(
        f"{point[0]:.6f},{point[1]:.6f},{point[2]:.6f},{int(checkpoint)}"
        for point, checkpoint in zip(centerline.points, centerline.checkpoints, strict=True)
    )
    return rows
