"""Atomic, provenance-rich construction of the exact TMRL-TRAIN centerline."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from tmrl_speedrun.map_geometry import (
    TMRL_TRAIN_SHA256,
    centerline_rows,
    derive_centerline,
    load_construction,
    sha256_file,
    verify_tmrl_train_construction,
)


def _atomic_payloads(payloads: dict[Path, bytes]) -> None:
    resolved = [path.resolve() for path in payloads]
    if len(set(resolved)) != len(resolved):
        raise ValueError("artifact output paths must be distinct")

    staged: dict[Path, Path] = {}
    try:
        for destination, payload in payloads.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.tmp")
            temporary.write_bytes(payload)
            staged[destination] = temporary
        for destination, temporary in staged.items():
            os.replace(temporary, destination)
    finally:
        for temporary in staged.values():
            if temporary.exists():
                temporary.unlink()


def build_tmrl_train_artifacts(
    construction_path: str | Path,
    map_path: str | Path,
    centerline_output: str | Path,
    diagnostic_output: str | Path,
    *,
    spacing_m: float = 4.0,
) -> dict[str, Any]:
    """Validate exact inputs, derive topology, and atomically write CSV plus JSON."""

    construction_source = Path(construction_path)
    map_source = Path(map_path)
    csv_destination = Path(centerline_output)
    diagnostic_destination = Path(diagnostic_output)
    input_paths = {construction_source.resolve(), map_source.resolve()}
    if csv_destination.resolve() in input_paths or diagnostic_destination.resolve() in input_paths:
        raise ValueError("artifact output must not overwrite a construction or Map.Gbx input")

    construction = load_construction(construction_source)
    verify_tmrl_train_construction(construction, map_source)
    centerline = derive_centerline(construction, spacing_m=spacing_m)
    construction_sha256 = sha256_file(construction_source)

    csv_lines = [
        "# format=tmrl-centerline-v1",
        "# source_kind=openplanet_root_map_construction",
        "# contains_driven_trajectory=false",
        f"# map_uid={construction.map_uid}",
        f"# map_uid_fingerprint={construction.map_uid_fingerprint}",
        f"# map_sha256={TMRL_TRAIN_SHA256}",
        f"# construction_export_sha256={construction_sha256}",
        f"# sample_spacing_m={spacing_m:.6f}",
        *centerline_rows(centerline),
    ]
    csv_payload = ("\n".join(csv_lines) + "\n").encode("utf-8")
    csv_sha256 = hashlib.sha256(csv_payload).hexdigest()

    diagnostic: dict[str, Any] = {
        "format_version": 1,
        "ok": True,
        "source": {
            "kind": "openplanet_root_map_construction",
            "contains_driven_trajectory": False,
            "construction_export_sha256": construction_sha256,
            "map_sha256": sha256_file(map_source),
            "gbx_manifest_parser": "GBX.NET 2.4.3 + GBX.NET.LZO 2.1.5 MiniLZO",
        },
        "map": {
            "uid": construction.map_uid,
            "uid_fingerprint": construction.map_uid_fingerprint,
            "name": construction.map_name,
            "block_count": len(construction.blocks),
            "road_block_count": sum(block.is_road for block in construction.blocks),
            "anchored_object_count": construction.anchored_object_count,
            "checkpoint_block_count": sum(
                block.waypoint_type == "checkpoint" for block in construction.blocks
            ),
        },
        "centerline": {
            "point_count": len(centerline.points),
            "segment_count": centerline.segment_count,
            "length_m": centerline.total_length_m,
            "checkpoint_labels": centerline.checkpoint_count,
            "sample_spacing_m": spacing_m,
            "csv_sha256": csv_sha256,
        },
    }
    diagnostic_payload = (
        json.dumps(diagnostic, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_payloads(
        {
            csv_destination: csv_payload,
            diagnostic_destination: diagnostic_payload,
        }
    )
    return diagnostic
