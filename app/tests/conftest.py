from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tmrl_speedrun.config import ProjectConfig, load_config


@pytest.fixture
def project_config() -> ProjectConfig:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "default.toml")
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(root / "tracks" / "simple" / "centerline.csv"),
        ),
    )

# Adding a no-lap map scans its ground in the simulator for the checkpoints' order:
# never in a test.
import os  # noqa: E402

os.environ.setdefault("TMRL_NO_ORDER_SCAN", "1")
