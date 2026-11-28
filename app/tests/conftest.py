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


@pytest.fixture
def big_pc(monkeypatch: pytest.MonkeyPatch) -> None:
    """A PC with plenty of memory and no WSL, whatever PC the tests run on: a league's replay
    is sized to the memory where its learner runs (replay_budget.py), and a test that expects
    today's 3,000,000 rows must not depend on the test PC's own memory."""

    from tmrl_speedrun import replay_budget

    monkeypatch.setattr(replay_budget, "total_memory_bytes", lambda: 64 * replay_budget.GB)
    monkeypatch.setattr(replay_budget, "running_in_wsl", lambda: False)
