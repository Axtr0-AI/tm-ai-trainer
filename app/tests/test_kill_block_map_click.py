"""Kill blocks put on the map by a click, with no game or car to read."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tmrl_speedrun import kill_blocks

ROOT = Path(__file__).resolve().parents[1]


def _panel() -> Any:
    pytest.importorskip("tkinter")  # the panel is a Tk window (a test Python may lack Tk)
    spec = importlib.util.spec_from_file_location(
        "forever_control_panel_map_click", ROOT / "tools" / "forever_control_panel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_click_on_the_map_adds_a_block_there_and_moves_the_chosen_one() -> None:
    panel = _panel()
    line = [(0.0, 30.0, 0.0), (50.0, 30.0, 0.0), (100.0, 30.0, 0.0)]
    view = kill_blocks.PlanView.fit([(x, z) for x, _y, z in line], 440, 440)
    said: list[str] = []
    window = SimpleNamespace(
        blocks=[], selected=None, line=line, ai_path=[], view=view, placing="add",
        canvas=SimpleNamespace(configure=lambda **kw: None),
        say=lambda text, error=False: said.append(text), _refresh=lambda: None,
    )  # fmt: skip
    window._road_points = lambda: panel.KillBlockWindow._road_points(window)
    px, py = view.place(60.0, 0.0)
    panel.KillBlockWindow._on_map_click(window, SimpleNamespace(x=px, y=py))
    assert len(window.blocks) == 1 and window.selected == 0 and window.placing is None
    added = window.blocks[0]
    assert added.center[0] == pytest.approx(60.0, abs=0.5)
    assert added.heading_deg == pytest.approx(90.0) and "Added" in said[-1]
    # "Move on the map": the chosen block goes to the next click, keeping its size.
    window.placing = "move"
    px, py = view.place(10.0, 0.0)
    panel.KillBlockWindow._on_map_click(window, SimpleNamespace(x=px, y=py))
    moved = window.blocks[0]
    assert moved.center[0] == pytest.approx(10.0, abs=0.5)
    assert (moved.length_m, moved.width_m, moved.name) == (
        added.length_m, added.width_m, added.name,
    )
    # A click with nothing asked for does nothing.
    panel.KillBlockWindow._on_map_click(window, SimpleNamespace(x=px, y=py))
    assert len(window.blocks) == 1
