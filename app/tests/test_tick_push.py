"""Send to TICK (src/tmrl_speedrun/tick_push.py and the Maps page of
tools/forever_control_panel.py): a lap goes into the input collection open in TICK, and
every way TICK can refuse it comes back as words for the owner; a sent lap is named for what
it is (the AI's, a brute force's, a furthest run), and the map's file is found from its
track or the project's kept copy."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

tickgym = pytest.importorskip("tickgym")
if not hasattr(tickgym.Gym, "push_revision"):  # pragma: no cover - tickgym before 1.2
    pytest.skip("tickgym 1.2 or newer is needed", allow_module_level=True)

from tmrl_speedrun import tick_push  # noqa: E402
from tmrl_speedrun.panel_records import BRUTE_LABEL, LapFile, MapRecord  # noqa: E402
from tmrl_speedrun.tick_push import NAME_MAX_CHARS, push_actions, send_lap  # noqa: E402

LAP_TEXT = "0 seed 7\n0 accel 1\n0 steer 0\n120 steer -40\n300 steer 0\n"


def refusal(code: Any, detail: str = "refused") -> Exception:
    return tickgym.GymError.of(code, detail)


class FakeGym:
    def __init__(self, refuse: Exception | None = None) -> None:
        self.refuse = refuse
        self.pushed: list[tuple[tuple[Any, ...], str, bool]] = []
        self.closed = False

    def push_revision(self, actions, *, name=None, make_current=True) -> Any:  # fmt: skip
        if self.refuse is not None:
            raise self.refuse
        self.pushed.append((tuple(actions), name, make_current))
        return SimpleNamespace(revision_number=4)

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, gym: FakeGym) -> None:
        self.gym = gym
        self.closed = False

    def connect(self, telemetry: Any) -> FakeGym:
        return self.gym

    def close(self) -> None:
        self.closed = True


def lap_files(tmp_path: Path) -> tuple[Path, Path]:
    map_file = tmp_path / "Map.Map.Gbx"
    map_file.write_bytes(b"GBX")
    lap = tmp_path / "best-lap-inputs.txt"
    lap.write_text(LAP_TEXT, encoding="utf-8")
    return map_file, lap


def test_a_lap_goes_into_the_open_inputs_and_is_shown(tmp_path: Path, monkeypatch) -> None:
    gym = FakeGym()
    session = FakeSession(gym)
    monkeypatch.setattr("tmrl_speedrun.tick_maps.open_gym_map", lambda client, path: session)
    map_file, lap = lap_files(tmp_path)
    sent = send_lap(map_file, lap, name="AI 15.478 s", map_name="3 - Lost in Haze")
    assert sent.ok and "revision 4" in sent.words and "is the one shown" in sent.words
    actions, name, current = gym.pushed[0]
    assert name == "AI 15.478 s" and current is True
    assert actions == tuple(tickgym.InputText.parse(LAP_TEXT))  # seed first, every input
    assert gym.closed and session.closed


def test_every_refusal_is_words_for_the_owner() -> None:
    codes = tickgym.ErrorCode
    words = {
        "none open": push_actions(
            FakeGym(refusal(codes.NO_INPUT_COLLECTION)), [], name="x", map_name="Mania"
        ),
        "other map": push_actions(FakeGym(refusal(codes.BAD_ENTRY)), [], name="x"),
        "away": push_actions(
            FakeGym(refusal(codes.UNAVAILABLE, "data service down")), [], name="x"
        ),
    }
    assert not any(sent.ok for sent in words.values())
    assert "open Mania's inputs in TICK" in words["none open"].words
    assert "of another map" in words["other map"].words
    assert "data service down" in words["away"].words


def test_a_long_name_is_cut_and_a_lap_can_go_in_without_being_shown() -> None:
    gym = FakeGym()
    sent = push_actions(gym, [], name="n" * 300, make_current=False)
    assert sent.ok and "is the one shown" not in sent.words
    assert len(gym.pushed[0][1]) == NAME_MAX_CHARS and gym.pushed[0][2] is False


def test_tick_not_running_and_an_unreadable_lap(tmp_path: Path, monkeypatch) -> None:
    def unreachable(client: Any, path: Any) -> Any:
        raise tickgym.TickError(0, "unreachable", "connection refused")

    monkeypatch.setattr("tmrl_speedrun.tick_maps.open_gym_map", unreachable)
    map_file, lap = lap_files(tmp_path)
    sent = send_lap(map_file, lap, name="x")
    assert not sent.ok and sent.words.startswith("TICK is not running")
    broken = tmp_path / "broken.txt"
    broken.write_text("this is not input text\n", encoding="utf-8")
    sent = send_lap(map_file, broken, name="x")
    assert not sent.ok and "could not be read" in sent.words


def test_an_old_tickgym_is_said_plainly(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tick_push, "push_available", lambda: False)
    map_file, lap = lap_files(tmp_path)
    sent = send_lap(map_file, lap, name="x")
    assert not sent.ok and "tickgym 1.2" in sent.words


# ---------------------------------------------------------------- the Maps page


def load_panel() -> Any:
    pytest.importorskip("tkinter")
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "forever_control_panel_push_test", root / "tools" / "forever_control_panel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_sent_lap_is_named_for_what_it_is() -> None:
    panel = load_panel()
    ai = LapFile(Path("a.txt"), 15.478, "3-lost-in-haze-tip2-1", "fastest lap from the start")
    assert panel.tick_revision_name(ai) == (
        "AI 15.478 s, fastest lap from the start, run 3-lost-in-haze-tip2-1"
    )
    brute = LapFile(Path("b.txt"), 17.888, "", BRUTE_LABEL)
    assert panel.tick_revision_name(brute) == "Brute force 17.888 s (not the AI)"
    furthest = LapFile(Path("c.txt"), 9.1, "run-1", "furthest run", progress="63% of the lap")
    assert panel.tick_revision_name(furthest) == "AI furthest run (63% of the lap), run run-1"


def test_the_maps_file_is_its_tracks_or_the_kept_copy(tmp_path: Path, monkeypatch) -> None:
    panel = load_panel()
    kept = tmp_path / "runs" / "maps" / "UID.Map.Gbx"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"GBX")
    track = SimpleNamespace(map_path=tmp_path / "gone.Map.Gbx", map_uid="UID")
    monkeypatch.setattr(panel, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(panel, "find_track", lambda track_id: track if track_id == "t" else None)
    record = MapRecord("Map", ("missing", "t"), None, None, None, None, 1)
    assert panel.record_map_file(record) == kept
    own = tmp_path / "own.Map.Gbx"
    own.write_bytes(b"GBX")
    track.map_path = own
    assert panel.record_map_file(record) == own
    assert panel.record_map_file(MapRecord("Map", ("missing",), None, None, None, None, 1)) is None
