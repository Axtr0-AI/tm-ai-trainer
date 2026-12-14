"""Reading a lap from one of the game's replays (src/tmrl_speedrun/replay_file.py), and
adding a map from a replay or from the game's replay of the player's PB."""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import replay_file
from tmrl_speedrun.replay_file import ReplayError

ROOT = Path(__file__).resolve().parents[1]
UID = "TestMapUid0123456789abcdefg"


def _bit_bytes(bits: list[int]) -> bytes:
    """Bits written from the lowest of each byte up, as the game writes them."""

    data = bytearray((len(bits) + 7) // 8)
    for index, bit in enumerate(bits):
        if bit:
            data[index >> 3] |= 1 << (index & 7)
    return bytes(data)


def _number(value: int, count: int) -> list[int]:
    return [(value >> index) & 1 for index in range(count)]


def _input_bits(ticks: list[tuple[int, int, int] | None], *, respawn_at: int = -1) -> bytes:
    """Trackmania 2020 input bits (format 12): a car from the first tick, then per tick
    either the same inputs (None) or new (steer, gas, brake)."""

    bits: list[int] = []
    for tick, inputs in enumerate(ticks):
        if tick == 0 or tick == respawn_at:
            states = 2 | ((1 << 31) if tick == respawn_at else 0)  # 2: a car
            bits += [0, 0, *_number(states, 34)]  # states changed, all 34 of them
        else:
            bits += [1]  # same states
        bits += [1]  # the mouse did not move
        if inputs is None:
            bits += [1]
        else:
            steer, gas, brake = inputs
            bits += [0, *_number(steer & 0xFF, 8), gas, brake]
    return _bit_bytes(bits)


def _replay(
    path: Path,
    ticks: list[tuple[int, int, int] | None],
    *,
    uid: str = UID,
    best_ms: int = 12340,
    start_ms: int = 0,
    respawn_at: int = -1,
) -> Path:
    """A small replay file of the game's kind, with an unpacked body."""

    data = _input_bits(ticks, respawn_at=respawn_at)
    chunk = struct.pack("<IIIIiI", 5, 1, 12, 0, start_ms, len(ticks))
    chunk += struct.pack("<I", len(data)) + data
    body = b"\x01\x02other chunks" + struct.pack("<I", 0x0309201D) + b"PIKS"
    body += struct.pack("<I", len(chunk)) + chunk + b"\xfa\xca\xde\x01"
    header = (
        f'<header type="replay"><map uid="{uid}" name="$o$FFFTest $sMap"/>'
        f'<times best="{best_ms}" respawns="0"/></header>'
    ).encode()
    gbx = b"GBX" + struct.pack("<H", 6) + b"BUUR" + struct.pack("<I", 0x03093000)
    gbx += struct.pack("<I", len(header)) + header + struct.pack("<II", 1, 0) + body
    path.write_bytes(gbx)
    return path


def test_lzo1x_unpacks_literals_matches_and_its_end_marker() -> None:
    # 3 literals "abc", a nearby match of 6 bytes from 3 back, then the end marker.
    packed = bytes([20, 97, 98, 99, 168, 0, 17, 0, 0])
    assert replay_file.lzo1x_decompress(packed, 9) == b"abcabcabc"
    with pytest.raises(ReplayError, match="not 8"):
        replay_file.lzo1x_decompress(packed, 8)
    with pytest.raises(ReplayError, match="before its start"):
        replay_file.lzo1x_decompress(bytes([18, 97, 168, 5, 17, 0, 0]), 7)
    with pytest.raises(ReplayError, match="ends too early"):
        replay_file.lzo1x_decompress(bytes([20, 97]), 3)


def test_a_replays_inputs_are_read_from_the_race_start(tmp_path: Path) -> None:
    ticks: list[tuple[int, int, int] | None] = [(-48, 1, 0), None, (-49, 1, 0), None]
    ticks += [(127, 1, 1), (-127, 0, 0), None]
    path = _replay(tmp_path / "a.Replay.Gbx", ticks, start_ms=-20)
    lap = replay_file.read_replay(path)
    assert (lap.map_uid, lap.time_ms, lap.respawns) == (UID, 12340, 0)
    assert replay_file.clean_name(lap.map_name) == "Test Map"
    # Ticks of 10 ms from -20 ms: what was held at the start is held at 0.
    assert lap.inputs == (
        (0, "steer", -49), (0, "accel", 1),
        (20, "steer", 127), (20, "brake", 1),
        (30, "steer", -127), (30, "accel", 0), (30, "brake", 0),
    )  # fmt: skip
    text = lap.input_text(note="a test")
    assert text.startswith("# a test\n0 seed 1\n0 steer -49\n0 accel 1\n")
    tickgym = pytest.importorskip("tickgym")
    actions = tickgym.InputText.parse(text)
    assert [action.tick for action in actions][-1] == 3  # 30 ms = tick 3


def test_a_replay_that_cannot_make_a_line_is_refused_in_words(tmp_path: Path) -> None:
    respawned = _replay(tmp_path / "r.Replay.Gbx", [(0, 1, 0), None, None], respawn_at=1)
    assert replay_file.read_replay(respawned).respawns == 1
    with pytest.raises(ReplayError, match="1 respawn; the reward line needs"):
        replay_file.lap_for_map(respawned)
    fine = _replay(tmp_path / "f.Replay.Gbx", [(0, 1, 0)])
    with pytest.raises(ReplayError, match=r"another map \(Test Map\)"):
        replay_file.lap_for_map(fine, "SomeOtherMapUid")
    assert replay_file.lap_for_map(fine, UID).inputs == ((0, "accel", 1),)
    not_a_replay = tmp_path / "lap.txt"
    not_a_replay.write_text("0 accel 1\n", encoding="utf-8")
    assert not replay_file.is_replay_file(not_a_replay)
    with pytest.raises(ReplayError, match="not a Trackmania file"):
        replay_file.read_replay(not_a_replay)
    # Bits left over that are not padding: read wrongly, so refused.
    with pytest.raises(ReplayError, match="cleanly"):
        replay_file.decode_inputs(_input_bits([(0, 1, 0)]) + b"\x01", 1, 12)
    with pytest.raises(ReplayError, match="format 7"):
        replay_file.decode_inputs(b"", 1, 7)


def test_the_pb_replay_of_a_map_is_found_by_its_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    autosaves = tmp_path / "Autosaves"
    autosaves.mkdir()
    monkeypatch.setattr(replay_file, "AUTOSAVES", autosaves)
    assert replay_file.find_pb_replay(UID) is None
    _replay(autosaves / "me_Other_PersonalBest_TimeAttack.Replay.Gbx", [(0, 1, 0)], uid="Other")
    _replay(autosaves / "me_Saved_Lap.Replay.Gbx", [(0, 1, 0)])  # not a PB autosave
    assert replay_file.find_pb_replay(UID) is None
    mine = _replay(autosaves / "me_Test_PersonalBest_TimeAttack.Replay.Gbx", [(0, 1, 0)])
    found = replay_file.find_pb_replay(UID)
    assert found is not None and found[0] == mine and found[1].time_ms == 12340
    header = replay_file.read_header(mine)
    assert header is not None and header.map_uid == UID


def _tool(name: str, alias: str) -> Any:
    if name == "forever_control_panel":
        pytest.importorskip("tkinter")  # the panel is a Tk window (a test Python may lack Tk)
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_adding_a_map_takes_a_replay_or_the_players_pb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    trainer = _tool("train_forever", "train_forever_replays")
    autosaves = tmp_path / "Autosaves"
    autosaves.mkdir()
    monkeypatch.setattr(replay_file, "AUTOSAVES", autosaves)
    map_file = tmp_path / "Test.Map.Gbx"
    map_file.write_bytes(b'GBX....<ident uid="' + UID.encode() + b'" name="Test Map" author="x"/>')
    parser = trainer.build_parser()
    # No PB saved for the map: refused, saying where it looked.
    args = parser.parse_args(["track-add", "--map", str(map_file), "--my-pb"])
    assert trainer.command_track_add(args) == 1
    assert "no replay of your personal best on this map" in capsys.readouterr().err
    # Two kinds of lap at once: refused.
    both = parser.parse_args(["track-add", "--map", str(map_file), "--my-pb", "--no-lap"])
    assert trainer.command_track_add(both) == 1
    # With the PB saved, it is the lap given to the track builder.
    pb = _replay(autosaves / "me_Test_PersonalBest_TimeAttack.Replay.Gbx", [(0, 1, 0)])
    given: dict[str, Any] = {}

    def add_track(**kwargs: Any) -> Any:
        given.update(kwargs)
        return type("Track", (), {"id": "test"})()

    monkeypatch.setattr("tmrl_speedrun.track_builder.add_track", add_track)
    args = parser.parse_args(["track-add", "--map", str(map_file), "--my-pb"])
    assert trainer.command_track_add(args) == 0
    assert given["lap_inputs_path"] == pb
    # The panel offers it, and asks in words that say only positions are kept.
    panel = _tool("forever_control_panel", "forever_control_panel_replays")
    found = panel.usable_pb_replay(map_file)
    assert found is not None and found[0] == pb
    question = panel.pb_question(found[1])
    assert "(0:12.340)" in question and "positions" in question
    assert panel.track_add_command(str(map_file), str(pb))[-2:] == ["--lap", str(pb)]


def test_the_track_builder_reads_a_replay_of_the_map_as_its_lap(tmp_path: Path) -> None:
    tickgym = pytest.importorskip("tickgym")
    from tmrl_speedrun.track_builder import read_lap_inputs
    from tmrl_speedrun.tracks import TrackError

    map_file = tmp_path / "Test.Map.Gbx"
    map_file.write_bytes(b'GBX....<ident uid="' + UID.encode() + b'" name="Test Map" author="x"/>')
    replay = _replay(tmp_path / "lap.Replay.Gbx", [(-30, 1, 0), None, (0, 1, 0)])
    said: list[str] = []
    actions = read_lap_inputs(replay, map_path=map_file, log=said.append)
    kinds = [action.kind for action in actions]
    assert kinds[0] == tickgym.InputActionKind.SEED and len(actions) == 4
    assert "12.340 s" in said[0] and "positions" in said[0]
    other = tmp_path / "Other.Map.Gbx"
    other.write_bytes(b'GBX....<ident uid="AnotherUid" name="Other" author="x"/>')
    with pytest.raises(TrackError, match="another map"):
        read_lap_inputs(replay, map_path=other, log=said.append)


def test_every_pb_replay_on_this_pc_reads_cleanly() -> None:
    """On a PC with the game: the game's own PB replays (skipped elsewhere)."""

    folder = replay_file.autosaves_folder()
    found = folder is not None and folder.is_dir()
    files = sorted(folder.glob("*PersonalBest*.Replay.Gbx"))[:200] if found else []  # type: ignore[union-attr]
    if not files:
        pytest.skip("no PB replays of the game on this PC")
    for path in files:
        lap = replay_file.read_replay(path)
        assert lap.inputs and lap.map_uid


def test_the_map_of_the_newest_pb_is_offered_with_that_pb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    panel = _tool("forever_control_panel", "forever_control_panel_newest_pb")
    autosaves = tmp_path / "Autosaves"
    autosaves.mkdir()
    monkeypatch.setattr(replay_file, "AUTOSAVES", autosaves)
    set_up: set[str] = set()
    files: dict[str, Path] = {}
    monkeypatch.setattr(panel, "track_for_map", lambda uid, *_: object() if uid in set_up else None)
    monkeypatch.setattr(panel, "find_map_file", lambda uid: files.get(uid))
    monkeypatch.setattr(panel, "find_cached_map", lambda uid: None)
    now = 1_900_000_000.0

    def pb(name: str, uid: str, minutes_ago: float, **kwargs: Any) -> Path:
        path = _replay(autosaves / f"me_{name}_PersonalBest_TimeAttack.Replay.Gbx", [(0, 1, 0)],
                       uid=uid, **kwargs)  # fmt: skip
        os.utime(path, (now - minutes_ago * 60, now - minutes_ago * 60))
        return path

    assert panel.newest_pb_offer(now) == (None, "")  # no PB lately
    pb("Old", "OldUid", 60 * 30)  # 30 hours ago: too long ago to be "the map I just drove"
    assert panel.newest_pb_offer(now) == (None, "")
    fresh = pb("Fresh", "FreshUid", 20)
    files["FreshUid"] = tmp_path / "Fresh.Map.Gbx"
    pb("Trained", "TrainedUid", 2)  # newer, but its map is set up already: passed over
    set_up.add("TrainedUid")
    offer, note = panel.newest_pb_offer(now)
    assert offer is not None and note == ""
    assert (offer.uid, offer.replay, round(offer.age_s)) == ("FreshUid", fresh, 1200)
    question = panel.newest_pb_question(offer)
    assert "20 min ago" in question and "(0:12.340)" in question and "no game plugin" in question
    # The newest map not set up cannot be used: nothing older is offered in its place.
    pb("Respawned", "RespawnUid", 1, respawn_at=0)
    files["RespawnUid"] = tmp_path / "R.Map.Gbx"
    offer, note = panel.newest_pb_offer(now)
    assert offer is None and "cannot show the way round" in note and "respawn" in note
    pb("Missing", "MissingUid", 0.5)
    offer, note = panel.newest_pb_offer(now)
    assert offer is None and "map file is not on this PC" in note
    # The map is added under its own name, not its file's (a kept map file is named by id).
    command = panel.track_add_command("x.Map.Gbx", str(fresh), "Test Map")
    assert command[-4:] == ["--lap", str(fresh), "--name", "Test Map"]
    assert "--name" not in panel.track_add_command("x.Map.Gbx", None)

def test_a_map_set_up_already_gets_a_new_line_from_the_players_pb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    panel = _tool("forever_control_panel", "forever_control_panel_new_line")
    # The command gives the new version of the map its own id and name.
    command = panel.track_add_command(
        "x.Map.Gbx", "pb.Replay.Gbx", "Fall 02 (PB line)", "fall-02-pb"
    )
    assert command[-6:] == ["--lap", "pb.Replay.Gbx", "--name", "Fall 02 (PB line)", "--id",
                            "fall-02-pb"]  # fmt: skip
    assert "--id" not in panel.track_add_command("x.Map.Gbx", None)
    # A free id: the map's own line is never replaced.
    (tmp_path / "fall-02-pb").mkdir()
    (tmp_path / "fall-02-pb" / "track.json").write_text("{}", encoding="utf-8")
    assert panel.free_track_id("fall-02-pb", tmp_path) == "fall-02-pb-2"
    assert panel.free_track_id("fall-02-lap", tmp_path) == "fall-02-lap"
    assert len(panel.free_track_id("x" * 60, tmp_path)) <= panel.MAX_TRACK_ID_LENGTH
    # The button: the chosen map's PB replay, a new track named and chosen, nothing replaced.
    map_file = tmp_path / "Fall 02.Map.Gbx"
    map_file.write_bytes(b"map")
    track = SimpleNamespace(id="fall-02", name="Fall 02", map_path=str(map_file), map_uid="u")
    header = SimpleNamespace(time_ms=31_234)
    pb = tmp_path / "pb.Replay.Gbx"
    monkeypatch.setattr(panel, "find_track", lambda chosen: track)
    monkeypatch.setattr(panel, "usable_pb_replay", lambda path: (pb, header))
    monkeypatch.setattr(panel, "TRACKS_ROOT", tmp_path)
    asked: list[str] = []

    def answer(title: str, question: str, parent: Any = None) -> bool:
        asked.append(question)
        return True

    monkeypatch.setattr("tkinter.messagebox.askyesnocancel", answer)
    started: list[tuple[Any, ...]] = []
    fake = SimpleNamespace(
        _form_track=lambda: "Fall 02", root=None,
        settings_message=SimpleNamespace(configure=lambda **kw: None),
        _map_file_for=lambda uid: None,
        _start_track_add=lambda *args: started.append(args),
    )  # fmt: skip
    panel.ControlPanel.add_line_from_lap(fake)
    assert "(0:31.234)" in asked[0] and "stays as it is" in asked[0]
    assert started == [(str(map_file), str(pb), "Fall 02 (PB line)", "fall-02-pb-2")]
