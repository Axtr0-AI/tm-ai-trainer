"""What a file, a folder or a website from somebody else must not be able to do."""

from __future__ import annotations

import json
import os
import pickle
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun import panel_link, shared_learner
from tmrl_speedrun.panel_link import Link, result_message, valid_setting_value
from tmrl_speedrun.tracks import Track, TrackError

torch = pytest.importorskip("torch")


class _RunsACommand:
    """What a hostile driver file holds: opening it the ordinary way would call a function
    of the maker's choosing (here: make a folder)."""

    def __init__(self, target: Path) -> None:
        self.target = target

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (os.mkdir, (str(self.target),))


def test_a_saved_file_cannot_run_code_and_the_trainers_own_files_still_load(
    tmp_path: Path,
) -> None:
    from tmrl_speedrun.safe_load import load_state

    marker = tmp_path / "made-by-the-file"
    for name, payload in (
        ("driver.pt", _RunsACommand(marker)),
        ("state.pt", {"actor": {"w": torch.zeros(2)}, "extra": _RunsACommand(marker)}),
    ):
        torch.save(payload, tmp_path / name)
        with pytest.raises(pickle.UnpicklingError):
            load_state(tmp_path / name)
        assert not marker.exists(), "the file's code ran"
    # Proof that the same file does run its code when read the ordinary way.
    torch.load(tmp_path / "driver.pt", weights_only=False)
    assert marker.is_dir()

    # What the trainer itself saves: tensors, numbers, text, numpy arrays and numpy's own
    # numbers, a random generator's state, packed bytes.
    own = {
        "actor": {"layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
        "log_alpha": -3.0,
        "kind": "trainer",
        "rows": np.arange(5, dtype=np.float32),
        "flags": np.array([True, False]),
        "count": np.int64(7),
        "time": np.float64(15.5),
        "rng": np.random.default_rng(3).bit_generator.state,
        "packed": b"\x00\x01\x02",
        "list": [1, 2.5, "three", None],
    }
    torch.save(own, tmp_path / "own.pt")
    read = load_state(tmp_path / "own.pt")
    assert torch.equal(read["actor"]["layer.weight"], own["actor"]["layer.weight"])
    assert np.array_equal(read["rows"], own["rows"]) and read["rows"].dtype == np.float32
    assert read["count"] == 7 and read["time"] == 15.5 and read["packed"] == b"\x00\x01\x02"
    assert read["rng"]["bit_generator"] == "PCG64" and read["list"] == [1, 2.5, "three", None]


def test_no_shipped_tool_reads_a_saved_file_the_unsafe_way() -> None:
    root = Path(__file__).resolve().parents[1]
    shipped = [
        *(root / "tools").glob("*.py"),
        root / "src" / "tmrl_speedrun" / "forever_training.py",
        root / "src" / "tmrl_speedrun" / "forever_league.py",
        root / "src" / "tmrl_speedrun" / "shared_learner.py",
    ]
    for path in shipped:
        text = path.read_text(encoding="utf-8")
        assert "weights_only=False" not in text, path.name
        assert "pickle.load" not in text and "allow_pickle=True" not in text, path.name


def _track(**changes: Any) -> Track:
    fields: dict[str, Any] = {
        "id": "my-map",
        "name": "My map",
        "map_path": Path("maps") / "My map.Map.Gbx",
        "map_uid": "ydHaoKk4H0nZNMRD8nHa8OqubVe",
        "centerline": "tracks/my-map/centerline.csv",
    }
    return Track(**{**fields, **changes})


def test_a_track_from_someone_else_cannot_point_outside_where_it_belongs() -> None:
    assert _track().map_uid == "ydHaoKk4H0nZNMRD8nHa8OqubVe"
    assert _track(map_uid="uid-with_both-1").map_uid == "uid-with_both-1"
    # The map's UID becomes a file name in the game plugin's folder.
    hostile = ("..\\..\\..\\Documents\\thesis", "../x", "C:\\Users\\me\\x", "a/b", "a b", "x" * 65)
    for uid in hostile:
        with pytest.raises(TrackError, match="map UID"):
            _track(map_uid=uid)
    # The reward line is a file inside the project folder.
    for line in ("/etc/passwd", "C:\\Windows\\x.csv", "..\\outside.csv", "tracks/../../x.csv",
                 "\\\\server\\share\\line.csv", ""):  # fmt: skip
        with pytest.raises(TrackError, match="reward line"):
            _track(centerline=line)
    # A map file on a network share would make Windows sign in to whoever runs the share.
    for place in ("\\\\attacker\\share\\x.Map.Gbx", "//attacker/share/x.Map.Gbx"):
        with pytest.raises(TrackError, match="network share"):
            _track(map_path=Path(place))
    assert _track(map_path=Path("C:/Users/me/Documents/Trackmania/Maps/x.Map.Gbx"))


def test_the_cars_only_talk_to_a_learner_on_this_pc(tmp_path: Path) -> None:
    file = tmp_path / shared_learner.ADDRESS_FILE
    assert shared_learner.read_address(tmp_path) is None
    file.write_text(json.dumps({"host": "127.0.0.1", "port": 50123}), encoding="utf-8")
    assert shared_learner.read_address(tmp_path) == ("127.0.0.1", 50123)
    # A run folder from somewhere else names another machine, or nonsense: not followed.
    for host, port in (("10.0.0.5", 50123), ("attacker.example", 443), ("0.0.0.0", 50123),
                       ("127.0.0.1", 0), ("127.0.0.1", 70000), ("127.0.0.1", "x")):  # fmt: skip
        file.write_text(json.dumps({"host": host, "port": port}), encoding="utf-8")
        assert shared_learner.read_address(tmp_path) is None, (host, port)


class _Socket:
    def __init__(self, frames: list[str]) -> None:
        self.frames, self.sent = list(frames), []

    def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    def recv(self, timeout: float | None = None) -> str:
        if self.frames:
            return self.frames.pop(0)
        raise TimeoutError


class _Source:
    def __init__(self) -> None:
        self.obeyed: list[str] = []

    def everything(self) -> list[dict]:
        return []

    def changes(self, now: float) -> list[dict]:
        return []

    def obey(self, command: Any) -> list[dict]:
        self.obeyed.append(command.name)
        if command.name == "play_champion":
            raise RuntimeError("something inside broke")
        return [result_message(command.id, True, "done")]


def test_the_link_helper_survives_a_broken_or_hostile_website() -> None:
    # A setting value no number can hold is simply not valid.
    described = {"kind": "int", "min": 1, "max": 10}
    assert valid_setting_value(described, 5) and not valid_setting_value(described, 10**400)
    assert not valid_setting_value({"kind": "float", "min": 0, "max": 1}, 10**400)

    def command(name: str) -> str:
        return json.dumps({"type": "command", "id": str(uuid.uuid4()), "name": name})

    said: list[str] = []
    source = _Source()
    link = Link("https://panel.example", "secret-token", source, say=said.append,
                sleep=lambda _s: None)  # fmt: skip
    assert "secret-token" not in repr(link)
    frames = [
        "[" * 100_000 + "]" * 100_000,  # nesting deeper than any parser allows
        "not json",
        json.dumps({"type": "command", "id": "x", "name": "format_disk"}),
        command("play_champion"),  # the source fails on this one
        command("stop"),
    ]
    socket = _Socket(frames)
    link.serve(socket, until=time.monotonic() + 0.4)
    # The failure was answered as a refusal and the helper went on to obey the stop.
    assert source.obeyed == ["play_champion", "stop"]
    results = [message for message in socket.sent if message["type"] == "result"]
    assert [message["ok"] for message in results] == [False, True]
    assert sum("Ignored a message" in line for line in said) == 3

    # A stream of commands is not a person: after a minute's allowance the rest are dropped.
    source = _Source()
    link = Link("https://panel.example", "t", source, say=said.append, sleep=lambda _s: None)
    flood = [command("stop") for _ in range(panel_link.COMMANDS_PER_MINUTE + 15)]
    link.serve(_Socket(flood), until=time.monotonic() + 0.6)
    assert len(source.obeyed) == panel_link.COMMANDS_PER_MINUTE
    assert sum("Too many commands" in line for line in said) == 1
