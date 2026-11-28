"""The PC's side of the web panel: its messages, the four commands, the link token, the
connection. No website is contacted: the connection test talks to a stand-in on this PC."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun.panel_lap import lap_picture
from tmrl_speedrun.panel_link import (
    FRAME_LIMIT,
    Command,
    EventWatch,
    Link,
    LinkError,
    RunFacts,
    TokenStore,
    champion_line,
    charts_message,
    clean,
    credential_name,
    encode,
    lap_message,
    lap_time_band,
    parse_command,
    progress,
    read_history,
    result_message,
    setting,
    site_origin,
    socket_address,
    status_message,
    table_message,
    thin,
    valid_setting_value,
)

COMMAND_ID = "63f54e1a-97b1-4493-881e-3c73ced45677"

# --------------------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------------------


def test_text_is_cut_to_what_the_site_accepts() -> None:
    assert clean("a\tb\x00c\x7f") == "a b c "
    assert len(clean("x" * 1000)) == 256 and len(clean("x" * 1000, 80)) == 80
    # Length is counted the way the site counts it (two units for such a letter).
    assert len(clean("\U0001f3c1" * 200, 80).encode("utf-16-le")) // 2 <= 80
    assert thin(list(range(100)), 5) == [0, 25, 50, 74, 99]
    assert thin([1, 2, 3], 5) == [1, 2, 3]


def test_the_status_says_what_the_panel_shows() -> None:
    message = status_message(
        RunFacts(
            run_name="2-vacanza-1",
            map_name="2 - Vacanza",
            state=("Training", "10 of 10 cars", "good"),
            champion_s=15.6199,
            best_s=16.19,
            first_champion_s=20.1,
            trend=("improving", "Improving"),
            facts=(("Session", "2 h 28 m"),),
            tiles=(("Training laps", "1,217,890", ""), ("", "x", "y")),
        )
    )
    assert message["champion_ms"] == 15620 and message["best_ms"] == 16190
    assert message["progress"] == 1.0  # past the person's best: the bar is full, not more
    assert message["state"] == {"label": "Training", "detail": "10 of 10 cars", "level": "good"}
    assert message["tiles"][1]["label"] == "-"  # a label is never blank
    empty = status_message(RunFacts("new", "Map", ("Stopped", "ready", "nonsense")))
    assert empty["champion_ms"] is None and empty["progress"] is None
    assert empty["state"]["level"] == "idle" and empty["trend"] == {"state": "none", "text": ""}
    assert progress(20.0, 18.0, 16.0) == 0.5 and progress(20.0, 18.0, 21.0) is None
    json.loads(encode(message))


def test_charts_are_a_band_a_step_line_and_the_laps_speed() -> None:
    laps = [(lap, 20.0 - lap / 100 + (lap % 7) / 10) for lap in range(1, 1001)]
    band = lap_time_band(laps, columns=50)
    assert len(band) == 50
    assert all(low <= middle <= high for _x, low, middle, high in band)
    assert [row[0] for row in band] == sorted(row[0] for row in band)
    assert lap_time_band([]) == []
    # The champion only ever steps down; a slower later test is not a step.
    assert champion_line([(50, 19.0), (10, 20.0), (80, 19.5), (90, 18.5)]) == [
        [10.0, 20.0], [50.0, 19.0], [90.0, 18.5],
    ]  # fmt: skip
    lap = lap_picture([(float(index), 0.0, 0.0) for index in range(40)])
    message = charts_message(laps, [(10, 20.0)], lap)
    assert message["speed"][0] == [0.0, 72.0] and len(message["speed"]) == 40
    assert charts_message([], [], None) == {
        "type": "charts", "lap_times": {"band": [], "champion": []}, "speed": [],
    }  # fmt: skip


def test_the_lap_from_above_keeps_within_the_sites_size(tmp_path: Path) -> None:
    lap = lap_picture([(index * 0.5, 10.0, index * 0.25) for index in range(30000)])
    line = [(float(index), 0.0, float(index)) for index in range(9000)]
    square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    message = lap_message(lap, line, [square, square[:2]])
    assert len(message["trace"]) == 2000 and len(message["map_line"]) == 2000
    assert message["trace"][0][:2] == [0.0, 0.0] and message["trace"][-1][:2] == [14999.5, 7499.75]
    assert message["blocked"] == [
        [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
    ]  # two corners: no box
    assert len(encode(message).encode("utf-8")) < FRAME_LIMIT
    assert lap_message(None, [], []) == {"type": "lap", "trace": [], "map_line": [], "blocked": []}
    with pytest.raises(LinkError):
        encode({"type": "event", "event": "error", "text": "x" * FRAME_LIMIT})


def test_a_table_has_rows_as_wide_as_its_headings() -> None:
    message = table_message(
        "maps", ["Map", "Champion"], [["City", "17.8 s"], ["Short"], ["A", float("nan")]]
    )
    assert message["rows"] == [["City", "17.8 s"], ["A", None]]
    assert table_message("tests", ["A"], [[True], [None], [3], ["x" * 999]])["rows"][3] == [
        "x" * 256
    ]


def test_a_long_runs_history_is_sampled_not_read_whole(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    lines = []
    for lap in range(1, 2001):
        lines.append(json.dumps({"event": "training_episode", "episode": lap,
                                 "finish_time_ms": 20000 - lap if lap % 3 else None}))  # fmt: skip
        if lap % 100 == 0:
            test = {"event": "evaluation", "training_episode": lap, "decision": "keep",
                    "champion_mean_ms": 19000.0 - lap, "champion_ms": [19000 - lap],
                    "candidate_mean_ms": 120000.0, "candidate_ms": [None]}  # fmt: skip
            lines.append(json.dumps(test))
    lines.append(json.dumps({"event": "evaluation", "training_episode": 5, "decision": "promote",
                             "champion_mean_ms": 1.0, "champion_ms": [1],
                             "candidate_mean_ms": 120000.0, "candidate_ms": [None]}))  # fmt: skip
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    whole = read_history(path)
    assert (
        len(whole.laps) == 1334 and len(whole.champions) == 20
    )  # the unfinished promotion is no time
    assert whole.first_champion_s == 18.9
    from tmrl_speedrun import panel_link

    sampled_limit = panel_link.WHOLE_FILE_BYTES
    panel_link.WHOLE_FILE_BYTES = 1000
    try:
        some = read_history(path, samples=200)
    finally:
        panel_link.WHOLE_FILE_BYTES = sampled_limit
    assert 100 <= len(some.laps) <= 200 and set(some.laps) <= set(whole.laps)
    assert read_history(tmp_path / "missing.jsonl").laps == ()


# --------------------------------------------------------------------------------------
# Notifications
# --------------------------------------------------------------------------------------


def test_improvements_are_told_at_once_then_bundled_and_the_past_is_not_told() -> None:
    watch = EventWatch(bundle_s=600)
    common = {"run": "r", "map_name": "City", "best_s": 17.9, "stuck": False, "error": False}

    def see(champion: float | None, now: float, training: bool = True, **more: object) -> list[str]:
        events = watch.observe(
            champion_s=champion, training=training, now=now, **{**common, **more}
        )
        return [f"{event['event']}: {event['text']}" for event in events]

    assert see(18.5, 0) == []  # the first look only notes where the run stands
    assert see(18.5, 10) == []
    assert see(18.4, 20) == ["new_champion: Faster champion on City: 18.400 s."]
    assert see(18.3, 30) == [] and see(18.2, 40) == []  # held: one was told a moment ago
    assert see(18.2, 700) == ["new_champion: 2 faster champions on City, now 18.200 s."]
    crossed = see(17.8, 1400)
    assert crossed[0].startswith("beat_best: The AI beat your best on City: 17.800 s")
    assert crossed[1] == "new_champion: Faster champion on City: 17.800 s."
    assert see(17.7, 2100) == [
        "new_champion: Faster champion on City: 17.700 s."
    ]  # no second "beat"
    assert see(17.7, 2200, stuck=True) == ["stalled: No faster champion on City for an hour."]
    assert see(17.7, 2300, stuck=True) == []
    assert see(17.7, 2400, training=False, stop_reason="time limit") == [
        "stopped: Training on City stopped: time limit."
    ]
    assert see(17.7, 2500, training=False, error=True) == [
        "error: Training on City ended with an error."
    ]
    # Another run on the panel: its numbers are not compared with the last run's.
    assert see(10.0, 2600, run="other") == []


# --------------------------------------------------------------------------------------
# Settings and commands
# --------------------------------------------------------------------------------------


def test_a_setting_is_described_and_a_value_checked_against_it() -> None:
    minutes = setting("stop_minutes", "Minutes", "int", 60, group="Session", low=1, high=100000)
    assert minutes == {"key": "stop_minutes", "label": "Minutes", "kind": "int", "value": 60,
                       "group": "Session", "min": 1, "max": 100000}  # fmt: skip
    assert valid_setting_value(minutes, 90) and valid_setting_value(minutes, 90.0)
    assert not any(
        valid_setting_value(minutes, value) for value in (0, 90.5, "90", True, None, float("nan"))
    )
    mode = setting("stop_mode", "Stop", "choice", "never", options=["never", "laps", "minutes"])
    assert valid_setting_value(mode, "laps")
    assert not valid_setting_value(mode, "rm -rf") and not valid_setting_value(mode, 1)
    flag = setting("stop_at_pb", "Stop at best", "bool", False)
    assert (
        "min" not in flag and valid_setting_value(flag, True) and not valid_setting_value(flag, 1)
    )
    best = setting("pb_seconds", "Best", "float", 16.19, low=1.0, high=36000.0)
    assert valid_setting_value(best, 15) and not valid_setting_value(best, 0.5)
    # A run whose name the site would refuse as a choice is shown, and cannot be set.
    odd = setting("run_name", "Run", "choice", "v2.1", options=["v2.1", "main"])
    assert odd["kind"] == "text" and "options" not in odd and not valid_setting_value(odd, "main")


def test_only_the_four_commands_are_read() -> None:
    assert parse_command({"type": "command", "id": COMMAND_ID, "name": "stop"}) == Command(
        COMMAND_ID, "stop"
    )
    assert parse_command(
        {
            "type": "command",
            "id": COMMAND_ID,
            "name": "set_setting",
            "args": {"key": "stop_minutes", "value": 5},
        }
    ) == Command(COMMAND_ID, "set_setting", "stop_minutes", 5)
    setting_command = {"type": "command", "id": COMMAND_ID, "name": "set_setting"}
    refused = [
        {"type": "command", "id": COMMAND_ID, "name": "run", "args": {"cmd": "calc.exe"}},
        {"type": "command", "id": COMMAND_ID, "name": "stop", "args": {}},
        {"type": "command", "id": COMMAND_ID, "name": "stop", "path": "C:\\"},
        {"type": "command", "id": "not-an-id", "name": "stop"},
        {"type": "command", "name": "stop"},
        {"type": "status", "id": COMMAND_ID, "name": "stop"},
        {**setting_command, "args": {"key": "../x", "value": 1}},
        {**setting_command, "args": {"key": "a", "value": 1, "x": 2}},
        {"type": "command", "id": COMMAND_ID, "name": "set_setting"},
        ["stop"], "stop", None,
    ]  # fmt: skip
    assert [parse_command(raw) for raw in refused] == [None] * len(refused)


def test_the_sites_address_must_be_https_and_nothing_more() -> None:
    assert site_origin(" https://panel.example/ ") == "https://panel.example"
    assert site_origin("http://localhost:8787") == "http://localhost:8787"
    assert socket_address("https://panel.example") == "wss://panel.example/api/device/ws"
    for bad in ("http://panel.example", "https://user:pw@panel.example", "https://panel.example/x",
                "https://panel.example?a=1", "panel.example", ""):  # fmt: skip
        with pytest.raises(LinkError):
            site_origin(bad)
    assert credential_name("https://panel.example") == "AI Training Panel helper (panel.example)"


def test_on_linux_the_link_token_is_a_file_only_its_owner_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat

    from tmrl_speedrun.panel_link import FileTokenStore

    folder = tmp_path / "config" / "ai-training-panel"
    store = FileTokenStore("https://panel.example:8443", folder)
    assert store.path == folder / "panel.example_8443.token" and store.read() is None
    store.delete()  # nothing there: no complaint
    store.write("a-token-for-the-test_0123456789")
    assert FileTokenStore("https://panel.example:8443", folder).read() == (
        "a-token-for-the-test_0123456789"
    )
    assert FileTokenStore("https://other.example", folder).read() is None
    assert sorted(item.name for item in folder.iterdir()) == ["panel.example_8443.token"]
    if sys.platform != "win32":
        # Nobody but the owner: the file 600, its folder 700.
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
        # Without a folder given it lives under the person's own settings folder, and the
        # helper's TokenStore is this store.
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        usual = TokenStore("https://panel.example")
        assert isinstance(usual, FileTokenStore)
        assert usual.path == tmp_path / "xdg" / "ai-training-panel" / "panel.example.token"
    store.write("a-newer-token_0123456789")
    assert store.read() == "a-newer-token_0123456789"
    store.delete()
    assert store.read() is None and list(folder.iterdir()) == []


@pytest.mark.skipif(
    sys.platform != "win32", reason="this token store is Windows' Credential Manager"
)
def test_the_link_token_is_kept_by_windows_and_can_be_forgotten() -> None:
    store = TokenStore("https://test-entry.invalid")
    store.delete()
    try:
        assert store.read() is None
        store.write("a-token-for-the-test_0123456789")
        assert TokenStore("https://test-entry.invalid").read() == "a-token-for-the-test_0123456789"
        assert TokenStore("https://other-entry.invalid").read() is None
    finally:
        store.delete()
    assert store.read() is None


# --------------------------------------------------------------------------------------
# The connection, against a stand-in for the site on this PC
# --------------------------------------------------------------------------------------


class FakeSource:
    def __init__(self) -> None:
        self.obeyed: list[Command] = []
        self.beats = 0

    def everything(self) -> list[dict]:
        return [status_message(RunFacts("run", "Map", ("Stopped", "ready", "idle"))),
                {"type": "settings", "settings": []}]  # fmt: skip

    def changes(self, now: float) -> list[dict]:
        self.beats += 1
        return []

    def obey(self, command: Command) -> list[dict]:
        self.obeyed.append(command)
        return [result_message(command.id, True, f"did {command.name}")]


def test_the_helper_sends_its_state_obeys_a_command_and_ignores_the_rest() -> None:
    from websockets.sync.server import serve

    seen: dict[str, object] = {"messages": []}
    done = threading.Event()

    def site(socket) -> None:  # the website's side of one connection
        if done.is_set():
            return  # the helper connecting again after the test's one conversation
        seen["authorization"] = socket.request.headers.get("Authorization")
        seen["agent"] = socket.request.headers.get("User-Agent")
        for _ in range(2):
            seen["messages"].append(json.loads(socket.recv(timeout=5)))
        socket.send(json.dumps({"type": "command", "id": COMMAND_ID, "name": "format_disk"}))
        socket.send(json.dumps({"type": "command", "id": COMMAND_ID, "name": "stop"}))
        seen["messages"].append(json.loads(socket.recv(timeout=5)))
        done.set()
        time.sleep(0.3)

    with serve(site, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        source = FakeSource()
        said: list[str] = []
        link = Link(
            f"http://127.0.0.1:{port}", "the-token", source, say=said.append, sleep=lambda _s: None
        )
        link.run(until=time.monotonic() + 3)
        server.shutdown()
    assert done.is_set()
    assert seen["authorization"] == "Bearer the-token"
    assert str(seen["agent"]).startswith("AI-Training-Panel-Helper/")
    assert [message["type"] for message in seen["messages"]] == ["status", "settings", "result"]
    assert seen["messages"][2] == {
        "type": "result",
        "id": COMMAND_ID,
        "ok": True,
        "text": "did stop",
    }
    assert source.obeyed == [Command(COMMAND_ID, "stop")]  # the unknown command was not passed on
    assert any("not a known command" in line for line in said)
    assert not any("the-token" in line for line in said)  # the token is never printed


class KeptToken:
    """Where the PC keeps its token, as far as a running helper looks at it."""

    def __init__(self, token: str | None) -> None:
        self.token = token

    def read(self) -> str | None:
        return self.token


class OneSocket:
    """A connection that hands the helper these frames, then nothing."""

    def __init__(self, frames: list[str]) -> None:
        self.frames = list(frames)
        self.sent: list[dict] = []

    def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    def recv(self, timeout: float | None = None) -> str:
        if self.frames:
            return self.frames.pop(0)
        raise TimeoutError


def test_a_helper_stops_once_this_pc_no_longer_keeps_its_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tmrl_speedrun import panel_link

    stop = json.dumps({"type": "command", "id": COMMAND_ID, "name": "stop"})
    # Forgotten here (--unlink) while a command is carried out: its answer still goes out,
    # then the helper stops instead of staying linked on its own.
    kept = KeptToken("the-token")
    source = FakeSource()

    def obey_and_forget(command: Command) -> list[dict]:
        kept.token = None
        return FakeSource.obey(source, command)

    source.obey = obey_and_forget  # type: ignore[method-assign]
    link = Link("https://panel.example", "the-token", source, sleep=lambda _s: None, store=kept)
    socket = OneSocket([stop])
    with pytest.raises(LinkError, match=panel_link.UNLINKED_HERE):
        link.serve(socket, until=time.monotonic() + 5)
    assert [message["type"] for message in socket.sent][-1] == "result"
    # Replaced by a new link while connected and quiet: seen at the next look.
    monkeypatch.setattr(panel_link, "TOKEN_LOOK_S", 0.0)
    kept = KeptToken("a-newer-token")
    link = Link("https://panel.example", "the-token", FakeSource(), sleep=lambda _s: None,
                store=kept)  # fmt: skip
    with pytest.raises(LinkError, match=panel_link.UNLINKED_HERE):
        link.serve(OneSocket([]), until=time.monotonic() + 5)
    # Before each connection: one forgotten while the helper waited to connect again is not
    # used again, and one forgotten before the first is not used at all.
    tries: list[str] = []

    def unreachable(address: str, **_how: object) -> object:
        tries.append(address)
        raise OSError("the internet is down")

    kept = KeptToken("the-token")
    link = Link("https://panel.example", "the-token", FakeSource(), connect=unreachable,
                say=lambda _text: None, sleep=lambda _s: setattr(kept, "token", None),
                store=kept)  # fmt: skip
    with pytest.raises(LinkError, match=panel_link.UNLINKED_HERE):
        link.run(until=time.monotonic() + 30)
    assert len(tries) == 1
    with pytest.raises(LinkError, match=panel_link.UNLINKED_HERE):
        link.run(until=time.monotonic() + 30)
    assert len(tries) == 1
    # Without a store to look at (as in the tests above), nothing of this applies.
    Link("https://panel.example", "t", FakeSource()).still_linked()


def _helper_tool() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "tools" / "panel_link.py"
    spec = importlib.util.spec_from_file_location("panel_link_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_forgetting_the_token_here_says_to_close_a_helper_that_still_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = _helper_tool()
    forgotten: list[str] = []

    class Store:
        def __init__(self, origin: str) -> None:
            self.origin = origin

        def delete(self) -> None:
            forgotten.append(self.origin)

    monkeypatch.setattr(tool, "TokenStore", Store)
    monkeypatch.setitem(sys.modules, "psutil", None)  # this test's own priority stays
    monkeypatch.chdir(Path.cwd())
    assert tool.main(["--site", "https://panel.example", "--unlink"]) == 0
    said = capsys.readouterr().out
    assert forgotten == ["https://panel.example"]
    assert "forgotten" in said and "window that is still open" in said
    assert ("PANEL_LINK" if sys.platform == "win32" else "panel_link.sh") in said


def test_a_long_maps_finished_laps_are_times_not_unfinished_laps(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from tmrl_speedrun.panel_link import nonfinish_score_ms

    tool = _helper_tool()
    # A run's own score for a lap not finished, from its status; without one, two minutes.
    assert nonfinish_score_ms({"nonfinish_score_ms": 300_000}) == 300_000.0
    for odd in ({}, None, "a status that is not a record"):
        assert nonfinish_score_ms(odd) == 120_000.0
    for value in (True, -5, 0, "300000", float("nan"), float("inf"), None, [300_000]):
        assert nonfinish_score_ms({"nonfinish_score_ms": value}) == 120_000.0
    assert tool.lap_seconds(150_000) is None
    assert tool.lap_seconds(150_000, 300_000.0) == 150.0
    assert tool.lap_seconds(300_000, 300_000.0) is None
    # A champion of two and a half minutes on its charts.
    root = tmp_path / "long-map"
    root.mkdir()
    test = {"event": "evaluation", "training_episode": 40, "decision": "promote",
            "candidate_mean_ms": 150_000.0, "candidate_ms": [150_000]}  # fmt: skip
    (root / "events.jsonl").write_text(json.dumps(test) + "\n", encoding="utf-8")
    assert read_history(root / "events.jsonl").champions == ()
    assert read_history(root / "events.jsonl", nonfinish_ms=300_000.0).champions == ((40, 150.0),)
    source = tool.PanelSource(SimpleNamespace(STATUS_FILE="status.json"))
    assert source.history(root).champions == ()
    (root / "status.json").write_text(json.dumps({"nonfinish_score_ms": 300_000}), "utf-8")
    assert source.history(root).champions == ((40, 150.0),)
