"""Following the game's map, and recording a driven lap for a map with no track yet."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun import game_map, lap_recorder, track_builder, tracks
from tmrl_speedrun.config import load_config
from tmrl_speedrun.lap_recorder import FinishZone, LapRecorder, LiveLapCapture
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.protocol import map_uid_fingerprint

ROOT = Path(__file__).resolve().parents[1]
UID = "OYmx2_int5k37dPa39ObFPziIL9"
FINGERPRINT = map_uid_fingerprint(UID)
BRIDGE = "[   ScriptRuntime] [  LOG] [23:06:10.953] [TMRLSpeedrunBridge]  Map session changed: "
EXTRACTOR = (
    "[   ScriptRuntime] [  LOG] [23:05:57.789] [TMRLMapGeometryExtractor]  "
    "Observed RootMap UID change: "
)


def _map_file(folder: Path, name: str, uid: str, title: str) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        b"GBX\x06\x00BUCR\x00\x00\x30\x03junk"
        + f'<header type="map" exever="3.3.0"><ident uid="{uid}" name="{title}" '.encode()
        + b'author="someone"/><desc envir="Stadium"/></header>'
    )
    path.write_bytes(header + b"\x00" * 500)
    return path


# ------------------------------------------------------------------------------ the map


def test_the_games_map_is_read_from_the_plugin_log(tmp_path: Path) -> None:
    log = tmp_path / "Openplanet.log"
    watcher = game_map.GameMapWatcher(log)
    assert watcher.poll() is None  # no log: the game has not run
    log.write_text("[ ScriptEngine] Loaded plugin 'Stats'\n", encoding="utf-8")
    assert watcher.poll() is None  # the plugins that report the map are not loaded
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"{BRIDGE}uid='{UID}', fingerprint={FINGERPRINT}, session=3\n")
    assert watcher.poll() == UID
    assert watcher.poll() == UID  # nothing new: the answer stands
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"{EXTRACTOR}'{UID}' -> ''.\nsomething else\n")
        handle.write(f"{EXTRACTOR}'' -> 'OtherMapUid_123'")  # a line still being written
    assert watcher.poll() == ""  # left the map; the unfinished line is not read yet
    with log.open("a", encoding="utf-8") as handle:
        handle.write(".\n")
    assert watcher.poll() == "OtherMapUid_123"
    # A new game session starts the log again, and what was known is over.
    log.write_text("fresh\n", encoding="utf-8")
    assert watcher.poll() is None
    assert game_map.uid_in_log_line(b"[TMRLSpeedrunBridge]  Telemetry ready") is None


def test_a_maps_file_is_found_by_its_uid(tmp_path: Path) -> None:
    maps = tmp_path / "Maps"
    first = _map_file(maps / "My Maps", "Hill.Map.Gbx", "HillUid_1", "$f00Hill $o$sClimb")
    _map_file(maps / "Downloaded", "Other.Map.Gbx", "OtherUid_2", "Other")
    (maps / "broken.Map.Gbx").write_bytes(b"not a map")
    assert game_map.map_identity(first) == ("HillUid_1", "Hill Climb")
    assert game_map.map_identity(maps / "broken.Map.Gbx") is None
    assert game_map.map_identity(maps / "missing.Map.Gbx") is None
    assert game_map.find_map_file("HillUid_1", maps) == first
    assert game_map.find_map_file("OtherUid_2", maps) == maps / "Downloaded" / "Other.Map.Gbx"
    assert game_map.find_map_file("nope", maps) is None
    assert game_map.find_map_file("", maps) is None
    assert game_map.find_map_file("HillUid_1", tmp_path / "nowhere") is None
    assert game_map.clean_map_name("$fffS$000now $zrun") == "Snow run"


# ------------------------------------------------------------------------------ the lap


def _frame(time_ms: int, x: float, **changes: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "valid": True,
        "map_uid_fingerprint": FINGERPRINT,
        "race_time_ms": time_ms,
        "session_id": 5,
        "start_time_ms": 1000,
        "respawns": 0,
        "position": (x, 5.0, 0.0),
        "finished": False,
        "end_time_ms": -1,
    }
    return SimpleNamespace(**{**values, **changes})


def _drive(recorder: LapRecorder, frames: list[SimpleNamespace]) -> Any:
    lap = None
    for frame in frames:
        lap = recorder.add(frame)
        if lap is not None:
            break
    return lap


def _gate(x: float) -> FinishZone:
    """A finish trigger: a 10 m wide, 6 m high wall across the road at ``x``."""

    vertices = np.array([[x, 0, -5], [x, 0, 5], [x, 6, 5], [x, 6, -5]], dtype=np.float64)
    return FinishZone(vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64))


def test_a_clean_lap_is_recorded_from_its_start_to_the_finish() -> None:
    recorder = LapRecorder(FINGERPRINT)
    # Joined mid-lap: nothing is kept until the race is restarted.
    assert _drive(recorder, [_frame(23_000 + 10 * n, 500.0 + n) for n in range(50)]) is None
    assert recorder.status.startswith("restart the race")
    lap = _drive(
        recorder,
        [_frame(-500, 0.0), _frame(0, 0.0)]
        + [_frame(100 * n, 2.0 * n) for n in range(1, 100)]
        + [_frame(10_000, 200.0, finished=True, end_time_ms=9_987)],
    )
    assert lap is not None and lap.time_ms == 9_987  # the game's own finish time
    assert lap.positions[0].tolist() == [0.0, 5.0, 0.0] and lap.positions[-1][0] == 200.0
    assert len(lap.positions) == 102 and recorder.status == "lap recorded"
    # The next lap needs another restart before it is recorded.
    assert recorder.add(_frame(10_100, 201.0)) is None


def test_laps_that_would_give_a_broken_line_are_thrown_away() -> None:
    recorder = LapRecorder(FINGERPRINT)
    start = [_frame(0, 0.0)] + [_frame(100 * n, 2.0 * n) for n in range(1, 60)]
    assert _drive(recorder, [*start, _frame(6_000, 120.0, respawns=1)]) is None
    assert "respawned" in recorder.status
    # Until a restart, even a finish does not count.
    assert recorder.add(_frame(6_100, 122.0, finished=True)) is None
    assert _drive(recorder, [*start, _frame(6_000, 400.0)]) is None and "jumped" in recorder.status
    assert _drive(recorder, [_frame(0, 0.0), _frame(900, 9.0, finished=True)]) is None
    assert "too short" in recorder.status
    # Another map's packets, and invalid ones, are not part of any lap.
    assert recorder.add(_frame(0, 0.0, map_uid_fingerprint=FINGERPRINT + 1)) is None
    assert recorder.add(_frame(0, 0.0, valid=False)) is None
    assert recorder.status == "waiting for a race on this map"
    # A new race (the timer went back) starts a new recording.
    lap = _drive(recorder, [*start, _frame(6_000, 120.0, finished=True, end_time_ms=6_000)])
    assert lap is not None and len(lap.positions) == 61


def test_the_finish_triggers_shape_ends_a_lap_the_game_does_not_end() -> None:
    gate = _gate(200.0)
    assert gate.distance((190.0, 3.0, 0.0)) == pytest.approx(10.0)
    assert gate.distance((200.0, 3.0, 9.0)) == pytest.approx(4.0)  # beside the gate
    assert gate.distance((203.0, 10.0, 9.0)) == pytest.approx((9 + 16 + 16) ** 0.5)
    frames = [_frame(0, 0.0)] + [_frame(100 * n, 2.0 * n) for n in range(1, 130)]
    lap = _drive(LapRecorder(FINGERPRINT, gate), frames)
    assert lap is not None and lap.positions[-1][0] == 198.0 and lap.time_ms == 9_900
    # Without the shape, a race that never says "finished" never ends.
    assert _drive(LapRecorder(FINGERPRINT), frames) is None
    # A start next to the finish does not count as crossing it ...
    near = [_frame(0, 199.0)] + [_frame(100 * n, 199.0 - 2.0 * n) for n in range(1, 80)]
    assert _drive(LapRecorder(FINGERPRINT, gate), near) is None
    # ... and in a race of two laps, lap 1 ends at the first crossing; the recording goes on
    # until the car is back on lap 1's road (tests/test_multilap_lap.py; until 2026-12-03 it
    # needed the whole race, the second crossing).
    two = FinishZone(gate.vertices, gate.triangles, crossings=2)
    out_and_back = (
        [_frame(0, 100.0)]
        + [_frame(100 * n, 100.0 + 2.0 * n) for n in range(1, 76)]  # through the gate to 250
        + [_frame(7_500 + 100 * n, 250.0 - 2.0 * n) for n in range(1, 60)]  # back through it
    )
    recorder = LapRecorder(FINGERPRINT, two)
    lap = _drive(recorder, out_and_back)
    assert lap is not None and lap.race_laps == 2 and recorder._crossings == 1
    assert lap.time_ms < 6_000 and lap.positions[lap.lap_end][0] <= 200.0
    assert lap.positions[-1][0] < 151.0  # back where lap 1 went in its first half
    assert _drive(LapRecorder(FINGERPRINT, gate), out_and_back).time_ms < 6_000


def test_the_capture_reads_telemetry_until_a_lap_is_done() -> None:
    from tmrl_speedrun.bridge.client import TelemetryDisconnected

    frames = (
        [_frame(0, 0.0)]
        + [_frame(100 * n, 2.0 * n) for n in range(1, 60)]
        + [_frame(6_000, 120.0, finished=True, end_time_ms=6_000)]
    )

    class Client:
        def __init__(self) -> None:
            self.connects, self.closed, self.queue = 0, 0, list(frames)

        def connect(self) -> None:
            self.connects += 1
            if self.connects == 1:
                raise TelemetryDisconnected("the plugin is not listening yet")

        def read(self) -> Any:
            if self.connects == 2 and len(self.queue) == 40:
                del self.queue[:25]  # the connection drops and 50 m of driving is missed
                raise TelemetryDisconnected("dropped")
            if not self.queue:
                raise TimeoutError
            return self.queue.pop(0)

        def close(self) -> None:
            self.closed += 1

    client = Client()
    laps: list[Any] = []
    notes: list[str] = []
    done = threading.Event()

    def got(lap: Any) -> None:
        laps.append(lap)
        done.set()

    capture = LiveLapCapture(
        LapRecorder(FINGERPRINT), got, notes.append, client=client, retry_s=0.01
    )
    capture.start()
    # After the gap the car is 50 m further on, so this lap is refused and none is reported.
    capture.join(timeout=0.5)
    assert not done.is_set() and "the car jumped" in " ".join(notes)
    assert notes[0].startswith("the game's telemetry plugin")
    client.queue = list(frames)  # the player restarts and drives it again
    assert done.wait(timeout=5.0)
    capture.join(timeout=5.0)
    assert not capture.is_alive() and client.closed >= 1
    assert len(laps) == 1 and laps[0].time_ms == 6_000 and notes[-1] == "lap recorded"
    # Stopping ends a capture that is still waiting.
    waiting = LiveLapCapture(
        LapRecorder(FINGERPRINT), got, notes.append, client=Client(), retry_s=0.01
    )
    waiting.start()
    waiting.stop()
    waiting.join(timeout=5.0)
    assert not waiting.is_alive() and len(laps) == 1


def test_a_recorded_lap_becomes_a_track(tmp_path: Path) -> None:
    project = tmp_path / "project"
    map_file = _map_file(tmp_path, "Hill Climb.Map.Gbx", "HillUid_1", "Hill Climb")
    positions = np.array([(float(x), 5.0, 0.0) for x in range(0, 301)], dtype=np.float64)
    trace = track_builder.LapTrace(
        map_uid="HillUid_1",
        positions=positions,
        checkpoints=np.zeros(len(positions), dtype=np.int64),
        finish_ms=31_500,
    )
    lines: list[str] = []
    track = track_builder.add_track_from_trace(
        trace,
        tracks_root=project / "tracks",
        project_root=project,
        map_path=map_file,
        progress=load_config(
            ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
        ).progress,
        name="Hill Climb",
        log=lines.append,
    )
    assert (track.id, track.source, track.length_m) == ("hill-climb", "live_telemetry_lap", 300.0)
    assert (track.reference_time_s, track.pb_seconds, track.episode_timeout_s) == (
        31.5, 31.5, 70.0,
    )  # fmt: skip
    assert tracks.read_track(project / "tracks", "hill-climb") == track
    line = Centerline.from_csv(project / track.centerline)
    assert line.total_length_m == pytest.approx(330.0)  # the road, then 30 m of run-out
    assert line.points[-1].tolist() == [330.0, 5.0, 0.0]
    text = (project / track.centerline).read_text(encoding="utf-8")
    assert "# source_kind=live_telemetry_lap" in text and "# contains_speed_or_inputs=false" in text
    assert "300 m of road, 0 checkpoints" in lines[0] and "100.0% of the way" in lines[1]
    unfinished = track_builder.LapTrace("HillUid_1", positions, trace.checkpoints, None)
    with pytest.raises(tracks.TrackError, match="did not reach the finish"):
        track_builder.add_track_from_trace(
            unfinished, tracks_root=project / "tracks", project_root=project,
            map_path=map_file, progress=load_config(
                ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
            ).progress, track_id="other",
        )  # fmt: skip
    assert lap_recorder.MIN_LAP_MS == 5_000


def test_a_live_lap_ends_at_the_finish_line_when_the_game_races_on() -> None:
    import dataclasses

    from tmrl_speedrun.lap_recorder import FinishAtLine

    @dataclasses.dataclass(frozen=True)
    class Frame:
        position: tuple[float, float, float]
        race_time_ms: int
        finished: bool = False
        end_time_ms: int = -1

    @dataclasses.dataclass(frozen=True)
    class Step:
        frame: Frame
        terminated: bool = False
        truncated: bool = False
        reason: str | None = None

    class Game:
        """A car at 90 m/s (4.5 m per decision) on a road whose finish is at x = 500. The
        game never ends the race, as with TICK attached."""

        def __init__(self, *, ends_itself_at: float | None = None) -> None:
            self.x, self.time_ms, self.neutral_calls, self.steps = 0.0, 0, 0, 0
            self.ends_itself_at = ends_itself_at
            self.extra = "kept"

        def reset(self, **options: Any) -> Step:
            self.x, self.time_ms = 0.0, 0
            return Step(Frame((0.0, 5.0, 0.0), 0))

        def step(self, requested: Any) -> Step:
            self.steps += 1
            self.x += 4.5
            self.time_ms += 50
            done = self.ends_itself_at is not None and self.x >= self.ends_itself_at
            frame = Frame((self.x, 5.0, 0.0), self.time_ms, finished=done)
            return Step(frame, terminated=done, reason="finish" if done else None)

        def neutral(self) -> None:
            self.neutral_calls += 1

    game = Game()
    lap = FinishAtLine(game, _gate(500.0))
    assert lap.extra == "kept"  # everything else is the game's own
    lap.reset(perform_restart=True, timeout_s=1.0)
    result = lap.step("go")
    while not result.terminated:
        assert game.neutral_calls == 0
        result = lap.step("go")
    # The gate is reached 2.5 m before its plane: at 497.5 m, between two decisions.
    assert result.reason == "finish" and result.frame.finished and game.neutral_calls == 1
    assert 495.0 <= game.x - 4.5 < 497.5 <= game.x
    assert result.frame.end_time_ms == pytest.approx(497.5 / 90.0 * 1000, abs=6)
    assert game.time_ms - 50 < result.frame.end_time_ms <= game.time_ms
    steps_taken = game.steps

    # A lap the game ends itself is passed through untouched.
    own = Game(ends_itself_at=300.0)
    passing = FinishAtLine(own, _gate(500.0))
    passing.reset()
    result = passing.step("go")
    while not result.terminated:
        result = passing.step("go")
    assert own.x < 310.0 and own.neutral_calls == 0 and result.frame.end_time_ms == -1
    # A restart begins a new lap: the same number of decisions to the line again.
    lap.reset(perform_restart=True, timeout_s=1.0)
    again = 0
    result = lap.step("go")
    while not result.terminated:
        again += 1
        result = lap.step("go")
    assert again + 1 == steps_taken - 0 and game.neutral_calls == 2
    # A finish right next to the start does not end the lap in its first seconds.
    near = Game()
    close = FinishAtLine(near, _gate(20.0))
    close.reset()
    assert not any(close.step("go").terminated for _ in range(60))  # 3 s, long past the gate


def test_a_map_the_game_downloaded_is_found_in_its_cache_and_kept(tmp_path: Path) -> None:
    cache = tmp_path / "Cache"
    cached = _map_file(cache, "191A990AC0F7.Map.Gbx", "ydHaoKk4H0nZ", "$s4 - Two Taps")
    _map_file(cache, "0BB1.Map.Gbx", "anotherMap", "Other")
    (cache / "0CC2.Texture.dds").write_bytes(b"not a map")
    assert game_map.find_cached_map("ydHaoKk4H0nZ", cache) == cached
    assert game_map.find_cached_map("neverPlayed", cache) is None
    assert game_map.find_cached_map("ydHaoKk4H0nZ", tmp_path / "missing") is None
    # The game may empty its cache, so the map is copied out under its UID.
    kept = game_map.keep_cached_map(cached, "ydHaoKk4H0nZ", tmp_path / "kept")
    assert kept == tmp_path / "kept" / "ydHaoKk4H0nZ.Map.Gbx"
    assert kept.read_bytes() == cached.read_bytes()
    assert game_map.map_identity(kept) == ("ydHaoKk4H0nZ", "4 - Two Taps")
    # Asked again, the copy is reused; a damaged copy is made again.
    stamp = kept.stat().st_mtime_ns
    assert game_map.keep_cached_map(cached, "ydHaoKk4H0nZ", tmp_path / "kept") == kept
    assert kept.stat().st_mtime_ns == stamp
    kept.write_bytes(b"cut short")
    game_map.keep_cached_map(cached, "ydHaoKk4H0nZ", tmp_path / "kept")
    assert kept.read_bytes() == cached.read_bytes()


def test_the_games_respawn_count_clearing_for_a_new_race_is_not_a_respawn() -> None:
    # The count of the race before can still be shown as the new race begins, then cleared.
    frames = [_frame(-500, 0.0, respawns=2), _frame(0, 0.0, respawns=2)]
    frames += [_frame(100 * n, 2.0 * n) for n in range(1, 60)]
    recorder = LapRecorder(FINGERPRINT)
    lap = _drive(recorder, [*frames, _frame(6_000, 120.0, finished=True, end_time_ms=5_990)])
    assert lap is not None and lap.time_ms == 5_990
    # A count that goes up during the lap is a respawn.
    again = LapRecorder(FINGERPRINT)
    assert _drive(again, [*frames, _frame(6_000, 120.0, respawns=1)]) is None
    assert "respawned" in again.status


def test_a_recording_attempt_leaves_a_trace_of_what_it_saw(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "trace.csv"
    frames = (
        [_frame(0, 0.0, sequence=1, race_state=1)]
        + [_frame(100 * n, 2.0 * n, sequence=1 + n, race_state=1) for n in range(1, 60)]
        + [_frame(6_000, 120.0, finished=True, end_time_ms=6_000, sequence=61, race_state=11)]
    )

    class Client:
        def __init__(self) -> None:
            self.queue = list(frames)

        def connect(self) -> None:
            pass

        def read(self) -> Any:
            if not self.queue:
                raise TimeoutError
            return self.queue.pop(0)

        def close(self) -> None:
            pass

    laps: list[Any] = []
    capture = LiveLapCapture(
        LapRecorder(FINGERPRINT), laps.append, lambda text: None, client=Client(),
        trace_path=path,
    )  # fmt: skip
    capture.start()
    capture.join(timeout=5.0)
    assert len(laps) == 1
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(lap_recorder.TRACE_COLUMNS)
    assert lines[1] == f"1,1,0,1000,-1,5,0.000,5.000,0.000,0,0,1,{FINGERPRINT}"
    assert lines[2] == "# after 1 packets: recording your lap"
    assert lines[-2] == f"61,1,6000,1000,6000,5,120.000,5.000,0.000,0,1,11,{FINGERPRINT}"
    assert lines[-1] == "# after 61 packets: lap recorded"
    assert len(lines) == 1 + 61 + 2
    # Without a path nothing is written and nothing is asked of a packet.
    silent = lap_recorder.CaptureTrace(None)
    silent.note("nothing")
    silent.frame(SimpleNamespace())
    silent.close()


def test_a_restart_that_moves_the_car_to_the_start_is_not_a_jump() -> None:
    # What the game really does at a restart: the new race's clock comes first, and the car
    # is put back on the start line a few packets later, hundreds of metres away.
    restart = [
        _frame(15_380, 834.0, start_time_ms=1_000),
        _frame(-130, 834.0, start_time_ms=17_000),
        _frame(-130, 834.0, start_time_ms=17_000),
        _frame(-120, 0.0, start_time_ms=17_000),
        _frame(0, 0.0, start_time_ms=17_000),
    ]
    driving = [_frame(100 * n, 2.0 * n, start_time_ms=17_000) for n in range(1, 60)]
    end = _frame(6_000, 120.0, start_time_ms=17_000, finished=True, end_time_ms=5_990)
    recorder = LapRecorder(FINGERPRINT)
    lap = _drive(recorder, [*restart, *driving, end])
    assert lap is not None and lap.time_ms == 5_990
    # The line begins on the start, not where the car stood before the restart.
    assert lap.positions[0].tolist() == [0.0, 5.0, 0.0] and lap.positions[-1][0] == 120.0
    assert float(np.linalg.norm(np.diff(lap.positions, axis=0), axis=1).max()) <= 2.0
    # The same move once the lap is under way is still a jump.
    late = LapRecorder(FINGERPRINT)
    jump = _frame(3_100, 400.0, start_time_ms=17_000)
    assert _drive(late, [*restart, *driving[:30], jump]) is None
    assert "jumped" in late.status
