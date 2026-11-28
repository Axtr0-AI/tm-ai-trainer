"""Three fixes from the code check of 2026-11-27 that the live trainer got and download 0.5
did not, ported back (report items 111, 114 and 45):

* A lap is replayed for up to 60 s after its last input change, not 10 s, so a lap (or a
  PB read from the game's replay) held at full throttle to the finish is no longer refused.
* The track builder takes the finish trigger the lap went through: the one whose surface is
  nearest where it ended, not the one whose middle is.
* The learner's port takes at most MAX_CAR_MESSAGE_BYTES in one car message, and once a
  message has begun the rest must come within CAR_MESSAGE_TIMEOUT_S; a car may still be
  quiet between messages for as long as it likes.

No simulator and no graphics card: made-up gyms, triggers and replays, and a learner's port
on this PC's loopback.
"""

from __future__ import annotations

import inspect
import socket
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun import shared_learner, track_builder
from tmrl_speedrun.lap_recorder import FinishZone, finish_gates
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.shared_learner import LearnerServer

# --------------------------------------------------------------------------------------
# Item 111: a lap held without input changes for its last 10 s or more
# --------------------------------------------------------------------------------------


class _Sample:
    def __init__(self, tick: int, finish_at: int) -> None:
        self.finished = tick >= finish_at
        self.vehicle = SimpleNamespace(position=(float(max(tick, 0)), 1.0, 2.0))
        self.race = SimpleNamespace(checkpoints_taken=0, race_time_ms=tick * 10)


class _Gym:
    """A gym whose car moves 1 m a tick along x and finishes at tick ``finish_at``."""

    def __init__(self, finish_at: int) -> None:
        self.map = SimpleNamespace(map_uid="Uid_1", lap_count=1, waypoints=[])
        self.tick = -1
        self.finish_at = finish_at

    @property
    def next_tick(self) -> int:
        return self.tick + 1

    def reset(self, seed: int = 0) -> _Sample:
        return _Sample(self.tick, self.finish_at)

    def step(self, ticks: int, actions: Any) -> _Sample:
        self.tick += 1
        return _Sample(self.tick, self.finish_at)

    def close(self) -> None:
        pass


def _client(gym: _Gym) -> Any:
    session = SimpleNamespace(connect=lambda groups: gym, close=lambda: None)
    return SimpleNamespace(open_map=lambda path: session)


def test_a_lap_with_no_input_change_in_its_last_10_s_is_replayed_to_the_finish(
    tmp_path: Path,
) -> None:
    tickgym = pytest.importorskip("tickgym")
    map_file = tmp_path / "x.Map.Gbx"
    map_file.write_bytes(b"map")
    lap = (tickgym.Action.accelerate(0),)  # pressed at the start and held to the finish
    # The finish 15 s after the last input change: cut off and refused before (10 s).
    trace = track_builder.replay_lap(map_file, lap, client=_client(_Gym(finish_at=1_500)))
    assert trace.finish_ms == 15_000
    assert track_builder.REPLAY_TAIL_TICKS == 6_000  # 60 s at 100 ticks a second
    # A lap that never finishes still ends, and counts as unfinished.
    stuck = _Gym(finish_at=10**9)
    unfinished = track_builder.replay_lap(map_file, lap, client=_client(stuck))
    assert unfinished.finish_ms is None
    assert stuck.tick == track_builder.REPLAY_TAIL_TICKS


def test_a_pb_replay_held_to_the_finish_is_replayed_to_its_own_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PB path: the game's replay keeps only input changes, so a PB whose last 15 s
    are held at full throttle has its last input at the start of those 15 s."""

    pytest.importorskip("tickgym")
    from test_replay_file import UID, _replay

    map_file = tmp_path / "Test.Map.Gbx"
    map_file.write_bytes(b'GBX....<ident uid="' + UID.encode() + b'" name="Test Map" author="x"/>')
    pb_file = tmp_path / "me_Test_PersonalBest_TimeAttack.Replay.Gbx"
    pb = _replay(pb_file, [(0, 1, 0)], best_ms=15_000)
    actions = track_builder.read_lap_inputs(pb, map_path=map_file, log=lambda _text: None)
    trace = track_builder.replay_lap(map_file, actions, client=_client(_Gym(finish_at=1_500)))
    assert trace.finish_ms == 15_000  # the replay's own time
    # With the old 10 s tail the same PB was cut off and refused.
    monkeypatch.setattr(track_builder, "REPLAY_TAIL_TICKS", 1_000)
    cut = track_builder.replay_lap(map_file, actions, client=_client(_Gym(finish_at=1_500)))
    assert cut.finish_ms is None


# --------------------------------------------------------------------------------------
# Item 114: the finish trigger a lap reached is the one it went through
# --------------------------------------------------------------------------------------


def _disc(centre: tuple[float, float, float], axis: int, radius: float = 13.0) -> Any:
    """A finish trigger: a flat disc facing along ``axis``, as a fan of triangles."""

    ring = []
    for step in range(12):
        angle = 2 * np.pi * step / 12
        offset = [0.0, 0.0, 0.0]
        offset[(axis + 1) % 3] = radius * float(np.cos(angle))
        offset[(axis + 2) % 3] = radius * float(np.sin(angle))
        ring.append([centre[i] + offset[i] for i in range(3)])
    vertices = np.array([list(centre), *ring], dtype=np.float64)
    triangles = np.array([[0, 1 + i, 1 + (i + 1) % 12] for i in range(12)], dtype=np.int64)
    return vertices, triangles


def _wall(x0: float, x1: float, z: float, top: float = 8.0) -> tuple[Any, Any]:
    """A finish standing across the z axis, from x0 to x1, as two triangles."""

    vertices = np.array([[x0, 0.0, z], [x1, 0.0, z], [x1, top, z], [x0, top, z]])
    return vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)


def _zone(*parts: tuple[Any, Any]) -> FinishZone:
    vertices, triangles, offset = [], [], 0
    for part_vertices, part_triangles in parts:
        vertices.append(part_vertices)
        triangles.append(part_triangles + offset)
        offset += len(part_vertices)
    return FinishZone(np.concatenate(vertices), np.concatenate(triangles))


def test_the_finish_a_lap_reached_is_the_one_it_went_through() -> None:
    # A wide finish the lap goes through 30 m to the side of its middle, and a small
    # trigger beside the road 5.5 m from where the lap ended, which it never touched.
    wide = _wall(-40.0, 40.0, 0.0)
    small = _disc((-30.0, 1.0, 6.0), axis=2, radius=2.0)
    zone = _zone(wide, small)
    end = np.array([-30.0, 1.0, 0.5])
    assert zone.distance(tuple(end.tolist())) == pytest.approx(0.5)
    gate = track_builder.finish_gate_reached(zone, end)
    assert gate is not None and gate.centre.tolist() == pytest.approx([0.0, 4.0, 0.0])
    # By the middles alone (the rule before) the small trigger would have been taken.
    nearest_middle = min(finish_gates(zone), key=lambda g: float(np.linalg.norm(g.centre - end)))
    assert nearest_middle.centre.tolist() == pytest.approx([-30.0, 1.0, 6.0])
    # Where the lap ends nearest the middle of the trigger it went through, as before.
    far = _disc((-300.0, 5.0, 0.0), axis=0)
    near = _disc((0.0, 5.0, 12.0), axis=2)
    both = _zone(near, far)
    reached = track_builder.finish_gate_reached(both, (12.0, 5.0, 8.64))
    assert reached is not None and reached.centre.tolist() == pytest.approx([0.0, 5.0, 12.0])
    empty = FinishZone(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    assert track_builder.finish_gate_reached(empty, end) is None


def test_a_lap_ending_on_the_seam_of_two_triggers_is_decided_by_their_middles() -> None:
    # Two triggers side by side, touching at x = -10; the lap ends on the seam, nearer the
    # middle of the left one (x = -25) than of the wider right one (x = 15).
    for left_first in (True, False):
        parts = [_wall(-40.0, -10.0, 0.0), _wall(-10.0, 40.0, 0.0)]
        zone = _zone(*(parts if left_first else parts[::-1]))
        gate = track_builder.finish_gate_reached(zone, (-10.0, 3.0, 0.0))
        assert gate is not None and gate.centre.tolist() == pytest.approx([-25.0, 4.0, 0.0])


def test_each_trigger_keeps_the_gate_finish_gates_gives_it() -> None:
    zone = _zone(_wall(-40.0, -10.0, 0.0), _wall(-10.0, 20.0, 0.0), _disc((300.0, 5.0, 0.0), 0))
    triggers = track_builder._finish_triggers(zone)
    gates = finish_gates(zone)
    assert len(triggers) == len(gates) == 3
    for (gate, own), expected in zip(triggers, gates, strict=True):
        assert np.allclose(gate.centre, expected.centre)
        assert np.allclose(np.abs(gate.normal), np.abs(expected.normal))
        assert gate.radius_m == pytest.approx(expected.radius_m)
        assert len(own.triangles) in (2, 12)


# --------------------------------------------------------------------------------------
# Item 45: the learner's port refuses oversized and stalled car messages
# --------------------------------------------------------------------------------------


def _rows(count: int, *, start: int = 0) -> list[Any]:
    """Rows as a car's spool packs them (``RowSpool.take`` reads only these fields)."""

    rng = np.random.default_rng(start)
    return [
        SimpleNamespace(
            observation=rng.normal(size=8).astype(np.float32),
            action=(float(rng.uniform(-1, 1)), 1.0, 0.0),
            reward=float(index),
            next_observation=rng.normal(size=8).astype(np.float32),
            terminated=False,
            truncated=False,
            components=dict.fromkeys(REWARD_COMPONENTS, 0.1),
            n_steps=1,
        )
        for index in range(start, start + count)
    ]


def _wait_for(condition: Any, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def _closed_by_server(sock: socket.socket, seconds: float = 5.0) -> bool:
    sock.settimeout(seconds)
    try:
        return sock.recv(1) == b""
    except TimeoutError:
        return False  # still open when it should have been ended
    except OSError:
        return True  # reset by the server


def test_the_learners_port_refuses_oversized_and_stalled_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shared_learner, "CAR_MESSAGE_TIMEOUT_S", 0.3)
    server = LearnerServer()
    header = shared_learner._HEADER
    try:
        # More than any car sends: the connection is ended at once, before room is made.
        big = socket.create_connection((server.host, server.port), timeout=2.0)
        big.sendall(header.pack(shared_learner.TAG_ROWS, shared_learner.MAX_CAR_MESSAGE_BYTES + 1))
        assert _closed_by_server(big)
        big.close()

        # A message begun and never finished: ended once its rest is late.
        stalled = socket.create_connection((server.host, server.port), timeout=2.0)
        stalled.sendall(header.pack(shared_learner.TAG_ROWS, 1_000) + b"x" * 10)
        began = time.monotonic()
        assert _closed_by_server(stalled)
        assert time.monotonic() - began < 4.0
        stalled.close()

        # A car quiet between messages for longer than that keeps its connection.
        link = shared_learner.RemoteLearnerLink(
            Path("."), "lg-m01", address=(server.host, server.port)
        )
        link.send(_rows(10))
        assert link.flush()
        assert _wait_for(lambda: len(server._chunks) == 1)
        time.sleep(0.8)
        link.send(_rows(10, start=10))
        assert link.flush() and _wait_for(lambda: len(server._chunks) == 2)
        assert link.failures == 0 and server.connections == 3
        link.close()
    finally:
        server.close()


def test_a_message_read_keeps_its_limits_and_the_sockets_own_wait() -> None:
    sender, reader = socket.socketpair()
    try:
        reader.settimeout(5.0)
        # Up to the limit is taken, and the socket's own wait is put back afterwards.
        shared_learner.send_message(sender, b"ROWS", b"12345678")
        assert shared_learner.read_message(reader, max_bytes=8, rest_timeout_s=1.0) == (
            b"ROWS",
            b"12345678",
        )
        assert reader.gettimeout() == 5.0
        shared_learner.send_message(sender, b"ROWS", b"123456789")
        with pytest.raises(ConnectionError, match="larger than any real one"):
            shared_learner.read_message(reader, max_bytes=8)
    finally:
        sender.close()
        reader.close()
    # The cars read the learner's driver with the larger limit and no extra wait, as before.
    assert shared_learner.MAX_MESSAGE_BYTES > shared_learner.MAX_CAR_MESSAGE_BYTES
    defaults = inspect.signature(shared_learner.read_message).parameters
    assert defaults["max_bytes"].default == shared_learner.MAX_MESSAGE_BYTES
    assert defaults["rest_timeout_s"].default is None
