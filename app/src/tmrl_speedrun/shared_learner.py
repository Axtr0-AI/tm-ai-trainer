"""One learner for many gyms.

A league car normally learns in its own process, one small update at a time on one CPU core.
With a shared learner the cars only drive: each sends the rows it would have put in its own
replay to one learner process, and takes that learner's newest driver before every lap. The
learner can then run on the GPU with batches far larger than a single car could use.

The cars and the learner talk over a localhost socket, because the gyms run on Windows and
the GPU build of PyTorch in WSL: Windows reaches a server inside WSL through 127.0.0.1 at
several hundred megabytes a second, while files passed through the shared folder manage
about fifteen. The learner listens on 127.0.0.1 only and writes its port to
``learner-address.json`` in the league's folder, next to:

    learner-status.json     what the learner is doing
    learner-console.log     its log
    learner-state.pt        its full state, saved every two minutes and when it stops
    learner-state.bak.pt    the state of the save before, read when the newest will not load
    learner-state.broken.pt a newest state that would not load, kept for a look

A car sends rows without waiting for an answer and asks for a driver newer than the one it
has. If the learner is not there yet, the car keeps its last rows and drives on.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import shutil
import socket
import struct
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.card_replay import CardReplayBuffer, join_card_batches, stored_rows
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.forever_files import atomic_json, replace_file, retry_while_busy
from tmrl_speedrun.kill_blocks import (
    KillBlock,
    KillBlockError,
    kill_blocks_from_json,
    laps_still_allowed,
)
from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer, concatenate_replay_batches
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.safe_load import load_state

ADDRESS_FILE = "learner-address.json"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
LEARNER_STATUS_FILE = "learner-status.json"
LEARNER_STATE_FILE = "learner-state.pt"
# The state of the save before the newest, kept as the cars keep theirs: a power cut or a
# crash of the PC just after a save can leave the newest file unreadable.
LEARNER_STATE_BACKUP_FILE = "learner-state.bak.pt"
# Where a newest save that would not load is put when the learner starts from the backup
# instead: kept for a look, and out of the way, so the next save does not make it the backup.
LEARNER_STATE_BROKEN_FILE = "learner-state.broken.pt"
LEARNER_LOG_FILE = "learner-console.log"
LEARNER_STOP_FILE = "learner-stop"
REPLAY_CACHE_META = "replay.json"
CHUNK_FIELDS = (
    "observations",
    "actions",
    "rewards",
    "next_observations",
    "terminated",
    "truncated",
    "n_steps",
    "reward_components",
)
SPOOL_ROWS = 4_000  # a car sends what it has at the end of each lap, or sooner at this many
# ... at least: a car's spool holds a whole race (``race_spool_rows``), so that a lap that
# reached the finish goes to the learner in one piece, tagged as one, however long it is.
# A race's rows beyond its decisions: the n-step tail, and some to spare.
SPOOL_SPARE_ROWS = 256
# What a row takes in a message beyond its two observations (actions, reward, its parts,
# flags, a PPO car's columns), generously.
ROW_EXTRA_BYTES = 256
PENDING_CHUNKS = 64  # what a car keeps while the learner cannot be reached
SERVER_CHUNKS = 4_096  # what the learner holds unread before the oldest is dropped
DEFAULT_BATCH_SIZE = 4_096
# The learner is the only place its critics live, so it saves them this often: a learner
# that is ended from outside (the PC sleeping, a closed window) never reaches its last save.
SAVE_EVERY_S = 120.0
# A learner that starts from a trained driver holds this many rows before its first update.
# Its critics are already good; a few thousand rows from one moment of driving would pull
# them, and then the driver, towards that moment alone. (Never more than the replay holds:
# ``warm_start_rows``.)
WARM_START_ROWS = 200_000
# A packaged champion with no replay rows comes from a run that kept none of its own
# driving, most likely a car of a league with a shared learner, whose critics never learned.
# A new league's learner starting from one teaches only its critics for this many updates
# first, unless it was given a warm-up of its own (the documented one for a changed reward).
SOURCE_CRITIC_WARMUP_UPDATES = 20_000
# How long a car waits for the learner's first driver before it gives up.
FIRST_DRIVER_WAIT_S = 300.0
DEFAULT_CAPACITY = 3_000_000
# A saved replay goes back onto the graphics card this many rows at a time (about 0.4 GB).
CARD_LOAD_ROWS = 250_000
LOCALHOST = "127.0.0.1"
CONNECT_TIMEOUT_S = 2.0
MESSAGE_TIMEOUT_S = 10.0
MAX_MESSAGE_BYTES = 512 * 1024 * 1024
# What the learner takes from a car in one message (code check of 2026-11-27, item 45). A
# car's largest is a test lap that reached the finish plus what it had not sent yet: some
# thousands of rows, a few tens of megabytes even with sight rays or a PPO car's extra
# columns. Anything larger is not a car's, and its room is never set aside (the drivers the
# cars read back are still allowed MAX_MESSAGE_BYTES).
MAX_CAR_MESSAGE_BYTES = 128 * 1024 * 1024
# Once a car's message has begun, the rest must come within this long: a car sends each
# message whole at once. Between messages a car may be quiet for as long as it likes (a
# long test block, a pause), so there is no limit on that wait.
CAR_MESSAGE_TIMEOUT_S = 60.0
TAG_ROWS, TAG_SYNC, TAG_ACTOR, TAG_NONE = b"ROWS", b"SYNC", b"ACTR", b"NONE"
# The rows of one lap that reached the finish. They go into the replay like any others and
# are also kept apart: while finishes are rare, the ring would push the few there are out
# within minutes, and the learner would forget that the finish pays.
TAG_FINISHED = b"WINS"
DEFAULT_FINISHED_CAPACITY = 200_000
# At most this share of a batch is drawn from the finished laps ...
FINISHED_SHARE = 0.10
# ... and no more than one row for every this many kept, so a single finished lap is not
# learned by heart.
FINISHED_ROWS_PER_DRAW = 50
# The league's champion record. Written once a driver finishes every lap of a test.
CHAMPION_RECORD_FILE = "league-best.json"
# Where a league keeps the champion and fastest lap it had before the map's kill
# blocks changed (``forever_league.set_aside_records``).
SET_ASIDE_FOLDER = "before-new-blocks"
FINISHED_PREFIX = "finished-"
FINISHED_META = "finished.json"
# Once the store of finished laps is full, finishes are no longer rare and the store is
# hundreds of megabytes: while the learner runs it is then written at most this often (and
# always at its last save), not at every two-minute save. Until it is full, every save that
# has a new lap to keep writes it.
FINISHED_SAVE_EVERY_S = 30 * 60.0
LAP_TIME_FIELD = "lap_ms"
# Marks a finished race taken up at a saved point (practice): its time is an estimate (the
# middle lap's time to where it began, plus what was driven), so it never sets the fastest
# lap the store of finished laps is gated by. Older cars send no such mark.
PRACTICE_FIELD = "practice"
# Once the buffer of finished laps is full, only laps within this share of the fastest lap
# seen go into it. While finishes are rare every one is kept; once every lap finishes, the
# buffer would otherwise just hold the last half minute of driving, and a lap that found a
# faster way would be gone again before it was learned from.
FAST_LAP_MARGIN = 0.01
# With no rows from any car for this long (TICK went away, every car stopped) the learner
# stops updating until rows come again. On 2026-12-04 it made about 4,000 updates on the
# same rows while every car was down.
IDLE_WITHOUT_ROWS_S = 90.0


def champion_finishes_all(record_file: Path) -> bool:
    """Whether the league has a champion that finished every lap it was timed on. A
    champion that finishes more laps than the one before it is promoted even when it
    misses some (2026-12-04); until one finishes them all the learner keeps exploring. A
    record from before that rule has no ``finished_all`` and always finished them all."""

    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return record_file.is_file()  # half-written: as before, the file is what counts
    return not isinstance(record, dict) or record.get("finished_all", True) is not False


def race_spool_rows(
    race_limit_s: float, decisions_per_s: float, n_step: int, observation_dim: int
) -> int:
    """How many rows a car's spool takes before it sends them in the middle of a race:
    every row a race can make (its decisions, its n-step tail and some to spare), so that
    a lap that reached the finish is sent whole, as one finished lap, at its end. With
    SPOOL_ROWS (4,000) a race over 200 s was sent in pieces, and only its last piece was
    kept apart as a finished lap. Never fewer than SPOOL_ROWS, and never so many that one
    message would carry more than half of what the learner takes from a car
    (MAX_CAR_MESSAGE_BYTES): only a race of about an hour comes near that."""

    rows = int(np.ceil(max(0.0, race_limit_s) * max(0.0, decisions_per_s)))
    rows += max(0, int(n_step)) + SPOOL_SPARE_ROWS
    row_bytes = 8 * max(1, int(observation_dim)) + ROW_EXTRA_BYTES
    most = (MAX_CAR_MESSAGE_BYTES // 2) // row_bytes
    return max(SPOOL_ROWS, min(rows, most))


def keeps_finished_lap(lap_ms: int | None, fastest_ms: int | None, *, buffer_full: bool) -> bool:
    """Whether a finished lap goes into the buffer of laps kept apart."""

    if not buffer_full or lap_ms is None or fastest_ms is None:
        return True
    return lap_ms <= fastest_ms * (1.0 + FAST_LAP_MARGIN)


def finished_rows_per_batch(kept: int, batch_size: int, share: float = FINISHED_SHARE) -> int:
    """How many rows of a batch come from the finished laps, given how many are kept."""

    return max(0, min(int(batch_size * share), kept // FINISHED_ROWS_PER_DRAW))


_HEADER = struct.Struct("<4sI")
_VERSION = struct.Struct("<i")


def _receive(sock: socket.socket, size: int) -> bytes:
    buffer = bytearray(size)
    view = memoryview(buffer)
    received = 0
    while received < size:
        count = sock.recv_into(view[received:])
        if count == 0:
            raise ConnectionError("the other side closed the connection")
        received += count
    return bytes(buffer)


def send_message(sock: socket.socket, tag: bytes, payload: bytes = b"") -> None:
    sock.sendall(_HEADER.pack(tag, len(payload)) + payload)


def read_message(
    sock: socket.socket,
    *,
    max_bytes: int = MAX_MESSAGE_BYTES,
    rest_timeout_s: float | None = None,
) -> tuple[bytes, bytes]:
    """One message: its tag and what it carries. ``max_bytes`` is the most it may carry;
    with ``rest_timeout_s`` the rest must come within that long once its header has come
    (the wait for the header itself is the socket's own)."""

    tag, size = _HEADER.unpack(_receive(sock, _HEADER.size))
    if size > max_bytes:
        raise ConnectionError(f"message of {size} bytes is larger than any real one")
    if not size:
        return tag, b""
    if rest_timeout_s is None:
        return tag, _receive(sock, size)
    before = sock.gettimeout()
    sock.settimeout(rest_timeout_s)
    try:
        return tag, _receive(sock, size)
    finally:
        sock.settimeout(before)


# --------------------------------------------------------------------------------------
# Rows: car -> learner
# --------------------------------------------------------------------------------------


class RowSpool:
    """Collects a car's replay rows and packs them for the learner."""

    def __init__(
        self,
        *,
        component_names: Sequence[str] = REWARD_COMPONENTS,
        max_rows: int = SPOOL_ROWS,
    ) -> None:
        self.component_names = tuple(component_names)
        self.max_rows = max_rows
        self._rows: list[Any] = []

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, rows: Sequence[Any]) -> None:
        self._rows.extend(rows)

    def take(self, lap_ms: int | None = None, *, practice: bool = False) -> bytes | None:
        """Everything collected so far as one packed chunk; ``None`` when there is nothing.
        ``lap_ms`` is the lap time, when the rows are one lap that reached the finish;
        ``practice`` says that lap was taken up at a saved point."""

        if not self._rows:
            return None
        rows, self._rows = self._rows, []
        chunk: dict[str, Any] = {} if lap_ms is None else {LAP_TIME_FIELD: np.int64(lap_ms)}
        if practice and lap_ms is not None:
            chunk[PRACTICE_FIELD] = np.bool_(True)
        chunk |= {
            "observations": np.asarray([row.observation for row in rows], dtype=np.float32),
            "actions": np.asarray([row.action for row in rows], dtype=np.float32),
            "rewards": np.asarray([row.reward for row in rows], dtype=np.float32),
            "next_observations": np.asarray(
                [row.next_observation for row in rows], dtype=np.float32
            ),
            "terminated": np.asarray([row.terminated for row in rows], dtype=np.bool_),
            "truncated": np.asarray([row.truncated for row in rows], dtype=np.bool_),
            "n_steps": np.asarray([row.n_steps for row in rows], dtype=np.uint8),
            "reward_components": np.asarray(
                [[row.components[name] for name in self.component_names] for row in rows],
                dtype=np.float32,
            ),
        }
        if all(getattr(row, "log_prob", None) is not None for row in rows):
            # A PPO car's rows (algorithms/ppo.py): what the learner needs to work out each
            # action's probability again, and which driver drew it. Other rows carry none.
            chunk |= {
                "log_probs": np.asarray([row.log_prob for row in rows], dtype=np.float32),
                "driver_versions": np.asarray([row.driver_version for row in rows], dtype=np.int64),
                "steering_latents": np.asarray(
                    [row.steering_latent for row in rows], dtype=np.float32
                ),
            }
        packed = io.BytesIO()
        np.savez(packed, **chunk)  # type: ignore[arg-type]
        return packed.getvalue()


# The extra columns of a PPO car's chunk (algorithms/ppo.py PPO_FIELDS).
PPO_CHUNK_FIELDS = ("log_probs", "driver_versions", "steering_latents")


def read_chunk(packed: bytes) -> dict[str, NDArray[Any]]:
    with np.load(io.BytesIO(packed)) as data:
        chunk = {name: np.asarray(data[name]) for name in CHUNK_FIELDS}
        chunk |= {name: np.asarray(data[name]) for name in PPO_CHUNK_FIELDS if name in data.files}
        return chunk


def chunk_lap_ms(packed: bytes) -> int | None:
    """The lap time a chunk of one finished lap carries, if it carries one."""

    with np.load(io.BytesIO(packed)) as data:
        return int(data[LAP_TIME_FIELD]) if LAP_TIME_FIELD in data.files else None


def chunk_is_practice(packed: bytes) -> bool:
    """Whether a chunk's finished lap was taken up at a saved point (its time an estimate)."""

    with np.load(io.BytesIO(packed)) as data:
        return PRACTICE_FIELD in data.files and bool(data[PRACTICE_FIELD])


def rows_over_horizon(chunk: dict[str, NDArray[Any]], max_n_steps: int | None) -> int:
    """How many of a chunk's rows look further ahead than ``max_n_steps`` decisions."""

    if max_n_steps is None:
        return 0
    return int(np.count_nonzero(np.asarray(chunk["n_steps"]) > max_n_steps))


def add_chunk(
    replay: ReplayBuffer | CardReplayBuffer,
    chunk: dict[str, NDArray[Any]],
    *,
    max_n_steps: int | None = None,
) -> int:
    """Put a chunk's rows into the replay ring at once; returns how many went in.

    Rows holding a value that is not a number are left out, as ``ReplayBuffer.add`` would
    refuse them one by one. With ``max_n_steps`` (the recipe's n-step return), so are rows
    whose return looks further ahead: the update refuses a batch holding one, so a single
    such row would end the learner, and since it saves its replay again, at every restart.
    """

    observations = np.asarray(chunk["observations"], dtype=replay.storage_dtype)
    next_observations = np.asarray(chunk["next_observations"], dtype=replay.storage_dtype)
    actions = np.asarray(chunk["actions"], dtype=np.float32)
    rewards = np.asarray(chunk["rewards"], dtype=np.float32)
    components = np.asarray(chunk["reward_components"], dtype=np.float32)
    count = len(rewards)
    if (
        observations.shape != (count, replay.observation_dim)
        or next_observations.shape != (count, replay.observation_dim)
        or actions.shape != (count, replay.action_dim)
        or components.shape != (count, len(replay.component_names))
        or any(len(chunk[name]) != count for name in ("terminated", "truncated", "n_steps"))
    ):
        raise ValueError("replay chunk does not match the learner's shapes")
    good = (
        np.isfinite(observations).all(axis=1)
        & np.isfinite(next_observations).all(axis=1)
        & np.isfinite(actions).all(axis=1)
        & np.isfinite(rewards)
        & np.isfinite(components).all(axis=1)
        & (np.asarray(chunk["n_steps"]) >= 1)
    )
    if max_n_steps is not None:
        good &= np.asarray(chunk["n_steps"]) <= max_n_steps
    keep = np.flatnonzero(good)[-replay.capacity :]
    count = len(keep)
    if count == 0:
        return 0
    slots = (replay.position + np.arange(count)) % replay.capacity
    rows: dict[str, NDArray[Any]] = {
        "observations": observations[keep],
        "next_observations": next_observations[keep],
        "actions": actions[keep],
        "rewards": rewards[keep],
        "terminated": np.asarray(chunk["terminated"], dtype=np.bool_)[keep],
        "truncated": np.asarray(chunk["truncated"], dtype=np.bool_)[keep],
        "n_steps": np.asarray(chunk["n_steps"], dtype=np.uint8)[keep],
        "reward_components": components[keep],
    }
    if isinstance(replay, CardReplayBuffer):
        replay.put_rows(slots, rows)  # a ring kept on the graphics card (card_replay.py)
    else:
        for name, values in rows.items():
            getattr(replay, name)[slots] = values
    replay.position = int((replay.position + count) % replay.capacity)
    replay.size = min(replay.size + count, replay.capacity)
    replay.total_inserted += count
    return count


def newest_spans(size: int, position: Any, keep: int) -> list[tuple[int, int]]:
    """The (start, stop) spans of a saved ring's newest ``keep`` rows, oldest first. A ring
    that had come round (``position`` inside it) has its oldest rows from ``position`` on;
    a save that does not say where it had come to (up to version 0.5) is taken in order."""

    if isinstance(position, int) and not isinstance(position, bool) and 0 < position < size:
        order = [(position, size), (0, position)]
    else:
        order = [(0, size)]
    spans: list[tuple[int, int]] = []
    left = max(0, int(keep))
    for start, stop in reversed(order):
        if left <= 0:
            break
        take = min(left, stop - start)
        spans.append((stop - take, stop))
        left -= take
    return spans[::-1]


def save_rows(path: Path, replay: ReplayBuffer | CardReplayBuffer, name: str) -> None:
    """Write one column of a replay's rows as a NumPy file. A ring in RAM is written
    straight from its own memory; one on the graphics card a piece at a time, so that a
    column of gigabytes is never all in RAM at once on its way to the disk."""

    if not isinstance(replay, CardReplayBuffer) or replay.size <= CARD_LOAD_ROWS:
        np.save(path, stored_rows(replay, name))
        return
    column = getattr(replay, name)
    size = replay.size
    first = column[:CARD_LOAD_ROWS].cpu().numpy()
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype=first.dtype, shape=(size, *first.shape[1:])
    )
    try:
        out[: len(first)] = first
        for start in range(len(first), size, CARD_LOAD_ROWS):
            stop = min(size, start + CARD_LOAD_ROWS)
            out[start:stop] = column[start:stop].cpu().numpy()
        out.flush()
    finally:
        del out


# --------------------------------------------------------------------------------------
# The link: a server in the learner, a client in each car
# --------------------------------------------------------------------------------------


class LearnerServer:
    """Listens on localhost for the cars: takes their rows and hands out the driver."""

    def __init__(
        self, host: str = LOCALHOST, port: int = 0, *, max_chunks: int = SERVER_CHUNKS
    ) -> None:
        self._socket = socket.create_server((host, port))
        self.host, self.port = self._socket.getsockname()[:2]
        self._chunks: deque[tuple[bytes, bool]] = deque(maxlen=max_chunks)
        self._actor: tuple[int, bytes] = (0, b"")
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._open: set[socket.socket] = set()
        self.connections = 0
        self.dropped_chunks = 0
        threading.Thread(target=self._accept, name="learner-accept", daemon=True).start()

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                connection, _address = self._socket.accept()
            except OSError:
                return
            self.connections += 1
            threading.Thread(
                target=self._serve, args=(connection,), name="learner-car", daemon=True
            ).start()

    def _serve(self, connection: socket.socket) -> None:
        with self._lock:
            self._open.add(connection)
        try:
            self._talk(connection)
        finally:
            with self._lock:
                self._open.discard(connection)

    def _talk(self, connection: socket.socket) -> None:
        with connection:
            with contextlib.suppress(OSError):
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                while not self._closed.is_set():
                    # A car's message: at most MAX_CAR_MESSAGE_BYTES, and once begun, whole
                    # within CAR_MESSAGE_TIMEOUT_S (a timeout is an OSError: the connection
                    # ends below). The wait for its next message has no limit.
                    tag, payload = read_message(
                        connection,
                        max_bytes=MAX_CAR_MESSAGE_BYTES,
                        rest_timeout_s=CAR_MESSAGE_TIMEOUT_S,
                    )
                    if tag in (TAG_ROWS, TAG_FINISHED):
                        with self._lock:
                            if len(self._chunks) == self._chunks.maxlen:
                                self.dropped_chunks += 1  # the oldest goes to make room
                            self._chunks.append((payload, tag == TAG_FINISHED))
                    elif tag == TAG_SYNC:
                        (have,) = _VERSION.unpack(payload)
                        with self._lock:
                            version, packed = self._actor
                        if version > have and packed:
                            send_message(connection, TAG_ACTOR, packed)
                        else:
                            send_message(connection, TAG_NONE)
                    else:
                        return
            except (OSError, ConnectionError, struct.error):
                return  # the car went away; it reconnects when it is back

    def set_actor(self, version: int, packed: bytes) -> None:
        with self._lock:
            self._actor = (version, packed)

    def take_chunks(self) -> list[tuple[bytes, bool]]:
        """Every chunk received since the last call, each with whether it is a lap that
        reached the finish."""

        with self._lock:
            chunks = list(self._chunks)
            self._chunks.clear()
        return chunks

    def close(self) -> None:
        """Stop listening and end every car's connection, so none sends into nothing."""

        self._closed.set()
        with contextlib.suppress(OSError):
            self._socket.close()
        with self._lock:
            connections = list(self._open)
        for connection in connections:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                connection.close()


def read_address(root: Path) -> tuple[str, int] | None:
    """Where a league's learner listens, once it has started."""

    try:
        raw = json.loads((root / ADDRESS_FILE).read_text(encoding="utf-8"))
        host, port = str(raw["host"]), int(raw["port"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # The learner is always a process on this PC. A run folder from somewhere else must
    # not be able to send the cars, and their driving, to another machine.
    if host not in LOOPBACK_HOSTS or not 0 < port < 65536:
        return None
    return host, port


class RemoteLearnerLink:
    """A car's side: where its rows go and where its driver comes from."""

    def __init__(
        self,
        root: Path,
        member: str,
        *,
        address: tuple[str, int] | None = None,
        use_average: bool = False,
        max_rows: int = SPOOL_ROWS,
    ) -> None:
        self.root = root
        self.member = member
        # Take the learner's averaged driver when it sends one (the cars that test do).
        self.use_average = use_average
        # A car gives the rows of its longest race (``race_spool_rows``): a lap that reached
        # the finish is then never sent in pieces, of which only the last would be tagged.
        self.spool = RowSpool(max_rows=max(1, int(max_rows)))
        self.version = 0
        self.updates = 0
        self.metrics: dict[str, float] | None = None
        self.rows_sent = 0
        self.failures = 0
        self.first_driver_wait_s = FIRST_DRIVER_WAIT_S
        self._address = address
        self._socket: socket.socket | None = None
        self._pending: deque[tuple[int, bytes, bytes]] = deque(maxlen=PENDING_CHUNKS)

    def _connection(self) -> socket.socket:
        if self._socket is not None:
            return self._socket
        address = self._address or read_address(self.root)
        if address is None:
            raise ConnectionError("the learner has not said where it listens yet")
        sock = socket.create_connection(address, timeout=CONNECT_TIMEOUT_S)
        sock.settimeout(MESSAGE_TIMEOUT_S)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket = sock
        return sock

    def close(self) -> None:
        sock, self._socket = self._socket, None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

    def send(self, rows: Sequence[Any]) -> None:
        self.spool.add(rows)
        if len(self.spool) >= self.spool.max_rows:
            self.flush()

    def flush(
        self, *, finished: bool = False, lap_ms: int | None = None, practice: bool = False
    ) -> bool:
        """Send every row collected so far; ``False`` if the learner could not be reached,
        in which case the rows are kept (up to a limit) for the next try. ``finished`` says
        these rows are one lap that reached the finish, which the learner also keeps apart;
        ``lap_ms`` is that lap's time, ``practice`` that it was taken up at a saved point."""

        count = len(self.spool)
        packed = self.spool.take(lap_ms if finished else None, practice=practice)
        if packed is not None:
            self._pending.append((count, packed, TAG_FINISHED if finished else TAG_ROWS))
        try:
            sock = self._connection()
            while self._pending:
                send_message(sock, self._pending[0][2], self._pending[0][1])
                self.rows_sent += self._pending.popleft()[0]
            return True
        except (OSError, ConnectionError):
            self.close()
            self.failures += 1
            return False

    def sync(self, learner: Any) -> bool:
        """Load the learner's newest driver into ``learner`` if there is a newer one."""

        import torch

        try:
            sock = self._connection()
            send_message(sock, TAG_SYNC, _VERSION.pack(self.version))
            tag, payload = read_message(sock)
        except (OSError, ConnectionError, struct.error):
            self.close()
            self.failures += 1
            return False
        if tag != TAG_ACTOR:
            return False
        state = load_state(io.BytesIO(payload))
        average = state.get("average_actor") if self.use_average else None
        learner.actor.load_state_dict(
            average if isinstance(average, dict) else state["actor"], strict=True
        )
        with torch.no_grad():
            learner.log_alpha.fill_(float(state["log_alpha"]))
        # An IQN learner sends how the cars explore now (algorithms/iqn.py); a QR-SAC
        # learner's driver carries its randomness in itself and sends nothing of the kind.
        explore = state.get("explore")
        if isinstance(explore, dict) and callable(getattr(learner, "set_exploration", None)):
            learner.set_exploration(explore)
        self.version = int(state["version"])
        self.updates = int(state.get("updates", 0))
        metrics = state.get("metrics")
        self.metrics = metrics if isinstance(metrics, dict) else None
        return True


# --------------------------------------------------------------------------------------
# The learner
# --------------------------------------------------------------------------------------


def warm_start_rows(kept: int, capacity: int) -> int:
    """The rows a learner continuing a trained driver holds before it learns again: the
    ``kept`` rows it starts with and WARM_START_ROWS more, but never more than its replay
    can hold. A replay smaller than that would otherwise never have enough, and learning
    would stop for good while the cars drove on."""

    return min(kept + WARM_START_ROWS, capacity)


def critics_trained_by(payload: Any) -> str | None:
    """Where a packaged champion's critics were trained, when its package says so; ``None``
    otherwise.

    A champion packaged from a car of a league with a shared learner comes with critics that
    never learned, unless it was packaged with the trained critics of that league's learner
    (``train_forever.package_with_learner_critics``, which notes ``packaged_from`` and in it
    ``critics_from``, the learner's file). Such a package holds no replay on purpose, and its
    critics need no warm-up: they learned in that learner, whose rules the packaging checks
    against the new run's recipe.
    """

    about = payload.get("packaged_from") if isinstance(payload, dict) else None
    trained_by = about.get("critics_from") if isinstance(about, dict) else None
    return trained_by if isinstance(trained_by, str) and trained_by else None


def keep_as_backup(path: Path, backup: Path) -> None:
    """Make ``backup`` hold what ``path`` holds now, without ever taking ``path`` away.

    Some readers look only for ``path``: the panel's lists of runs, a league working out
    which of its cars are new, a new league taking this one's learner, the block step
    giving a league a trial's learner. They must find it at every moment of a save, also
    when the program is stopped half-way through one. So the backup is made a second name
    for the same file (a hard link), which writes nothing, and the save then puts its new
    file in place of ``path`` alone. Where the disk has no hard links (FAT and exFAT drives,
    some network folders, perhaps a Windows folder seen from WSL), the file is copied
    instead, as it was before. Nothing writes into a saved state file (every save puts a
    new file in its place), so the two names part at the next save and the backup stays as
    it was.
    """

    staging = backup.with_name(backup.name + ".tmp")
    try:
        staging.unlink(missing_ok=True)  # left by a stop half-way through an earlier save
        try:
            os.link(path, staging)
        except (OSError, NotImplementedError):
            staging.unlink(missing_ok=True)
            retry_while_busy(lambda: shutil.copyfile(path, staging))
        replace_file(staging, backup)
    finally:
        # Already gone, except where the backup was this very file (a save that stopped
        # after making its backup): renaming one name of a file onto another does nothing.
        staging.unlink(missing_ok=True)


def write_learner_state(root: Path, payload: dict[str, Any]) -> None:
    """Save a learner's state the way a car saves its own: to a temporary file that is
    flushed to the disk before it takes the place of the newest one, which is kept as
    ``LEARNER_STATE_BACKUP_FILE`` (``keep_as_backup``: a second name for it where the disk
    allows, so nothing is written twice, and the newest file is never missing)."""

    import torch

    root.mkdir(parents=True, exist_ok=True)
    target = root / LEARNER_STATE_FILE
    temporary = root / (LEARNER_STATE_FILE + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        # A folder shared with Windows from WSL may not take this; the file is still whole
        # once it is in place, it is only not yet sure to be on the disk.
        with contextlib.suppress(OSError):
            os.fsync(handle.fileno())
    if target.exists():
        keep_as_backup(target, root / LEARNER_STATE_BACKUP_FILE)
    retry_while_busy(lambda: os.replace(temporary, target))


# What reading a broken or cut-off saved file raises. torch.load and its safe loader raise
# many kinds for one (seen: RuntimeError, EOFError, UnpicklingError, IndexError), so any
# ordinary error counts; only errors such as KeyboardInterrupt are let through, and those
# in _NOT_BROKEN.
_UNREADABLE: tuple[type[Exception], ...] = (Exception,)
# Errors that say nothing about the file itself: another program still holding it once the
# wait for it is over (Windows), no right to read it, or too little memory. Starting from
# the save before would hide them and throw away the newest save's learning for nothing,
# so they are raised as they are.
_NOT_BROKEN: tuple[type[Exception], ...] = (PermissionError, MemoryError)


def _load_learner_file(path: Path) -> Any:
    """``load_state``, waiting while another program has the file open (Windows)."""

    return retry_while_busy(lambda: load_state(path))


def read_learner_state(root: Path, log: Callable[[str], None] = print) -> dict[str, Any] | None:
    """A league learner's saved state, read by the learner as it starts; ``None`` when it
    has none.

    When the newest file is missing or will not load (cut off by a power cut or a crash of
    the PC), the state of the save before it is used, and said. The newest file is then
    moved to ``LEARNER_STATE_BROKEN_FILE`` for a look, and a copy of the backup takes its
    place: the learner's next save would otherwise keep the broken file as its backup, and
    the only good save would be gone. When neither loads, the newest file's error is
    raised: starting over from an untrained driver would silently throw away everything
    the league had learned. So is an error that does not show a broken file (``_NOT_BROKEN``).
    """

    newest, backup = root / LEARNER_STATE_FILE, root / LEARNER_STATE_BACKUP_FILE
    if not newest.exists() and not backup.exists():
        return None
    problem: BaseException | None = None
    if newest.exists():
        try:
            state = _load_learner_file(newest)
        except _NOT_BROKEN:
            raise
        except _UNREADABLE as exc:
            problem = exc
        else:
            if isinstance(state, dict):
                return state
            problem = ValueError(f"{LEARNER_STATE_FILE} does not hold a learner's state")
    if backup.exists():
        try:
            state = _load_learner_file(backup)
        except _NOT_BROKEN:
            raise
        except _UNREADABLE as exc:
            state, problem = None, problem or exc
        if isinstance(state, dict):
            reason = (
                "it is missing"
                if problem is None
                else f"it will not load: {type(problem).__name__}: {problem}"
            )
            log(
                f"The learner's newest saved state cannot be used ({reason}); continuing "
                f"from {LEARNER_STATE_BACKUP_FILE}, the save before it."
            )
            _put_back_the_backup(root, broken=problem is not None, log=log)
            return state
    if problem is None:
        problem = ValueError(f"{LEARNER_STATE_BACKUP_FILE} does not hold a learner's state")
    raise problem


def _put_back_the_backup(root: Path, *, broken: bool, log: Callable[[str], None]) -> None:
    """After a start from the backup: move a newest file that would not load out of the way
    (``LEARNER_STATE_BROKEN_FILE``), and put a copy of the backup in its place. A copy, not
    a second name, so that nothing done to the newest file can reach the backup. A failure
    here is only said: the learner has its state and can carry on."""

    newest = root / LEARNER_STATE_FILE
    temporary = root / (LEARNER_STATE_FILE + ".tmp")
    try:
        if broken and newest.exists():
            replace_file(newest, root / LEARNER_STATE_BROKEN_FILE)
            log(f"The file that would not load is kept as {LEARNER_STATE_BROKEN_FILE}.")
        retry_while_busy(lambda: shutil.copyfile(root / LEARNER_STATE_BACKUP_FILE, temporary))
        replace_file(temporary, newest)
    except OSError as exc:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
        log(
            f"Could not put {LEARNER_STATE_BACKUP_FILE} back as {LEARNER_STATE_FILE} ({exc}); "
            "the learner carries on from it all the same."
        )


def observation_dim_for(config: ProjectConfig, sight: str | None = None) -> int:
    """How many inputs a driver of this recipe has; ``sight`` adds its rays' (sight.py)."""

    from tmrl_speedrun.observation_factory import make_observation_builder
    from tmrl_speedrun.progress import Centerline

    centerline = Centerline.from_csv(config.progress.centerline_path)
    from tmrl_speedrun.sight import sight_dimension

    base = int(make_observation_builder(config.observation, centerline).spec.dimension)
    return base + sight_dimension(sight)


class SharedLearner:
    """Reads the cars' rows, learns from them in large batches, and publishes its driver."""

    def __init__(
        self,
        config: ProjectConfig,
        observation_dim: int,
        root: Path,
        *,
        device: str = "cpu",
        batch_size: int = DEFAULT_BATCH_SIZE,
        capacity: int = DEFAULT_CAPACITY,
        warmup_rows: int | None = None,
        publish_every: int | None = None,
        max_actor_step_kl: float | None = None,
        average_decay: float | None = None,
        finished_capacity: int = DEFAULT_FINISHED_CAPACITY,
        explore_until_champion: bool = False,
        lean_update: bool = False,
        fast_update: bool = False,
        graph_update: bool = False,
        critic_warmup_updates: int = 0,
        network: str | None = None,
        replay_on_card: bool = False,
        method: str = "qrsac",
        iqn_settings: Any | None = None,
        method_settings: Any | None = None,
        log: Callable[[str], None] = print,
        ppo_settings: Any | None = None,
        kill_blocks: Sequence[KillBlock] | None = None,
        track_record: Path | None = None,
    ) -> None:
        from tmrl_speedrun.algorithms.iqn import METHOD_IQN, IQNLearner
        from tmrl_speedrun.algorithms.league_methods import (
            ACTOR_CRITIC_METHODS,
            LEAGUE_METHODS,
            METHOD_QRSAC,
            TITLES,
            make_learner,
            recipe_problems,
        )
        from tmrl_speedrun.algorithms.ppo import METHOD_PPO, PPOLearner, PPORollout
        from tmrl_speedrun.algorithms.sac import SACLearner
        from tmrl_speedrun.networks import learner_class

        if average_decay is not None and not 0.0 < average_decay < 1.0:
            raise ValueError("average_decay must be between 0 and 1")
        if finished_capacity < 0:
            raise ValueError("finished_capacity cannot be negative")
        if method not in LEAGUE_METHODS:
            raise ValueError(f"the learning method is one of {', '.join(LEAGUE_METHODS)}")
        # CrossQ and REDQ (algorithms/league_methods.py) keep QR-SAC's driver and learn with
        # their own critics and their own settings. Their learner follows the rules an IQN
        # learner follows here (a budget of updates per row, its own saved weights).
        self.method_settings = method_settings if method in ACTOR_CRITIC_METHODS else None
        if method in ACTOR_CRITIC_METHODS:
            title = TITLES[method]
            if getattr(method_settings, "method", None) != method:
                raise ValueError(f"a {title} learner needs its {title} settings")
            if network is not None:
                raise ValueError(
                    f"{title} builds its driver and critics of plain layers, not as a "
                    f"{network} network"
                )
            problems = recipe_problems(method, config)
            if problems:
                raise ValueError(f"{title} cannot learn from this recipe: " + "; ".join(problems))
            # Its own rule waits for this many rows in the replay before any update
            # (``league_methods``), whatever this learner's own warm-up: in a smaller replay
            # it would wait for ever, and the league would drive on with a driver that never
            # learns.
            starts = int(method_settings.learning_starts)
            if starts > capacity:
                raise ValueError(
                    f"{title} first learns once its replay holds {starts:,} rows "
                    f"(learning_starts), but this replay holds only {capacity:,}: it would "
                    "never learn. Give the league a larger replay, or the method a smaller "
                    "learning_starts."
                )
        elif method_settings is not None:
            raise ValueError("CrossQ or REDQ settings are for a CrossQ or REDQ learner")
        # PPO follows its own rules (no replay, no budget): its branches are its own.
        self.own_rules = method not in (METHOD_QRSAC, METHOD_PPO)
        # PPO (algorithms/ppo.py, experimental) learns from fresh rows only: it has no
        # replay, and what changes how a QR-SAC driver or its replay learns is refused.
        self.ppo = ppo_settings if method == METHOD_PPO else None
        if method == METHOD_PPO:
            if ppo_settings is None:
                raise ValueError("a PPO learner needs its PPO settings")
            refused = [
                name
                for name, used in (
                    (
                        "keeping the driver random until a champion (--explore)",
                        explore_until_champion,
                    ),
                    ("a critic warm-up", critic_warmup_updates),
                    ("a network other than plain layers", network is not None),
                    ("a running average of the driver", average_decay is not None),
                    ("a replay on the graphics card", replay_on_card),
                    (
                        "the lean, fast or graph QR-SAC update",
                        lean_update or fast_update or graph_update,
                    ),
                )
                if used
            ]
            if refused:
                raise ValueError(
                    "PPO does not take " + ", ".join(refused) + " (they are QR-SAC options)"
                )
            # No replay: a ring of one row stands in for it where the counts are read.
            batch_size = int(ppo_settings.minibatch_rows)
            capacity = 1
            finished_capacity = 0
        elif ppo_settings is not None:
            raise ValueError("PPO settings are for a PPO learner")
        # IQN (algorithms/iqn.py) learns a Q-network with its own settings; the league's
        # recipe then only sets the cars' inputs, reward and rows. Options that change how a
        # QR-SAC driver learns are refused for it rather than silently left out.
        self.method = method
        self.iqn = iqn_settings if method == METHOD_IQN else None
        if method == METHOD_IQN:
            if iqn_settings is None:
                raise ValueError("an IQN learner needs its IQN settings")
            refused = [
                name
                for name, used in (
                    (
                        "keeping the driver random until a champion (--explore)",
                        explore_until_champion,
                    ),
                    ("a critic warm-up", critic_warmup_updates),
                    ("a network other than plain layers", network is not None),
                )
                if used
            ]
            if refused:
                raise ValueError(
                    "IQN does not take " + ", ".join(refused) + " (they are QR-SAC options)"
                )
            # Linesight's batch, and a ring as large as its largest memory: the rows are
            # drawn from the newest ones only (``draw``).
            batch_size = int(iqn_settings.batch_size)
            capacity = int(iqn_settings.memory_capacity)

        self.config = config
        self.root = root
        self.device = device
        self.batch_size = batch_size
        self.log = log
        # The recipe's n-step return: rows that look further ahead (from a run trained with
        # a longer one) are left out wherever rows come in, as the update refuses them.
        self.max_n_steps = int(config.algorithm.n_step)
        self.long_rows_dropped = 0
        self._long_rows_said = False
        # The map's kill blocks as this learner was started with them (``None``: not known).
        # They are written with the finished laps kept apart, and kept laps driven before a
        # block was added, moved or resized are not taken back (``load_finished``). They are
        # written with the saved replay too, which is not taken back after any change to
        # the blocks (``load_replay``).
        self.kill_blocks = None if kill_blocks is None else tuple(kill_blocks)
        # The file of the track's record the blocks were read from (``None``: not known). A
        # save from before blocks were written with it is taken back on a map with blocks
        # only if it is newer than this file (``_saved_after_track_record``).
        self.track_record = track_record
        # The recipes cap how far one update may move the driver and undo any update that
        # goes over. With large batches every update went over: in the first GPU run the
        # cap undid all of them from minute 15 on, so the driver stopped changing while the
        # temperature fell without end. The shared learner therefore runs without the cap
        # unless one is asked for.
        algorithm = dataclasses.replace(
            config.algorithm, device=device, max_actor_step_kl=max_actor_step_kl
        )
        options: dict[str, Any] = {}
        if config.temperature_control is not None:
            options["temperature_control"] = config.temperature_control
        # The lean learner does the same arithmetic and waits for the graphics card far less
        # often (see lean_learner.py); a saved state loads into either.
        self.lean_update = lean_update
        # The fast learner goes further the same way (fast_learner.py): five waits an
        # update instead of about fifty, the same weights bit for bit on the processor.
        self.fast_update = fast_update
        # The graph learner records the fast update on the card once and replays it
        # (graph_learner.py): the processor no longer waits for the card each update.
        self.graph_update = graph_update
        self.network = network  # the league's recorded network (networks.py)
        if self.iqn is not None:
            # The lean and fast options only regroup a QR-SAC update's waits for the card;
            # the IQN update is written to wait once every few updates (iqn.METRICS_EVERY).
            self.learner = IQNLearner(
                observation_dim, self.iqn, device=device, seed=config.experiment.seed
            )
        elif self.method_settings is not None:
            # As for IQN, the lean and fast options regroup a QR-SAC update's waits only;
            # these learners wait for the card once before each step.
            self.learner = make_learner(
                method,
                observation_dim,
                algorithm,
                self.method_settings,
                device=device,
                seed=config.experiment.seed,
            )
        elif self.ppo is not None:
            # The recipe's driver network learns by PPO; its value network is PPO's own.
            self.learner = PPOLearner(
                observation_dim,
                self.ppo,
                config.algorithm,
                device=device,
                seed=config.experiment.seed,
            )
        else:
            self.learner = learner_class(
                network, lean=lean_update, fast=fast_update, graph=graph_update
            )(
                observation_dim,
                algorithm,
                seed=config.experiment.seed,
                policy_guard=config.policy_guard,
                **options,
            )
        # The ring, and the laps that reached the finish, kept apart from it (see
        # TAG_FINISHED). Asked for with ``replay_on_card``, both live on the learner's device
        # instead of in RAM: the same rows and the same batches (card_replay.py). A card
        # without room for them is not an error: the learner then keeps them in RAM.
        self.replay: ReplayBuffer | CardReplayBuffer
        self.finished: ReplayBuffer | CardReplayBuffer | None = None
        self.replay_on_card = False
        seed = config.experiment.seed
        if replay_on_card:
            try:
                self.replay = CardReplayBuffer(
                    capacity,
                    observation_dim,
                    device=self.learner.device,
                    storage_dtype=config.replay.storage_dtype,
                    seed=seed,
                )
                if finished_capacity:
                    self.finished = CardReplayBuffer(
                        finished_capacity,
                        observation_dim,
                        device=self.learner.device,
                        storage_dtype=config.replay.storage_dtype,
                        seed=seed + 1,
                    )
                self.replay_on_card = True
            except RuntimeError as exc:  # PyTorch's out-of-memory error is one of these
                self.finished = None
                first_line = (str(exc).splitlines() or [type(exc).__name__])[0]
                self.log(
                    "The replay does not fit on the learner's device "
                    f"({first_line}); keeping it in RAM instead."
                )
        if not self.replay_on_card:
            self.replay = ReplayBuffer(
                capacity,
                observation_dim,
                storage_dtype=config.replay.storage_dtype,
                seed=seed,
            )
            if finished_capacity:
                self.finished = ReplayBuffer(
                    finished_capacity,
                    observation_dim,
                    storage_dtype=config.replay.storage_dtype,
                    seed=seed + 1,
                )
        # IQN with Rainbow's prioritized replay (algorithms/prioritized.py, experimental):
        # one priority per ring slot, kept where the rows are (on the learner's device with
        # the replay on the card, else in RAM). It chooses which rows of IQN's window of
        # newest rows are drawn; the laps kept apart are drawn as before, at weight 1.
        self.priorities: Any | None = None
        self._drawn: tuple[Any, Any] | None = None  # the last prioritized draw's slots, weights
        if self.iqn is not None and self.iqn.prioritized_replay:
            from tmrl_speedrun.algorithms.prioritized import PriorityTable

            self.priorities = PriorityTable(
                self.replay.capacity,
                alpha=self.iqn.per_alpha,
                epsilon=self.iqn.per_epsilon,
                device=self.replay.device if self.replay_on_card else "cpu",
                seed=seed + 2,
            )
        # Until a driver finishes every lap of a test there is nothing to refine, only a
        # finish to find, so the driver is kept as random as the recipes' "auto" setting
        # makes it. The recipe's own (calmer) target takes over with the first champion.
        self.calm_entropy = float(self.learner.target_entropy)
        self.explore_entropy: float | None = None
        if explore_until_champion:
            self.explore_entropy = float(
                SACLearner(
                    observation_dim,
                    dataclasses.replace(config.algorithm, device="cpu", target_entropy="auto"),
                    seed=config.experiment.seed,
                ).target_entropy
            )
            if self.explore_entropy <= self.calm_entropy:
                self.explore_entropy = None  # the recipe is already at least that random
        self.exploring: bool | None = None  # not looked yet
        self.finished_laps = 0  # laps that reached the finish, received this far
        self.kept_laps = 0  # of those, the ones that went into the buffer kept apart
        self.fastest_lap_ms: int | None = None
        self.keep_folder: Path | None = None  # where the finished laps are written at a save
        # When the finished laps were last written (or read), and how many had been kept
        # by then: a save writes them only when there is something new (``_finished_due``).
        self._finished_written_at: float | None = None
        self._finished_written_laps = 0
        # Learning waits for at least one batch, and for the recipe's own warm-up (for IQN:
        # the rows its memory schedule wants first; for CrossQ and REDQ: their settings').
        if self.iqn is not None:
            recipe_warmup = self.iqn.memory_at(0)[1]
            recipe_publish = self.iqn.publish_every_updates
        elif self.method_settings is not None:
            recipe_warmup = self.method_settings.learning_starts
            recipe_publish = self.method_settings.publish_every_updates
        else:
            recipe_warmup = config.algorithm.warmup_steps
            recipe_publish = config.algorithm.policy_sync_interval_updates
        self.warmup_rows = max(batch_size, recipe_warmup if warmup_rows is None else warmup_rows)
        self.publish_every = recipe_publish if publish_every is None else publish_every
        # A running average of the driver's weights. From one update to the next the
        # driver wobbles (its test laps differ by tenths of a second); the average of the
        # last few hundred versions is steadier, so it is the one worth testing.
        self.average_decay = average_decay
        self.average_actor: Any | None = None
        if average_decay is not None:
            self.average_actor = copy.deepcopy(self.learner.actor)
            for parameter in self.average_actor.parameters():
                parameter.requires_grad_(False)
        self.server: LearnerServer | None = None
        self.updates = 0
        self.driver_steps_undone = 0
        self.rows = 0
        self.version = 0
        self.bad_chunks = 0
        self.last_metrics: Any | None = None
        # Whether a restore under a changed recipe kept the saved optimizers' state.
        self.optimizers_carried = False
        # After a change of reward or discount a trained driver's critics value everything
        # wrongly, and a driver updated from them unlearns its driving in minutes. So for
        # this many updates only the critics learn (they score the driver as it is, under
        # the new reward); the driver and its temperature stay as they were. The count left
        # is saved, so a later start of the same league does not warm up again.
        if isinstance(critic_warmup_updates, bool) or critic_warmup_updates < 0:
            raise ValueError("critic_warmup_updates cannot be negative")
        self.critic_warmup_left = int(critic_warmup_updates)
        self.critic_warmup_done = 0
        # Where the loop's time goes: taking in the cars' rows, and learning.
        self.seconds_ingesting = 0.0
        self.seconds_training = 0.0
        # ... and, within learning: drawing batches, the updates themselves, and averaging
        # and sending out the driver.
        self.seconds_drawing = 0.0
        self.seconds_updating = 0.0
        self.seconds_publishing = 0.0
        self._started = time.monotonic()
        self._rate_mark = (self._started, 0, 0)
        self.rates = {"updates_per_s": 0.0, "samples_per_s": 0.0, "rows_per_s": 0.0}
        # PPO: the rows gathered for its next update, and the rows it could not learn from.
        self.rollout = None if self.ppo is None else PPORollout(self.ppo, observation_dim)
        self.stale_rows = 0  # from a driver more than its version lag behind (dropped)
        self.unusable_rows = 0  # with no probabilities, or holding values that are not numbers

    # ----------------------------------------------------------------------------------

    def load_weights(self, state: dict[str, Any]) -> None:
        """Start from a saved driver: its networks and temperature, with fresh optimizers.

        A full saved state belongs to the device it was made on, so only the weights move.
        """

        import torch

        if self.own_rules:
            # IQN: one network, a target, and the decision count the schedules follow.
            # CrossQ and REDQ: the driver, their critics and their counts. A saved driver of
            # another method is refused there with a clear message.
            self.learner.load_weights(state)
            self._restart_average(state.get("average_actor"))
            if "rows" in state and isinstance(state.get("updates"), int):
                self.updates = int(state["updates"])
            return
        if self.ppo is not None:
            # The driver and the value network; a saved QR-SAC or IQN driver is refused.
            self.learner.load_weights(state)
            if "rows" in state and isinstance(state.get("updates"), int):
                self.updates = int(state["updates"])
            return
        self.learner.actor.load_state_dict(state["actor"])
        self.learner.critic.load_state_dict(state["critic"])
        self.learner.target_critic.load_state_dict(state["target_critic"])
        self._restart_average(state.get("average_actor"))
        # A learner's own saved state carries its count; a champion from elsewhere does not.
        if "rows" in state and isinstance(state.get("updates"), int):
            self.updates = int(state["updates"])
        with torch.no_grad():
            self.learner.log_alpha.copy_(
                torch.as_tensor(state["log_alpha"]).to(self.learner.log_alpha.device)
            )

    def _carry_optimizers(self, full: dict[str, Any]) -> bool:
        """After a change of recipe or device: keep the saved optimizers' running averages.

        The weights are the same ones those averages were built on, so they still fit;
        starting the optimizers from nothing makes the first updates much larger than the
        ones before the restart. The learning rates are the present recipe's, whatever the
        saved ones were. Returns whether the optimizers were carried over; when anything
        does not fit they are left as new.
        """

        if self.own_rules:
            return bool(self.learner.carry_optimizer(full))
        if self.ppo is not None:
            return bool(self.learner.carry_optimizer(full))
        learner, algorithm = self.learner, self.config.algorithm
        wanted = (
            ("actor_optimizer", learner.actor_optimizer, algorithm.actor_lr),
            ("critic_optimizer", learner.critic_optimizer, algorithm.critic_lr),
            ("alpha_optimizer", learner.alpha_optimizer, algorithm.entropy_lr),
        )
        if not all(isinstance(full.get(name), dict) for name, _optimizer, _rate in wanted):
            return False
        before = [copy.deepcopy(optimizer.state_dict()) for _name, optimizer, _rate in wanted]
        try:
            for name, optimizer, rate in wanted:
                optimizer.load_state_dict(full[name])
                for group in optimizer.param_groups:
                    group["lr"] = float(rate)
        except (ValueError, RuntimeError, KeyError, TypeError):
            for (_name, optimizer, _rate), state in zip(wanted, before, strict=True):
                optimizer.load_state_dict(state)
            return False
        return True

    def _restart_average(self, saved: Any = None) -> None:
        """The averaged driver after a load: the saved average, else the driver itself."""

        if self.average_actor is None:
            return
        if isinstance(saved, dict):
            self.average_actor.load_state_dict(saved)
        else:
            self.average_actor.load_state_dict(self.learner.actor.state_dict())

    def _average_step(self) -> None:
        import torch

        if self.average_actor is None or self.average_decay is None:
            return
        with torch.no_grad():
            pairs = zip(
                self.average_actor.parameters(), self.learner.actor.parameters(), strict=True
            )
            for average, current in pairs:
                average.lerp_(current, 1.0 - self.average_decay)

    def _cpu_state(self, module: Any) -> dict[str, Any]:
        return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}

    def seed_replay(self, state: dict[str, Any]) -> int:
        """Start with the rows of a saved replay (``ReplayBuffer.state_dict`` with data),
        so a learner continuing from a champion has that champion's driving to learn from
        at once. Returns the rows taken; rows of another shape are refused."""

        data = state.get("data")
        size = int(state.get("size", 0))
        if not isinstance(data, dict) or size <= 0:
            return 0
        if int(state.get("observation_dim", -1)) != self.replay.observation_dim:
            raise ValueError("the saved replay has a different number of inputs")
        chunk = {name: np.asarray(data[name])[:size] for name in CHUNK_FIELDS}
        self._note_long_rows(rows_over_horizon(chunk, self.max_n_steps), "the champion's replay")
        added = add_chunk(self.replay, chunk, max_n_steps=self.max_n_steps)
        self.rows += added
        return added

    def _note_long_rows(self, count: int, where: str) -> None:
        """Count rows left out for looking further ahead than the recipe's n-step return,
        and say so: once for a saved store, once a session for the cars' rows."""

        if count <= 0:
            return
        self.long_rows_dropped += count
        if where == "the cars":
            if self._long_rows_said:
                return
            self._long_rows_said = True
            where += " (counted from here on in the status as long_rows_dropped)"
        self.log(
            f"Left out {count:,} rows from {where}: they look further ahead than this "
            f"recipe's {self.max_n_steps}-step returns, which the update cannot learn from."
        )

    def weights(self) -> dict[str, Any]:
        cpu = {
            name: {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
            for name, module in (
                ("actor", self.learner.actor),
                ("critic", self.learner.critic),
                ("target_critic", self.learner.target_critic),
            )
            if module is not None  # CrossQ's critics have no target copy
        }
        if self.average_actor is not None:
            cpu["average_actor"] = self._cpu_state(self.average_actor)
        # For IQN, what tools need to rebuild the driver: that it is IQN, and its settings.
        # For CrossQ and REDQ: their mark, settings and counts.
        method: dict[str, Any] = self.learner.weights() if self.own_rules else {}
        if self.ppo is not None:
            # For PPO also the newest driver's version: a restarted learner goes on counting
            # from it, so the cars' rows are told apart by version across a restart too.
            method = {**self.learner.weights(), "driver_version": self.version}
        return {
            **cpu,
            **method,
            "log_alpha": float(self.learner.log_alpha.detach().cpu()),
            "observation_dim": self.learner.observation_dim,
            "updates": self.updates,
            "rows": self.rows,
        }

    def save(self, replay_cache: Path | None = None) -> None:
        """Save the learner. With ``replay_cache`` the replay goes there too, marked as
        belonging to this save, so the next start can carry on exactly where this one
        stopped. The replay is gigabytes, so only the last save of a session writes it."""

        state_id = uuid.uuid4().hex
        payload = {
            **self.weights(),
            "state_id": state_id,
            # Everything, optimizers included, for a restart on the same device.
            "full": self.learner.state_dict(),
            "critic_warmup_left": self.critic_warmup_left,
        }
        # Flushed to the disk, with the save before kept (``write_learner_state``): the
        # critics live nowhere else, and a broken file used to stop the league for good.
        write_learner_state(self.root, payload)
        if replay_cache is not None:
            self.save_replay(replay_cache, state_id)
        keep = replay_cache or self.keep_folder
        if keep is not None and self._finished_due(final=replay_cache is not None):
            self.save_finished(keep)

    def _finished_due(self, *, final: bool) -> bool:
        """Whether a save writes the laps that reached the finish.

        At the last save of a session, always. Before that only when a lap was kept since
        they were last written: at once while the store has room (finishes are still rare,
        and each one is hard to get back), at most every FINISHED_SAVE_EVERY_S once it is
        full (every lap finishes then, and rewriting hundreds of megabytes every two minutes
        wore out the disk for nothing)."""

        kept = self.finished
        if kept is None or kept.size == 0:
            return False
        if final:
            return True
        if self.kept_laps == self._finished_written_laps:
            return False
        if kept.size < kept.capacity:
            return True
        last = self._finished_written_at
        return last is None or time.monotonic() - last >= FINISHED_SAVE_EVERY_S

    def restore(self, state: dict[str, Any], replay_cache: Path | None = None) -> tuple[bool, int]:
        """Continue from this learner's own saved state. Returns (whether the optimizers
        came back too, how many replay rows came back)."""

        exact = False
        full = state.get("full")
        if isinstance(full, dict):
            try:
                self.learner.load_state_dict(full)
                exact = True
            except (ValueError, RuntimeError, KeyError):
                exact = False  # another device or recipe: the weights alone still fit
        if exact:
            self.updates = int(state.get("updates", 0))
            self._restart_average(state.get("average_actor"))
            # The same recipe as when it was saved: any warm-up left over is the saved one.
            left = state.get("critic_warmup_left")
            if isinstance(left, int) and not isinstance(left, bool) and left >= 0:
                self.critic_warmup_left = left
        else:
            self.load_weights(state)
            self.optimizers_carried = isinstance(full, dict) and self._carry_optimizers(full)
        saved_version = state.get("driver_version")
        if self.ppo is not None and isinstance(saved_version, int) and saved_version > 0:
            self.version = max(self.version, saved_version)
            # PPO keeps no replay whose count would bring the rows received back.
            self.rows = max(self.rows, int(state.get("rows", 0) or 0))
        rows = 0
        if replay_cache is not None:
            rows = self.load_replay(replay_cache, str(state.get("state_id", "")))
            self.load_finished(replay_cache)
        return exact, rows

    def save_replay(self, folder: Path, state_id: str) -> None:
        """Write the replay for the next session. The map's kill blocks go with it, so that
        a replay driven under other blocks is not taken back later (``load_replay``)."""

        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / REPLAY_CACHE_META
        meta.unlink(missing_ok=True)  # while the arrays are written the cache is nobody's
        replay = self.replay
        for name in CHUNK_FIELDS:
            save_rows(folder / f"{name}.npy", replay, name)
        record: dict[str, Any] = {
            "state_id": state_id,
            "size": replay.size,
            "observation_dim": replay.observation_dim,
            "total_inserted": replay.total_inserted,
            # Where the ring had come to: a load that keeps fewer rows keeps the newest.
            "position": replay.position,
            "capacity": replay.capacity,
        }
        if self.kill_blocks is not None:
            record["kill_blocks"] = [block.to_json() for block in self.kill_blocks]
        meta.write_text(json.dumps(record), encoding="utf-8")

    def load_replay(self, folder: Path, state_id: str) -> int:
        """Take back the replay saved with the state ``state_id``; anything else is left.

        A replay saved under other kill blocks than this learner's is left too, whatever
        changed: a block added, moved, resized or taken away. Its races ended where the
        blocks were then, and the learner would keep learning those ends. It starts instead
        with an empty replay, which the cars fill under the blocks as they are now.

        A replay saved before blocks were recorded with it (by version 0.5 or before), on a
        map that has blocks now, is taken back only if it was saved after the track's record
        was last written: the record holds the blocks, so they have not changed since.
        Otherwise it is left out, as a block may have changed over it. (A learner that is
        not told the record's file takes it back, and says that whether the blocks changed
        is not known.) Its next save records today's blocks, so that from then on a change
        to them leaves it out too.
        """

        try:
            meta = json.loads((folder / REPLAY_CACHE_META).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        if (
            not state_id
            or meta.get("state_id") != state_id
            or meta.get("observation_dim") != self.replay.observation_dim
        ):
            return 0
        if not self._replay_blocks_allow(meta):
            return 0
        unrecorded = bool(self.kill_blocks) and "kill_blocks" not in meta
        judged = unrecorded and self.track_record is not None
        if judged and not self._saved_after_track_record(folder / REPLAY_CACHE_META):
            rows = meta.get("size")
            self.log(
                "The saved replay"
                + (f" ({rows:,} rows)" if isinstance(rows, int) else "")
                + " was saved before the map's kill blocks were saved with it, and before "
                "the track's record was last written, so the blocks may have changed since: "
                "it is left out. The learner starts with an empty replay and fills it from "
                "the cars under the blocks as they are now."
            )
            return 0
        try:
            chunk = {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in CHUNK_FIELDS}
            limit = self.max_n_steps
            self._note_long_rows(rows_over_horizon(chunk, limit), "the saved replay")
            # In pieces, to the card or into RAM, so that gigabytes of rows never sit in RAM
            # on their way into the ring: read whole, and its rows copied once more on the
            # way, a saved replay took twice its size at once, and the system ended a learner
            # doing that (exit code -9). Only the newest rows the ring holds are read (its
            # capacity is what fits this PC's memory: ``replay_budget``), in the order they
            # came in where the save says where its ring had come to (``position``). The
            # saved rows were all checked when they first came in.
            size = len(chunk["rewards"])
            added = 0
            for start, stop in newest_spans(size, meta.get("position"), self.replay.capacity):
                for at in range(start, stop, CARD_LOAD_ROWS):
                    piece = {
                        name: rows[at : min(stop, at + CARD_LOAD_ROWS)]
                        for name, rows in chunk.items()
                    }
                    added += add_chunk(self.replay, piece, max_n_steps=limit)
        except (OSError, ValueError):
            return 0
        if size > self.replay.capacity:
            self.log(
                f"The saved replay has {size:,} rows, more than this learner's replay holds "
                f"({self.replay.capacity:,}, what fits this PC's memory): the newest "
                f"{added:,} are taken back."
            )
        self.rows = max(self.rows, int(meta.get("total_inserted", added)))
        self.replay.total_inserted = max(self.replay.total_inserted, self.rows)
        if added and unrecorded:
            # Which blocks these rows met was never written down (a replay saved by version
            # 0.5 or before). Its next save records them.
            self.log(
                f"The saved replay ({added:,} rows) was saved before the map's kill blocks "
                "were saved with it, "
                + (
                    "but after the track's record was last written, so they have not changed "
                    "since. It is taken back"
                    if judged
                    else "so whether they changed since is not known. It is taken back as before"
                )
                + "; from now on a change to the blocks leaves it out."
            )
        return added

    def _saved_after_track_record(self, saved: Path) -> bool:
        """Whether the file ``saved`` was written after the track's record last was (so the
        map's blocks have not changed since it was). ``False`` when either cannot be read."""

        if self.track_record is None:
            return False
        try:
            return saved.stat().st_mtime > self.track_record.stat().st_mtime
        except OSError:
            return False

    def _replay_blocks_allow(self, meta: dict[str, Any]) -> bool:
        """Whether the saved replay was driven under the kill blocks there are now."""

        if self.kill_blocks is None or "kill_blocks" not in meta:
            return True  # not known here, or a replay from before blocks were recorded
        try:
            recorded = kill_blocks_from_json(meta["kill_blocks"])
        except KillBlockError:
            recorded = None
        # The same boxes, whatever they are called: each block now was there then, and each
        # block then is there now. (Unlike the kept finished laps, a block taken away counts
        # too: the replay holds races that ended in it.)
        if (
            recorded is not None
            and laps_still_allowed(recorded, self.kill_blocks)
            and laps_still_allowed(self.kill_blocks, recorded)
        ):
            return True
        rows = meta.get("size")
        self.log(
            "The map's kill blocks changed since the saved replay was written"
            + (f" ({rows:,} rows)" if isinstance(rows, int) else "")
            + ": it is left out, as its races ended under the old blocks. The learner starts "
            "with an empty replay and fills it from the cars under the blocks as they are now."
        )
        return False

    def save_finished(self, folder: Path) -> None:
        """Write the laps that reached the finish next to the replay cache. Unlike the
        replay they are written while the learner runs (``_finished_due`` says when): they
        are the one thing a learner that has seen few finishes cannot get back by driving
        for a minute. The map's kill blocks go with them, so laps driven before a block
        changed are not taken back later (``load_finished``)."""

        kept = self.finished
        if kept is None or kept.size == 0:
            return
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / FINISHED_META
        meta.unlink(missing_ok=True)
        for name in CHUNK_FIELDS:
            save_rows(folder / f"{FINISHED_PREFIX}{name}.npy", kept, name)
        record: dict[str, Any] = {
            "size": kept.size,
            "observation_dim": kept.observation_dim,
            "laps": self.finished_laps,
            "kept_laps": self.kept_laps,
            "fastest_lap_ms": self.fastest_lap_ms,
        }
        if self.kill_blocks is not None:
            record["kill_blocks"] = [block.to_json() for block in self.kill_blocks]
        meta.write_text(json.dumps(record), encoding="utf-8")
        self._finished_written_at = time.monotonic()
        self._finished_written_laps = self.kept_laps

    def load_finished(self, folder: Path) -> int:
        """Take back the finished laps of an earlier session; returns the rows.

        Laps kept under other kill blocks than this learner's are left out when a block has
        been added, moved or resized since (a block taken away rules out no lap): they may
        drive through the new block, and the learner would keep learning the way the block
        closed. A store written before blocks were recorded with it, on a map that has
        blocks now, is taken back only if it was written after the track's record last was
        (the record holds the blocks, so none was added over its laps since); otherwise it is
        left out. (A learner that is not told the record's file takes it back, and says that
        whether a block was added over its laps is not known.) Its next save records today's
        blocks, so that from then on a block added, moved or resized leaves those laps out.
        """

        kept = self.finished
        if kept is None:
            return 0
        try:
            meta = json.loads((folder / FINISHED_META).read_text(encoding="utf-8"))
            if meta.get("observation_dim") != kept.observation_dim:
                return 0
            if not self._finished_blocks_allow(meta):
                return 0
            unrecorded = bool(self.kill_blocks) and "kill_blocks" not in meta
            judged = unrecorded and self.track_record is not None
            if judged and not self._saved_after_track_record(folder / FINISHED_META):
                laps = meta.get("kept_laps")
                self.log(
                    "The kept finished laps"
                    + (
                        f" ({laps:,} lap{'' if laps == 1 else 's'})"
                        if isinstance(laps, int)
                        else ""
                    )
                    + " were saved before the map's kill blocks were saved with them, and "
                    "before the track's record was last written, so a block may have been "
                    "added over them since: they are left out, with the fastest lap time."
                )
                return 0
            chunk = {
                name: np.load(folder / f"{FINISHED_PREFIX}{name}.npy", mmap_mode="r")
                for name in CHUNK_FIELDS
            }
            limit = self.max_n_steps
            self._note_long_rows(rows_over_horizon(chunk, limit), "the kept finished laps")
            added = add_chunk(kept, chunk, max_n_steps=limit)
        except (OSError, ValueError):
            return 0
        self.finished_laps = max(self.finished_laps, int(meta.get("laps", 0)))
        self.kept_laps = max(self.kept_laps, int(meta.get("kept_laps", 0)))
        fastest = meta.get("fastest_lap_ms")
        if isinstance(fastest, int) and fastest > 0:
            self.fastest_lap_ms = fastest
        if added and unrecorded:
            # Which blocks these laps met was never written down (a store saved before
            # version 0.5). Leaving the blocks out of its next save as well would only let
            # every later block change keep them too.
            self.log(
                f"The kept finished laps ({added:,} rows) were saved before the map's kill "
                "blocks were saved with them, "
                + (
                    "but after the track's record was last written, so no block was added "
                    "over them since. They are taken back"
                    if judged
                    else "so whether a block was added over them before now is not known. "
                    "They are taken back as before"
                )
                + "; from now on a block added, moved or resized leaves them out."
            )
        # What is on the disk is what was just read: nothing to write until a new lap.
        self._finished_written_at = time.monotonic()
        self._finished_written_laps = self.kept_laps
        return added

    def _finished_blocks_allow(self, meta: dict[str, Any]) -> bool:
        """Whether the kill blocks the kept laps were written under still allow them."""

        if self.kill_blocks is None or "kill_blocks" not in meta:
            return True  # not known here, or a store from before blocks were recorded
        try:
            recorded = kill_blocks_from_json(meta["kill_blocks"])
        except KillBlockError:
            recorded = None
        if recorded is not None and laps_still_allowed(recorded, self.kill_blocks):
            return True
        laps = meta.get("kept_laps")
        self.log(
            "The map's kill blocks changed since the kept finished laps were driven"
            + (f" ({laps:,} laps)" if isinstance(laps, int) else "")
            + ": they are left out, as they may drive through a new block. The fastest lap "
            "time is forgotten with them, so laps under the new blocks are kept again."
        )
        return False

    # ----------------------------------------------------------------------------------

    def serve(self, host: str = LOCALHOST, port: int = 0) -> LearnerServer:
        """Start listening for the cars and tell them where."""

        if self.server is None:
            self.server = LearnerServer(host, port)
            self.root.mkdir(parents=True, exist_ok=True)
            atomic_json(
                self.root / ADDRESS_FILE, {"host": self.server.host, "port": self.server.port}
            )
        return self.server

    def ingest(self) -> int:
        """Take every chunk the cars have sent into replay; returns the rows added."""

        if self.server is None:
            return 0
        if self.ppo is not None:
            return self._ppo_ingest()
        added = 0
        limit = self.max_n_steps
        for packed, finished in self.server.take_chunks():
            try:
                chunk = read_chunk(packed)
                self._note_long_rows(rows_over_horizon(chunk, limit), "the cars")
                added += add_chunk(self.replay, chunk, max_n_steps=limit)
                if finished and self.finished is not None:
                    self.finished_laps += 1
                    lap_ms = chunk_lap_ms(packed)
                    kept = self.finished
                    if keeps_finished_lap(
                        lap_ms, self.fastest_lap_ms, buffer_full=kept.size >= kept.capacity
                    ):
                        add_chunk(kept, chunk, max_n_steps=limit)
                        self.kept_laps += 1
                    # A practice race's time is an estimate: only a whole lap from the
                    # start sets the fastest lap the store is gated by.
                    if (
                        lap_ms is not None
                        and not chunk_is_practice(packed)
                        and (self.fastest_lap_ms is None or lap_ms < self.fastest_lap_ms)
                    ):
                        self.fastest_lap_ms = lap_ms
            except (OSError, ValueError, KeyError, EOFError):
                self.bad_chunks += 1
        self.rows += added
        if self.own_rules:
            # Every row is one decision driven: IQN's schedules and budget count them, and
            # CrossQ's and REDQ's budgets of updates per row.
            self.learner.note_rows(added)
        return added

    def _ppo_ingest(self) -> int:
        """PPO's side of ``ingest``: each chunk's rows go into the rollout, but only those
        drawn by a driver at most ``max_version_lag`` versions old; the others are counted
        and dropped. Returns the rows received."""

        assert self.server is not None and self.rollout is not None
        received = 0
        for packed, finished in self.server.take_chunks():
            try:
                chunk = read_chunk(packed)
                kept, stale, unusable = self.rollout.add(chunk, self.version)
                lap_ms = chunk_lap_ms(packed) if finished else None
            except (OSError, ValueError, KeyError, EOFError):
                self.bad_chunks += 1
                continue
            received += kept + stale + unusable
            self.stale_rows += stale
            self.unusable_rows += unusable
            if finished:
                # Counted for the status only: PPO keeps no laps apart.
                self.finished_laps += 1
                if lap_ms is not None and (
                    self.fastest_lap_ms is None or lap_ms < self.fastest_lap_ms
                ):
                    self.fastest_lap_ms = lap_ms
        self.rows += received
        return received

    def _ppo_train(self) -> int:
        """PPO's side of ``train``: once a full batch is in, one update (a few passes over
        it), the batch thrown away, and the new driver published. Returns the gradient steps
        done (0 while the batch is still filling)."""

        assert self.ppo is not None and self.rollout is not None
        if self.rollout.rows < self.ppo.rollout_rows:
            return 0
        began = time.perf_counter()
        batch = self.rollout.take()
        drawn = time.perf_counter()
        self.last_metrics = self.learner.learn(batch, self.version)
        updated = time.perf_counter()
        self.updates += self.last_metrics.minibatch_updates
        self.driver_steps_undone += bool(self.last_metrics.actor_update_rolled_back)
        if not self.last_metrics.actor_update_rolled_back:
            # An undone update changed nothing: the cars keep the driver, and its version.
            self.publish()
        ended = time.perf_counter()
        self.seconds_drawing += drawn - began
        self.seconds_updating += updated - drawn
        self.seconds_publishing += ended - updated
        return max(1, self.last_metrics.minibatch_updates)

    def sample(self) -> ReplayBatch:
        """One batch: mostly the ring, with a share from the laps that reached the finish."""

        kept = self.finished
        if kept is None:
            share = 0
        elif self.iqn is None:
            share = finished_rows_per_batch(kept.size, self.batch_size)
        else:
            share = finished_rows_per_batch(kept.size, self.batch_size, self.iqn.finished_share)
        if kept is None or share == 0:
            return self.draw(self.batch_size)
        join = join_card_batches if self.replay_on_card else concatenate_replay_batches
        return join(self.draw(self.batch_size - share), kept.sample(share))

    def draw(self, count: int) -> ReplayBatch:
        """``count`` rows of the ring: evenly, or for IQN from its newest rows only (by
        priority, with prioritized replay)."""

        if self.priorities is not None:
            return self._prioritized_draw(count)
        if self.iqn is not None:
            return self.replay.rows_at(self.newest_slots(count))
        return self.replay.sample(count)

    def _prioritized_draw(self, count: int) -> ReplayBatch:
        """IQN's window of newest rows, drawn by priority; the slots and importance weights
        are kept for the update (``_prioritized_update``)."""

        assert self.priorities is not None and self.iqn is not None
        memory, _start = self.learner.memory_now()
        beta = self.iqn.per_beta_at(self.learner.schedule_frames())
        slots, weights = self.priorities.draw(self.replay, memory, count, beta)
        self._drawn = (slots, weights)
        if self.replay_on_card:
            return self.replay.rows_at(slots)  # the slots stay on the card
        return self.replay.rows_at(slots.numpy())

    def _prioritized_update(self, batch: ReplayBatch) -> Any:
        """One IQN update weighted by the last draw's importance weights (the laps kept
        apart, after the ring's rows in the batch, at weight 1), then the drawn rows' new
        priorities."""

        assert self.priorities is not None and self._drawn is not None
        torch = self.priorities.torch
        slots, weights = self._drawn
        self._drawn = None
        extra = len(batch.rewards) - len(weights)
        if extra > 0:
            weights = torch.cat((weights, weights.new_ones(extra)))
        metrics = self.learner.update(batch, weights=weights)
        losses = self.learner.last_row_losses
        self.priorities.update(slots, losses[: len(slots)])
        return metrics

    def newest_slots(self, count: int) -> NDArray[np.int64]:
        """``count`` ring slots drawn evenly from the newest rows: as many as IQN's memory
        schedule holds now (Linesight's replay is that many rows, the oldest dropped)."""

        assert self.iqn is not None
        memory, _start = self.learner.memory_now()
        replay = self.replay
        window = max(1, min(int(replay.size), int(memory)))
        back = replay._rng.integers(0, window, size=count)
        return np.asarray((replay.position - 1 - back) % replay.capacity, dtype=np.int64)

    def follow_champion(self) -> None:
        """Explore while the league has no champion; settle on the recipe's target after."""

        if self.explore_entropy is None:
            return
        # A league whose champion was set aside for new kill blocks has a trained
        # driver: it has one stretch to relearn, not a finish to find.
        has_champion = champion_finishes_all(self.root / CHAMPION_RECORD_FILE)
        exploring = not has_champion and not (self.root / SET_ASIDE_FOLDER).is_dir()
        if exploring is self.exploring:
            return
        self.exploring = exploring
        self.learner.target_entropy = self.explore_entropy if exploring else self.calm_entropy
        if exploring:
            self.log(
                "No champion yet: the driver is kept more random until one finishes every "
                f"test lap (entropy target {self.explore_entropy:.3g})."
            )
        elif has_champion:
            self.log(
                f"The league has a champion: entropy target {self.calm_entropy:.3g} from now on."
            )
        else:
            self.log(
                "The champion was set aside for new kill blocks; the driver is trained "
                f"already, so the entropy target stays {self.calm_entropy:.3g}."
            )

    def train(self, seconds: float) -> int:
        """Run updates for about ``seconds``; returns how many were done."""

        if self.ppo is not None:
            return self._ppo_train()
        # Never more rows than the replay can hold: such a wait would never end.
        if self.replay.size < min(self.warmup_rows, self.replay.capacity):
            return 0
        done = 0
        deadline = time.perf_counter() + seconds
        while True:
            if self.own_rules and not self.learner.may_update(self.replay.size):
                # Linesight's budget: each row driven is learned from a set number of times
                # on average, so the learner waits for the cars rather than run ahead.
                # (CrossQ and REDQ: at most their updates per row driven.)
                return done
            began = time.perf_counter()
            batch = self.sample()
            drawn = time.perf_counter()
            if self.critic_warmup_left > 0:
                self.learner.critic_only_update(batch)
                updated = time.perf_counter()
                self.critic_warmup_left -= 1
                self.critic_warmup_done += 1
                done += 1
                if self.critic_warmup_left == 0:
                    self.log(
                        f"Critic warm-up done ({self.critic_warmup_done} updates): the driver "
                        "learns again from here."
                    )
            else:
                if self.priorities is not None:
                    self.last_metrics = self._prioritized_update(batch)
                else:
                    self.last_metrics = self.learner.update(batch)
                updated = time.perf_counter()
                self.updates += 1
                self._average_step()
                self.driver_steps_undone += bool(self.last_metrics.actor_update_rolled_back)
                done += 1
                if self.updates % self.publish_every == 0:
                    self.publish()
            ended = time.perf_counter()
            self.seconds_drawing += drawn - began
            self.seconds_updating += updated - drawn
            self.seconds_publishing += ended - updated
            if ended >= deadline:
                return done

    def publish(self) -> None:
        """Make the current driver the one the cars get when they next ask."""

        import torch

        self.version += 1
        payload: dict[str, Any] = {
            "version": self.version,
            "actor": self._cpu_state(self.learner.actor),
            "log_alpha": float(self.learner.log_alpha.detach().cpu()),
            "updates": self.updates,
            # The cars pass these on with their laps, which is where the charts read.
            "metrics": self.metrics(),
        }
        if self.average_actor is not None:
            payload["average_actor"] = self._cpu_state(self.average_actor)
        if self.iqn is not None:
            # How the cars explore now; its "log_alpha" above is the log of epsilon.
            payload["method"] = self.method
            payload["explore"] = dict(self.learner.exploration)
        elif self.method_settings is not None:
            # For the record only: a car drives a CrossQ or REDQ driver as a QR-SAC one.
            payload["method"] = self.method
        elif self.ppo is not None:
            # The cars mark each row with this version; "log_alpha" above is the log of the
            # pedal entropy bonus.
            payload["method"] = self.method
        packed = io.BytesIO()
        torch.save(payload, packed)
        if self.server is not None:
            self.server.set_actor(self.version, packed.getvalue())

    def metrics(self) -> dict[str, float] | None:
        """The last update's numbers, as a car's own learner would report them."""

        if self.last_metrics is None:
            return None
        values = dataclasses.asdict(self.last_metrics)
        return {
            name: float(value)
            for name, value in values.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(value)
        }

    def status(self, *, running: bool) -> dict[str, Any]:
        metrics = self.last_metrics
        if self.iqn is not None:
            return self._iqn_status(running=running)
        if self.ppo is not None:
            return self._ppo_status(running=running)
        status = {
            "running": running,
            "device": self.device,
            "batch_size": self.batch_size,
            "updates": self.updates,
            "driver_steps_undone": self.driver_steps_undone,
            "rows": self.rows,
            "replay_rows": self.replay.size,
            "replay_capacity": self.replay.capacity,
            "finished_rows": 0 if self.finished is None else self.finished.size,
            "finished_laps": self.finished_laps,
            "kept_laps": self.kept_laps,
            "fastest_lap_ms": self.fastest_lap_ms,
            "exploring": bool(self.exploring),
            "entropy_target": float(self.learner.target_entropy),
            "actor_version": self.version,
            "bad_chunks": self.bad_chunks,
            "long_rows_dropped": self.long_rows_dropped,
            "dropped_chunks": 0 if self.server is None else self.server.dropped_chunks,
            "cars_connected": 0 if self.server is None else self.server.connections,
            "elapsed_s": time.monotonic() - self._started,
            "seconds_ingesting": self.seconds_ingesting,
            "seconds_training": self.seconds_training,
            "seconds_drawing": self.seconds_drawing,
            "seconds_updating": self.seconds_updating,
            "seconds_publishing": self.seconds_publishing,
            "lean_update": self.lean_update,
            "fast_update": self.fast_update,
            "graph_update": self.graph_update,
            "graph_recordings": getattr(self.learner, "graph_captures", 0),
            "graph_error": getattr(self.learner, "graph_error", None),
            "network": self.network,
            "replay_on_card": self.replay_on_card,
            "critic_warmup_left": self.critic_warmup_left,
            **self.rates,
            "entropy_alpha": float(self.learner.alpha.detach().cpu()),
            "q_mean": None if metrics is None else float(metrics.q_mean),
            "critic_loss": None if metrics is None else float(metrics.critic_loss),
            "policy_entropy": None if metrics is None else float(metrics.policy_entropy),
        }
        if self.method_settings is not None:
            # CrossQ or REDQ: which, and how many critic and driver updates per row so far.
            status.update(self.learner.status_extra())
        return status

    def _iqn_status(self, *, running: bool) -> dict[str, Any]:
        """The status of an IQN learner: the same counts, and IQN's numbers in place of the
        QR-SAC driver's temperature and entropy."""

        metrics = self.last_metrics
        learner = self.learner
        memory, start = learner.memory_now()
        return {
            "running": running,
            "method": self.method,
            "device": self.device,
            "batch_size": self.batch_size,
            "updates": self.updates,
            "driver_steps_undone": 0,
            "rows": self.rows,
            "replay_rows": self.replay.size,
            "replay_capacity": self.replay.capacity,
            "finished_rows": 0 if self.finished is None else self.finished.size,
            "finished_laps": self.finished_laps,
            "kept_laps": self.kept_laps,
            "fastest_lap_ms": self.fastest_lap_ms,
            "actor_version": self.version,
            "bad_chunks": self.bad_chunks,
            "long_rows_dropped": self.long_rows_dropped,
            "dropped_chunks": 0 if self.server is None else self.server.dropped_chunks,
            "cars_connected": 0 if self.server is None else self.server.connections,
            "elapsed_s": time.monotonic() - self._started,
            "seconds_ingesting": self.seconds_ingesting,
            "seconds_training": self.seconds_training,
            "seconds_drawing": self.seconds_drawing,
            "seconds_updating": self.seconds_updating,
            "seconds_publishing": self.seconds_publishing,
            "replay_on_card": self.replay_on_card,
            **self.rates,
            "frames": learner.frames,
            "schedule_frames": learner.schedule_frames(),
            "epsilon": learner.epsilon,
            "epsilon_boltzmann": float(learner.exploration["epsilon_boltzmann"]),
            "learning_rate": self.iqn.learning_rate_at(learner.schedule_frames()),  # type: ignore[union-attr]
            "gamma": self.iqn.gamma_at(learner.schedule_frames()),  # type: ignore[union-attr]
            "memory_rows": memory,
            "learning_starts_at_rows": start,
            "samples_per_row": learner.samples_per_row_now(),
            "entropy_alpha": learner.epsilon,
            "q_mean": None if metrics is None else float(metrics.q_mean),
            "critic_loss": None if metrics is None else float(metrics.critic_loss),
            "policy_entropy": None,
            **self._rainbow_status(),
        }

    def _rainbow_status(self) -> dict[str, Any]:
        """IQN's Rainbow options, when a league has them on (nothing otherwise)."""

        status: dict[str, Any] = {}
        settings, metrics = self.iqn, self.last_metrics
        if settings is None:
            return status
        if settings.prioritized_replay:
            status["prioritized_replay"] = True
            status["priority_beta"] = settings.per_beta_at(self.learner.schedule_frames())
        if settings.noisy_nets:
            status["noisy_nets"] = True
            status["noisy_sigma"] = None if metrics is None else float(metrics.noisy_sigma)
        return status

    def _ppo_status(self, *, running: bool) -> dict[str, Any]:
        """The status of a PPO learner: the same counts where they mean something, and PPO's
        numbers. Its "replay_rows" are the rows gathered for the next update."""

        metrics = self.last_metrics
        assert self.ppo is not None and self.rollout is not None
        received = max(1, self.rows)

        def number(name: str) -> float | None:
            return None if metrics is None else float(getattr(metrics, name))

        return {
            "running": running,
            "method": self.method,
            "device": self.device,
            "batch_size": self.batch_size,
            "rollout_rows": self.ppo.rollout_rows,
            "updates": self.updates,
            "iterations": self.learner.iterations,
            "driver_steps_undone": self.driver_steps_undone,
            "rows": self.rows,
            "replay_rows": self.rollout.rows,
            "replay_capacity": self.ppo.rollout_rows,
            "stale_rows": self.stale_rows,
            "stale_share": self.stale_rows / received,
            "unusable_rows": self.unusable_rows,
            "finished_rows": 0,
            "finished_laps": self.finished_laps,
            "kept_laps": 0,
            "fastest_lap_ms": self.fastest_lap_ms,
            "actor_version": self.version,
            "bad_chunks": self.bad_chunks,
            "dropped_chunks": 0 if self.server is None else self.server.dropped_chunks,
            "cars_connected": 0 if self.server is None else self.server.connections,
            "elapsed_s": time.monotonic() - self._started,
            "seconds_ingesting": self.seconds_ingesting,
            "seconds_training": self.seconds_training,
            "seconds_drawing": self.seconds_drawing,
            "seconds_updating": self.seconds_updating,
            "seconds_publishing": self.seconds_publishing,
            "replay_on_card": False,
            **self.rates,
            "entropy_alpha": float(self.learner.alpha.detach().cpu()),
            "q_mean": number("q_mean"),
            "critic_loss": number("critic_loss"),
            "policy_entropy": number("policy_entropy"),
            "approx_kl": number("approx_kl"),
            "clip_fraction": number("clip_fraction"),
            "explained_variance": number("explained_variance"),
            "steering_std": number("steering_std"),
            "lagged_share": number("lagged_share"),
            "fresh_log_prob_gap": number("fresh_log_prob_gap"),
            "epochs_done": None if metrics is None else int(metrics.epochs_done),
        }

    def write_status(self, *, running: bool) -> None:
        now = time.monotonic()
        then, updates, rows = self._rate_mark
        if now - then >= 1.0:
            span = now - then
            self.rates = {
                "updates_per_s": (self.updates - updates) / span,
                "samples_per_s": (self.updates - updates) * self.batch_size / span,
                "rows_per_s": (self.rows - rows) / span,
            }
            self._rate_mark = (now, self.updates, self.rows)
        status = _finite(self.status(running=running))
        with contextlib.suppress(PermissionError):
            atomic_json(self.root / LEARNER_STATUS_FILE, status, timeout_s=2.0)

    def run(
        self,
        stop: Callable[[], bool],
        *,
        report_every_s: float = 30.0,
        save_every_s: float = SAVE_EVERY_S,
        replay_cache: Path | None = None,
    ) -> None:
        """Learn until ``stop`` says so, saving every ``save_every_s`` and at the end. The
        last save also writes the replay to ``replay_cache`` when one is given."""

        self.serve()
        self.keep_folder = replay_cache
        self.follow_champion()
        self.publish()  # the cars start from this learner's driver, not ten different ones
        next_status = 0.0
        next_report = time.monotonic() + report_every_s
        next_save = time.monotonic() + save_every_s
        last_rows_at = time.monotonic()
        idle = False
        try:
            while not stop():
                began = time.perf_counter()
                added = self.ingest()
                between = time.perf_counter()
                if added:
                    last_rows_at = time.monotonic()
                    if idle:
                        idle = False
                        self.log("Rows are coming in again: learning goes on.")
                if not idle and time.monotonic() - last_rows_at > IDLE_WITHOUT_ROWS_S:
                    idle = True
                    self.log(
                        f"No rows from the cars for {IDLE_WITHOUT_ROWS_S:.0f} s (TICK down, or "
                        "every car stopped): learning waits for them, as learning the same "
                        "rows over and over would only learn them by heart."
                    )
                done = 0 if idle else self.train(0.25)
                self.seconds_ingesting += between - began
                self.seconds_training += time.perf_counter() - between
                if not added and not done:
                    time.sleep(0.05)  # nothing to read and not enough to learn from yet
                now = time.monotonic()
                if now >= next_status:
                    # Not more often: from WSL this file is written through the slow
                    # shared-folder path, and that time comes out of learning.
                    next_status = now + 5.0
                    self.follow_champion()
                    self.write_status(running=True)
                if now >= next_report:
                    next_report = now + report_every_s
                    self.log(self.describe())
                if now >= next_save and self.updates:
                    next_save = now + save_every_s
                    self.save()
        finally:
            self.ingest()  # what the cars sent while the last update ran
            self.publish()
            self.save(replay_cache)
            self.write_status(running=False)
            if self.server is not None:
                self.server.close()
            with contextlib.suppress(OSError):
                (self.root / ADDRESS_FILE).unlink()

    def describe(self) -> str:
        rates = self.rates
        if self.ppo is not None:
            return self._ppo_describe()
        if self.iqn is not None:
            memory, _start = self.learner.memory_now()
            rainbow = self._rainbow_status()
            randomness = (
                f" (IQN: newest {min(memory, self.replay.size):,} drawn from"
                + (
                    f" by priority, beta {rainbow['priority_beta']:.3g}"
                    if "priority_beta" in rainbow
                    else ""
                )
                + f", {self.learner.samples_per_row_now():.1f} samples per row), "
                f"epsilon {self.learner.epsilon:.3g}"
                + (
                    f", noisy nets (sigma {rainbow['noisy_sigma']:.3g})"
                    if rainbow.get("noisy_sigma") is not None
                    else ", noisy nets"
                    if "noisy_nets" in rainbow
                    else ""
                )
            )
        else:
            randomness = f", alpha {float(self.learner.alpha.detach().cpu()):.3g}"
            if self.method_settings is not None:
                randomness += (
                    f" ({self.method_settings.title}: "
                    f"{self.learner.updates_per_row_now():.3g} critic updates per row)"
                )
        return (
            f"[learner] {self.updates} updates ({rates['updates_per_s']:.1f}/s, "
            f"{rates['samples_per_s']:,.0f} samples/s), {self.rows:,} rows in "
            f"({rates['rows_per_s']:,.0f}/s), replay {self.replay.size:,}"
            + randomness
            + (
                ""
                if self.finished is None
                else f", finished laps {self.finished_laps} ({self.finished.size:,} rows kept"
                + (
                    ")"
                    if self.fastest_lap_ms is None
                    else f", fastest {self.fastest_lap_ms / 1000:.3f} s)"
                )
            )
        )

    def _ppo_describe(self) -> str:
        assert self.ppo is not None and self.rollout is not None
        rates, metrics = self.rates, self.last_metrics
        learned = (
            ""
            if metrics is None
            else f"; last update: kl {metrics.approx_kl:.3g}, clipped {metrics.clip_fraction:.0%}"
            f", value explains {metrics.explained_variance:.0%}"
        )
        fastest = (
            "" if self.fastest_lap_ms is None else f", fastest {self.fastest_lap_ms / 1000:.3f} s"
        )
        return (
            f"[learner] PPO: {self.learner.iterations} batches learned ({self.updates} steps, "
            f"{rates['updates_per_s']:.1f}/s), driver version {self.version}, "
            f"{self.rows:,} rows in ({rates['rows_per_s']:,.0f}/s), "
            f"{self.rollout.rows:,} of {self.ppo.rollout_rows:,} gathered, "
            f"{self.stale_rows:,} stale dropped, finished laps {self.finished_laps}{fastest}"
            + learned
        )


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    return value


def read_learner_status(root: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads((root / LEARNER_STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None
