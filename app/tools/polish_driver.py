"""Polish a saved driver directly on lap time: a search over its own weights.

Training teaches a driver through a reward, and a league's champion is the best of the
drivers its learner happened to pass through. This tool goes on from there with a second
kind of learning from the AI's own driving. Each round it makes slightly changed copies of
the driver's weights, drives every copy on the same starts in the headless simulator, and
moves the driver toward the changes that gave faster laps (an evolution strategy: mirrored
copies, weighted recombination of the better half). Nothing but the driver's own laps goes
in: no human laps, no optimiser output, no hand-made inputs. The result is a driver, not a
list of inputs.

A driver is timed on many slightly different starts, because one lap's time is partly luck.
By default these are "nudged" starts: real laps, driven from the first tick, in which only
the steering of the first two decisions is moved by a few steering levels (see ``NUDGED``
below for why, and for the league's "delayed" test starts, ``--start-kind delayed``). Three
sets of starts are kept apart:

- starts 116 to 163: the search draws a few of these each round to rank the copies;
- starts 0 to 15: after each round the moved driver is timed on all sixteen, and the best
  one so far by that time is what gets saved;
- starts 16 to 115: never used here. ``compare_drivers.py`` judges the saved driver against
  the one it came from on those (``--nudged`` for the nudged ones).

usage:
  polish_driver.py scan   --run 2-vacanza-1 [--driver FILE] [--part steer,all]
                          [--sizes 0.003,0.01,0.03] [--copies 16] [--starts 6]
  polish_driver.py polish --run 2-vacanza-1 --name NAME [--driver FILE] [--part steer]
                          [--size 0.01] [--copies 40] [--starts 5] [--minutes 30] [--continue]
  polish_driver.py lap    --run 2-vacanza-1 --driver FILE --out FOLDER [--copies 2000]

``scan`` only measures: how much copies changed by each size differ in lap time. ``polish``
writes into ``runs/polish/NAME/``: ``best-actor.pt`` (the best driver so far by its time on
starts 0 to 15), ``last-actor.pt`` and ``average-actor.pt`` (the driver as it stands, and the
average of the recent ones), ``polish.jsonl`` (one line a round) and ``state.npz`` (to go on
with ``--continue``). ``lap`` drives a driver from the standard start and writes that lap's
inputs as TICK input text; with ``--copies`` it also drives that many near-identical copies
from the standard start and keeps the fastest lap, the way a league's fastest lap is the
luckiest of its training laps.

The driver file is a league's ``league-best.pt`` or ``champion-actor.pt`` (the default is the
run's own ``league-best.pt``), a learner's ``learner-state.pt``, or an earlier ``best-actor.pt``.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import queue
import statistics
import sys
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

# Two kinds of start give a driver many different laps to be timed on.
#
# A league's test starts ("delayed", numbers below NUDGED): the car waits N ticks with no
# input, then the driver drives; the lap time is the race time less the wait. Measured on
# Vacanza (2026-11-18) these come out about 0.02 s faster than a lap from the standard start:
# the gym's clock reads -10 ms after a reset, so taking off N ticks takes off 10 ms too
# much, and a car that has waited three ticks or more also gets away better (5.2 against
# 3.8 km/h after the first decision). Fair between two drivers, flattering against a
# stopwatch.
#
# Nudged starts (NUDGED + n): the driver drives from the first tick, as in a real lap, and
# only the steering of its third to fifth decisions is moved by a few of the game's 127
# levels, at 10 to 25 km/h. That changes nothing a driver would notice and is enough to make
# the lap come out differently. The lap time is the race time, and NUDGED + 0 is the
# standard start itself. These are the default here.
NUDGED = 1000
STEER_LEVELS = 127
START_KINDS = ("nudged", "delayed")
# For either kind: 0 to 15 time the driver after each round, 16 to 115 are left for the
# final check (``compare_drivers.py``), 116 to 163 are what the search draws from, and 164
# to 263 are for choosing between a search's saved drivers (``auto_polish.py``), so that the
# final check stays untouched by any choice.
VALIDATION_NUMBERS = tuple(range(0, 16))
HELD_OUT_NUMBERS = tuple(range(16, 116))
SEARCH_NUMBERS = tuple(range(116, 164))
PICK_NUMBERS = tuple(range(164, 264))


def starts_of(kind: str, numbers: tuple[int, ...]) -> tuple[int, ...]:
    if kind not in START_KINDS:
        raise ValueError(f"the kind of start must be one of {START_KINDS}")
    return tuple(number + (NUDGED if kind == "nudged" else 0) for number in numbers)


# What a lap that did not finish counts as, in ms: worse than any finished lap, and less bad
# the further it got.
#
# It must be far above any lap of any map, so that a driver with one more unfinished lap
# always scores worse, whatever its other laps took. Until 2026-11-20 this was 30,000 less
# 10,000 times the share of the lap driven: on a 47 s map a crash at 90 % then counted as
# a 21 s lap and beat a finish, and on a 20 s map a crash in the last 0.3 % did.
UNFINISHED_MS = 10_000_000.0
UNFINISHED_PROGRESS_MS = 100_000.0
# Which weights the search may change:
#   steer  the last layer's steering row (257 numbers): how the driver's learned features
#          are read out into steering;
#   heads  that plus the pedal read-outs;
#   biases the steering row plus every hidden unit's bias (769 numbers on a 256x256 driver):
#          also shifts the features themselves;
#   top    the steering row plus the last hidden layer;
#   all    every weight that deterministic driving uses.
# The steering spread's row (how random training laps are) is never changed.
PARTS = ("steer", "biases", "heads", "top", "all")
POLISH_ROOT = PROJECT_ROOT / "runs" / "polish"
BEST_FILE = "best-actor.pt"
LAST_FILE = "last-actor.pt"
AVERAGE_FILE = "average-actor.pt"
STATE_FILE = "state.npz"
LOG_FILE = "polish.jsonl"
STOP_FILE = "stop"
ENDED_FILE = "ended.json"  # how the last polish call ended: time, flat or stopped
Layout = list[tuple[str, tuple[int, ...]]]
Flat = NDArray[np.float32]


# --------------------------------------------------------------------------------------
# A driver's weights as one row of numbers
# --------------------------------------------------------------------------------------


def layout_of(state: dict[str, Any]) -> Layout:
    return [(key, tuple(int(size) for size in value.shape)) for key, value in state.items()]


def flatten(state: dict[str, Any], layout: Layout) -> Flat:
    parts = [
        np.asarray(state[key].detach().cpu().numpy(), dtype=np.float32).ravel() for key, _ in layout
    ]
    return np.concatenate(parts)


def unflatten(flat: Flat, layout: Layout) -> dict[str, Any]:
    import torch

    state, at = {}, 0
    for key, shape in layout:
        size = math.prod(shape)
        state[key] = torch.from_numpy(
            np.array(flat[at : at + size], dtype=np.float32).reshape(shape)
        )
        at += size
    if at != flat.size:
        raise ValueError("the weights do not fit the driver's layout")
    return state


def search_space(flat: Flat, layout: Layout, part: str) -> tuple[NDArray[np.int64], Flat]:
    """The weights the search may change, and the size of a unit step for each.

    A unit step is the typical size of the weights it belongs to (a layer's root mean
    square; a bias takes its layer's), so that one ``size`` means the same share of change
    everywhere.
    """

    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}")
    offsets: dict[str, tuple[int, tuple[int, ...]]] = {}
    at = 0
    for key, shape in layout:
        offsets[key] = (at, shape)
        at += math.prod(shape)

    def numbers(key: str, row: int | None = None) -> NDArray[np.int64]:
        start, shape = offsets[key]
        if row is None:
            return np.arange(start, start + math.prod(shape), dtype=np.int64)
        width = math.prod(shape[1:])
        return np.arange(start + row * width, start + (row + 1) * width, dtype=np.int64)

    # Row 0 of the steering head is the steering's mean; row 1 is its spread.
    steer = (numbers("steering_head.weight", 0), numbers("steering_head.bias", 0))
    pedals = [
        (numbers(f"{name}.weight"), numbers(f"{name}.bias"))
        for name in ("pedal_logits", "joint_head")
        if f"{name}.weight" in offsets
    ]
    trunk = sorted(
        (
            key[: -len(".weight")]
            for key in offsets
            if key.startswith("trunk.") and key.endswith(".weight")
        ),
        key=lambda name: int(name.split(".")[1]),
    )
    layers = [(numbers(f"{name}.weight"), numbers(f"{name}.bias")) for name in trunk]

    def whole(layer: tuple[NDArray[np.int64], NDArray[np.int64]]) -> tuple[Any, list[Any]]:
        return layer[0], [layer[0], layer[1]]

    def bias_only(layer: tuple[NDArray[np.int64], NDArray[np.int64]]) -> tuple[Any, list[Any]]:
        return layer[0], [layer[1]]

    # Each entry: the weights whose typical size sets the step, and what may change.
    groups = {
        "steer": [whole(steer)],
        "biases": [*map(bias_only, layers), whole(steer)],
        "heads": [whole(steer), *map(whole, pedals)],
        "top": [*map(whole, layers[-1:]), whole(steer)],
        "all": [*map(whole, layers), whole(steer), *map(whole, pedals)],
    }[part]
    indices, scales = [], []
    for sized_by, changed in groups:
        typical = max(float(np.sqrt(np.mean(np.square(flat[sized_by], dtype=np.float64)))), 1e-3)
        for chosen in changed:
            indices.append(chosen)
            scales.append(np.full(chosen.size, typical, dtype=np.float32))
    return np.concatenate(indices), np.concatenate(scales)


def recombination_weights(copies: int) -> NDArray[np.float64]:
    """How much each of the better half of the copies counts: the best most, summing to 1."""

    if copies < 2 or copies % 2:
        raise ValueError("the number of copies must be even and at least 2")
    better = copies // 2
    raw = math.log(better + 0.5) - np.log(np.arange(1, better + 1))
    return raw / raw.sum()


def recombine(noise: Flat, scores: list[float], weights: NDArray[np.float64]) -> Flat:
    """The step the round's results point to: the better copies' changes, weighted.

    A round in which every copy scored the same points nowhere: no step. (Steering goes to
    the game in whole levels and pedals as the likeliest choice, so different weights can
    drive the very same lap.)
    """

    values = np.asarray(scores, dtype=np.float64)
    if values.size and float(values.max()) == float(values.min()):
        return np.zeros(noise.shape[1], dtype=np.float32)
    order = np.argsort(values, kind="stable")[: weights.size]
    return (weights[:, None] * noise[order]).sum(axis=0).astype(np.float32)


def is_flat(times: list[float], window: int, least_ms: float) -> bool:
    """Whether a search has stopped gaining: the middle time of the last ``window`` rounds
    is not at least ``least_ms`` better than that of the ``window`` rounds before them."""

    if window < 1 or len(times) < 2 * window:
        return False
    earlier = statistics.median(times[-2 * window : -window])
    later = statistics.median(times[-window:])
    return earlier - later < least_ms


def lap_score(laps: list[tuple[int, int | None, float]]) -> float:
    """One number for a driver's laps, in ms: lower is better."""

    values = [
        float(lap_ms) if lap_ms is not None else UNFINISHED_MS - UNFINISHED_PROGRESS_MS * progress
        for _start, lap_ms, progress in laps
    ]
    return statistics.fmean(values)


# --------------------------------------------------------------------------------------
# Simulators
# --------------------------------------------------------------------------------------


def build_car(setup: dict[str, Any]) -> tuple[Any, Any, Any]:
    """One simulator on the run's map with a driver to load weights into."""

    import torch

    torch.set_num_threads(1)
    from train_forever import load_run_config

    from tmrl_speedrun.forever_training import _ActorDriver, _new_learner
    from tmrl_speedrun.shared_learner import observation_dim_for
    from tmrl_speedrun.tickgym_environment import TickGymEnvironment, TickGymSettings
    from tmrl_speedrun.tracks import read_track

    track = None if setup["track"] is None else read_track(PROJECT_ROOT / "tracks", setup["track"])
    config = load_run_config(PROJECT_ROOT / setup["config"], track)
    backend = TickGymSettings.from_json(setup["backend"])
    learner = _new_learner(config, observation_dim_for(config, backend.sight), backend.network)
    environment = TickGymEnvironment(
        config,
        backend,
        best_lap_dir=None,
        fall_below_m=None if track is None else track.fall_below_m,
        kill_blocks=() if track is None or setup.get("no_blocks") else track.kill_blocks,
        log=lambda _text: None,
    )
    environment.start()
    return environment, learner.actor, _ActorDriver(learner.actor)


def start_nudges(start: int) -> tuple[int, ...]:
    """A nudged start's steering offsets, decision by decision, in steering levels.

    The third, fourth and fifth decisions are moved (0.10 to 0.25 s into the race, at 10 to
    25 km/h); the first two are left alone, because steering does nothing to a car that is
    barely rolling. Start ``NUDGED`` itself is the standard start: no offsets.
    """

    number = start - NUDGED
    if number <= 0:
        return ()
    return (0, 0, (number * 7) % 31 - 15, (number * 11) % 29 - 14, (number * 13) % 23 - 11)


def drive_lap(environment: Any, driver: Any, start: int) -> tuple[int | None, float, Any]:
    """One deterministic lap by the driver: the lap time (None if not finished).

    ``start`` below ``NUDGED`` is a league test start: wait that many ticks, then drive; the
    lap time is the race time less the wait. From ``NUDGED`` on it is a nudged start: a real
    lap from the first tick, and the lap time is the race time.
    """

    reset = environment.reset()
    waited, nudges = 0, ()
    if start >= NUDGED:
        nudges = start_nudges(start)
    elif start:
        reset = environment.delay_start(start)
        waited = start
    observation = reset.observation
    decision = 0
    while True:
        action = driver.act(np.asarray(observation))
        if decision < len(nudges) and nudges[decision]:
            steering = float(action.steering) + nudges[decision] / STEER_LEVELS
            action = type(action)(min(1.0, max(-1.0, steering)), action.throttle, action.brake)
        decision += 1
        result = environment.step(action)
        observation = result.observation
        if result.terminated or result.truncated:
            if result.reason == "finish":
                lap_ms = int(result.frame.race_time_ms) - waited * int(environment.tick_ms)
                return lap_ms, 1.0, result
            return None, float(result.info.get("progress_fraction") or 0.0), result


def _simulator(setup: dict[str, Any], tasks: Any, results: Any) -> None:
    environment = None
    try:
        environment, actor, driver = build_car(setup)
        base: Flat = setup["base"]
        indices = setup["indices"]
        layout: Layout = setup["layout"]
        results.put(("ready", None, None))
        while True:
            task = tasks.get()
            if task is None:
                break
            tag, values, starts = task
            flat = base.copy()
            if values is not None:
                flat[indices] = values
            actor.load_state_dict(unflatten(flat, layout))
            laps = []
            for start in starts:
                lap_ms, progress, _result = drive_lap(environment, driver, int(start))
                laps.append((int(start), lap_ms, progress))
            results.put(("laps", tag, laps))
    except BaseException:  # the main process must hear of it, whatever it was
        results.put(("error", None, traceback.format_exc()))
    finally:
        if environment is not None:
            environment.close()


class Simulators:
    """Several simulators, each in its own process, that time weights on starts."""

    def __init__(self, setup: dict[str, Any], workers: int) -> None:
        context = multiprocessing.get_context("spawn")
        self.tasks: Any = context.Queue()
        self.results: Any = context.Queue()
        self.processes = [
            context.Process(target=_simulator, args=(setup, self.tasks, self.results), daemon=True)
            for _ in range(workers)
        ]
        for process in self.processes:
            process.start()
        for _ in self.processes:
            self._take(timeout_s=180.0)

    def _take(self, timeout_s: float = 300.0) -> tuple[Any, Any]:
        try:
            kind, tag, payload = self.results.get(timeout=timeout_s)
        except queue.Empty:
            raise SystemExit("a simulator did not answer; is TICK running?") from None
        if kind == "error":
            raise SystemExit(f"a simulator stopped:\n{payload}")
        return tag, payload

    def time(
        self, jobs: list[tuple[Any, Flat | None, tuple[int, ...]]]
    ) -> dict[Any, list[tuple[int, int | None, float]]]:
        """Drive every job (tag, the changed weights or None for the base, starts)."""

        for job in jobs:
            self.tasks.put(job)
        timed: dict[Any, list[tuple[int, int | None, float]]] = {}
        for _ in jobs:
            tag, laps = self._take()
            timed[tag] = laps
        return timed

    def time_spread(
        self, tag: Any, values: Flat | None, starts: tuple[int, ...]
    ) -> list[tuple[int, int | None, float]]:
        """One driver on many starts, shared out over all the simulators."""

        share = max(1, len(self.processes))
        jobs = [
            ((tag, index), values, starts[index::share])
            for index in range(share)
            if starts[index::share]
        ]
        timed = self.time(jobs)
        return sorted(lap for laps in timed.values() for lap in laps)

    def close(self) -> None:
        for _ in self.processes:
            self.tasks.put(None)
        for process in self.processes:
            process.join(timeout=20.0)
            if process.is_alive():
                process.terminate()


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def refuse_iqn_driver(path: Path) -> None:
    """This tool changes a QR-SAC driver's weights; an IQN driver is refused by name."""

    from compare_drivers import driver_settings

    if path.is_file() and driver_settings(path) is not None:
        raise SystemExit(
            f"{path} is an IQN driver (algorithms/iqn.py); this tool fine-tunes and replays "
            "QR-SAC drivers only. Time an IQN driver with tools/compare_drivers.py."
        )


def load_setup(
    args: argparse.Namespace, part: str
) -> tuple[dict[str, Any], Flat, Path, dict[str, Any]]:
    from compare_drivers import actor_state, run_setup

    root, config, backend, track = run_setup(args.run)
    source = Path(args.driver) if args.driver else root / "league-best.pt"
    if not source.is_file():
        raise SystemExit(f"driver file not found: {source}")
    refuse_iqn_driver(source)
    state = actor_state(source)
    layout = layout_of(state)
    base = flatten(state, layout)
    indices, scale = search_space(base, layout, part)
    from tmrl_speedrun.safe_load import load_state
    saved = load_state(source)
    about = {
        key: saved[key]
        for key in (
            "schema_version",
            "observation_dim",
            "hidden_sizes",
            "pedal_modes",
            "hybrid_mode_distribution",
        )
        if isinstance(saved, dict) and key in saved
    }
    setup = {
        "config": config, "backend": backend, "track": track, "no_blocks": False,
        "layout": layout, "base": base, "indices": indices, "scale": scale,
    }  # fmt: skip
    return setup, scale, source, about


def describe_laps(laps: list[tuple[int, int | None, float]]) -> str:
    finished = [lap_ms for _start, lap_ms, _progress in laps if lap_ms is not None]
    if not finished:
        return f"finished 0 of {len(laps)}"
    text = f"mean {statistics.fmean(finished) / 1000:.3f} s, fastest {min(finished) / 1000:.3f} s"
    return (
        text if len(finished) == len(laps) else f"finished {len(finished)} of {len(laps)}; {text}"
    )


def measure_sizes(
    simulators: Simulators,
    base_values: Flat,
    scale: Flat,
    sizes: list[float],
    copies: int,
    starts: tuple[int, ...],
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int | None, float]], list[dict[str, Any]]]:
    """The unchanged driver's laps, and for each size what copies changed by it lose or gain.

    ``mean_ms`` and the rest are against the unchanged driver, over the copies that
    finished every start (None when fewer than two did).
    """

    own = simulators.time_spread("base", None, starts)
    own_score = lap_score(own)
    rows: list[dict[str, Any]] = []
    for size in sizes:
        noise = rng.standard_normal((copies, base_values.size), dtype=np.float32)
        jobs = [
            (index, base_values + size * scale * noise[index], starts) for index in range(copies)
        ]
        began = time.monotonic()
        timed = simulators.time(jobs)
        took = time.monotonic() - began
        differences = [
            lap_score(timed[index]) - own_score
            for index in range(copies)
            if all(lap is not None for _a, lap, _p in timed[index])
        ]
        row: dict[str, Any] = {
            "size": size, "copies": copies, "finished_all": len(differences),
            "mean_ms": None, "spread_ms": None, "best_ms": None, "faster": None,
            "laps": copies * len(starts), "seconds": took,
        }  # fmt: skip
        if len(differences) >= 2:
            row.update(
                mean_ms=statistics.fmean(differences),
                spread_ms=statistics.stdev(differences),
                best_ms=min(differences),
                faster=sum(1 for d in differences if d < 0),
            )
        rows.append(row)
    return own, rows


def describe_size(row: dict[str, Any]) -> str:
    line = (
        f"size {row['size']:g}: {row['finished_all']} of {row['copies']} copies "
        "finished every start"
    )
    if row["mean_ms"] is not None:
        line += (
            f"; against unchanged: mean {row['mean_ms']:+.0f} ms, "
            f"spread {row['spread_ms']:.0f} ms, best {row['best_ms']:+.0f} ms, "
            f"{row['faster']} faster"
        )
    rate = row["laps"] / row["seconds"]
    return f"{line}  ({row['laps']} laps in {row['seconds']:.0f} s = {rate:.1f} laps/s)"


def scan(args: argparse.Namespace) -> int:
    """How much do copies changed by each size differ in lap time? Measures; changes nothing."""

    rng = np.random.default_rng(args.seed)
    pool = starts_of(args.start_kind, SEARCH_NUMBERS)
    starts = tuple(int(s) for s in sorted(rng.choice(pool, size=args.starts, replace=False)))
    sizes = [float(text) for text in args.sizes.split(",")]
    for part in args.part.split(","):
        setup, scale, source, _about = load_setup(args, part)
        base_values = setup["base"][setup["indices"]]
        simulators = Simulators(setup, args.workers)
        try:
            print(
                f"part '{part}' ({base_values.size:,} weights) of {source.name}; "
                f"starts {list(starts)}",
                flush=True,
            )
            own, rows = measure_sizes(
                simulators, base_values, scale, sizes, args.copies, starts, rng
            )
            print(f"  unchanged: {describe_laps(own)}")
            for row in rows:
                print(f"  {describe_size(row)}", flush=True)
        finally:
            simulators.close()
    return 0


SEARCH_FIELDS = ("center", "best", "best_ms", "size", "round", "laps", "part")


def save_search(path: Path, **arrays: Any) -> None:
    """Write the search's state whole or not at all. np.savez writes into the file it is
    given, so a hard stop or a power cut in the middle of a save would leave a broken file
    as the only one; here it goes to a temporary file first and is then put in place."""

    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:  # a handle: savez adds ".npz" to other names
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_search(path: Path) -> dict[str, Any]:
    """The saved search, every field read; a file that cannot be read stops the run with
    words on what to do, instead of starting the search again over a better best.pt."""

    try:
        with np.load(path) as kept:
            saved = {name: kept[name] for name in kept.files}
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as exc:
        problem = f"{type(exc).__name__}: {exc}"
    else:
        missing = [name for name in SEARCH_FIELDS if name not in saved]
        if not missing:
            return saved
        problem = f"it lacks {', '.join(missing)}"
    raise SystemExit(
        f"the saved search {path} cannot be read ({problem}). Move it aside to start this "
        "stage's search again; best.pt keeps the best driver found so far."
    )


def save_driver(
    folder: Path,
    name: str,
    flat: Flat,
    layout: Layout,
    about: dict[str, Any],
    record: dict[str, Any],
) -> None:
    import torch

    temporary = folder / (name + ".tmp")
    torch.save(
        {**about, "kind": "polished_actor_v1", "actor": unflatten(flat, layout), "record": record},
        temporary,
    )
    temporary.replace(folder / name)


def polish(args: argparse.Namespace) -> int:
    if args.copies < 4 or args.copies % 2:
        raise SystemExit("--copies must be even and at least 4")
    if not 1 <= args.starts <= len(SEARCH_NUMBERS):
        raise SystemExit(f"--starts must be between 1 and {len(SEARCH_NUMBERS)}")
    kind = args.start_kind
    pool = starts_of(kind, SEARCH_NUMBERS)
    validation = starts_of(kind, VALIDATION_NUMBERS)
    folder = POLISH_ROOT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STOP_FILE).unlink(missing_ok=True)
    setup, scale, source, about = load_setup(args, args.part)
    layout: Layout = setup["layout"]
    base: Flat = setup["base"]
    indices = setup["indices"]
    rng = np.random.default_rng(args.seed)
    size = 0.01 if args.size is None else float(args.size)
    center = base[indices].copy()
    round_number, laps_driven, since_best = 0, 0, 0
    best_values, best_ms = center.copy(), math.inf
    if getattr(args, "continue"):
        kept = read_search(folder / STATE_FILE)
        if str(kept["part"]) != args.part or kept["center"].size != center.size:
            raise SystemExit("the saved search was over another part of the driver")
        saved_kind = str(kept["kind"]) if "kind" in kept else "delayed"
        if saved_kind != kind:
            raise SystemExit("the saved search timed its laps on the other kind of start")
        center, best_values = kept["center"].astype(np.float32), kept["best"].astype(np.float32)
        best_ms = float(kept["best_ms"])
        size = float(kept["size"]) if args.size is None else float(args.size)
        round_number, laps_driven = int(kept["round"]), int(kept["laps"])
        rng = np.random.default_rng([args.seed, round_number])
    weights = recombination_weights(args.copies)
    half = args.copies // 2
    simulators = Simulators(setup, args.workers)
    began = time.monotonic()
    stop_at = began + args.minutes * 60.0
    stop_files = [folder / STOP_FILE]
    if getattr(args, "stop_file", None):
        stop_files.append(Path(args.stop_file))
    flat_rounds = int(getattr(args, "flat_rounds", 0) or 0)
    flat_ms = float(getattr(args, "flat_ms", 3.0))
    centers: list[float] = []  # the driver's time after each of this call's rounds
    ended = "time"

    def validate(values: Flat) -> tuple[float, list[tuple[int, int | None, float]]]:
        laps = simulators.time_spread("validation", values, validation)
        return lap_score(laps), laps

    def keep(name: str, values: Flat, ms: float | None) -> None:
        flat = base.copy()
        flat[indices] = values
        record = {
            "polished_from": str(source), "part": args.part, "round": round_number,
            "time_ms": ms, "starts": f"{kind} {VALIDATION_NUMBERS[0]} to {VALIDATION_NUMBERS[-1]}",
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }  # fmt: skip
        save_driver(folder, name, flat, layout, about, record)

    average: Flat | None = None

    try:
        own_ms, own_laps = validate(base[indices])
        laps_driven += len(own_laps)
        print(f"polishing {source} ({center.size:,} weights, part '{args.part}') into {folder}")
        print(f"  before: {describe_laps(own_laps)} on the {kind} starts 0 to 15", flush=True)
        if not getattr(args, "continue"):
            best_ms = own_ms
        with (folder / LOG_FILE).open("a", encoding="utf-8") as log:
            while time.monotonic() < stop_at:
                if any(file.exists() for file in stop_files):
                    ended = "stopped"
                    break
                if is_flat(centers, flat_rounds, flat_ms):
                    ended = "flat"
                    print(
                        f"  no longer gaining: under {flat_ms:g} ms over the last "
                        f"{flat_rounds} rounds",
                        flush=True,
                    )
                    break
                round_number += 1
                starts = tuple(
                    int(s) for s in sorted(rng.choice(pool, size=args.starts, replace=False))
                )
                noise = rng.standard_normal((half, center.size), dtype=np.float32)
                noise = np.concatenate([noise, -noise])  # mirrored: every change and its opposite
                jobs = [
                    (index, center + size * scale * noise[index], starts)
                    for index in range(args.copies)
                ]
                timed = simulators.time(jobs)
                scores = [lap_score(timed[index]) for index in range(args.copies)]
                laps_driven += args.copies * len(starts)
                center = center + args.rate * size * scale * recombine(noise, scores, weights)
                center_ms, center_laps = validate(center)
                laps_driven += len(center_laps)
                centers.append(center_ms)
                improved = center_ms < best_ms
                if improved:
                    best_values, best_ms, since_best = center.copy(), center_ms, 0
                    keep(BEST_FILE, best_values, best_ms)
                else:
                    since_best += 1
                # One round's time on sixteen starts is partly luck, and "the best so far"
                # is picked for its luck too. The driver as it now stands and the average
                # of the recent ones are kept beside it, to be judged on fresh starts.
                average = (
                    center.copy()
                    if average is None
                    else args.smooth * average + (1.0 - args.smooth) * center
                )
                keep(LAST_FILE, center, center_ms)
                keep(AVERAGE_FILE, average, None)
                finished = sum(
                    1
                    for index in range(args.copies)
                    if all(lap is not None for _a, lap, _p in timed[index])
                )
                line = {
                    "round": round_number, "size": size, "starts": list(starts),
                    "copies_best_ms": min(scores), "copies_middle_ms": statistics.median(scores),
                    "copies_finished": finished, "center_ms": center_ms, "best_ms": best_ms,
                    "laps": laps_driven, "elapsed_s": round(time.monotonic() - began, 1),
                }  # fmt: skip
                log.write(json.dumps(line) + "\n")
                log.flush()
                middle_s = statistics.median(scores) / 1000
                print(
                    f"round {round_number}: copies {min(scores) / 1000:.3f} to {middle_s:.3f} s "
                    f"(middle), {finished}/{args.copies} finished all; "
                    f"driver now {center_ms / 1000:.3f} s{' (new best)' if improved else ''}, "
                    f"best {best_ms / 1000:.3f} s; size {size:g}; "
                    f"{laps_driven} laps, {(time.monotonic() - began) / 60:.1f} min",
                    flush=True,
                )
                if since_best >= args.patience:
                    # No better driver for a while: go back to the best and take smaller steps.
                    center, size, since_best = best_values.copy(), size * args.shrink, 0
                    print(f"  back to the best driver; size now {size:g}", flush=True)
                save_search(
                    folder / STATE_FILE, center=center, best=best_values, best_ms=best_ms,
                    size=size, round=round_number, laps=laps_driven, part=args.part, kind=kind,
                )  # fmt: skip
        print(
            f"done: {own_ms / 1000:.3f} s -> {best_ms / 1000:.3f} s on the {kind} starts 0 to 15 "
            f"after {round_number} rounds, {laps_driven} laps"
        )
        print(
            f"best driver: {folder / BEST_FILE}"
            if best_ms < own_ms
            else "no better driver was found"
        )
        (folder / ENDED_FILE).write_text(
            json.dumps({"ended": ended, "rounds": len(centers), "size": size}), encoding="utf-8"
        )
    finally:
        simulators.close()
    return 0


def lap(args: argparse.Namespace) -> int:
    """Drive a driver from the standard start and keep that lap's inputs."""

    import torch
    from compare_drivers import actor_state, run_setup

    _root, config, backend, track = run_setup(args.run)
    setup: dict[str, Any] = {
        "config": config,
        "backend": backend,
        "track": track,
        "no_blocks": False,
    }
    refuse_iqn_driver(Path(args.driver))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = actor_state(Path(args.driver))
    layout = layout_of(state)
    chosen = flatten(state, layout)
    note: dict[str, Any] = {"driver": str(args.driver), "seed": backend.get("seed")}
    if args.copies:
        # A lap's time is partly luck: the smallest change to a driver moves one lap by
        # hundredths either way. A league's "fastest lap" is the luckiest of its many
        # training laps; this is the same pick among near-identical copies of one driver,
        # every one driven from the standard start.
        indices, scale = search_space(chosen, layout, "steer")
        rng = np.random.default_rng(args.seed)
        noise = rng.standard_normal((args.copies, indices.size), dtype=np.float32)
        values = chosen[indices] + args.size * scale * noise
        simulators = Simulators(
            {**setup, "layout": layout, "base": chosen, "indices": indices}, args.workers
        )
        try:
            timed = simulators.time(
                [
                    ("own", None, (0,)),
                    *((index, values[index], (0,)) for index in range(args.copies)),
                ]
            )
        finally:
            simulators.close()
        times = {tag: laps[0][1] for tag, laps in timed.items() if laps[0][1] is not None}
        if not times:
            print("no copy finished from the standard start")
            return 1
        copies = sorted(value for tag, value in times.items() if tag != "own")
        fastest = min(times, key=lambda tag: times[tag])
        own = times.get("own")
        # Only the driver itself may have finished: then it is the lap kept, and no copy
        # has a middle or fastest time to show.
        spread = (
            f"middle {statistics.median(copies) / 1000:.3f} s, fastest {copies[0] / 1000:.3f} s"
            if copies
            else "none to compare"
        )
        print(
            f"the driver itself: {'did not finish' if own is None else f'{own / 1000:.3f} s'}; "
            f"{len(copies)} of {args.copies} copies finished: {spread}"
        )
        note.update(copies=args.copies, size=args.size, copy_seed=args.seed, own_ms=own)
        if fastest != "own":
            chosen = chosen.copy()
            chosen[indices] = values[fastest]
    environment, actor, driver = build_car(setup)
    try:
        actor.load_state_dict(unflatten(chosen, layout))
        lap_ms, _progress, result = drive_lap(environment, driver, 0)
        if lap_ms is None:
            print(f"the lap from the standard start did not finish ({result.reason})")
            return 1
        name = f"lap-{lap_ms / 1000:.3f}s.txt"
        exported = environment.export_lap(out / name)
        torch.save(
            {
                "kind": "polished_actor_v1",
                "actor": unflatten(chosen, layout),
                "record": {**note, "time_ms": lap_ms},
            },
            out / "lap-driver.pt",
        )
        (out / "lap.json").write_text(
            json.dumps(
                {
                    "finish_ms": lap_ms,
                    "exported_finish_ms": exported,
                    "inputs": name,
                    # The run it was driven on: the Maps page files the lap under its map.
                    "run": args.run,
                    **note,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"standard start: {lap_ms / 1000:.3f} s; inputs in {out / name}")
        if not args.copies:
            nudged = starts_of("nudged", VALIDATION_NUMBERS)[1:]
            others = [drive_lap(environment, driver, start)[0] for start in nudged]
            print(
                "nudged starts 1 to 15:",
                [None if value is None else value / 1000 for value in others],
            )
    finally:
        environment.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("scan", "polish", "lap"):
        sub = commands.add_parser(name)
        sub.add_argument("--run", required=True, help="the run whose map and recipe to drive")
        sub.add_argument(
            "--driver", default=None, help="the driver's file (default: the run's league-best.pt)"
        )
        sub.add_argument("--workers", type=int, default=10, help="simulators to run at once")
        sub.add_argument("--seed", type=int, default=1)
        if name == "lap":
            sub.add_argument(
                "--out", required=True, help="the folder to write the lap's inputs into"
            )
            sub.add_argument(
                "--copies",
                type=int,
                default=0,
                help="also try this many near-identical copies and keep the fastest lap",
            )
            sub.add_argument("--size", type=float, default=0.003, help="how much the copies differ")
            continue
        sub.add_argument(
            "--copies",
            type=int,
            default=16 if name == "scan" else 40,
            help="changed copies per round",
        )
        sub.add_argument(
            "--starts", type=int, default=6 if name == "scan" else 5, help="starts each copy drives"
        )
        sub.add_argument(
            "--start-kind",
            default="nudged",
            choices=START_KINDS,
            help="nudged: real laps whose first two steering decisions are moved a little "
            "(default); delayed: the league's test starts",
        )
    scan_parser, polish_parser = commands.choices["scan"], commands.choices["polish"]
    scan_parser.add_argument("--part", default="steer,all", help=f"comma-separated, from {PARTS}")
    scan_parser.add_argument(
        "--sizes", default="0.003,0.01,0.03,0.1", help="sizes of change to try"
    )
    polish_parser.add_argument(
        "--name", required=True, help="the folder under runs/polish to write into"
    )
    polish_parser.add_argument("--part", default="steer", choices=PARTS)
    polish_parser.add_argument(
        "--size",
        type=float,
        default=None,
        help="size of the copies' changes (default 0.01, or the saved search's)",
    )
    polish_parser.add_argument(
        "--rate", type=float, default=1.0, help="how far to move along the round's step"
    )
    polish_parser.add_argument("--minutes", type=float, default=30.0)
    polish_parser.add_argument(
        "--smooth", type=float, default=0.9, help="how much of the running average each round keeps"
    )
    polish_parser.add_argument(
        "--patience",
        type=int,
        default=10_000,
        help="rounds without a better driver before stepping back",
    )
    polish_parser.add_argument(
        "--shrink", type=float, default=0.7, help="what the size is multiplied by then"
    )
    polish_parser.add_argument(
        "--continue", action="store_true", help="go on from the folder's saved search"
    )
    polish_parser.add_argument(
        "--flat-rounds",
        type=int,
        default=0,
        help="stop early once the driver's time over this many rounds is no better than over "
        "the same number before them (0: run the full time)",
    )
    polish_parser.add_argument(
        "--flat-ms", type=float, default=3.0, help="what counts as better for --flat-rounds"
    )
    polish_parser.add_argument("--stop-file", default=None, help="also stop when this file exists")
    args = parser.parse_args(argv)
    return {"scan": scan, "polish": polish, "lap": lap}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
