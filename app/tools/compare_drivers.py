"""Compare two saved drivers on the same starts: a sharper fair test.

A league's own test gives each driver 16 starts. With laps that differ by about a tenth of
a second from one start to the next, that cannot tell drivers apart that are a few
hundredths apart. Here both drivers drive the same starts (100 by default, none of them
used by the league's own tests), and the result is judged start by start: on the same start
most of the luck is the same for both, so the differences are far steadier than the times.

A start is "wait N ticks before the first decision" (the league's start variants). The
drivers drive as in a test: mean steering and the most likely pedals, no randomness. Only
headless (tickgym) runs can be compared. Nothing is written into the run.

Times on those starts come out about 0.02 s faster than a lap from the standard start (the
wait is over-counted and a car that has waited gets away better; see ``polish_driver.py``).
That is the same for both drivers, so the difference between them stands. With ``--nudged``
the starts are real laps instead (driven from the first tick, with the steering of the
third to fifth decisions moved a little), and the times are real lap times.

usage:
  compare_drivers.py --run 2-vacanza-1 --a <driver file> --b <driver file>
                     [--starts 100] [--first 16] [--workers 10] [--no-blocks] [--nudged]

A driver file is a league's ``league-best.pt`` or ``champion-actor.pt``, or a shared
learner's ``learner-state.pt``. An IQN driver (algorithms/iqn.py) is recognised from its file
and driven greedily, its action values the mean over fixed quantile fractions.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

# The league's tests use starts 0 to 15 and, since 2026-12-04, time each champion on starts
# 16 to 31; comparisons begin after them.
FIRST_HELD_OUT_START = 32
# How many starts a comparison drives unless told: on short maps one start's difference
# varies by tens of milliseconds and 100 starts see a few hundredths. On a long race it
# varies by seconds (G - Sanded Scree, 10 laps: about 6.5 s), and 100 starts see only about
# 1.3 s; 700 see about 0.5 s.
SHORT_RACE_STARTS = 100
LONG_RACE_STARTS = 700
LONG_RACE_MS = 60_000.0


def actor_state(path: Path) -> dict[str, Any]:
    """The driver's weights from any of the files a league keeps."""


    from tmrl_speedrun.safe_load import load_state
    saved = load_state(path)
    if isinstance(saved, dict):
        if isinstance(saved.get("actor"), dict):
            return saved["actor"]
        learner = saved.get("learner")
        if isinstance(learner, dict) and isinstance(learner.get("actor"), dict):
            return learner["actor"]
    raise SystemExit(f"{path} holds no driver this tool knows how to read")


def driver_settings(path: Path) -> Any:
    """The IQN settings an IQN driver's file carries; ``None`` for a QR-SAC driver."""

    from tmrl_speedrun.algorithms.iqn import settings_in
    from tmrl_speedrun.safe_load import load_state

    return settings_in(load_state(path))


def run_setup(run_name: str) -> tuple[Path, str, dict[str, Any], str | None]:
    """The run's folder, its recipe, its gym record and its track."""

    root = PROJECT_ROOT / "runs" / "forever" / run_name
    try:
        record = json.loads((root / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read run '{run_name}': {exc}") from exc
    backend = record.get("backend")
    if not isinstance(backend, dict) or backend.get("kind") != "tickgym":
        raise SystemExit(f"run '{run_name}' does not drive a headless gym")
    config = record.get("config")
    members = (record.get("league") or {}).get("members") or []
    if members and isinstance(members[0], dict) and members[0].get("config"):
        config = members[0]["config"]
    if not isinstance(config, str):
        raise SystemExit(f"run '{run_name}' names no recipe")
    return root, config, backend, record.get("track")


def same_map_track(own: str | None, other: str) -> str:
    """``other`` if it is a track of the map the run's own track is of; a driver is never
    timed on another map by a slip of the hand."""

    from tmrl_speedrun.tracks import read_track

    if own is None:
        raise SystemExit("the run has no track, so it cannot be timed on another one")
    first = read_track(PROJECT_ROOT / "tracks", own)
    second = read_track(PROJECT_ROOT / "tracks", other)
    if first.map_uid != second.map_uid:
        raise SystemExit(f"track '{other}' is of another map than the run's track '{own}'")
    return other


def drive_starts(job: dict[str, Any]) -> list[tuple[int, str, int | None, str]]:
    """In one process: both drivers on each of this job's starts."""

    import torch

    torch.set_num_threads(1)
    from polish_driver import NUDGED, drive_lap
    from train_forever import load_run_config

    from tmrl_speedrun.forever_training import _ActorDriver, _new_learner
    from tmrl_speedrun.shared_learner import observation_dim_for
    from tmrl_speedrun.tickgym_environment import TickGymEnvironment, TickGymSettings
    from tmrl_speedrun.tracks import read_track

    track = None if job["track"] is None else read_track(PROJECT_ROOT / "tracks", job["track"])
    config = load_run_config(PROJECT_ROOT / job["config"], track)
    backend = TickGymSettings.from_json(job["backend"])
    drivers = {}
    for name in ("a", "b"):
        iqn = driver_settings(Path(job[name]))
        learner = _new_learner(
            config,
            observation_dim_for(config, backend.sight),
            None if iqn is not None else backend.network,
            iqn,
        )
        learner.actor.load_state_dict(actor_state(Path(job[name])))
        drivers[name] = _ActorDriver(learner.actor)
    blocks = () if track is None or job["no_blocks"] else track.kill_blocks
    results: list[tuple[int, str, int | None, str]] = []
    with tempfile.TemporaryDirectory() as scratch:
        environment = TickGymEnvironment(
            config,
            backend,
            best_lap_dir=Path(scratch),
            fall_below_m=None if track is None else track.fall_below_m,
            kill_blocks=blocks,
            log=lambda _text: None,
        )
        try:
            environment.start()
            for start in job["starts"]:
                for name, driver in drivers.items():
                    code = start + NUDGED if job.get("nudged") else start
                    lap_ms, _progress, result = drive_lap(environment, driver, code)
                    results.append((start, name, lap_ms, str(result.reason)))
        finally:
            environment.close()
    return results


def describe(label: str, times: list[int], starts: int) -> str:
    if not times:
        return f"{label}: finished 0 of {starts} starts"
    ordered = sorted(times)
    return (
        f"{label}: finished {len(times)} of {starts}; mean {statistics.fmean(times) / 1000:.3f} s, "
        f"middle {statistics.median(times) / 1000:.3f} s, fastest {ordered[0] / 1000:.3f} s, "
        f"slowest {ordered[-1] / 1000:.3f} s"
    )


def default_starts(run: str) -> int:
    """``LONG_RACE_STARTS`` where the run's league champion takes over ``LONG_RACE_MS``."""

    try:
        record = json.loads(
            (PROJECT_ROOT / "runs" / "forever" / run / "league-best.json").read_text(
                encoding="utf-8"
            )
        )
        time_ms = float(record["time_ms"])
    except (OSError, ValueError, KeyError, TypeError):
        return SHORT_RACE_STARTS
    return LONG_RACE_STARTS if time_ms > LONG_RACE_MS else SHORT_RACE_STARTS


def finish_verdict(times: dict[str, dict[int, int | None]], starts: list[int]) -> str | None:
    """The verdict when one driver finishes clearly more of the starts than the other: on
    the starts only one of them finished, a sign test at two standard deviations. ``None``
    when finishing does not tell them apart and their times should decide."""

    only_a = sum(1 for s in starts if times["a"].get(s) is not None and times["b"].get(s) is None)
    only_b = sum(1 for s in starts if times["b"].get(s) is not None and times["a"].get(s) is None)
    split = only_a + only_b
    if split < 3 or abs(only_a - only_b) < 2.0 * math.sqrt(split):
        return None
    better, worse = ("A", "B") if only_a > only_b else ("B", "A")
    return (
        f"{better} finishes more often: {max(only_a, only_b)} starts only it finished, "
        f"{min(only_a, only_b)} only {worse} finished (times on the rest are not the question)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="the run whose map and recipe to drive")
    parser.add_argument("--a", required=True, help="the first driver's file")
    parser.add_argument("--b", required=True, help="the second driver's file")
    parser.add_argument(
        "--starts",
        type=int,
        default=None,
        help=(
            f"how many starts (default {SHORT_RACE_STARTS}; {LONG_RACE_STARTS} where the "
            f"league's champion takes over {LONG_RACE_MS / 1000:.0f} s)"
        ),
    )
    parser.add_argument(
        "--first",
        type=int,
        default=FIRST_HELD_OUT_START,
        help=(
            f"the first start's number (default {FIRST_HELD_OUT_START}: the league's tests "
            "and champion timing use the ones before it)"
        ),
    )
    parser.add_argument("--workers", type=int, default=10, help="simulators to run at once")
    parser.add_argument(
        "--no-blocks",
        action="store_true",
        help="ignore the map's kill blocks (to time a driver from before a block was placed)",
    )
    parser.add_argument(
        "--nudged",
        action="store_true",
        help="time real laps (steering nudged early on) instead of the league's delayed starts",
    )
    parser.add_argument(
        "--track",
        default=None,
        help="time on this track of the same map instead of the run's own (its kill blocks "
        "and fall rule): a driver trained on a copy of a track with one more kill block is "
        "timed on the track as it was",
    )
    parser.add_argument("--json", default=None, help="also write every lap to this file")
    args = parser.parse_args(argv)
    if args.starts is None:
        args.starts = default_starts(args.run)
    if args.starts < 2 or args.first < 0 or args.workers < 1:
        raise SystemExit("--starts must be 2 or more; --first and --workers cannot be negative")
    for name in ("a", "b"):
        if not Path(getattr(args, name)).is_file():
            raise SystemExit(f"driver file not found: {getattr(args, name)}")

    _root, config, backend, track = run_setup(args.run)
    if args.track:
        track = same_map_track(track, args.track)
    starts = list(range(args.first, args.first + args.starts))
    workers = min(args.workers, len(starts))
    jobs = [
        {
            "config": config, "backend": backend, "track": track, "no_blocks": args.no_blocks,
            "nudged": args.nudged,
            "a": str(Path(args.a).resolve()), "b": str(Path(args.b).resolve()),
            "starts": starts[index::workers],
        }
        for index in range(workers)
    ]  # fmt: skip
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        laps = [lap for part in pool.map(drive_starts, jobs) for lap in part]

    times: dict[str, dict[int, int | None]] = {"a": {}, "b": {}}
    reasons: dict[str, dict[str, int]] = {"a": {}, "b": {}}
    for start, name, lap_ms, reason in laps:
        times[name][start] = lap_ms
        reasons[name][reason] = reasons[name].get(reason, 0) + 1
    kind = "nudged starts, real lap times" if args.nudged else "starts"
    print(f"{args.starts} {kind} ({args.first} to {starts[-1]}) on run '{args.run}'"
          + (f", timed on track '{track}'" if args.track else "")
          + (", kill blocks ignored" if args.no_blocks else ""))  # fmt: skip
    for name, path in (("a", args.a), ("b", args.b)):
        finished = [value for value in times[name].values() if value is not None]
        print(describe(f"  {name.upper()} ({Path(path).name})", finished, args.starts))
        unfinished = {key: value for key, value in reasons[name].items() if key != "finish"}
        if unfinished:
            print(f"      did not finish: {unfinished}")
    both = [s for s in starts if times["a"].get(s) is not None and times["b"].get(s) is not None]
    # A driver that crashes out more often is not faster, whatever its finished laps say.
    finishing = finish_verdict(times, starts)
    if len(both) >= 2:
        differences = [(times["b"][s] - times["a"][s]) / 1000 for s in both]  # type: ignore[operator]
        mean = statistics.fmean(differences)
        spread = statistics.stdev(differences)
        error = spread / math.sqrt(len(differences))
        faster = sum(1 for value in differences if value < 0)
        slower = sum(1 for value in differences if value > 0)
        a_times = [times["a"][s] / 1000 for s in both]  # type: ignore[operator]
        b_times = [times["b"][s] / 1000 for s in both]  # type: ignore[operator]
        try:
            together = statistics.correlation(a_times, b_times)
        except statistics.StatisticsError:
            together = float("nan")
        verdict = (
            "B is faster" if mean + 2 * error < 0
            else "A is faster" if mean - 2 * error > 0
            else "no difference this test can see"
        )  # fmt: skip
        print(
            f"  same-start difference (B minus A) over {len(both)} starts: {mean:+.3f} s, give or "
            f"take {2 * error:.3f} s; B faster on {faster}, slower on {slower}"
        )
        print(
            f"  one start's difference varies by {spread:.3f} s; the two drivers' times on the "
            f"same start go together by {together:.2f} (1 = fully)"
        )
        print(f"  verdict: {finishing or verdict}")
    elif finishing is not None:
        print(f"  verdict: {finishing}")
    else:
        print("  too few starts finished by both drivers to compare them start by start")
    if args.json:
        Path(args.json).write_text(json.dumps({"starts": starts, "times": times}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
