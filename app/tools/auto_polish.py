"""Polish a league's champion by itself: the choices of ``polish_driver.py`` made by rule.

``polish_driver.py`` polishes a saved driver on lap time, and by hand somebody has to pick
the size of the changes, see when a search has stopped gaining, widen it, and judge the
result. This tool does those steps by rule, so a league can go from training to a polished
driver with nobody watching:

1. For each part of the driver in turn (``steer``, then ``biases``): measure what copies
   changed by several sizes lose (a scan), and take the largest size whose copies stay
   within a small cost of the unchanged driver.
2. Polish at that size until the driver's time has stopped getting better (``--flat-rounds``).
   The last part then goes on at 0.6 of the size, up to three sizes; a size that gains
   nothing ends the part. The parts before it keep their one size.
3. Time the part's saved drivers and the driver it started from on 100 starts kept for this
   choice, and carry the fastest on to the next part.
4. At the end, time the finished driver against the champion on the 100 held-out starts,
   and export the fastest standard-start lap among near-identical copies.

Only the AI's own laps in the headless simulator go in. The league and its champion file
are read, never written: the result is a separate driver under ``runs/polish/auto/``.

usage:
  auto_polish.py run    --run 2-vacanza-1 [--driver FILE] [--parts steer,biases]
                        [--workers 12] [--max-stage-minutes 120] [--stop-file FILE] [--again]
  auto_polish.py status --run 2-vacanza-1
  auto_polish.py stop   --run 2-vacanza-1

``run`` writes into ``runs/polish/auto/<run>/champion-<n>/`` (n is the champion's number on
the league's board): ``status.json``, ``auto.log``, one folder per part, ``polished-actor.pt``,
``lap/`` with the fastest lap's inputs, and ``result.json`` when it has finished. Stopped
part-way (``stop``, or the stop file), the next ``run`` goes on where it was. A champion that
already has a ``result.json`` is not polished twice (``--again`` starts over).

The rules' numbers come from two maps (Vacanza and tmrl-train, November 2026); see
``docs/TICKGYM_TRAINING.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import shutil
import statistics
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import polish_driver as polish  # noqa: E402

AUTO_ROOT = polish.POLISH_ROOT / "auto"
RUNS_ROOT = PROJECT_ROOT / "runs" / "forever"
STATUS_FILE = "status.json"
PROGRESS_FILE = "progress.json"
RESULT_FILE = "result.json"
LATEST_FILE = "latest.json"
LOG_FILE = "auto.log"
POLISHED_FILE = "polished-actor.pt"
CHAMPION_COPY = "champion.pt"
BOARD_FILE = "league-best.json"
BOARD_DRIVER = "league-best.pt"

# The parts polished, in order. On Vacanza the steering row ran out near 15.54 s and the
# hidden units' biases then gave another 0.04 s; the larger parts (heads, top) gave nothing
# in 30 minutes each with 40 copies a round.
DEFAULT_PARTS = ("steer", "biases")
PART_NAMES = {
    "steer": "steering read-out",
    "biases": "steering read-out and the hidden units' biases",
    "heads": "steering and pedal read-outs",
    "top": "steering read-out and the last hidden layer",
    "all": "every weight",
}
SCAN_SIZES = (0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03)

# A size has stopped gaining when this many rounds are no better than as many before them.
# With 50 the first, large size was ended while it still gained 2 to 3 ms per 50 rounds, and
# the finer sizes after it did not make that up (Vacanza, 2026-11-19: 15.544 and 15.557 s
# with 50; 15.519 s with 100, for about twice the time).
FLAT_ROUNDS = 100


# --------------------------------------------------------------------------------------
# The rules (no simulator needed)
# --------------------------------------------------------------------------------------


def allowed_cost_ms(lap_ms: float) -> float:
    """What copies may lose on average against the unchanged driver at the chosen size:
    0.05% of the lap, at least 8 ms. Sizes that worked by hand cost 2 to 14 ms."""

    return max(8.0, 0.0005 * lap_ms)


def flat_ms_for(lap_ms: float) -> float:
    """The least gain between two windows of rounds that still counts as gaining:
    0.015% of the lap, at least 2 ms."""

    return max(2.0, 0.00015 * lap_ms)


def choose_size(rows: list[dict[str, Any]], cost_ms: float) -> float:
    """The largest scanned size, going up from the smallest, whose copies (nearly) all
    finish every start and lose no more than ``cost_ms`` on average beyond what the
    smallest size loses. Half the smallest size when even that one is too much.

    The smallest size's own loss is taken as given: a champion can be tens of ms faster
    on the scan's few starts than every near copy of it (a lab league's champion lost
    37 ms to changes of 0.002 and little more up to 0.01), and what matters for the search
    is the further harm a larger change does.
    """

    ordered = sorted(rows, key=lambda row: float(row["size"]))
    if not ordered:
        raise ValueError("a scan with no sizes")

    def loss(row: dict[str, Any]) -> float | None:
        may_fail = max(1, int(row["copies"]) // 16)
        if int(row["finished_all"]) < int(row["copies"]) - may_fail or row["mean_ms"] is None:
            return None
        return float(row["mean_ms"])

    smallest = loss(ordered[0])
    if smallest is None or smallest > 3 * cost_ms:
        return float(ordered[0]["size"]) / 2
    chosen = float(ordered[0]["size"])
    for row in ordered[1:]:
        cost = loss(row)
        if cost is None or cost > max(0.0, smallest) + cost_ms:
            break
        chosen = float(row["size"])
    return chosen


def pass_gain(times: list[float], window: int) -> float | None:
    """How much the driver's time fell over one pass: the middle of its first rounds less
    the middle of its last ones. None for a pass too short to say."""

    if len(times) < 4:
        return None
    span = max(2, min(window, len(times) // 2))
    return statistics.median(times[:span]) - statistics.median(times[-span:])


def sizes_for(index: int, parts: int, max_passes: int) -> int:
    """How many sizes of change a part goes through: only the last part shrinks its size.

    The last part holds the earlier parts' numbers too, so the fine sizes are not lost. In
    the first full run (Vacanza, 2026-11-19) the steering part went down to a third of its
    size, and the part after it then gained nothing: no small change made its driver faster.
    """

    return max(1, max_passes) if index >= parts - 1 else 1


def pick_driver(scores: dict[str, float], start: str = "start") -> str:
    """The fastest of a part's drivers; the one it started from unless another is faster."""

    best = start
    for name, score in scores.items():
        if score < scores[best]:
            best = name
    return best


def paired(
    a_laps: list[tuple[int, int | None, float]], b_laps: list[tuple[int, int | None, float]]
) -> dict[str, Any]:
    """Two drivers on the same starts: each one's mean, and B minus A start by start."""

    a = {start: ms for start, ms, _progress in a_laps if ms is not None}
    b = {start: ms for start, ms, _progress in b_laps if ms is not None}
    both = sorted(set(a) & set(b))
    differences = [b[start] - a[start] for start in both]
    return {
        "starts": len(a_laps),
        "a_finished": len(a),
        "b_finished": len(b),
        "a_mean_ms": statistics.fmean(a.values()) if a else None,
        "b_mean_ms": statistics.fmean(b.values()) if b else None,
        "difference_ms": statistics.fmean(differences) if differences else None,
        "give_or_take_ms": (
            2 * statistics.stdev(differences) / math.sqrt(len(differences))
            if len(differences) >= 2
            else None
        ),
        "b_faster_on": sum(1 for d in differences if d < 0),
        "b_slower_on": sum(1 for d in differences if d > 0),
    }


def champion_number(run_root: Path) -> int:
    """The champion's number on the league's board; 0 for a run without a board."""

    try:
        record = json.loads((run_root / BOARD_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    try:
        return int(record.get("sequence", 0)) if isinstance(record, dict) else 0
    except (TypeError, ValueError):
        return 0


def folder_for(run: str, number: int, driver: Path | None = None) -> Path:
    """Where one champion's polish lives; a driver named by hand gets a folder of its own."""

    if driver is None:
        return AUTO_ROOT / run / f"champion-{number}"
    digest = hashlib.sha256(str(driver.resolve()).encode("utf-8")).hexdigest()[:8]
    return AUTO_ROOT / run / f"driver-{driver.stem}-{digest}"


def already_polished(run: str, run_root: Path | None = None) -> bool:
    """Whether the run's champion as it now stands has a finished polish."""

    root = RUNS_ROOT / run if run_root is None else run_root
    return (folder_for(run, champion_number(root)) / RESULT_FILE).is_file()


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.3f} s"


# --------------------------------------------------------------------------------------
# One automatic polish
# --------------------------------------------------------------------------------------


class Auto:
    """The state of one automatic polish: where it writes, how it reports, how it stops."""

    def __init__(self, args: argparse.Namespace, folder: Path) -> None:
        self.args = args
        self.folder = folder
        self.out = sys.stdout  # polish_driver's own lines are sent to a file; ours are not
        self.stop_file = folder / polish.STOP_FILE
        self.outside_stop = Path(args.stop_file) if args.stop_file else None
        self.status: dict[str, Any] = {
            "kind": "auto_polish_status_v1",
            "run": args.run,
            "state": "starting",
            "step": "starting",
            "started_at_utc": now_utc(),
        }
        self.pick_numbers = polish.PICK_NUMBERS[: args.judge_starts]
        self.watching: Path | None = None  # the polish log being written right now
        self.watching_label = ""
        self._done = threading.Event()
        self._reporter = threading.Thread(target=self._report, daemon=True)

    def say(self, text: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with (self.folder / LOG_FILE).open("a", encoding="utf-8") as log:
            log.write(f"{stamp} {text}\n")
        if self.out is not None:
            print(text, file=self.out, flush=True)

    def set(self, **values: Any) -> None:
        self.status.update(values, updated_at_utc=now_utc())
        write_json(self.folder / STATUS_FILE, self.status)

    def stopped(self) -> bool:
        if self.outside_stop is not None and self.outside_stop.exists():
            self.stop_file.write_text(now_utc() + "\n", encoding="utf-8")
        return self.stop_file.exists()

    def start(self) -> None:
        self._reporter.start()

    def close(self) -> None:
        self._done.set()

    def _report(self) -> None:
        """While a search runs: pass an outside stop on, and say now and then where it is."""

        next_line = time.monotonic() + self.args.report_minutes * 60.0
        while not self._done.wait(2.0):
            self.stopped()
            if self.watching is None or time.monotonic() < next_line:
                continue
            next_line = time.monotonic() + self.args.report_minutes * 60.0
            last = last_round(self.watching)
            if last is not None:
                self.set(current_ms=last["center_ms"], round=last["round"])
                self.say(
                    f"Fine-tuning, {self.watching_label}: round {last['round']}, "
                    f"usual lap {seconds(last['center_ms'])}"
                )


def last_round(log: Path) -> dict[str, Any] | None:
    try:
        lines = log.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return dict(json.loads(line))
        except ValueError:
            continue
    return None


def center_times(log: Path, rounds: int) -> list[float]:
    """The driver's time after each of a polish log's last ``rounds`` rounds."""

    try:
        lines = log.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    times: list[float] = []
    for line in lines[-rounds:] if rounds > 0 else []:
        try:
            times.append(float(json.loads(line)["center_ms"]))
        except (ValueError, KeyError, TypeError):
            continue
    return times


def driver_values(path: Path, layout: polish.Layout, indices: Any) -> polish.Flat:
    from compare_drivers import actor_state

    return polish.flatten(actor_state(path), layout)[indices]


def setup_for(run: str, driver: Path, part: str) -> tuple[dict[str, Any], polish.Flat]:
    setup, scale, _source, _about = polish.load_setup(
        argparse.Namespace(run=run, driver=str(driver)), part
    )
    return setup, scale


def scan_part(auto: Auto, driver: Path, part: str) -> tuple[float, int, list[dict[str, Any]]]:
    """The driver's own lap time, how many weights the part has, and the scan's rows."""

    args = auto.args
    rng = np.random.default_rng(args.seed)
    pool = polish.starts_of("nudged", polish.SEARCH_NUMBERS)
    starts = tuple(int(s) for s in sorted(rng.choice(pool, size=args.scan_starts, replace=False)))
    setup, scale = setup_for(args.run, driver, part)
    base_values = setup["base"][setup["indices"]]
    simulators = polish.Simulators(setup, args.workers)
    try:
        own, rows = polish.measure_sizes(
            simulators, base_values, scale, list(args.scan_sizes), args.scan_copies, starts, rng
        )
    finally:
        simulators.close()
    finished = [ms for _start, ms, _progress in own if ms is not None]
    if not finished:
        raise SystemExit("the driver finished none of the scan's starts; nothing to polish")
    return statistics.fmean(finished), int(base_values.size), rows


def time_drivers(
    auto: Auto, base: Path, drivers: dict[str, Path], numbers: tuple[int, ...]
) -> dict[str, list[tuple[int, int | None, float]]]:
    """Every driver's laps on the same nudged starts."""

    setup, _scale = setup_for(auto.args.run, base, "all")
    starts = polish.starts_of("nudged", numbers)
    simulators = polish.Simulators(setup, auto.args.workers)
    try:
        return {
            name: simulators.time_spread(
                name, driver_values(path, setup["layout"], setup["indices"]), starts
            )
            for name, path in drivers.items()
        }
    finally:
        simulators.close()


def polish_pass(auto: Auto, name: str, entry: dict[str, Any], starts: int, minutes: float) -> str:
    """One polish call on a part at the entry's size. Returns how it ended."""

    args = auto.args
    stage_folder = polish.POLISH_ROOT / name
    stage_folder.mkdir(parents=True, exist_ok=True)
    (stage_folder / polish.ENDED_FILE).unlink(missing_ok=True)
    argv = [
        "polish", "--run", args.run, "--name", name, "--driver", entry["start"],
        "--part", entry["part"], "--size", f"{entry['size']:g}",
        "--copies", str(args.copies), "--starts", str(starts),
        "--minutes", f"{minutes:g}", "--workers", str(args.workers), "--seed", str(args.seed),
        "--flat-rounds", str(args.flat_rounds), "--flat-ms", f"{entry['flat_ms']:g}",
        "--stop-file", str(auto.stop_file),
    ]  # fmt: skip
    if (stage_folder / polish.STATE_FILE).is_file():
        argv.append("--continue")
    auto.watching, auto.watching_label = stage_folder / polish.LOG_FILE, entry["label"]
    try:
        with (
            (stage_folder / "console.log").open("a", encoding="utf-8") as console,
            contextlib.redirect_stdout(console),
        ):
            polish.main(argv)
    finally:
        auto.watching = None
    ended = read_json(stage_folder / polish.ENDED_FILE) or {}
    entry["last_rounds"] = int(ended.get("rounds", 0))
    return str(ended.get("ended", "time"))


def run_stage(auto: Auto, progress: dict[str, Any], index: int, part: str, current: Path) -> Path:
    """Polish one part of the driver. Returns the driver to carry on with."""

    args = auto.args
    stages: list[dict[str, Any]] = progress["stages"]
    if index >= len(stages):
        stages.append(
            {"part": part, "start": str(current), "size": None, "passes": 0, "minutes": 0.0}
        )
    entry = stages[index]
    if entry.get("done"):
        return Path(entry["picked"])
    name = f"auto/{args.run}/{auto.folder.name}/{part}"
    stage_folder = polish.POLISH_ROOT / name
    start_driver = Path(entry["start"])
    step = f"step {index + 1} of {len(args.part_list)}"
    if entry["size"] is None:
        auto.set(state="scanning", step=f"{step}: choosing the size of change", part=part)
        lap_ms, weights, rows = scan_part(auto, start_driver, part)
        size = choose_size(rows, allowed_cost_ms(lap_ms))
        entry.update(
            size=size, lap_ms=lap_ms, weights=weights, scan=rows, flat_ms=flat_ms_for(lap_ms),
            label=f"{PART_NAMES.get(part, part)} ({weights:,} numbers)",
        )  # fmt: skip
        write_json(auto.folder / PROGRESS_FILE, progress)
        auto.say(
            f"Fine-tuning {step}: the {entry['label']}. The driver's lap is "
            f"{seconds(lap_ms)}; changes of size {size:g} to begin with."
        )
    sizes = sizes_for(index, len(args.part_list), args.max_passes)
    while entry["passes"] < sizes and not auto.stopped():
        left = args.max_stage_minutes - float(entry["minutes"])
        if left < 1.0:
            break
        first = index == 0 and entry["passes"] == 0
        auto.set(state="polishing", step=f"{step}: {entry['label']}", part=part, size=entry["size"])
        began = time.monotonic()
        ended = polish_pass(auto, name, entry, args.first_starts if first else args.starts, left)
        entry["minutes"] = float(entry["minutes"]) + (time.monotonic() - began) / 60.0
        times = center_times(stage_folder / polish.LOG_FILE, entry["last_rounds"])
        gain = pass_gain(times, args.flat_rounds)
        if ended == "stopped":
            write_json(auto.folder / PROGRESS_FILE, progress)
            break
        entry["passes"] += 1
        said = "too short to say" if gain is None else f"{gain:+.0f} ms"
        auto.say(
            f"Fine-tuning {step}: size {entry['size']:g} ended after {len(times)} rounds "
            f"(gain {said}); usual lap now {seconds(times[-1] if times else None)}."
        )
        gained = gain is not None and gain >= float(entry["flat_ms"])
        entry["size"] = float(entry["size"]) * args.shrink
        write_json(auto.folder / PROGRESS_FILE, progress)
        if ended == "time" or not gained:
            break  # out of time, or this size gained nothing: a smaller one will not either
    if auto.stopped():
        return start_driver
    # Which of the part's drivers to carry on with: timed on starts no search has seen.
    auto.set(state="judging", step=f"{step}: choosing the best driver", part=part)
    candidates = {"start": start_driver}
    for label, file in (
        ("best", polish.BEST_FILE), ("average", polish.AVERAGE_FILE), ("last", polish.LAST_FILE),
    ):  # fmt: skip
        if (stage_folder / file).is_file():
            candidates[label] = stage_folder / file
    laps = time_drivers(auto, start_driver, candidates, auto.pick_numbers)
    scores = {label: polish.lap_score(laps[label]) for label in candidates}
    chosen = pick_driver(scores)
    picked = auto.folder / f"after-{part}.pt"
    shutil.copyfile(candidates[chosen], picked)
    entry.update(done=True, picked=str(picked), picked_name=chosen, scores=scores)
    write_json(auto.folder / PROGRESS_FILE, progress)
    auto.say(
        f"Fine-tuning {step} done: usual lap {seconds(scores['start'])} -> "
        f"{seconds(scores[chosen])} on {len(auto.pick_numbers)} fresh starts"
        + (" (no gain; keeping the driver as it was)." if chosen == "start" else ".")
    )
    return picked


def run(args: argparse.Namespace) -> int:
    from compare_drivers import run_setup

    run_root, _config, _backend, _track = run_setup(args.run)
    driver = Path(args.driver) if args.driver else None
    source = run_root / BOARD_DRIVER if driver is None else driver
    if not source.is_file():
        raise SystemExit(f"driver file not found: {source}")
    folder = folder_for(args.run, champion_number(run_root), driver)
    if (folder / RESULT_FILE).is_file() and not args.again:
        print(f"This champion is already fine-tuned: {folder / RESULT_FILE}", flush=True)
        return 0
    if args.again and folder.exists():
        # Nothing is deleted: the earlier attempt is set aside under a dated name.
        folder.rename(folder.with_name(f"{folder.name}-before-{time.strftime('%Y%m%d-%H%M%S')}"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / polish.STOP_FILE).unlink(missing_ok=True)
    write_json(folder.parent / LATEST_FILE, {"folder": folder.name})
    champion = folder / CHAMPION_COPY
    if not champion.is_file():
        shutil.copyfile(source, champion)  # the league may replace its file while this runs
    args.part_list = [part for part in args.parts.split(",") if part]
    unknown = [part for part in args.part_list if part not in polish.PARTS]
    if unknown or not args.part_list:
        raise SystemExit(f"--parts must name parts from {polish.PARTS}")
    args.scan_sizes = tuple(float(text) for text in args.sizes.split(","))
    progress = read_json(folder / PROGRESS_FILE) or {"stages": []}
    auto = Auto(args, folder)
    held_out = polish.HELD_OUT_NUMBERS[: args.judge_starts]
    began = time.monotonic()
    auto.set(state="starting", step="starting", folder=str(folder))
    auto.say(f"Fine-tuning the champion of '{args.run}' by itself; results go to {folder}")
    auto.start()
    try:
        current = champion
        for index, part in enumerate(args.part_list):
            current = run_stage(auto, progress, index, part, current)
            if auto.stopped():
                auto.set(state="stopped", step="stopped; the next start goes on from here")
                auto.say("Fine-tuning stopped. Starting it again goes on from here.")
                return 0
        polished = folder / POLISHED_FILE
        shutil.copyfile(current, polished)
        auto.set(state="checking", step="timing the result against the champion")
        laps = time_drivers(auto, champion, {"a": champion, "b": polished}, held_out)
        check = paired(laps["a"], laps["b"])
        if auto.stopped():
            # No result yet: the next start times the driver again and exports its lap.
            auto.set(state="stopped", step="stopped; the next start goes on from here")
            auto.say("Fine-tuning stopped. Starting it again goes on from here.")
            return 0
        fastest: dict[str, Any] | None = None
        if args.lap_copies > 0:
            auto.set(state="exporting", step="driving copies for the fastest lap")
            lap_folder = folder / "lap"
            with (
                (folder / "lap-console.log").open("a", encoding="utf-8") as console,
                contextlib.redirect_stdout(console),
            ):
                polish.main([
                    "lap", "--run", args.run, "--driver", str(polished), "--out", str(lap_folder),
                    "--copies", str(args.lap_copies), "--workers", str(args.workers),
                    "--seed", str(args.seed),
                ])  # fmt: skip
            fastest = read_json(lap_folder / "lap.json")
        result = {
            "kind": "auto_polish_result_v1",
            "run": args.run,
            "champion_number": champion_number(run_root) if driver is None else None,
            "polished_from": str(source),
            "driver": str(polished),
            "stages": progress["stages"],
            "check": check,
            "fastest_lap_ms": None if fastest is None else fastest.get("finish_ms"),
            "fastest_lap_inputs": (
                None if fastest is None else str(folder / "lap" / str(fastest.get("inputs")))
            ),
            "fastest_lap_copies": args.lap_copies,
            "minutes": round((time.monotonic() - began) / 60.0, 1),
            "finished_at_utc": now_utc(),
        }
        write_json(folder / RESULT_FILE, result)
        auto.set(state="done", step="finished", current_ms=check["b_mean_ms"])
        difference, margin = check["difference_ms"], check["give_or_take_ms"]
        auto.say(
            f"Fine-tuning finished after {result['minutes']:g} minutes. Usual lap on "
            f"{check['starts']} fresh real laps: {seconds(check['a_mean_ms'])} -> "
            f"{seconds(check['b_mean_ms'])}"
            + (
                ""
                if difference is None or margin is None
                else f" ({difference / 1000:+.3f} s, give or take {margin / 1000:.3f} s; "
                f"faster on {check['b_faster_on']} of {check['a_finished']})"
            )
            + "."
        )
        if fastest is not None:
            auto.say(
                f"Fastest lap from the standard start: {seconds(fastest.get('finish_ms'))} "
                f"(the pick of {args.lap_copies} near-identical copies); inputs in "
                f"{result['fastest_lap_inputs']}"
            )
        auto.say(f"The fine-tuned driver: {polished}")
        return 0
    except BaseException as exc:
        auto.set(state="failed", step=f"failed: {type(exc).__name__}: {exc}")
        auto.say(f"Fine-tuning ended with an error: {type(exc).__name__}: {exc}")
        raise
    finally:
        auto.close()


def latest_folder(run: str) -> Path | None:
    pointer = read_json(AUTO_ROOT / run / LATEST_FILE)
    if pointer is None or not isinstance(pointer.get("folder"), str):
        return None
    folder = AUTO_ROOT / run / pointer["folder"]
    return folder if folder.is_dir() else None


def status(args: argparse.Namespace) -> int:
    folder = latest_folder(args.run)
    if folder is None:
        print(f"No automatic fine-tuning has run for '{args.run}'.")
        return 0
    state = read_json(folder / STATUS_FILE) or {}
    print(f"{folder}")
    print(f"  {state.get('state', 'unknown')}: {state.get('step', '')}")
    if state.get("current_ms") is not None:
        print(f"  usual lap {seconds(state['current_ms'])}")
    result = read_json(folder / RESULT_FILE)
    if result is not None:
        check = result.get("check") or {}
        print(
            f"  finished: {seconds(check.get('a_mean_ms'))} -> {seconds(check.get('b_mean_ms'))}"
            f"; fastest lap {seconds(result.get('fastest_lap_ms'))}"
        )
    return 0


def stop(args: argparse.Namespace) -> int:
    folder = latest_folder(args.run)
    if folder is None:
        print(f"No automatic fine-tuning has run for '{args.run}'.")
        return 0
    (folder / polish.STOP_FILE).write_text(now_utc() + "\n", encoding="utf-8")
    print("Stop requested. The fine-tuning ends after the round it is driving.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status", "stop"):
        commands.add_parser(name).add_argument(
            "--run", required=True, help="the league whose champion to polish"
        )
    runner = commands.choices["run"]
    runner.add_argument("--driver", default=None, help="polish this file, not the champion")
    runner.add_argument("--parts", default=",".join(DEFAULT_PARTS), help="parts, in order")
    runner.add_argument("--workers", type=int, default=12, help="simulators to run at once")
    runner.add_argument("--seed", type=int, default=1)
    runner.add_argument("--sizes", default=",".join(f"{size:g}" for size in SCAN_SIZES))
    runner.add_argument("--scan-copies", type=int, default=16)
    runner.add_argument("--scan-starts", type=int, default=6)
    runner.add_argument("--copies", type=int, default=40, help="changed copies per round")
    runner.add_argument(
        "--first-starts", type=int, default=5, help="starts per copy for the first size"
    )
    runner.add_argument("--starts", type=int, default=8, help="starts per copy after that")
    runner.add_argument(
        "--flat-rounds",
        type=int,
        default=FLAT_ROUNDS,
        help="rounds per window when judging a stall",
    )
    runner.add_argument(
        "--max-passes", type=int, default=3,
        help="sizes tried for the last part (the parts before it keep one size)",
    )  # fmt: skip
    runner.add_argument("--shrink", type=float, default=0.6, help="each next size, as a share")
    runner.add_argument("--max-stage-minutes", type=float, default=120.0)
    runner.add_argument(
        "--judge-starts", type=int, default=100, help="fresh starts for choosing and checking"
    )
    runner.add_argument(
        "--lap-copies", type=int, default=2000, help="copies driven for the fastest lap"
    )
    runner.add_argument("--report-minutes", type=float, default=5.0)
    runner.add_argument("--stop-file", default=None, help="also stop when this file exists")
    runner.add_argument("--again", action="store_true", help="polish a finished champion anew")
    runner.add_argument(
        "--quick",
        action="store_true",
        help="a few minutes with tiny settings, to check that everything runs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "status":
        return status(args)
    if args.command == "stop":
        return stop(args)
    if args.quick:
        args.sizes, args.scan_copies, args.scan_starts = "0.005,0.01", 8, 2
        args.copies, args.first_starts, args.starts = 8, 2, 2
        args.flat_rounds, args.max_passes, args.max_stage_minutes = 3, 2, 2.0
        args.judge_starts, args.lap_copies, args.report_minutes = 12, 24, 0.5
    if args.copies < 4 or args.copies % 2:
        raise SystemExit("--copies must be even and at least 4")
    if not 1 <= args.judge_starts <= len(polish.PICK_NUMBERS):
        raise SystemExit(f"--judge-starts must be between 1 and {len(polish.PICK_NUMBERS)}")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
