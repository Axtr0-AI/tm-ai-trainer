"""Brute force the best lap on a map in TICK's headless simulator: the panel's Brute force.

Starts from the fastest lap on the map whose inputs are kept: the AI's fastest (any run,
any car), or this map's brute-force best when that is faster; or from a file given with
--inputs (TICK input text or a game replay of the map). Only while no training uses TICK:
it refuses to start when any trainer, fine-tune or test runs, and the panel holds Start
back while it runs.

The search: TICK's own brute force (tickgym 1.2 and TICK 3.5 or newer;
src/tmrl_speedrun/tick_optimizer.py), which times every attempt at the finish to fractions
of a millisecond; its best lap is also added to the input collection open in TICK, when
that is this map's. Where TICK cannot, the project's own search
(src/tmrl_speedrun/brute_force.py; --engine ours picks it).

Everything goes to runs/brute/<map uid>/, apart from the AI's runs:
  best-inputs.txt   the map's brute-force best, as TICK input text (seed first)
  best.json         its time, the lap it started from and when
  finds.jsonl       one line per faster lap found
  status.json       what the search is doing, for the panel (rewritten every few seconds)
  stop              written by the panel's Stop (or by hand): the search ends and saves

    python tools/brute_force.py run --map-uid UID [--run-name RUN] [--inputs FILE]
                                    [--workers N] [--minutes 0] [--engine auto|tick|ours]
                                    [--no-push]
    python tools/brute_force.py status --map-uid UID

With --auto (the panel's Auto TAS) it runs every TAS step in turn instead, from the AI's lap
(tools/auto_tas.py; --hours, 5 by default).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tmrl_speedrun.brute_force import (  # noqa: E402
    TICK_MS,
    BruteForce,
    BruteForceError,
    Find,
    LapInputs,
    Progress,
    RouteLine,
    SearchSettings,
    TickDriver,
    input_text,
    lap_from_actions,
)
from tmrl_speedrun.tick_optimizer import (  # noqa: E402
    TickSearch,
    TickSearchSettings,
    TickUnavailable,
    tick_optimizer_available,
)

BRUTE_FOLDER = Path("runs") / "brute"
BEST_INPUTS = "best-inputs.txt"
BEST_RECORD = "best.json"
FINDS_LOG = "finds.jsonl"
STATUS_FILE = "status.json"
STOP_FILE = "stop"
STATUS_EVERY_S = 2.0
MAP_BEST_WORDS = "this map's brute-force best"
# Exit codes the panel tells apart.
EXIT_BUSY = 3  # something else uses TICK
EXIT_NO_LAP = 4  # nothing on the map to start from, or the map file is missing
EXIT_FAILED = 1
# Programs of this project that drive TICK's simulator; the brute force waits for them all.
TICK_USERS = (
    "train_forever.py",
    "handover.py",
    "polish_driver.py",
    "auto_polish.py",
    "settings_queue.py",
    "residual_search.py",
    "record_climb.py",
    "compare_drivers.py",
    "brute_force.py",
    "auto_tas.py",
)


def say(line: str) -> None:
    """A line for the panel's log (it reads this program's stderr)."""

    print(line, file=sys.stderr, flush=True)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def brute_root(project_root: Path, map_uid: str) -> Path:
    return project_root / BRUTE_FOLDER / map_uid


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Written whole and then moved into place: a reader never sees half a file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def tick_users(own_pid: int | None = None) -> list[str]:
    """What of this project drives TICK right now, in words ("train_forever.py train
    run 3-lost-in-haze-cp-1"); this program and its parents are left out."""

    try:
        import psutil
    except ImportError:
        return []
    own_pid = os.getpid() if own_pid is None else own_pid
    mine = {own_pid}
    with contextlib.suppress(Exception):
        mine.update(parent.pid for parent in psutil.Process(own_pid).parents())
    found = []
    cars = False
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if process.info["pid"] in mine:
                continue
            if not str(process.info["name"] or "").lower().startswith("python"):
                continue
            words = [str(word) for word in process.info["cmdline"] or []]
            # The file's own name: a test run of tests/test_brute_force.py does not drive TICK.
            script = next(
                (
                    word
                    for word in words
                    if word.replace("\\", "/").rsplit("/", 1)[-1] in TICK_USERS
                ),
                None,
            )
            if script is None:
                continue
            if script.endswith("train_forever.py") and not ({"train", "play"} & set(words)):
                continue  # its other commands (status, check) do not drive
            if "--league" in words:
                cars = True  # a league's car: its league is named, not each car
                continue
            name = script.replace("\\", "/").rsplit("/", 1)[-1]
            run = ""
            for flag in ("--run-name", "--run", "--map-uid"):
                if flag in words and words.index(flag) + 1 < len(words):
                    run = f" ({words[words.index(flag) + 1]})"
                    break
            found.append(f"{name}{run}")
        except Exception:  # gone, or not ours to read
            continue
    if cars and not found:
        found.append("a league's cars")
    return sorted(set(found))


def map_name_and_file(project_root: Path, map_uid: str) -> tuple[str, Path | None]:
    """The map's name (its track's) and a file of it TICK can open."""

    from tmrl_speedrun.game_map import find_cached_map, find_map_file
    from tmrl_speedrun.tracks import list_tracks

    try:
        tracks = [
            track for track in list_tracks(project_root / "tracks") if track.map_uid == map_uid
        ]
    except OSError:
        tracks = []
    name = tracks[0].name if tracks else map_uid
    candidates: list[Path | None] = [track.map_path for track in tracks]
    candidates.append(project_root / "runs" / "maps" / f"{map_uid}.Map.Gbx")
    with contextlib.suppress(Exception):
        candidates.append(find_map_file(map_uid))
    with contextlib.suppress(Exception):
        candidates.append(find_cached_map(map_uid))
    for path in candidates:
        if path is not None and Path(path).is_file():
            return name, Path(path)
    return name, None


def route_line(project_root: Path, map_uid: str, run_name: str = "") -> RouteLine | None:
    """The map's route line (the one the AI's reward follows), to judge tries by how far
    along it the car gets: the run's track's when the run names one of this map's tracks,
    else the first of this map's tracks whose line can be read. ``None``: no line."""

    from tmrl_speedrun.tracks import list_tracks, read_run_track

    try:
        tracks = [
            track for track in list_tracks(project_root / "tracks") if track.map_uid == map_uid
        ]
    except OSError:
        return None
    if run_name:
        wanted = read_run_track(project_root / "runs" / "forever" / run_name / "run.json")
        tracks.sort(key=lambda track: track.id != wanted)
    for track in tracks:
        path = project_root / track.centerline
        if not path.is_file():
            continue
        try:
            return RouteLine.from_csv(path)
        except BruteForceError:
            continue
    return None


def ai_fastest_lap(project_root: Path, map_uid: str) -> tuple[Path, float, str] | None:
    """The fastest lap the AI drove on the map whose inputs are kept, as the Maps page
    finds it: (its input file, its time, where it is from in words)."""

    from tmrl_speedrun.panel_records import map_records, scan_runs
    from tmrl_speedrun.tracks import list_tracks

    try:
        tracks = list_tracks(project_root / "tracks")
    except OSError:
        return None
    for record in map_records(tracks, scan_runs(project_root), project_root):
        if map_uid in {track.map_uid for track in tracks if track.id in record.track_ids}:
            lap = record.fastest_inputs
            if lap is None:
                return None
            return (
                lap.path,
                float(lap.seconds),
                f"the AI's fastest lap ({lap.source}, run {lap.run})",
            )
    return None


def brute_best(project_root: Path, map_uid: str) -> tuple[Path, float, str] | None:
    """This map's brute-force best, if it has one."""

    root = brute_root(project_root, map_uid)
    record = read_json(root / BEST_RECORD)
    finish = record.get("finish_ms")
    if not isinstance(finish, int) or not (root / BEST_INPUTS).is_file():
        return None
    return root / BEST_INPUTS, finish / 1000, MAP_BEST_WORDS


def starting_lap(
    project_root: Path, map_uid: str, inputs: Path | None
) -> tuple[Path, float | None, str] | None:
    """The lap to start from: the given file, else the faster of the map's brute-force
    best and the AI's fastest lap."""

    if inputs is not None:
        return inputs, None, f"the file {inputs.name}"
    kept = [
        lap
        for lap in (brute_best(project_root, map_uid), ai_fastest_lap(project_root, map_uid))
        if lap
    ]
    return min(kept, key=lambda lap: lap[1]) if kept else None


def read_start(path: Path, map_file: Path) -> LapInputs:
    from tmrl_speedrun.track_builder import TrackError, read_lap_inputs

    try:
        actions = read_lap_inputs(path, map_path=map_file, log=say)
    except TrackError as exc:
        raise BruteForceError(str(exc)) from exc
    return lap_from_actions(actions)


class Recorder:
    """Writes what the search finds and how it stands into the map's brute-force folder."""

    def __init__(
        self, root: Path, *, map_uid: str, map_name: str, run_name: str, start_words: str
    ) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.map_uid = map_uid
        self.map_name = map_name
        self.run_name = run_name
        self.start_words = start_words
        self.started_utc = utc_now()
        record = read_json(root / BEST_RECORD)
        kept = record.get("finish_ms")
        self.map_best_ms = (
            kept if isinstance(kept, int) and (root / BEST_INPUTS).is_file() else None
        )
        # TICK's exact finish of the map's best (TICK's own brute force keeps it), so that a
        # gain of a fraction of a millisecond on the same lap still counts.
        score = record.get("score_ms")
        self.map_best_score: float | None = (
            float(score)
            if self.map_best_ms is not None and isinstance(score, int | float)
            else None
        )
        self.announced_ms: int | None = None  # the last time said and logged in this search
        self.extra: dict[str, Any] = {}  # more for the status file (the engine, exact times)
        self.last_status = 0.0
        self.progress: Progress | None = None

    def beats_map_best(self, find: Find) -> bool:
        if self.map_best_ms is None:
            return True
        if find.finish_ms != self.map_best_ms:
            return find.finish_ms < self.map_best_ms
        return (
            find.score_ms is not None
            and self.map_best_score is not None
            and find.score_ms < self.map_best_score
        )

    def find(self, find: Find) -> None:
        progress = self.progress
        start_ms = progress.start_ms if progress else find.finish_ms
        last = (
            self.announced_ms
            if self.announced_ms is not None
            else (progress.start_ms if progress else None)
        )
        # Said and logged when the time in whole milliseconds drops (TICK's own brute force
        # also hands back laps faster by a fraction of one, often).
        if last is None or find.finish_ms < last:
            self.announced_ms = find.finish_ms
            self.announce(find, start_ms)
        if not self.beats_map_best(find):
            return  # a slower lap than the map's best (a file started from) does not replace it
        write_text(self.root / BEST_INPUTS, input_text(find.lap, find.finish_ms // TICK_MS + 5))
        record = {
            "map_uid": self.map_uid, "map_name": self.map_name, "finish_ms": find.finish_ms,
            "start_ms": start_ms, "from": self.start_words, "run": self.run_name,
            "found_utc": utc_now(), "tries": find.tries, "seed": find.lap.seed,
            "note": "A brute-forced list of inputs (TAS), not the AI. Simulator time.",
        }  # fmt: skip
        if find.score_ms is not None:
            record["score_ms"] = round(find.score_ms, 4)
            record["engine"] = "TICK's own brute force"
        write_json(self.root / BEST_RECORD, record)
        self.map_best_ms = find.finish_ms
        self.map_best_score = find.score_ms
        self.status(force=True)

    def announce(self, find: Find, start_ms: int) -> None:
        gain = (start_ms - find.finish_ms) / 1000
        low, high = find.window
        where = f"{low * TICK_MS / 1000:.2f}-{(high + 1) * TICK_MS / 1000:.2f} s"
        exact = "" if find.score_ms is None else f" (exactly {find.score_ms:.2f} ms)"
        how = (
            f"changed at {where}, after {find.tries:,} tries"
            if find.score_ms is None
            else f"TICK searching {where}, after {find.tries:,} attempts"
        )
        say(
            f"Brute force: {find.finish_ms / 1000:.3f} s{exact} ({gain:.3f} s faster than the "
            f"start lap's {start_ms / 1000:.3f} s), {how}."
        )
        line = {
            "time_utc": utc_now(), "finish_ms": find.finish_ms, "start_ms": start_ms,
            "window_s": [low * TICK_MS / 1000, (high + 1) * TICK_MS / 1000],
            "tries": find.tries, "from": self.start_words,
        }  # fmt: skip
        if find.score_ms is not None:
            line["score_ms"] = round(find.score_ms, 4)
        with (
            contextlib.suppress(OSError),
            (self.root / FINDS_LOG).open("a", encoding="utf-8") as handle,
        ):
            handle.write(json.dumps(line) + "\n")

    def status(
        self, *, force: bool = False, running: bool = True, result: str = "", note: str = ""
    ) -> None:
        now = time.monotonic()
        if not force and now - self.last_status < STATUS_EVERY_S:
            return
        self.last_status = now
        progress = self.progress
        data: dict[str, Any] = {
            "running": running, "pid": os.getpid(), "map_uid": self.map_uid,
            "map_name": self.map_name, "run": self.run_name, "from": self.start_words,
            "started_utc": self.started_utc, "updated_utc": utc_now(), "result": result,
            "note": note, "map_best_ms": self.map_best_ms,
        }  # fmt: skip
        if progress is not None:
            low, high = progress.window
            data.update({
                "start_ms": progress.start_ms, "best_ms": progress.best_ms,
                "tries": progress.tries, "tries_per_s": round(progress.tries_per_second(), 1),
                "finds": progress.finds, "passes": progress.passes,
                "window_s": [low * TICK_MS / 1000, (high + 1) * TICK_MS / 1000],
                "steer_step": progress.steer_step, "mismatches": progress.mismatches,
                "tries_per_window": progress.tries_per_window, "mode": progress.mode,
                "work_ms": progress.work_ms, "kept": progress.kept,
                "undone": progress.undone, "stage": progress.stage,
            })  # fmt: skip
        data.update(self.extra)
        with contextlib.suppress(OSError):
            write_json(self.root / STATUS_FILE, data)


def open_drivers(map_file: Path, workers: int) -> tuple[Any, list[Any], list[TickDriver]]:
    """A session on the map and up to ``workers`` gyms on it (fewer when TICK has fewer
    free)."""

    import tickgym

    from tmrl_speedrun.tick_maps import open_gym_map

    try:
        session = open_gym_map(tickgym.Client(), map_file)
    except tickgym.TickError as exc:
        hint = " Start TICK and try again." if getattr(exc, "code", None) == "unreachable" else ""
        raise BruteForceError(f"TICK could not open the map: {exc}.{hint}") from exc
    gyms: list[Any] = []
    try:
        for _ in range(max(1, workers)):
            try:
                # The race for times, the vehicle for where the car is (look-ahead).
                gyms.append(
                    session.connect(tickgym.TelemetryGroup.RACE | tickgym.TelemetryGroup.VEHICLE)
                )
            except tickgym.TickError:
                if not gyms:
                    raise
                break
    except tickgym.TickError as exc:
        session.close()
        raise BruteForceError(f"TICK could not open a gym on the map: {exc}") from exc
    return session, gyms, [TickDriver(gym) for gym in gyms]


def run(args: argparse.Namespace) -> int:
    if getattr(args, "auto", False):
        sys.path.insert(0, str(PROJECT_ROOT / "tools"))
        from auto_tas import run_auto

        return run_auto(args)
    project_root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    map_uid = args.map_uid
    root = brute_root(project_root, map_uid)
    root.mkdir(parents=True, exist_ok=True)
    # Its own stop file, and the brute-force folder's (the panel's Stop for any map).
    stop_files = (root / STOP_FILE, root.parent / STOP_FILE)
    for stop_file in stop_files:
        stop_file.unlink(missing_ok=True)
    busy = tick_users()
    if busy:
        say(
            "Brute force not started: TICK is in use by " + ", ".join(busy) + ". It only runs "
            "while the AI is stopped."
        )
        return EXIT_BUSY
    map_name, map_file = map_name_and_file(project_root, map_uid)
    if map_file is None:
        say(f"Brute force not started: no file of the map {map_name} was found.")
        return EXIT_NO_LAP
    start = starting_lap(project_root, map_uid, Path(args.inputs) if args.inputs else None)
    if start is None:
        say(
            f"Brute force not started: no finished lap on {map_name} has its inputs kept. "
            "Train the AI until it finishes a lap first."
        )
        return EXIT_NO_LAP
    start_path, start_s, start_words = start
    recorder = Recorder(
        root, map_uid=map_uid, map_name=map_name, run_name=args.run_name or "",
        start_words=start_words,
    )  # fmt: skip
    deadline = time.monotonic() + args.minutes * 60 if args.minutes > 0 else None

    def should_stop() -> bool:
        if any(stop_file.exists() for stop_file in stop_files):
            return True
        return deadline is not None and time.monotonic() > deadline

    session = None
    gyms: list[Any] = []
    search: BruteForce | TickSearch | None = None
    result = "error"
    note = ""
    shown = "" if start_s is None else f" (kept as {start_s:.3f} s)"
    try:
        lap = read_start(start_path, map_file)
        use_tick = args.engine != "ours"
        if use_tick and not tick_optimizer_available():
            if args.engine == "tick":
                raise BruteForceError("TICK's own brute force needs tickgym 1.2 or newer")
            say(
                "Brute force: TICK's own brute force needs tickgym 1.2 or newer; using the "
                "project's own search."
            )
            use_tick = False
        if use_tick:
            session, gyms, _drivers = open_drivers(map_file, 1)
            tick = TickSearch(
                gyms[0], lap, TickSearchSettings(workers=args.workers or None),
                should_stop=should_stop, on_find=recorder.find,
                on_note=lambda line: say(f"Brute force: {line}."),
            )  # fmt: skip
            search = tick
            try:
                finish = tick.check_start()
            except TickUnavailable as exc:
                if args.engine == "tick":
                    raise BruteForceError(f"{exc}: it needs TICK 3.5 or newer") from exc
                say(
                    f"Brute force: {exc}: it needs TICK 3.5 or newer; using the project's own "
                    "search."
                )
                tick.close()
                close_all(session, gyms)
                session, gyms, search = None, [], None
                use_tick = False
        if use_tick:
            result, note = run_tick(
                tick, recorder, map_name=map_name, start_words=start_words, shown=shown,
                finish=finish, start_is_map_best=start_words == MAP_BEST_WORDS,
                push=not args.no_push,
            )  # fmt: skip
            return 0
        route = None if args.finish_only else route_line(project_root, map_uid, args.run_name)
        session, gyms, drivers = open_drivers(map_file, args.workers)
        settings = SearchSettings()
        search = BruteForce(
            drivers, lap, settings, should_stop=should_stop, on_find=recorder.find,
            on_progress=lambda progress: recorder.status(),
            on_note=lambda line: say(f"Brute force: {line}."), route=route,
        )  # fmt: skip
        recorder.extra["engine"] = "ours"
        finish = search.check_start()
        recorder.progress = search.progress
        judged = (
            "tries judged by the finish time only"
            if route is None
            else "tries judged a second after each stretch, by how far along the route the car is"
        )
        say(
            f"Brute force on {map_name}: starting from {start_words}, {finish / 1000:.3f} s in "
            f"the simulator{shown}, with {len(drivers)} gyms, {judged}. It runs until Stop, or "
            "until passes over the whole lap find nothing faster."
        )
        recorder.status(force=True)
        result = search.run()
        best = search.progress.best_ms
        gained = (search.progress.start_ms - best) / 1000
        note = (
            f"{best / 1000:.3f} s, {gained:.3f} s faster than the start lap"
            if gained > 0
            else f"nothing faster than the start lap's {best / 1000:.3f} s"
        )
        say(
            ("Brute force done: passes over the whole lap find nothing faster any more. "
             if result == "done" else "Brute force stopped. ")
            + note.capitalize() + f", after {search.progress.tries:,} tries."
        )  # fmt: skip
        return 0
    except BruteForceError as exc:
        note = str(exc)
        say(f"Brute force ended: {note}")
        return EXIT_FAILED
    except KeyboardInterrupt:
        result = "stopped"
        return 0
    finally:
        if search is not None:
            search.close()
        close_all(session, gyms)
        recorder.status(force=True, running=False, result=result, note=note)
        for stop_file in stop_files:
            stop_file.unlink(missing_ok=True)


def close_all(session: Any, gyms: list[Any]) -> None:
    for gym in gyms:
        with contextlib.suppress(Exception):
            gym.close()
    if session is not None:
        with contextlib.suppress(Exception):
            session.close()


def run_tick(
    tick: TickSearch,
    recorder: Recorder,
    *,
    map_name: str,
    start_words: str,
    shown: str,
    finish: int,
    start_is_map_best: bool,
    push: bool,
) -> tuple[str, str]:
    """TICK's own brute force, after its start check: (result, note)."""

    if start_is_map_best and recorder.map_best_score is None:
        recorder.map_best_score = tick.start_score  # the map's best, timed exactly at last
    recorder.progress = tick.progress

    def exact() -> dict[str, Any]:
        return {
            "engine": "tick",
            "start_score_ms": None if tick.start_score is None else round(tick.start_score, 4),
            "best_score_ms": None if tick.best_score is None else round(tick.best_score, 4),
            "rounds": tick.rounds,
        }

    def progress(_progress: Progress) -> None:
        recorder.extra.update(exact())
        recorder.status()

    tick.on_progress = progress
    recorder.extra.update(exact())
    exactly = "" if tick.start_score is None else f" (exactly {tick.start_score:.2f} ms)"
    say(
        f"Brute force on {map_name} with TICK's own brute force: starting from {start_words}, "
        f"{finish / 1000:.3f} s in the simulator{exactly}{shown}. Every attempt is timed at "
        "the finish; each round "
        + (
            "first takes the checkpoints sooner one by one (then fits the rest of the lap to "
            "the finish), then "
            if tick.settings.checkpoints
            else ""
        )
        + "searches windows from the last 3 s to the whole lap, each until it stalls. It runs "
        "until Stop, or until a whole round gains less than "
        f"{tick.settings.round_gain_ms:g} ms."
    )
    recorder.status(force=True)
    result = tick.run()
    recorder.extra.update(exact())
    best = tick.progress.best_ms
    gained = (tick.progress.start_ms - best) / 1000
    gained_ms = (tick.start_score or 0.0) - (tick.best_score or 0.0)
    if gained > 0:
        note = f"{best / 1000:.3f} s, {gained:.3f} s faster than the start lap"
    elif gained_ms > 0:
        note = (
            f"{best / 1000:.3f} s still, {gained_ms:.2f} ms faster than the start lap to "
            "TICK's exact time"
        )
    else:
        note = f"nothing faster than the start lap's {best / 1000:.3f} s"
    say(
        ("Brute force done: a whole round over the lap gains almost nothing any more. "
         if result == "done" else "Brute force stopped. ")
        + note[0].upper() + note[1:] + f", after {tick.progress.tries:,} attempts."
    )  # fmt: skip
    if push and gained_ms > 0:
        say(f"Brute force: {push_to_tick(tick)}.")
    return result, note


def push_to_tick(tick: TickSearch) -> str:
    """Add the best lap to the input collection open in TICK (tickgym 1.2's push_revision),
    without making it the one shown: words on how it went."""

    import tickgym

    try:
        pushed = tick.gym.push_revision(
            tick.best_actions,
            name=f"Brute force {tick.progress.best_ms / 1000:.3f} s",
            make_current=False,
        )
    except tickgym.NoInputCollectionError:
        return (
            "to get its laps in TICK as well, open an input collection of this map in TICK "
            "before the brute force"
        )
    except tickgym.BadEntryError:
        return "the inputs open in TICK are of another map, so the lap was not added there"
    except Exception as exc:  # TICK's data service away, or it refused
        return f"the lap could not be added to TICK ({exc})"
    return f"the lap is in TICK too, as revision {pushed.revision_number} of the inputs open there"


def status(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    root = brute_root(project_root, args.map_uid)
    print(
        json.dumps(
            {"best": read_json(root / BEST_RECORD), "status": read_json(root / STATUS_FILE)},
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="brute force the map's best lap")
    go.add_argument("--map-uid", required=True)
    go.add_argument("--run-name", default="", help="the panel's run, for the record only")
    go.add_argument("--inputs", default="", help="start from this file instead")
    go.add_argument("--workers", type=int, default=os.cpu_count() or 10,
                    help="gyms at once (default: one per processor thread)")  # fmt: skip
    go.add_argument("--minutes", type=float, default=0.0, help="0: until Stop or done")
    go.add_argument("--engine", choices=("auto", "tick", "ours"), default="auto",
                    help="auto (default): TICK's own brute force where tickgym and TICK have "
                    "it (tickgym 1.2, TICK 3.5), else the project's own search")  # fmt: skip
    go.add_argument("--no-push", action="store_true",
                    help="TICK's own brute force: do not add the best lap to the input "
                    "collection open in TICK")  # fmt: skip
    go.add_argument("--finish-only", action="store_true",
                    help="judge tries by the finish time only, even where the map has a "
                    "route line")  # fmt: skip
    go.add_argument("--project-root", default="", help="where runs/ and tracks/ are")
    go.add_argument("--auto", action="store_true",
                    help="Auto TAS: every TAS step in turn from the AI's lap "
                    "(tools/auto_tas.py)")  # fmt: skip
    go.add_argument("--hours", type=float, default=5.0,
                    help="--auto: about how long all its steps take")  # fmt: skip
    go.set_defaults(handler=run)
    look = commands.add_parser("status", help="print the map's brute-force best and status")
    look.add_argument("--map-uid", required=True)
    look.add_argument("--project-root", default="")
    look.set_defaults(handler=status)
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
