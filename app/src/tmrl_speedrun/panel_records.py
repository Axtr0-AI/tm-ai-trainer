"""What the control panel says about progress: how the champion of the run on screen is
moving, and the best the AI has done on each map across every run the project keeps.

Everything here reads files that training writes anyway (``status.json``, ``run.json``);
nothing is written, and nothing here draws.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tmrl_speedrun.forever_league import fine_tune_too_long
from tmrl_speedrun.forever_training import (
    CHAMPION_LAP_INPUTS,
    CHAMPION_LAP_RECORD,
    NONFINISH_SCORE_MS,
    RUN_FILE,
    STATUS_FILE,
    run_nonfinish_score_ms,
)
from tmrl_speedrun.tracks import Track, read_run_track

# --------------------------------------------------------------------------------------
# How the champion is moving
# --------------------------------------------------------------------------------------

IMPROVING_WITHIN_MIN = 20.0
STUCK_AFTER_MIN = 60.0


@dataclass(frozen=True, slots=True)
class ChampionStep:
    """A test after which the champion was faster than any champion before it."""

    at_s: float  # seconds since 1970
    seconds: float
    gain_s: float


@dataclass(frozen=True, slots=True)
class Trend:
    state: str  # "improving", "slowing", "stuck", "idle" or "none"
    text: str


def champion_steps(tests: Iterable[tuple[float | None, float | None]]) -> list[ChampionStep]:
    """The times the champion got faster, from (when, the champion's time after the test)
    for each test in order. Tests without a time or a timed champion are passed over; the
    first champion sets the mark and is not a step."""

    tracker = StepTracker()
    tracker.take(list(tests))
    return tracker.steps


class StepTracker:
    """``champion_steps`` for a list of tests that only grows: each call reads the tests
    that are new, so a long run costs no more to follow than a short one."""

    def __init__(self) -> None:
        self.count = 0
        self.best: float | None = None
        self.steps: list[ChampionStep] = []

    def take(
        self,
        tests: Sequence[Any],
        read: Callable[[Any], tuple[float | None, float | None]] | None = None,
    ) -> list[ChampionStep]:
        """Read the tests from where the last call stopped (from the start if the list
        got shorter: it was replaced); returns every step so far. ``read`` turns a test
        into (when, the champion's time after it); without it the tests are such pairs."""

        if len(tests) < self.count:
            self.count, self.best, self.steps = 0, None, []
        for test in tests[self.count :]:
            at_s, seconds = test if read is None else read(test)
            if seconds is None:
                continue
            if self.best is None:
                self.best = seconds
            elif seconds < self.best - 1e-9:
                if at_s is not None:
                    self.steps.append(ChampionStep(at_s, seconds, self.best - seconds))
                self.best = seconds
        self.count = len(tests)
        return self.steps


def ago_words(seconds: float) -> str:
    """A length of time in a few words: "12 min", "1 h 40 min", "2 d 3 h"."""

    minutes = max(0, round(seconds / 60))
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    days, hours = divmod(hours, 24)
    return f"{days} d {hours} h" if hours else f"{days} d"


def champion_trend(
    steps: Sequence[ChampionStep],
    now_s: float,
    *,
    running: bool,
    has_champion: bool,
    stall_minutes: float | None = None,
) -> Trend:
    """One line on how training is going, from when the champion last got faster.

    ``stall_minutes``: after this long without a faster champion a league hands over to the
    lap-time fine-tune (``None``: it does not).
    """

    if not has_champion:
        return Trend("none", "")
    if not steps:
        text = "No faster champion yet since the first one" if running else ""
        return Trend("slowing" if running else "none", text)
    last = steps[-1]
    since_s = max(0.0, now_s - last.at_s)
    if not running:
        when = datetime.fromtimestamp(last.at_s)
        return Trend(
            "idle",
            f"Last faster champion {when:%d %b %H:%M}, by {last.gain_s:.3f} s",
        )
    minutes = since_s / 60
    if minutes < IMPROVING_WITHIN_MIN:
        hour = sum(step.gain_s for step in steps if now_s - step.at_s <= 3600)
        return Trend(
            "improving",
            f"Improving  ·  last faster champion {ago_words(since_s)} ago, by "
            f"{last.gain_s:.3f} s  ·  {hour:.3f} s gained in the last hour",
        )
    if minutes < STUCK_AFTER_MIN:
        return Trend("slowing", f"Slowing  ·  no faster champion for {ago_words(since_s)}")
    text = f"Stuck  ·  no faster champion for {ago_words(since_s)}"
    if stall_minutes is not None and fine_tune_too_long(last.seconds * 1000):
        # The trainer fine-tunes races of a minute or less only (train_forever.py).
        text += "  ·  races this long are not fine-tuned: training goes on"
    elif stall_minutes is not None and minutes < stall_minutes:
        text += f"  ·  fine-tuning takes over at {ago_words(stall_minutes * 60)}"
    return Trend("stuck", text)


# --------------------------------------------------------------------------------------
# Every run's best
# --------------------------------------------------------------------------------------

MEMBER_NAME = re.compile(r"-m\d\d$")  # a league's cars: <league>-m01 ...
THROWAWAY_PREFIX = "zz-"
POLISH_FOLDER = Path("runs") / "polish" / "auto"


@dataclass(frozen=True, slots=True)
class RunRecord:
    run: str
    tree: str  # "" for the runs the panel starts, else the code copy's folder name
    track_id: str
    map_file: str  # the map file's name in lower case; "" when the run records none
    champion_s: float | None  # its champion's test average
    best_lap_s: float | None  # its fastest single training lap
    training_laps: int
    updated: datetime | None
    tuned_s: float | None = None  # the champion's usual lap after the lap-time fine-tune
    # The map it drives, by the game's own id: its backend's, if its run.json records one,
    # else its track's (from its own tree's track record); "" when neither is known.
    map_uid: str = ""
    # What a test lap that does not finish scores in this run (its status.json's word; 120 s
    # for a run that wrote none): a time at or above it is no lap time.
    nonfinish_ms: int = NONFINISH_SCORE_MS

    @property
    def label(self) -> str:
        return self.run if not self.tree else f"{self.run}  (test, {self.tree})"


def _lap_seconds(value: Any, below_ms: float = NONFINISH_SCORE_MS) -> float | None:
    """A time in milliseconds as seconds; ``None`` for anything that is not a lap time: a
    test average at or above the run's non-finish score ``below_ms`` holds a lap that did
    not finish, and a finished lap is always shorter than it."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not 0 < value < below_ms:
        return None
    return float(value) / 1000


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _parse_time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def read_tuned_s(
    project_root: Path, run: str, below_ms: float = NONFINISH_SCORE_MS
) -> float | None:
    """The usual lap of a run's champion after its finished automatic fine-tune
    (``below_ms``: the run's non-finish score)."""

    folder = project_root / POLISH_FOLDER / run
    pointer = _read_json(folder / "latest.json").get("folder")
    if not isinstance(pointer, str):
        return None
    state = _read_json(folder / pointer / "status.json")
    if state.get("state") != "done":
        return None
    if state.get("start_kind", "nudged") != "nudged":
        # Timed on the league's delayed test starts (a fine-tune of a code copy's test): those
        # flatter a lap and are not what the page compares, real laps from the start.
        return None
    return _lap_seconds(state.get("current_ms"), below_ms)


def league_nonfinish_score_ms(root: Path, status: dict[str, Any]) -> int | None:
    """What a test lap that does not finish scores in a league, from its cars' own
    status.json; ``None`` when no car says. The cars are the ones the league's status lists,
    else the folders named ``<league>-m<n>``. A league's own status said nothing of it before
    2026-12-04, and read without it every lap over 2:00 looked unfinished (G - Sanded Scree's
    7:39.853 finish was shown as a furthest run that did not finish)."""

    league = status.get("league")
    rows = league.get("members") if isinstance(league, dict) else None
    names = [str(row["name"]) for row in rows or () if isinstance(row, dict) and row.get("name")]
    folders = [root.parent / name for name in names] or sorted(root.parent.glob(f"{root.name}-m*"))
    for folder in folders:
        value = _read_json(folder / STATUS_FILE).get("nonfinish_score_ms")
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
            return int(value)
    return None


def status_nonfinish_score_ms(root: Path, status: dict[str, Any]) -> int:
    """A run's non-finish score: its status.json's, or for a league whose status does not
    say, its cars' (``league_nonfinish_score_ms``); else the usual 120 s."""

    if "nonfinish_score_ms" not in status and isinstance(status.get("league"), dict):
        found = league_nonfinish_score_ms(root, status)
        if found is not None:
            return max(NONFINISH_SCORE_MS, found)
    return run_nonfinish_score_ms(status)


def read_run_record(root: Path, tree: str = "") -> RunRecord | None:
    """What a run folder says of its best; ``None`` for a folder that is not a run."""

    status = _read_json(root / STATUS_FILE)
    if not status:
        return None
    counters = status.get("counters") if isinstance(status.get("counters"), dict) else {}
    backend = _read_json(root / RUN_FILE).get("backend")
    map_path = backend.get("map_path") if isinstance(backend, dict) else None
    try:
        track_id = read_run_track(root / RUN_FILE) or ""
    except Exception:  # an unreadable record must not hide the other runs
        track_id = ""
    map_uid = backend.get("map_uid") if isinstance(backend, dict) else None
    if not isinstance(map_uid, str) or not map_uid:
        map_uid = _track_map_uid(root, track_id)
    laps = counters.get("training_episodes")
    nonfinish = status_nonfinish_score_ms(root, status)  # 120 s for a run from before it
    return RunRecord(
        run=root.name,
        tree=tree,
        track_id=track_id,
        # The file's own name, whichever system wrote the path (a run folder may have
        # been recorded on Windows and be read on Linux, or the other way round).
        map_file=re.split(r"[\\/]", map_path)[-1].lower() if isinstance(map_path, str) else "",
        champion_s=_lap_seconds(status.get("champion_mean_ms"), nonfinish),
        best_lap_s=_lap_seconds(counters.get("best_training_finish_ms"), nonfinish),
        training_laps=laps if isinstance(laps, int) and not isinstance(laps, bool) else 0,
        updated=_parse_time(status.get("updated_at_utc")),
        map_uid=map_uid,
        nonfinish_ms=nonfinish,
    )


def _track_map_uid(run_root: Path, track_id: str) -> str:
    """The map id of a run's track, from the track record of the run's own tree
    (``<tree>/tracks/<id>/track.json``, for ``<tree>/runs/forever/<run>``); "" when it
    cannot be read."""

    if not track_id or len(run_root.parents) < 3:
        return ""
    uid = _read_json(run_root.parents[2] / "tracks" / track_id / "track.json").get("map_uid")
    return uid if isinstance(uid, str) else ""


def run_folders(runs_root: Path) -> list[Path]:
    """The run folders under ``runs_root``, without a league's cars (the league stands for
    them) and without throwaway runs."""

    try:
        names = {entry.name for entry in os.scandir(runs_root) if entry.is_dir()}
    except OSError:
        return []
    return [
        runs_root / name
        for name in sorted(names)
        if not name.startswith(THROWAWAY_PREFIX)
        and not (MEMBER_NAME.search(name) and MEMBER_NAME.sub("", name) in names)
    ]


def code_trees(project_root: Path) -> list[tuple[str, Path]]:
    """The project and its code copies (runs/dev*), each with runs of its own."""

    trees = [("", project_root)]
    try:
        copies = sorted(path for path in (project_root / "runs").glob("dev*") if path.is_dir())
    except OSError:
        copies = []
    return trees + [(path.name, path) for path in copies]


def scan_runs(project_root: Path) -> list[RunRecord]:
    """Every run the project keeps, the code copies' test leagues included."""

    records: list[RunRecord] = []
    for tree, root in code_trees(project_root):
        for folder in run_folders(root / "runs" / "forever"):
            record = read_run_record(folder, tree)
            if record is None:
                continue
            tuned = read_tuned_s(root, record.run, record.nonfinish_ms)
            if tuned is not None:
                record = RunRecord(**{**_fields(record), "tuned_s": tuned})
            records.append(record)
    return records


def _fields(record: RunRecord) -> dict[str, Any]:
    return {name: getattr(record, name) for name in RunRecord.__slots__}


# The files a headless run keeps of its fastest lap (tickgym_environment's names): the lap's
# record and its inputs as TICK input text.
BEST_LAP_RECORD = "best-lap.json"
BEST_LAP_INPUTS = "best-lap-inputs.txt"
# The lap the fine-tuned champion drives from the start: <polish>/<run>/<try>/lap/lap-15.492s.txt
_TUNED_LAP = re.compile(r"^lap-(\d+(?:\.\d+)?)s\.txt$")
# The champion's own lap from the start, kept beside it (forever_training's names): a single
# run's in its folder, a league's beside its board (league-best.json, whose sequence it names).
LEAGUE_BEST_RECORD = "league-best.json"
# What each kind of kept lap is called where it is shown.
# best-lap.json keeps any car's fastest lap from the standard start: a training lap or a
# champion test's lap (tickgym_environment._keep_best_lap).
TRAINING_LAP_LABEL = "fastest lap from the start"
CHAMPION_LAP_LABEL = "champion's lap from the start"
TUNED_LAP_LABEL = "fine-tuned champion"
# Before any car finishes: the furthest a car got (tickgym_environment's names).
FURTHEST_RUN_RECORD = "furthest-run.json"
FURTHEST_RUN_INPUTS = "furthest-run-inputs.txt"
FURTHEST_RUN_LABEL = "furthest run (did not finish)"
# A lap from the standard start that a fine-tuned driver drove outside the automatic
# fine-tune's folders (tools/polish_driver.py lap --out <folder>): lap.json names its inputs,
# and, since 2026-11-29, its run; older ones name only the driver's file.
SEARCH_LAP_RECORD = "lap.json"
SEARCH_LAP_LABEL = "fine-tuned driver"
_RUN_IN_DRIVER = re.compile(r"[\\/](?:forever|auto)[\\/]([A-Za-z0-9._-]+)[\\/]")


@dataclass(frozen=True, slots=True)
class LapFile:
    """The inputs of one lap the AI drove, as TICK input text, ready to be handed out."""

    path: Path
    seconds: float
    run: str
    source: str  # in words: where the lap comes from
    # For a run that did not finish (``seconds`` is when it ended): how far it got, in words.
    progress: str = ""


def furthest_words(record: Any) -> tuple[str, str] | None:
    """How far a furthest run's record (furthest-run.json) says it got, in words: a short
    headline ("63%"; on a no-lap map "checkpoint 5", or "40 m" before the first) and the
    rest ("of the lap, checkpoint 5"). ``None`` for a record that is not one."""

    if not isinstance(record, dict):
        return None
    values = [record.get(key) for key in ("share", "line_m", "checkpoints")]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        return None
    numbers = [float(value) for value in values]  # type: ignore[arg-type]
    share, metres, taken = numbers[0], numbers[1], int(numbers[2])
    if record.get("compare") == "checkpoints_then_metres":
        line = record.get("line") if isinstance(record.get("line"), dict) else {}
        version = line.get("trail_version")
        along = "along the trail" + (f" (version {version})" if isinstance(version, int) else "")
        if taken:
            return f"checkpoint {taken}", f"{metres:,.0f} m {along}"
        return f"{metres:,.0f} m", along
    rest = "of the lap" + (f", checkpoint {taken}" if taken else "")
    return f"{share:.0%}", rest


def furthest_tile(record: Any, recent_average: float | None) -> tuple[str, str] | None:
    """What the "Fastest lap" tile shows before the first finish: the furthest run
    ever, and the furthest the last 20 training laps got on average."""

    words = furthest_words(record)
    if words is None:
        return None
    headline, rest = words
    second = f"{rest}, the furthest yet"
    if recent_average is not None:
        second += f"  ·  last 20 average {recent_average:.0%}"
    return headline, second


def read_furthest_record(root: Path) -> dict[str, Any]:
    """A run folder's furthest-run record ({} when it has none)."""

    return _read_json(root / FURTHEST_RUN_RECORD)


def furthest_run(root: Path, record: RunRecord) -> LapFile | None:
    """A run's furthest run that did not finish, with its inputs kept (furthest-run.json in
    its folder: a car's, or a league's, which keeps the furthest of its cars')."""

    kept = _read_json(root / FURTHEST_RUN_RECORD)
    words = furthest_words(kept)
    inputs = root / FURTHEST_RUN_INPUTS
    ended = kept.get("race_ms")
    if words is None or not inputs.is_file() or not isinstance(ended, int):
        return None
    headline, rest = words
    joined = rest.startswith(("of ", "along "))  # "63% of the lap", "40 m along the trail"
    progress = f"{headline} {rest}" if joined else f"{headline}, {rest}"
    return LapFile(inputs, ended / 1000, record.run, FURTHEST_RUN_LABEL, progress=progress)


def run_folder(project_root: Path, record: RunRecord) -> Path:
    """Where a run's files are: the project's runs, or a code copy's."""

    tree = project_root if not record.tree else project_root / "runs" / record.tree
    return tree / "runs" / "forever" / record.run


def search_laps(tree_root: Path) -> dict[str, list[LapFile]]:
    """The laps fine-tuned drivers drove from the standard start outside the automatic
    fine-tune's folders (``runs/polish/**/lap.json`` of a project or a code copy), by run: the
    run the record names, or for an older record the run its driver's file is in."""

    polish = tree_root / "runs" / "polish"
    found: dict[str, list[LapFile]] = {}
    try:
        records = [
            path
            for path in polish.rglob(SEARCH_LAP_RECORD)
            if path.relative_to(polish).parts[0] != POLISH_FOLDER.name
        ]
    except OSError:
        return found
    for path in records:
        data = _read_json(path)
        run = data.get("run")
        if not isinstance(run, str) or not run:
            match = _RUN_IN_DRIVER.search(str(data.get("driver", "")))
            run = match.group(1) if match else ""
        inputs = data.get("inputs")
        seconds = _lap_seconds(data.get("finish_ms"))
        if not run or not isinstance(inputs, str) or seconds is None:
            continue
        lap = path.parent / Path(inputs).name
        if not lap.is_file():
            continue
        copies = data.get("copies")
        label = SEARCH_LAP_LABEL + (
            f", best of {copies} copies" if isinstance(copies, int) and copies > 1 else ""
        )
        found.setdefault(run, []).append(LapFile(lap, seconds, run, label))
    return found


def lap_files(
    project_root: Path,
    record: RunRecord,
    searched: dict[str, dict[str, list[LapFile]]] | None = None,
) -> list[LapFile]:
    """The laps of a run that have their inputs kept: its fastest training lap, its
    champion's own lap from the start (``champion_lap``), the laps its fine-tuned champions
    drove from the start, and (``searched``: ``search_laps`` of each code tree, by tree name)
    the laps fine-tuned drivers of it drove in lap searches."""

    found: list[LapFile] = []
    root = run_folder(project_root, record)
    seconds = _lap_seconds(_read_json(root / BEST_LAP_RECORD).get("finish_ms"), record.nonfinish_ms)
    if seconds is not None and (root / BEST_LAP_INPUTS).is_file():
        found.append(LapFile(root / BEST_LAP_INPUTS, seconds, record.run, TRAINING_LAP_LABEL))
    champion = champion_lap(root, record)
    if champion is not None:
        found.append(champion)
    tree_root = project_root if not record.tree else project_root / "runs" / record.tree
    with contextlib.suppress(OSError):
        for lap in (tree_root / POLISH_FOLDER / record.run).glob("*/lap/lap-*s.txt"):
            match = _TUNED_LAP.match(lap.name)
            if match is not None:
                found.append(LapFile(lap, float(match.group(1)), record.run, TUNED_LAP_LABEL))
    if searched:
        found += searched.get(record.tree, {}).get(record.run, [])
    return found


def champion_lap(root: Path, record: RunRecord) -> LapFile | None:
    """The champion's own lap from the start kept in a run's folder, when it is the lap of
    the champion that stands there now: a league's names the board's sequence it was put
    there with (league-best.json's), a single run's the time its champion was promoted
    (status.json's). A lap of an earlier champion is never shown as this one's."""

    lap = _read_json(root / CHAMPION_LAP_RECORD)
    seconds = _lap_seconds(lap.get("finish_ms"), record.nonfinish_ms)
    inputs = root / CHAMPION_LAP_INPUTS
    belongs = lap.get("champion")
    if seconds is None or not isinstance(belongs, dict) or not inputs.is_file():
        return None
    if "sequence" in belongs:
        key, current = "sequence", _read_json(root / LEAGUE_BEST_RECORD).get("sequence")
    else:
        standing = _read_json(root / STATUS_FILE).get("champion")
        key = "promoted_at_utc"
        current = standing.get(key) if isinstance(standing, dict) else None
    if current is None or belongs.get(key) != current:
        return None
    return LapFile(inputs, seconds, record.run, CHAMPION_LAP_LABEL)


def fastest_lap_from_start_s(root: Path) -> float | None:
    """The fastest lap a run's cars drove from the standard start: its kept fastest lap
    (best-lap.json, any car's lap from the start, a training lap or a champion test's), its
    standing champion's own lap, or the lap a fine-tune of its champion drove
    (``fine_tuned_laps_s``), whichever is fastest; ``None`` when it has none. The league's
    own count of training laps leaves the champion tests' laps out."""

    nonfinish_ms = status_nonfinish_score_ms(root, _read_json(root / STATUS_FILE))
    kept = _lap_seconds(_read_json(root / BEST_LAP_RECORD).get("finish_ms"), nonfinish_ms)
    record = RunRecord(root.name, "", "", "", None, None, 0, None, nonfinish_ms=nonfinish_ms)
    champion = champion_lap(root, record)
    found = [s for s in (kept, None if champion is None else champion.seconds) if s is not None]
    found += fine_tuned_laps_s(root, nonfinish_ms)
    return min(found) if found else None


# Where a league puts its records when the map's kill blocks change (shared_learner's
# SET_ASIDE_FOLDER): <run>/before-new-blocks/<date-time>/.
SET_ASIDE_FOLDER_NAME = "before-new-blocks"


def fine_tuned_laps_s(root: Path, below_ms: float = NONFINISH_SCORE_MS) -> list[float]:
    """The laps from the standard start that the automatic fine-tunes of a run's champions
    drove (``runs/polish/auto/<run>/<champion>/lap/lap.json`` beside the run's
    ``runs/forever``), each as seconds. A lap made before the run's records were last set
    aside for new kill blocks is left out, as that fastest lap was: it may drive where a
    block stands now."""

    if len(root.parents) < 3:
        return []
    polish = root.parents[2] / POLISH_FOLDER / root.name
    set_aside = root / SET_ASIDE_FOLDER_NAME
    since: float | None = None
    with contextlib.suppress(OSError):
        stamps = [folder.stat().st_mtime for folder in set_aside.iterdir() if folder.is_dir()]
        since = max(stamps) if stamps else None
    laps: list[float] = []
    with contextlib.suppress(OSError):
        for record_path in polish.glob("*/lap/lap.json"):
            record = _read_json(record_path)
            seconds = _lap_seconds(record.get("finish_ms"), below_ms)
            inputs = record_path.parent / str(record.get("inputs") or "")
            if seconds is None or not inputs.is_file():
                continue
            if since is not None and record_path.stat().st_mtime <= since:
                continue
            laps.append(seconds)
    return laps


@dataclass(frozen=True, slots=True)
class MapRecord:
    """One map: the fastest the AI has been on it, whichever run did it."""

    name: str
    track_ids: tuple[str, ...]
    pb_s: float | None
    champion: RunRecord | None  # the run whose champion is fastest
    best_lap: RunRecord | None  # the run with the fastest single lap
    tuned: RunRecord | None  # the run with the fastest fine-tuned champion
    runs: int
    fastest_inputs: LapFile | None = None  # the fastest lap whose inputs are kept
    # The fastest champion's own lap from the start (with its inputs) of any of its runs.
    champion_lap: LapFile | None = None
    # Where no run has a finished lap kept: the furthest run that did not finish.
    furthest_run: LapFile | None = None
    # Where ``pb_s`` comes from: "replay", the player's PB replay in the game's folder;
    # "line", the lap the map's reward line was made from (not necessarily a PB); "" none.
    pb_source: str = ""
    # The map's brute-force best (tools/brute_force.py): a list of inputs, not the AI, so
    # it is kept and shown apart from every time above.
    brute: LapFile | None = None


# The brute force of a map's best lap (tools/brute_force.py) keeps its best apart from the
# AI's runs, in runs/brute/<map uid>/: best.json (its time) and best-inputs.txt (its inputs).
BRUTE_FOLDER = ("runs", "brute")
BRUTE_RECORD = "best.json"
BRUTE_INPUTS = "best-inputs.txt"
BRUTE_LABEL = "brute force (not the AI)"


def brute_lap(project_root: Path, map_uid: str) -> LapFile | None:
    """A map's brute-force best: its inputs and time, or ``None`` when it has none."""

    if not map_uid or not re.fullmatch(r"[A-Za-z0-9_-]+", map_uid):
        return None
    root = project_root.joinpath(*BRUTE_FOLDER, map_uid)
    finish = _read_json(root / BRUTE_RECORD).get("finish_ms")
    inputs = root / BRUTE_INPUTS
    if isinstance(finish, bool) or not isinstance(finish, int) or finish <= 0:
        return None
    if not inputs.is_file():
        return None
    return LapFile(inputs, finish / 1000, "", BRUTE_LABEL)


def fastest_single_lap_s(record: MapRecord) -> float | None:
    """The fastest single lap the AI drove on a map: its fastest training lap, or a
    champion's own lap from the start or a fine-tuned driver's lap where that was faster."""

    times = [
        seconds
        for seconds in (
            None if record.best_lap is None else record.best_lap.best_lap_s,
            None if record.champion_lap is None else record.champion_lap.seconds,
            None if record.fastest_inputs is None else record.fastest_inputs.seconds,
        )
        if seconds is not None
    ]
    return min(times) if times else None


def _fastest(runs: Sequence[RunRecord], field: str) -> RunRecord | None:
    timed = [run for run in runs if getattr(run, field) is not None]
    return min(timed, key=lambda run: getattr(run, field)) if timed else None


def map_records(
    tracks: Sequence[Track],
    runs: Sequence[RunRecord],
    project_root: Path | None = None,
    pbs: Mapping[str, float] | None = None,
) -> list[MapRecord]:
    """One record per map that has a track, by name. Several tracks can share a map (another
    reward line for it, a copy with a kill block): their runs count for the one map.

    A run belongs to the map it drives, by the map's id (``RunRecord.map_uid``). One whose
    map id is not known goes by its map file's name, but only where one map's tracks have a
    file of that name: two maps can each have a "Track.Map.Gbx", and neither must take the
    other's runs, times and laps (nor hand out the other's lap to copy). A run that records
    neither (the live game) belongs to the map of its track. With ``project_root`` each
    record also names the fastest lap on the map whose inputs are kept (``fastest_inputs``:
    a training lap, a champion's own lap from the start, or a fine-tuned champion's), and
    the fastest champion's own lap from the start (``champion_lap``). ``pbs`` are the
    player's personal bests by map id (``replay_file.pb_times``): a map's PB is that where
    there is one, else the time of the lap its reward line was made from.
    """

    by_map: dict[str, list[Track]] = {}
    uids_by_file: dict[str, set[str]] = {}
    for track in tracks:
        by_map.setdefault(track.map_uid, []).append(track)
        name = re.split(r"[\\/]", str(track.map_path))[-1].lower()  # as a run's (read_run_record)
        uids_by_file.setdefault(name, set()).add(track.map_uid)

    def map_of(run: RunRecord) -> str | None:
        if run.map_uid:
            return run.map_uid
        uids = uids_by_file.get(run.map_file, set())
        return next(iter(uids)) if len(uids) == 1 else None

    searched = (
        {tree: search_laps(root) for tree, root in code_trees(project_root)}
        if project_root is not None
        else None
    )
    records = []
    for uid, group in by_map.items():
        group.sort(key=lambda track: (len(track.id), track.id))
        ids = tuple(track.id for track in group)
        own = [
            run
            for run in runs
            if (
                map_of(run) == uid
                if run.map_uid or run.map_file
                else (not run.tree and run.track_id in ids)
            )
        ]
        laps = (
            [lap for run in own for lap in lap_files(project_root, run, searched)]
            if project_root
            else []
        )
        champion_laps = [lap for lap in laps if lap.source == CHAMPION_LAP_LABEL]
        # Only where nothing finished: then the furthest any run got (checkpoints, then share).
        furthest: list[tuple[tuple[int, float], LapFile]] = []
        if project_root is not None and not laps:
            for run in own:
                lap = furthest_run(run_folder(project_root, run), run)
                kept = _read_json(run_folder(project_root, run) / FURTHEST_RUN_RECORD)
                if lap is not None:
                    reach = (int(kept.get("checkpoints") or 0), float(kept.get("share") or 0.0))
                    furthest.append((reach, lap))
        line_pb = next((t.pb_seconds for t in group if t.pb_seconds is not None), None)
        replay_pb = (pbs or {}).get(uid)
        pb_s = replay_pb if replay_pb is not None else line_pb
        pb_source = "replay" if replay_pb is not None else "line" if line_pb is not None else ""
        records.append(
            MapRecord(
                name=group[0].name,
                track_ids=ids,
                pb_s=pb_s,
                pb_source=pb_source,
                champion=_fastest(own, "champion_s"),
                best_lap=_fastest(own, "best_lap_s"),
                tuned=_fastest(own, "tuned_s"),
                runs=len(own),
                fastest_inputs=min(laps, key=lambda lap: lap.seconds) if laps else None,
                champion_lap=(
                    min(champion_laps, key=lambda lap: lap.seconds) if champion_laps else None
                ),
                furthest_run=max(furthest, key=lambda pair: pair[0])[1] if furthest else None,
                brute=None if project_root is None else brute_lap(project_root, uid),
            )
        )
    return sorted(records, key=lambda record: record.name.lower())
