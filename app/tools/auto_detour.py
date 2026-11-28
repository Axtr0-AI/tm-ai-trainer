"""Try a kill block at a stalled league's slowest corner, by itself.

A league that has stopped finding faster champions may be driving a slow way round a corner
that small changes never leave. This tool does what the player does by hand with a kill
block: it puts a box across the driver's OWN approach to its costliest corner
(``tmrl_speedrun.detour``), lets a copy of the league train with the box for a while, and
keeps the copy's driver only if it is the faster one on the track as it was.

1. The corners of the league's fastest lap (``best-lap-path.csv``), the costliest first. A
   corner is tried only if a box exists that ends the lap's own way and no car on the track's
   reward line (the line rule ``only``): a driver that already takes the line's way has
   nothing to go round to, and then nothing is tried.
2. For each box, up to ``--trials``: a copy of the track with that one box more, and a trial
   league that begins from the league's learner. No finished lap within
   ``--finish-within-minutes`` ends the trial at once (the box was a dead end).
3. The trial's champion against the league's champion on the same 100 held-out starts, on
   the league's own track (no box). It has to be faster by more than the comparison's own
   doubt and by ``--min-gain`` seconds.
4. Kept: the league's saved learner is put aside (``learner-state.before-block-<n>.pt``, its
   save before beside it) and the trial's takes its place; the league's saved replay is
   cleared, as for every league that begins from another one's learner. The league then
   trains on, on its own track: the box moved the driver and is not needed after that. Not
   kept: nothing about the league changes.
5. The trial's league, its cars and its copy of the track are removed again; they are this
   tool's own and carry its marker. What happened is written to
   ``runs/detour/auto/<league>/champion-<n>/result.json``.

While trials run the league is only read. Only the AI's own laps in the headless simulator go
in; the box says where not to drive, never where to drive.

usage:
  auto_detour.py check  --run LEAGUE
  auto_detour.py run    --run LEAGUE [--trials 2] [--trial-minutes 30] [--stop-file FILE]
                        [--max-minutes M] [--again]
  auto_detour.py status --run LEAGUE

``check`` reads files only and says what ``run`` would try. A champion that has a
``result.json`` is not tried twice (``--again`` starts over). The league must not be training
while ``run`` works; ``train_forever.py`` calls it between two sessions of a league
(``--blocks-when-stalled``), with what is left of the league's own time limit as
``--max-minutes``: a trial is cut to fit it, and a step with no room for a trial writes no
result, so it is due again.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tmrl_speedrun import detour  # noqa: E402
from tmrl_speedrun.forever_files import replace_file  # noqa: E402
from tmrl_speedrun.forever_league import LeagueSpec, read_league_spec  # noqa: E402
from tmrl_speedrun.forever_training import RUN_FILE  # noqa: E402
from tmrl_speedrun.shared_learner import (  # noqa: E402
    LEARNER_STATE_BACKUP_FILE,
    LEARNER_STATE_FILE,
)
from tmrl_speedrun.this_pc import LEARNER_WSL, ThisPC  # noqa: E402
from tmrl_speedrun.tickgym_environment import TickGymSettings, read_run_backend  # noqa: E402
from tmrl_speedrun.tracks import (  # noqa: E402
    TRIAL_TRACK_MARKER,
    TrackError,
    read_run_track,
    read_track,
)
from tmrl_speedrun.trail import is_explore  # noqa: E402
from tmrl_speedrun.weight_noise import sizes_text  # noqa: E402

RUNS_ROOT = PROJECT_ROOT / "runs" / "forever"
TRACKS_ROOT = PROJECT_ROOT / "tracks"
AUTO_ROOT = PROJECT_ROOT / "runs" / "detour" / "auto"
TRAINER = PROJECT_ROOT / "tools" / "train_forever.py"
COMPARE = PROJECT_ROOT / "tools" / "compare_drivers.py"
# Where this PC's GPU learner runs (this_pc.py): in WSL, its replay is kept in WSL's own home
# folder; where the trainer runs, in the league's folder (tools/shared_learner.py).
THIS_PC = ThisPC.load(PROJECT_ROOT)
WSL_DISTRO = os.environ.get("TMRL_WSL_DISTRO", THIS_PC.wsl_distro)
NATIVE_REPLAY_FOLDER = "learner-replay"
# Timing simulators at once, never more than the PC has cores.
COMPARE_WORKERS = max(1, min(12, os.cpu_count() or 1))
# A trial's sessions use the track records as they are and leave the game plugin's file
# alone: that file is one per map, so a trial's box would reach the league's own track.
NO_GAME_KILL_BLOCKS_ENV = "TMRL_NO_GAME_KILL_BLOCKS"

BOARD_FILE = "league-best.json"
BOARD_DRIVER = "league-best.pt"
LAP_PATH_FILE = "best-lap-path.csv"
RESULT_FILE = "result.json"
STATUS_FILE = "status.json"
LOG_FILE = "auto.log"
KEPT_DRIVER = "kept-driver.pt"
# Left in every folder this tool makes; only a folder that carries it is ever removed, and a
# track copy that carries it is never listed (``tracks.list_tracks``).
MARKER = TRIAL_TRACK_MARKER

# The rule's numbers as they were tested (City Hopping, November 2026). One box per trial;
# the line rule is not a choice here.
LINE_RULE = "only"
SHARE = 0.5
WIDTH_M = 16.0
HEIGHT_M = 24.0
DEFAULT_TRIALS = 2
DEFAULT_TRIAL_MINUTES = 30.0
DEFAULT_FINISH_WITHIN_MINUTES = 6.0
DEFAULT_MIN_GAIN_S = 0.02
# A trial's driver may fail this many more of the 100 starts than the league's champion.
FINISH_SLACK = 2
# How a trial's cars test their driver: often and on many laps, so a first champion and a
# faster one show within minutes.
TRIAL_ARGUMENTS = [
    "--eval-every", "10", "--laps-per-side", "8", "--promote-margin-ms", "10",
    "--rollback-after", "3",
]  # fmt: skip
POLL_S = 10.0
# A learner writes its status every half minute; this long without it is a frozen learner.
FROZEN_MINUTES = 4.0
# With a time limit for the whole step (``--max-minutes``): what a trial's start, its end and
# the timing of its driver take besides its training. A trial is cut to fit what is left
# after this, and none begins with less left than ``--finish-within-minutes``.
STEP_RESERVE_MINUTES = 3.0
OUT_OF_TIME = "out of time"


class StepError(RuntimeError):
    """The step cannot be done on this league as it stands."""


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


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


# --------------------------------------------------------------------------------------
# Names and records
# --------------------------------------------------------------------------------------


def champion_number(run_root: Path) -> int:
    """The champion's number on the league's board; 0 for a league without one."""

    record = read_json(run_root / BOARD_FILE) or {}
    try:
        return int(record.get("sequence", 0))
    except (TypeError, ValueError):
        return 0


def board_seconds(run_root: Path) -> float | None:
    record = read_json(run_root / BOARD_FILE) or {}
    try:
        return round(float(record["time_ms"]) / 1000, 3)
    except (KeyError, TypeError, ValueError):
        return None


def folder_for(run: str, number: int) -> Path:
    return AUTO_ROOT / run / f"champion-{number}"


def already_tried(run: str, run_root: Path | None = None) -> bool:
    """Whether the league's champion as it now stands has had its block step."""

    root = RUNS_ROOT / run if run_root is None else run_root
    return (folder_for(run, champion_number(root)) / RESULT_FILE).is_file()


def trial_name(run: str, number: int) -> str:
    """A trial league's name. Leagues are told apart by name alone where the learner keeps
    its replay, so the league's own name is part of it."""

    return f"{run}-blk{number}"


def trial_track(base_track: str, run: str, number: int) -> str:
    return detour.trial_track_id(base_track, "blk", run, number)


# --------------------------------------------------------------------------------------
# What there is to try
# --------------------------------------------------------------------------------------


def league_facts(run: str) -> tuple[Path, LeagueSpec, TickGymSettings, str]:
    """The league's folder, record, simulator settings and track; ``StepError`` says why a
    league cannot have the step."""

    root = RUNS_ROOT / run
    spec = read_league_spec(root / RUN_FILE)
    if spec is None:
        raise StepError(f"'{run}' is not a league")
    if spec.shared_learner is None:
        raise StepError("the step is for leagues with one learner for every car")
    backend = read_run_backend(root / RUN_FILE)
    track = read_run_track(root / RUN_FILE)
    if backend is None or track is None:
        raise StepError("the league has no headless track recorded")
    if len({member.config for member in spec.members}) != 1:
        raise StepError("the league's cars do not share one recipe")
    try:
        no_lap = is_explore(read_track(TRACKS_ROOT, track))
    except TrackError as exc:
        raise StepError(f"the league's track cannot be read: {exc}") from exc
    if no_lap:
        # Its line is the league's own trail, which a copy of the track would not have.
        raise StepError("a map added with no lap has no reward line from a driven lap")
    return root, spec, backend, track


def boxes_for(root: Path, track: str) -> tuple[int, list[detour.BoxToTry]]:
    """How many corners the league's fastest lap has, and the boxes to try on them."""

    points = detour.read_path(root / LAP_PATH_FILE)
    line = detour.track_line(TRACKS_ROOT, track)
    tries = detour.boxes_to_try(
        points, line, name="Block trial", share=SHARE, width_m=WIDTH_M, height_m=HEIGHT_M,
        line_rule=LINE_RULE,
    )  # fmt: skip
    return len(detour.lap_corners(points)), tries


def describe_box(tried: detour.BoxToTry) -> str:
    block = tried.block
    return f"{tried.corner.describe()}; box {block.length_m:g} x {block.width_m:g} m"


# --------------------------------------------------------------------------------------
# A trial league
# --------------------------------------------------------------------------------------


def trial_command(
    run: str,
    spec: LeagueSpec,
    backend: TickGymSettings,
    trial: str,
    track_id: str,
    minutes: float,
) -> list[str]:
    """How a trial league is started: the league's own cars, recipe and learner settings, on
    the copy of the track, from the league's learner."""

    shared = spec.shared_learner
    assert shared is not None
    command = [
        sys.executable, "-u", str(TRAINER), "train", "--run-name", trial, *TRIAL_ARGUMENTS,
        "--max-minutes", f"{minutes:.1f}", "--track", track_id,
        "--league-members", str(len(spec.members)),
        "--league-config", str(PROJECT_ROOT / spec.members[0].config),
        "--shared-learner", shared.device, "--learner-batch", str(shared.batch_size),
        "--learner-testers", str(shared.testers), "--source-run", run,
        "--gym-steering", backend.steering, "--gym-seed", str(backend.seed),
    ]  # fmt: skip
    # The league's sight exactly, none included (a new run may otherwise pick its own).
    command += ["--gym-no-sight"] if backend.sight is None else ["--gym-sight", backend.sight]
    if backend.network is not None:
        command += ["--gym-network", backend.network]
    if shared.average_decay is not None:
        command += ["--learner-average", repr(shared.average_decay)]
    if shared.lean_update:
        command.append("--learner-lean")
    if shared.fast_update:
        command.append("--learner-fast")
    if shared.replay_on_card:
        command.append("--learner-replay-on-card")
    if shared.replay_rows:
        command += ["--learner-replay-rows", str(shared.replay_rows)]
    if shared.scouts:
        command += ["--learner-scouts", str(shared.scouts)]
        if shared.practice:
            command.append("--learner-practice")
    if shared.start_tries > 0:
        command += ["--learner-start-tries", repr(shared.start_tries)]
    # How the league's cars drive, so the trial differs from the league in its one box only.
    if shared.noise_scouts:
        command += [
            "--learner-noise-scouts", str(shared.noise_scouts),
            "--learner-noise-sizes", sizes_text(shared.noise_sizes),
        ]  # fmt: skip
    return command


def forget_replay(run: str) -> None:
    """Clear a league's saved replay (several GB, where the learner runs). A league without
    one begins with an empty replay, as every new league does."""

    if not re.fullmatch(r"[A-Za-z0-9._-]+", run):
        raise StepError(f"'{run}' is not a name to hand to a shell")
    # A learner that runs where the trainer does keeps it in the league's folder.
    shutil.rmtree(RUNS_ROOT / run / NATIVE_REPLAY_FOLDER, ignore_errors=True)
    if THIS_PC.gpu_learner != LEARNER_WSL:
        return
    subprocess.call(
        ["wsl.exe", "-d", WSL_DISTRO, "--", "bash", "-lc",
         f"rm -rf ~/tmrl-runs/shared-learner/{run}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip


def stop_league(run: str) -> None:
    subprocess.call(
        [sys.executable, str(TRAINER), "stop", "--run-name", run],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip


def end_frozen(run: str, process: subprocess.Popen[bytes]) -> None:
    """End a trial whose learner no longer answers: the cars the usual way, the learner by
    ending its process, and the trial's own process if it still waits."""

    stop_league(run)
    if THIS_PC.gpu_learner == LEARNER_WSL:
        subprocess.call(
            ["wsl.exe", "-d", WSL_DISTRO, "--", "pkill", "-9", "-f",
             f"shared_learner.py --run .*/{run} "],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
    # A learner that runs where the trainer does is the trial's own child: its controller
    # ends it after the cars, and if the controller is ended below, the cars and the learner
    # stop by themselves once its heartbeat stops (on Windows the whole tree is ended).
    try:
        process.wait(timeout=180)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.call(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )  # fmt: skip
        else:
            process.kill()


def mine(folder: Path) -> bool:
    return (folder / MARKER).is_file()


def remove_trial(trial: str, track_id: str) -> list[str]:
    """Remove a trial's league, its cars, its saved replay and its copy of the track. Only
    folders that carry this tool's marker go; returns what could not be removed."""

    left: list[str] = []
    root = RUNS_ROOT / trial
    if root.exists():
        if not mine(root):
            left.append(f"runs/forever/{trial} (not made by this tool)")
        else:
            forget_replay(trial)
            for folder in [*sorted(RUNS_ROOT.glob(f"{trial}-m[0-9][0-9]")), root]:
                shutil.rmtree(folder, ignore_errors=True)
                if folder.exists():
                    left.append(f"runs/forever/{folder.name}")
    copy = TRACKS_ROOT / track_id
    if copy.exists():
        if not mine(copy):
            left.append(f"tracks/{track_id} (not made by this tool)")
        else:
            shutil.rmtree(copy, ignore_errors=True)
            if copy.exists():
                left.append(f"tracks/{track_id}")
    return left


# --------------------------------------------------------------------------------------
# Judging a trial
# --------------------------------------------------------------------------------------


def _timed(text: str, label: str) -> dict[str, Any] | None:
    """One driver's line of ``compare_drivers.py``, as numbers."""

    match = re.search(
        rf"{label} \([^)]*\): finished (\d+) of (\d+); mean ([\d.]+) s, middle ([\d.]+) s, "
        r"fastest ([\d.]+) s, slowest ([\d.]+) s",
        text,
    )
    if match is None:
        return None
    finished, starts, mean, middle, fastest, slowest = match.groups()
    return {
        "finished": int(finished), "starts": int(starts), "mean_s": float(mean),
        "middle_s": float(middle), "fastest_s": float(fastest), "slowest_s": float(slowest),
    }  # fmt: skip


def read_comparison(text: str) -> dict[str, Any]:
    """What ``compare_drivers.py`` printed, as numbers: ``first`` is its driver A."""

    first, second = _timed(text, "A"), _timed(text, "B")
    if first is None or second is None:
        return {"error": text[-400:]}
    report: dict[str, Any] = {"first": first, "second": second}
    match = re.search(
        r"same-start difference \(B minus A\) over (\d+) starts: ([+-][\d.]+) s, give or take "
        r"([\d.]+) s",
        text,
    )
    if match is not None:
        report |= {
            "starts_both_finished": int(match.group(1)), "difference_s": float(match.group(2)),
            "give_or_take_s": float(match.group(3)),
        }  # fmt: skip
    return report


def compare_champions(
    run: str, first: Path, second: Path, *, track: str, workers: int = COMPARE_WORKERS
) -> dict[str, Any]:
    """Two drivers on the same 100 held-out real starts, driven with ``run``'s recipe on
    ``track``. ``difference_s`` is the second's time less the first's over the starts both
    finished: above zero, the first is the faster one."""

    command = [
        sys.executable, str(COMPARE), "--run", run, "--a", str(first), "--b", str(second),
        "--nudged", "--workers", str(workers), "--track", track,
    ]  # fmt: skip
    done = subprocess.run(
        command, cwd=PROJECT_ROOT, capture_output=True, text=True,
        env=dict(os.environ, **{NO_GAME_KILL_BLOCKS_ENV: "1"}),
    )  # fmt: skip
    return read_comparison(done.stdout + done.stderr)


def verdict(paired: dict[str, Any], min_gain_s: float) -> tuple[bool, str]:
    """Whether a trial's driver (the first of the pair) is kept, and why. It has to be the
    faster one on the same starts by more than the comparison's own doubt, and may not
    finish clearly less often than the league's champion."""

    if "error" in paired:
        return False, "the comparison failed"
    trial, driver = paired["first"], paired["second"]
    if trial["finished"] < driver["finished"] - FINISH_SLACK:
        return False, (
            f"finishes less often ({trial['finished']} against {driver['finished']} of "
            f"{trial['starts']} starts)"
        )
    difference = paired.get("difference_s")
    if difference is None:
        return False, "too few starts finished by both"
    need = max(float(min_gain_s), float(paired.get("give_or_take_s", 0.0)))
    times = f"{trial['mean_s']:.3f} s against {driver['mean_s']:.3f} s"
    if difference <= need:
        return False, f"not faster ({times} on the same starts)"
    return True, f"faster by {difference:.3f} s on the same starts ({times})"


# --------------------------------------------------------------------------------------
# Keeping a trial's driver
# --------------------------------------------------------------------------------------


def adopt(league_root: Path, trial_root: Path, number: int) -> Path:
    """Give the league the trial's learner. The league's own is put aside first and its
    saved replay cleared (those rows are of the way the driver has just left). The cars
    take the learner's driver when the league next starts, and the league's own tests put
    it on the board. Returns where the league's learner as it was is kept.

    The league's save before its newest (learner-state.bak.pt) is put aside too, beside it
    (``learner-state.before-block-<n>.bak.pt``; dropped when one is there already). Left in
    place, it would be read whenever the trial's learner would not load
    (``shared_learner.read_learner_state``), and the league would carry on from its learner
    as it was before the block, with its replay cleared. It goes before the learner is
    replaced, so a stop half-way leaves the league its own learner (with no backup until its
    next save). The trial's learner is flushed to the disk before it takes the place of the
    league's: once the trial's folder is removed, there is no other copy of it until the
    league's next save keeps one as its backup."""

    state = league_root / LEARNER_STATE_FILE
    source = trial_root / LEARNER_STATE_FILE
    if not state.is_file() or not source.is_file():
        raise StepError("a saved learner is missing, so nothing was changed")
    aside = league_root / f"learner-state.before-block-{number}.pt"
    if not aside.exists():
        shutil.copyfile(state, aside)
    backup = league_root / LEARNER_STATE_BACKUP_FILE
    if backup.exists():
        backup_aside = league_root / f"learner-state.before-block-{number}.bak.pt"
        if backup_aside.exists():
            backup.unlink()
        else:
            replace_file(backup, backup_aside)
    fresh = state.with_name(state.name + ".new")
    with source.open("rb") as reading, fresh.open("wb") as writing:
        shutil.copyfileobj(reading, writing, 1024 * 1024)
        writing.flush()
        with contextlib.suppress(OSError):  # a folder that does not take it
            os.fsync(writing.fileno())
    replace_file(fresh, state)
    forget_replay(league_root.name)
    return aside


# --------------------------------------------------------------------------------------
# One step
# --------------------------------------------------------------------------------------


class Step:
    """One league's block step: where it writes, and whether it was asked to stop."""

    def __init__(self, run: str, folder: Path, stop_file: Path | None) -> None:
        self.run = run
        self.folder = folder
        self.stop_file = stop_file
        folder.mkdir(parents=True, exist_ok=True)

    def say(self, text: str) -> None:
        print(text, flush=True)
        with (self.folder / LOG_FILE).open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")

    def stopped(self) -> bool:
        return self.stop_file is not None and self.stop_file.exists()

    def status(self, **what: Any) -> None:
        write_json(
            self.folder / STATUS_FILE,
            {"kind": "auto_detour_status_v1", "run": self.run, "at_utc": now_utc(), **what},
        )


def run_trial(
    step: Step, command: list[str], trial: str, *, minutes: float, within: float, label: str
) -> tuple[bool, float]:
    """Run a trial league; whether it ended the ordinary way, and how many minutes it ran.
    It is ended early when it has no finished lap after ``within`` minutes, and when the
    step is asked to stop."""

    root = RUNS_ROOT / trial
    learner_status = root / "learner-status.json"
    began = time.time()
    asked = False
    next_line = began + 60.0
    with (step.folder / f"{trial}.out").open("ab") as out:
        process = subprocess.Popen(
            command, cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
            env=dict(os.environ, **{NO_GAME_KILL_BLOCKS_ENV: "1"}),
        )  # fmt: skip
        # The marker goes in as soon as the league's folder is there, so a trial that is
        # cut short can still be cleared away.
        while process.poll() is None:
            time.sleep(POLL_S)
            if root.is_dir() and not mine(root):
                (root / MARKER).write_text(f"block trial of league {step.run}\n", encoding="utf-8")
            used = (time.time() - began) / 60
            best = board_seconds(root)
            if time.time() >= next_line:
                next_line = time.time() + 60.0
                lap = "no finished lap yet" if best is None else f"fastest tested {best:.3f} s"
                step.say(f"{label}: {used:.0f} of {minutes:g} minutes, {lap}")
                step.status(state="trial", trial=trial, minutes=round(used, 1), board_s=best)
            if asked:
                continue
            if step.stopped() or (used > within and best is None):
                # Asked once; the trial saves and ends by itself.
                asked = True
                stop_league(trial)
            else:
                try:
                    quiet = time.time() - max(learner_status.stat().st_mtime, began)
                except OSError:
                    quiet = time.time() - began
                if quiet > FROZEN_MINUTES * 60:
                    step.say(f"{label}: its learner has written nothing for {quiet / 60:.0f} min")
                    end_frozen(trial, process)
                    return False, (time.time() - began) / 60
        code = process.wait()
    if root.is_dir() and not mine(root):
        (root / MARKER).write_text(f"block trial of league {step.run}\n", encoding="utf-8")
    return code == 0, (time.time() - began) / 60


def run(args: argparse.Namespace) -> int:
    run_name = str(args.run)
    try:
        root, spec, backend, track = league_facts(run_name)
    except StepError as exc:
        print(f"No block step: {exc}.", flush=True)
        return 1
    number = champion_number(root)
    folder = folder_for(run_name, number)
    if (folder / RESULT_FILE).is_file() and not args.again:
        print("This champion has had its block step already.", flush=True)
        return 0
    stop_file = Path(args.stop_file) if args.stop_file else None
    step = Step(run_name, folder, stop_file)
    result: dict[str, Any] = {
        "kind": "auto_detour_result_v1", "run": run_name, "champion": number, "track": track,
        "began_utc": now_utc(), "line_rule": LINE_RULE, "trials": [], "kept": False,
    }  # fmt: skip

    def finish(outcome: str, why: str) -> int:
        result.update({"outcome": outcome, "why": why, "ended_utc": now_utc()})
        write_json(folder / RESULT_FILE, result)
        step.status(state="done", outcome=outcome)
        return 0

    if not (root / BOARD_DRIVER).is_file() or not (root / LAP_PATH_FILE).is_file():
        step.say("No block is tried: the league has no champion's lap on file.")
        return finish("nothing to try", "no champion's lap on file")
    try:
        corners, tries = boxes_for(root, track)
    except detour.DetourError as exc:
        step.say(f"No block is tried: {exc}.")
        return finish("nothing to try", str(exc))
    result |= {"corners": corners, "boxes": len(tries)}
    if not tries:
        why = (
            "the lap has no corner that costs time"
            if corners == 0
            else f"the driver takes the reward line's own way at all {corners} corner(s)"
        )
        step.say(f"No block is tried: {why}.")
        return finish("nothing to try", why)
    step.say(
        f"The lap has {corners} corner(s); {len(tries)} of them can be closed without closing "
        "the reward line's way."
    )
    champion = root / BOARD_DRIVER
    began = time.monotonic()
    out_of_time = False
    for number_of, tried in enumerate(tries[: int(args.trials)], 1):
        trial = trial_name(run_name, number_of)
        track_id = trial_track(track, run_name, number_of)
        label = f"Block trial {number_of}"
        trial_minutes = float(args.trial_minutes)
        if args.max_minutes is not None:
            # The step's time is the league's: a trial is cut to what is left of it.
            room = float(args.max_minutes) - (time.monotonic() - began) / 60
            room -= STEP_RESERVE_MINUTES
            if room < float(args.finish_within_minutes):
                step.say(
                    f"{label} is not begun: the step's {args.max_minutes:.3g} minutes leave too "
                    "few for a trial."
                )
                out_of_time = True
                break
            trial_minutes = min(trial_minutes, room)
        left = remove_trial(trial, track_id)  # what an earlier, interrupted step left
        if left:
            step.say(f"{label} cannot begin: {', '.join(left)} is in the way.")
            return 1
        note: dict[str, Any] = {
            "number": number_of, "run": trial, "track": track_id,
            "corner": {
                "lost_s": round(tried.corner.lost_s, 3),
                "slows_from_s": round(tried.corner.start * detour.PATH_STEP_S, 2),
                "slowest_at_s": round(tried.corner.slowest * detour.PATH_STEP_S, 2),
            },
            "block": tried.block.to_json(),
        }  # fmt: skip
        try:
            detour.detour_track(
                TRACKS_ROOT,
                track,
                track_id,
                tried.block,
                note=f"block trial {number_of} of league {run_name}",
            )
            (TRACKS_ROOT / track_id / MARKER).write_text(
                f"block trial of league {run_name}\n", encoding="utf-8"
            )
        except (detour.DetourError, OSError) as exc:
            step.say(f"{label} cannot begin: {exc}.")
            return 1
        step.say(
            f"{label}: a block across the driver's own approach to a corner "
            f"({describe_box(tried)}), for up to {trial_minutes:.3g} minutes."
        )
        command = trial_command(run_name, spec, backend, trial, track_id, trial_minutes)
        ok, minutes = run_trial(
            step, command, trial, minutes=trial_minutes,
            within=args.finish_within_minutes, label=label,
        )  # fmt: skip
        trial_root = RUNS_ROOT / trial
        note |= {"minutes": round(minutes, 1), "board_s": board_seconds(trial_root)}
        if step.stopped():
            step.say("Stopped; the trial is cleared away and the league is as it was.")
            remove_trial(trial, track_id)
            step.status(state="stopped")
            return 0  # no result: the step is due again when the league next stalls
        if not ok:
            kept, why = False, "its league ended with an error"
        elif note["board_s"] is None:
            kept, why = False, f"no finished lap in {args.finish_within_minutes:g} minutes"
        else:
            step.say(f"{label}: timing its driver against the champion on the same 100 starts.")
            step.status(state="timing", trial=trial)
            paired = compare_champions(trial, trial_root / BOARD_DRIVER, champion, track=track)
            note["paired"] = paired
            kept, why = verdict(paired, args.min_gain)
        note |= {"kept": kept, "why": why}
        result["trials"].append(note)
        if not kept:
            step.say(f"{label}: {why}. The block is dropped.")
            for name in (LAP_PATH_FILE, BOARD_FILE):
                if (trial_root / name).is_file():
                    shutil.copyfile(trial_root / name, folder / f"trial-{number_of}-{name}")
            left = remove_trial(trial, track_id)
            if left:
                step.say(f"Could not remove: {', '.join(left)}.")
            continue
        try:
            shutil.copyfile(trial_root / BOARD_DRIVER, folder / KEPT_DRIVER)
            shutil.copyfile(
                trial_root / LAP_PATH_FILE, folder / f"trial-{number_of}-{LAP_PATH_FILE}"
            )
            aside = adopt(root, trial_root, number)
        except (StepError, OSError) as exc:
            step.say(f"{label}: {why}, but its driver could not be handed over: {exc}.")
            remove_trial(trial, track_id)
            return 1
        result |= {"kept": True, "kept_trial": number_of, "learner_as_it_was": aside.name}
        step.say(
            f"{label}: {why}. The league trains on from this driver, on its own track without "
            f"the block. Its learner as it was is kept as {aside.name}."
        )
        left = remove_trial(trial, track_id)
        if left:
            step.say(f"Could not remove: {', '.join(left)}.")
        return finish("kept", why)
    if out_of_time and not result["trials"]:
        # Nothing was tried, so nothing is written down: the step is due again the next
        # time this champion stalls with time to spare.
        step.say("No block was tried for lack of time; the league is as it was.")
        step.status(state=OUT_OF_TIME)
        return 0
    if out_of_time:
        result["out_of_time"] = True
    step.say("No block made the driver faster; the league is as it was.")
    return finish("not kept", "no trial's driver was faster on the track as it was")


def check(args: argparse.Namespace) -> int:
    """Say what ``run`` would try, from the league's files alone."""

    try:
        root, _spec, _backend, track = league_facts(str(args.run))
        corners, tries = boxes_for(root, track)
    except (StepError, detour.DetourError, OSError) as exc:
        print(f"Nothing to try: {exc}.")
        return 0
    print(f"League '{args.run}' on track '{track}': champion {champion_number(root)}.")
    print(f"The lap has {corners} corner(s); boxes to try: {len(tries)}.")
    for number, tried in enumerate(tries, 1):
        print(f"  {number}. {describe_box(tried)}")
    if already_tried(str(args.run), root):
        print("This champion has had its block step already.")
    return 0


def status(args: argparse.Namespace) -> int:
    folders = sorted(
        (AUTO_ROOT / str(args.run)).glob("champion-*"), key=lambda path: path.stat().st_mtime
    )
    if not folders:
        print("No block step yet.")
        return 0
    latest = folders[-1]
    print(json.dumps(read_json(latest / RESULT_FILE) or read_json(latest / STATUS_FILE), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run", help="try blocks on a stalled league's slowest corners")
    runner.add_argument("--run", required=True, help="the league (folder under runs/forever)")
    runner.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="boxes to try at most")
    runner.add_argument("--trial-minutes", type=float, default=DEFAULT_TRIAL_MINUTES)
    runner.add_argument(
        "--finish-within-minutes", type=float, default=DEFAULT_FINISH_WITHIN_MINUTES,
        help="a trial with no finished lap after this long is a dead end",
    )  # fmt: skip
    runner.add_argument(
        "--min-gain", type=float, default=DEFAULT_MIN_GAIN_S,
        help="seconds a trial's driver has to be faster by on the same starts",
    )  # fmt: skip
    runner.add_argument(
        "--max-minutes", type=float, default=None,
        help="the whole step's time, trials and timing included: a trial is cut to fit, and "
        "none begins without room for one (no limit unless given)",
    )  # fmt: skip
    runner.add_argument("--stop-file", default=None, help="end the step when this file appears")
    runner.add_argument("--again", action="store_true", help="try a champion that was tried")
    runner.set_defaults(function=run)
    checker = sub.add_parser("check", help="what a run would try (reads files only)")
    checker.add_argument("--run", required=True)
    checker.set_defaults(function=check)
    shower = sub.add_parser("status", help="the latest step's result")
    shower.add_argument("--run", required=True)
    shower.set_defaults(function=status)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
