"""Teach a QR-SAC driver to drive like an IQN champion, then start a QR-SAC league from it.

The IQN league's champion on Vacanza beat the QR-SAC league's over 116 starts (16.002 s
against 16.221 s), but it steers in three steps and misses the finish on 5 to 8 % of
starts. This tool copies its choices into a QR-SAC driver network (smooth steering and a
choice of four pedal modes), so that a QR-SAC league, and after it the fine-tuning tools
(polish_driver.py, auto_polish.py), can go on from IQN's faster line.

THE OWNER'S RULING (2026-11-27): copying the AI's OWN driving is fine, because it is all
AI. That is an exception to ADR-001 of the live tree's docs/DECISIONS.md, which otherwise
bans imitation targets; a merge of this tool into the live tree needs ADR-001 amended. The
limits, as built in:

  - The teacher is an IQN driver of this project (``distill_compare.is_iqn``). Replays,
    ghosts, input lists, record lines and anything else that is not a saved driver are
    refused. No human driving is used anywhere.
  - Nothing is forced, nudged or overridden in any recorded race: no delayed starts, no
    start tries, no random start pedals, no mixing of two networks' commands. Each
    decision's command is exactly what the driving network returned (the recorder stores it
    as it went to the simulator). The teacher's exploring laps use IQN's own exploration
    (its end-of-training epsilon and Boltzmann noise); the student learns only the
    teacher's greedy labels, never those random moves.
  - Round 0 is the teacher's own laps (one greedy lap plus --teacher-laps exploring
    ones). Every later round is the student's own driving, each lap driven by the student
    from the standard start to its end: one deterministic lap plus --student-laps with its
    own sampling, as in a training race. Each state is labelled
    afterwards with the teacher's greedy choice (DAgger-style labelling: the car drives its
    own network, and nothing overrides its inputs).
  - The one exception to "one network drives a lap from its start" is the saved-point
    segments, OFF by default (``--point-share``): there the teacher drives the race to a
    saved point of its own greedy lap (not recorded), and the student drives on from
    there for at most ``--point-decisions`` decisions. Driving on from a saved point of the
    AI's own lap was allowed by the owner on 2026-11-23. Such segments are never timed.
  - Timed laps only from the real start: the lap checks race the student against the
    teacher on real laps (``distill_compare.py --nudged``, starts 164 to 195 of the set
    kept for choosing between saved drivers), and they are never training data. A second
    race on the league's own test starts 0 to 15 (delayed, as the league tests) only asks
    whether each lap finishes: a student that misses one cannot become the league's
    champion while it is frozen (the gate).

Borrowed: policy distillation (Rusu et al. 2016) and DAgger (Ross et al. 2011). New here:
the mapping of IQN's actions onto QR-SAC's (``src/tmrl_speedrun/distill.py``), the steering
spread set from the recipe's entropy target, and the league start with trained critics.

usage (from the code copy's folder, with TICK running):
  distill_driver.py dagger  --name vac1 --run <league> --teacher <IQN league-best.pt>
                            --critics-from <QR-SAC league's learner-state.pt> [--rounds 4]
  distill_driver.py collect --name vac1 [--run ... --teacher ... --critics-from ...]
  distill_driver.py train   --name vac1 [--student K] [--spread formula|match|<log-dev>]
  distill_driver.py check   --name vac1 [--student K] [--no-laps] [--delayed]
  distill_driver.py seed-league --name vac1 --league q-distill1-vac-1128
                            [--recipe <recipe>] [--critic-warmup 25000] [--ignore-gate]

``dagger`` does the rest in order: collect round 0 (the teacher), then for each round k:
fit student-k on rounds 0..k-1, collect round k with student-k, check student-k (on its own
states; lap checks from round ``--laps-from`` on). It stops early when the agreement on the
student's own states stops rising (``--min-gain``). Steps whose files exist are skipped, so
a rerun resumes and a larger ``--rounds`` goes on. A file ``stop`` in the folder stops it
between steps.

Everything goes to ``runs/distill/NAME/``: plan.json, teacher.pt (a copy, its SHA-256 in
the plan and checked at every step), round-RR.npz and .json, student-K.pt, check-K.json,
student-best.pt with best.json, and distill.jsonl (one line per step). All learning is on
the processor; the simulators drive one per worker.

In the download (this copy), the IQN-aware driving, planning and lap timing come from
``tools/distill_compare.py``: the code copy runs/dev-distill's compare tool, kept apart from
the download's own ``tools/compare_drivers.py``. ``seed-league`` writes
``runs/forever/LEAGUE/learner-state.pt`` (with ``distill-start.json`` beside it); a league
then started under that name with ``--fresh`` and a shared learner (never ``--source`` or
``--source-run``) continues from it: its learner reads that file as its own last save
(driver, critics and temperature; no replay, fresh optimisers, the critic warm-up it is
started with). The league's folder may be there already, holding only what the control
panel puts into a new run's folder first (``stop``, ``console.log``, ``handover.json``); a
folder that holds a league or a run is refused (``league_name_problem``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

# The dev copy's compare tool, as its own module: the download's compare_drivers.py is
# another tool, which the panel and the other tools use.
import distill_compare as compare  # noqa: E402
from polish_driver import PICK_NUMBERS  # noqa: E402

DISTILL_ROOT = PROJECT_ROOT / "runs" / "distill"
FOREVER_ROOT = PROJECT_ROOT / "runs" / "forever"
PLAN_FILE = "plan.json"
TEACHER_FILE = "teacher.pt"
LOG_FILE = "distill.jsonl"
STOP_FILE = "stop"
BEST_FILE = "student-best.pt"
BEST_RECORD = "best.json"
START_RECORD = "distill-start.json"  # written next to a seeded league's learner-state.pt
MIN_FREE_BYTES = 2 * 1024**3  # C: was nearly full on 2026-11-17
# The kinds of recorded race.
TEACHER_GREEDY = "teacher-greedy"
TEACHER_EXPLORE = "teacher-explore"
STUDENT_TEST = "student-test"
STUDENT_TRAIN = "student-train"
STUDENT_POINT = "student-point"
# Saved points of the teacher's greedy lap for the (optional) segments: one every 40
# decisions from decision 20 (about 8 on Vacanza); a segment drives on for at most 8 s.
POINT_FIRST = 20
POINT_EVERY = 40
POINT_DECISIONS = 160
# The lap checks: real laps on the first starts of the set kept for choosing between saved
# drivers (polish_driver.PICK_NUMBERS, 164 to 263), so starts 16 to 115 stay untouched for
# the final race.
CHECK_FIRST = PICK_NUMBERS[0]
CHECK_STARTS = 32
# The go/no-go rule for a student (on the same check starts): no more than one unfinished
# start more than the teacher, and no more than 0.05 s slower on the starts both finished.
# The best RL fine-tune from a trained driver so far gained 0.059 s; a student further
# behind than that is unlikely to be won back.
GATE_EXTRA_UNFINISHED = 1
GATE_SLOWER_S = 0.05
# The league's own tests (--laps-per-side 8 in the printed command): a first block on
# delayed starts 0 to 7 and its confirmation on 8 to 15, and a driver is promoted only when
# it finished every one (ForeverTrainer.decide). The seeded student stays frozen through
# the critic warm-up, so each test of it gives the same laps: one missed start there keeps
# it off the board for the whole warm-up. The gate therefore also asks for all of them.
LEAGUE_LAPS_PER_SIDE = 8
LEAGUE_TEST_STARTS = 2 * LEAGUE_LAPS_PER_SIDE
# Critic-only updates at the league's start: enough (about 8 minutes at 53 a second) for
# the frozen student to be tested and confirmed as the league's champion first (which the
# gate's league-start rule makes possible).
DEFAULT_CRITIC_WARMUP = 25_000
SPREAD_SAMPLE = 5000  # states of the newest round the spread is measured on
# Round 0's settings when not given (a resumed run must give the same ones or none).
DEFAULT_SEED = 1
TEACHER_EPSILON = 0.03
TEACHER_BOLTZMANN = 0.03
TEACHER_TAU = 0.05


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(text: str) -> None:
    print(text, flush=True)


def valid_name(name: str, what: str) -> str:
    if not name or any(ch in name for ch in '\\/:*?"<>| ') or name in {".", ".."}:
        raise SystemExit(f"invalid {what} name {name!r}")
    return name


def distill_folder(name: str) -> Path:
    return DISTILL_ROOT / valid_name(name, "distillation")


def round_file(folder: Path, number: int) -> Path:
    return folder / f"round-{number:02d}.npz"


def round_record(folder: Path, number: int) -> Path:
    return folder / f"round-{number:02d}.json"


def student_file(folder: Path, number: int) -> Path:
    return folder / f"student-{number}.pt"


def check_file(folder: Path, number: int) -> Path:
    return folder / f"check-{number}.json"


def rounds_present(folder: Path) -> int:
    count = 0
    while round_file(folder, count).is_file():
        count += 1
    return count


def students_present(folder: Path) -> int:
    count = 0
    while student_file(folder, count + 1).is_file():
        count += 1
    return count


def log_line(folder: Path, record: dict[str, Any]) -> None:
    with (folder / LOG_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": now_utc(), **record}) + "\n")


def need_disk(folder: Path) -> None:
    probe = folder if folder.exists() else folder.parent
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < MIN_FREE_BYTES:
        raise SystemExit(
            f"only {free / 1024**3:.1f} GB free on the drive of {probe}; this needs at least "
            f"{MIN_FREE_BYTES / 1024**3:.0f} GB"
        )


def read_driver_file(path: Path, what: str) -> Any:
    """A saved driver, read so that it cannot run code. Anything that is not one (a
    replay, a ghost, an input list, a record line) is refused."""

    from tmrl_speedrun.safe_load import load_state

    if not path.is_file():
        raise SystemExit(f"{what} file not found: {path}")
    try:
        saved = load_state(path)
    except Exception as exc:
        raise SystemExit(
            f"{path} is not a saved driver this tool can read ({type(exc).__name__}); replays, "
            f"ghosts, input lists and record lines cannot be the {what}"
        ) from exc
    if compare._driver_place(saved) is None:
        raise SystemExit(f"{path} holds no driver's weights; it cannot be the {what}")
    return saved


def run_config(plan: dict[str, Any], recipe: str | None = None) -> Any:
    """The recipe (the run's, or ``recipe``) with the run's track put in."""

    from train_forever import load_run_config

    from tmrl_speedrun.tracks import read_track

    track = None if plan["track"] is None else read_track(PROJECT_ROOT / "tracks", plan["track"])
    return load_run_config(PROJECT_ROOT / (recipe or plan["config"]), track)


def require_hybrid(config: Any) -> None:
    algorithm = config.algorithm
    if algorithm.name not in ("qrsac", "hybrid_sac") or algorithm.pedal_modes != 4:
        raise SystemExit(
            "the student is the recipe's QR-SAC driver with smooth steering and four pedal "
            f"modes; this recipe's driver is {algorithm.name} with {algorithm.pedal_modes} modes"
        )


def new_actor(config: Any, observation_dim: int, network: str | None) -> Any:
    from tmrl_speedrun.forever_training import _new_learner

    actor = _new_learner(config, observation_dim, network).actor
    actor.eval()
    return actor


def teacher_actions(plan: dict[str, Any]) -> Any:
    from tmrl_speedrun.algorithms.iqn import ActionSet, IQNSettings

    settings = IQNSettings.from_json(plan["teacher"]["build"]["settings"])
    return ActionSet(settings.steering_levels, settings.both_pedals)


# --------------------------------------------------------------------------------------
# The plan (round 0)
# --------------------------------------------------------------------------------------


def make_plan(folder: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Check the teacher, the run and the critics' source once, copy the teacher, and write
    plan.json."""

    from tmrl_speedrun import distill
    from tmrl_speedrun.safe_load import load_state
    from tmrl_speedrun.shared_learner import observation_dim_for

    missing = [
        flag
        for flag, value in (
            ("--run", args.run), ("--teacher", args.teacher), ("--critics-from", args.critics_from)
        )
        if not value
    ]  # fmt: skip
    if missing:
        raise SystemExit(f"the first round needs {', '.join(missing)}")
    root, config_name, backend, track = compare.run_setup(args.run)
    compare.same_files_here(root, config_name, track)
    teacher = Path(args.teacher).resolve()
    saved = read_driver_file(teacher, "teacher")
    if not compare.is_iqn(saved):
        raise SystemExit(
            f"{teacher} is not an IQN driver: the teacher must be an IQN driver of this project"
        )
    try:
        plans, notes = compare.plan_drivers({"teacher": teacher}, {}, config_name, backend, track)
    except compare.DriverError as exc:
        raise SystemExit(str(exc)) from exc
    planned = plans["teacher"]
    probe = {"config": config_name, "track": track}
    config = run_config(probe)
    require_hybrid(config)
    sight = backend.get("sight")
    seen = observation_dim_for(config, sight if isinstance(sight, str) else None)
    if int(planned["seen"]) != seen:
        raise SystemExit(
            f"the run gives {seen} inputs but the teacher was set up for {planned['seen']}"
        )
    critics_path = Path(args.critics_from).resolve()
    try:
        critics = distill.read_critics_source(load_state(critics_path), critics_path)
    except distill.DistillError as exc:
        raise SystemExit(str(exc)) from exc
    if critics["observation_dim"] not in (None, seen):
        raise SystemExit(
            f"{critics_path} learned on {critics['observation_dim']} inputs; this run gives {seen}"
        )
    folder.mkdir(parents=True, exist_ok=True)
    need_disk(folder)
    copy = folder / TEACHER_FILE
    shutil.copyfile(teacher, copy)
    digest = distill.sha256_file(teacher)
    if distill.sha256_file(copy) != digest:
        raise SystemExit("the teacher's copy differs from the teacher; nothing was planned")
    plan = {
        "schema_version": 1,
        "made_at_utc": now_utc(),
        "run": str(root),
        "run_given": args.run,
        "config": config_name,
        "backend": backend,
        "track": track,
        "observation_dim": seen,
        "teacher": {
            "source": str(teacher),
            "sha256": digest,
            "copy": TEACHER_FILE,
            # How the workers build it: from the copy, as distill_compare plans an IQN driver.
            "build": {**planned, "path": str(copy)},
            "notes": notes,
        },
        "critics": {
            "path": str(critics_path),
            "sha256": distill.sha256_file(critics_path),
            "log_alpha": critics["log_alpha"],
            "updates": critics["updates"],
            "rows": critics["rows"],
        },
        "seed": int(given_or(args.seed, DEFAULT_SEED)),
        "teacher_exploration": {
            "epsilon": float(given_or(args.teacher_epsilon, TEACHER_EPSILON)),
            "epsilon_boltzmann": float(given_or(args.teacher_boltzmann, TEACHER_BOLTZMANN)),
            "tau_boltzmann": float(given_or(args.teacher_tau, TEACHER_TAU)),
        },
        "label_smoothing": distill.LABEL_SMOOTHING,
        "steer_clamp": distill.STEER_CLAMP,
        "hold_weight": distill.HOLD_WEIGHT,
    }
    distill.write_json(folder / PLAN_FILE, plan)
    log_line(folder, {"step": "plan", "teacher": str(teacher), "sha256": digest,
                      "run": str(root), "critics": str(critics_path)})  # fmt: skip
    for line in notes:
        say(line)
    say(f"planned {folder.name}: teacher {teacher} (SHA-256 {digest[:12]}...), run {root}")
    return plan


def given_or(value: Any, default: Any) -> Any:
    return default if value is None else value


def open_plan(folder: Path, args: argparse.Namespace | None = None) -> dict[str, Any]:
    """The plan, after checking that the teacher's copy is still the teacher, and that
    round 0's settings given again (--teacher, --run, --critics-from, --seed and the
    teacher's exploration) are the plan's: a resumed run never changes them silently."""

    from tmrl_speedrun import distill

    try:
        plan: dict[str, Any] = json.loads((folder / PLAN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"no plan in {folder} ({exc}); collect round 0 first") from exc
    copy = folder / plan["teacher"]["copy"]
    if not copy.is_file() or distill.sha256_file(copy) != plan["teacher"]["sha256"]:
        raise SystemExit(
            f"{copy} is not the teacher this distillation began with (its SHA-256 differs); "
            "start a new --name for another teacher"
        )
    given = getattr(args, "teacher", None)
    if given and (
        not Path(given).is_file() or distill.sha256_file(Path(given)) != plan["teacher"]["sha256"]
    ):
        raise SystemExit(
            f"{folder.name} copies {plan['teacher']['source']}; {given} is another file. "
            "Start a new --name for another teacher"
        )
    differ = []
    run = getattr(args, "run", None)
    if run and str(compare.run_setup(run)[0]) != plan["run"]:
        differ.append(f"--run {run} (planned: {plan['run']})")
    critics = getattr(args, "critics_from", None)
    if critics and (
        not Path(critics).is_file()
        or distill.sha256_file(Path(critics)) != plan["critics"]["sha256"]
    ):
        differ.append(f"--critics-from {critics} (planned: {plan['critics']['path']}, as it was)")
    explore = plan["teacher_exploration"]
    for flag, name, planned in (
        ("--seed", "seed", plan["seed"]),
        ("--teacher-epsilon", "teacher_epsilon", explore["epsilon"]),
        ("--teacher-boltzmann", "teacher_boltzmann", explore["epsilon_boltzmann"]),
        ("--teacher-tau", "teacher_tau", explore["tau_boltzmann"]),
    ):
        value = getattr(args, name, None)
        if value is not None and float(value) != float(planned):
            differ.append(f"{flag} {value} (planned: {planned})")
    if differ:
        raise SystemExit(
            f"{folder.name} was planned with other round-0 settings: {'; '.join(differ)}. "
            "Leave them out to go on as planned, or start a new --name"
        )
    return plan


# --------------------------------------------------------------------------------------
# Driving and recording
# --------------------------------------------------------------------------------------


@dataclass
class Recorded:
    """One recorded race: what the car saw, what its network asked for, what was done."""

    obs: list[Any] = field(default_factory=list)
    requested: list[Any] = field(default_factory=list)
    executed: list[Any] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    reason: str = ""
    progress: float = 0.0
    finished: bool = False
    race_ms: int | None = None


def drive_recorded(
    environment: Any,
    choose: Any,
    first: Any,
    *,
    first_step: int = 0,
    limit: int | None = None,
    timed: bool = True,
) -> Recorded:
    """Drive from ``first`` (a reset's or a restored point's result) with ``choose``
    (observation -> command) until the race ends, or for ``limit`` decisions. Each command
    goes to the simulator exactly as the network returned it: nothing is delayed, nudged or
    mixed. The race time is kept only for a finished race from the standard start
    (``timed``), and only for information."""

    from tmrl_speedrun.types import Action

    record = Recorded()
    observation = first.observation
    step = first_step
    while True:
        values = np.asarray(observation, dtype=np.float32)
        command = np.asarray(choose(values), dtype=np.float32).reshape(3)
        record.obs.append(values.copy())
        record.requested.append(command.copy())
        record.steps.append(step)
        result = environment.step(Action(float(command[0]), float(command[1]), float(command[2])))
        record.executed.append(np.asarray(result.executed_action.as_tuple(), dtype=np.float32))
        step += 1
        observation = result.observation
        if result.terminated or result.truncated:
            record.reason = str(result.reason)
            record.finished = result.reason == "finish"
            record.progress = (
                1.0 if record.finished else float(result.info.get("progress_fraction") or 0.0)
            )
            if record.finished and timed:
                record.race_ms = int(result.frame.race_time_ms)
            return record
        if limit is not None and step - first_step >= limit:
            record.reason = "segment end"
            record.progress = float(result.info.get("progress_fraction") or 0.0)
            return record


def teacher_choice(driver: Any, *, deterministic: bool) -> Any:
    """The IQN teacher's own decision: greedy, or with IQN's own exploration."""

    learner, take = driver.learner, driver.take
    return lambda observation: learner.act(observation[:take], deterministic=deterministic)


def student_choice(actor: Any, *, deterministic: bool, generator: Any = None) -> Any:
    """The student's own decision, as a car takes it: its deterministic choice, or a
    sample of its own distribution (a training race)."""

    import torch

    def choose(observation: Any) -> Any:
        with torch.inference_mode():
            tensor = torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
            action, _ = actor.sample(tensor, deterministic=deterministic, generator=generator)
        return action[0].numpy()

    return choose


def lap_seed(seed: int, round_number: int, lap: int) -> int:
    state = np.random.SeedSequence([int(seed), int(round_number), int(lap)]).generate_state(1)
    return int(state[0])


def reseed_teacher(learner: Any, seed: int) -> None:
    """The teacher's exploring streams, started anew for one lap (so a lap can be driven
    again exactly)."""

    learner.rng = np.random.default_rng(seed)
    learner.act_generator.manual_seed(seed)


def teacher_points(
    environment: Any, driver: Any, *, first: int = POINT_FIRST, every: int = POINT_EVERY
) -> list[tuple[int, Any]]:
    """Drive the teacher's greedy lap (not recorded) and save a point every ``every``
    decisions from decision ``first``: (decision, saved point)."""

    from tmrl_speedrun.types import Action

    choose = teacher_choice(driver, deterministic=True)
    last = environment.reset()
    decision, points = 0, []
    while True:
        if decision >= first and (decision - first) % every == 0:
            points.append((decision, environment.save_point(last)))
        command = choose(np.asarray(last.observation, dtype=np.float32))
        result = environment.step(Action(*(float(value) for value in command)))
        decision += 1
        if result.terminated or result.truncated:
            return points
        last = result


def drive_spec(
    environment: Any,
    teacher: Any,
    student: Any,
    spec: dict[str, Any],
    points: list[tuple[int, Any]],
    job: dict[str, Any],
) -> tuple[Recorded, int | None]:
    """One planned race: (its record, the decision of the saved point it began at)."""

    import torch

    kind, seed = spec["kind"], int(spec["seed"])
    if kind == TEACHER_GREEDY:
        choose = teacher_choice(teacher, deterministic=True)
    elif kind == TEACHER_EXPLORE:
        teacher.learner.set_exploration(job["exploration"])
        reseed_teacher(teacher.learner, seed)
        choose = teacher_choice(teacher, deterministic=False)
    elif kind == STUDENT_TEST:
        choose = student_choice(student, deterministic=True)
    elif kind in (STUDENT_TRAIN, STUDENT_POINT):
        generator = torch.Generator().manual_seed(seed)
        choose = student_choice(student, deterministic=False, generator=generator)
    else:
        raise ValueError(f"unknown kind of race {kind!r}")
    if kind == STUDENT_POINT:
        if not points:
            return Recorded(reason="no saved point"), None
        decision, point = points[int(np.random.default_rng(seed).integers(len(points)))]
        first = environment.restore_point(point)
        record = drive_recorded(
            environment, choose, first, first_step=decision,
            limit=int(job["point_decisions"]), timed=False,
        )  # fmt: skip
        return record, decision
    return drive_recorded(environment, choose, environment.reset()), None


def drive_part(environment: Any, teacher: Any, student: Any, job: dict[str, Any]) -> dict[str, Any]:
    """This worker's races, each labelled with the teacher's greedy choice."""

    from tmrl_speedrun import distill

    take = int(teacher.take)
    points: list[tuple[int, Any]] = []
    if any(spec["kind"] == STUDENT_POINT for spec in job["laps"]):
        points = teacher_points(
            environment, teacher, first=int(job["point_first"]), every=int(job["point_every"])
        )
    columns: dict[str, list[Any]] = {name: [] for name in distill.ROUND_FIELDS}
    table: list[dict[str, Any]] = []
    try:
        for spec in job["laps"]:
            record, began = drive_spec(environment, teacher, student, spec, points, job)
            count = len(record.obs)
            if count:
                obs = np.stack(record.obs).astype(np.float32)
                q, labels = distill.label_states(teacher.learner.actor, obs[:, :take])
            else:  # a segment with no saved point to begin at
                obs = np.zeros((0, int(teacher.seen)), np.float32)
                q = np.zeros((0, teacher.learner.actions.count), np.float32)
                labels = np.zeros(0, np.int64)
            columns["obs"].append(obs)
            columns["q"].append(q)
            columns["label"].append(np.asarray(labels, dtype=np.int16))
            columns["requested"].append(np.asarray(record.requested, np.float32).reshape(-1, 3))
            columns["executed"].append(np.asarray(record.executed, np.float32).reshape(-1, 3))
            columns["lap"].append(np.full(count, int(spec["lap"]), dtype=np.int32))
            columns["step"].append(np.asarray(record.steps, dtype=np.int16))
            table.append({
                "lap": int(spec["lap"]), "kind": spec["kind"], "seed": int(spec["seed"]),
                "point": began, "reason": record.reason, "progress": round(record.progress, 5),
                "finished": record.finished, "race_ms": record.race_ms, "decisions": count,
            })  # fmt: skip
    finally:
        discard = getattr(environment, "discard_point", None)
        for _decision, point in points:
            if discard is not None:
                with contextlib.suppress(Exception):
                    discard(point)
    return {
        "arrays": {
            name: np.concatenate(parts) if parts else np.zeros(0) for name, parts in columns.items()
        },
        "laps": table,
    }


def load_student_actor(path: Path, config: Any, backend: Any) -> Any:
    from tmrl_speedrun import distill
    from tmrl_speedrun.shared_learner import observation_dim_for

    actor = new_actor(config, observation_dim_for(config, backend.sight), backend.network)
    distill.fit_actor(actor, compare.actor_state(path), f"student {path.name}")
    return actor


def collect_part(job: dict[str, Any]) -> dict[str, Any]:
    """In one process: a simulator, the teacher (and the student), and this job's races."""

    import torch

    torch.set_num_threads(1)
    from train_forever import load_run_config

    from tmrl_speedrun.tickgym_environment import TickGymEnvironment, TickGymSettings
    from tmrl_speedrun.tracks import read_track

    track = None if job["track"] is None else read_track(PROJECT_ROOT / "tracks", job["track"])
    config = load_run_config(PROJECT_ROOT / job["config"], track)
    backend = TickGymSettings.from_json(job["backend"])
    teacher = compare.build_driver(job["teacher"], config, backend)
    student = None
    if job["student"] is not None:
        student = load_student_actor(Path(job["student"]), config, backend)
    environment = TickGymEnvironment(
        config,
        backend,
        best_lap_dir=None,
        fall_below_m=None if track is None else track.fall_below_m,
        kill_blocks=() if track is None else track.kill_blocks,
        log=lambda _text: None,
    )
    try:
        environment.start()
        return drive_part(environment, teacher, student, job)
    finally:
        environment.close()


# --------------------------------------------------------------------------------------
# collect
# --------------------------------------------------------------------------------------


def lap_specs(
    plan: dict[str, Any],
    round_number: int,
    *,
    teacher_laps: int,
    student_laps: int,
    point_share: float,
) -> list[dict[str, Any]]:
    """The races of one round, numbered. Lap 0 is the deterministic one (the teacher's
    greedy lap, or the student's test lap); every later lap has its own seed."""

    seed = int(plan["seed"])
    if round_number == 0:
        kinds = [TEACHER_GREEDY] + [TEACHER_EXPLORE] * teacher_laps
    else:
        segments = round(student_laps * point_share)
        kinds = [STUDENT_TEST] + [STUDENT_TRAIN] * (student_laps - segments)
        kinds += [STUDENT_POINT] * segments
    return [
        {"lap": lap, "kind": kind, "seed": lap_seed(seed, round_number, lap)}
        for lap, kind in enumerate(kinds)
    ]


def gather(parts: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The workers' parts as one round, in lap order (a lap's states keep their order)."""

    from tmrl_speedrun import distill

    arrays = {
        name: np.concatenate([part["arrays"][name] for part in parts if len(part["arrays"]["obs"])])
        if any(len(part["arrays"]["obs"]) for part in parts)
        else np.zeros(0)
        for name in distill.ROUND_FIELDS
    }
    if len(arrays["obs"]):
        order = np.argsort(arrays["lap"], kind="stable")
        arrays = {name: value[order] for name, value in arrays.items()}
    table = sorted((row for part in parts for row in part["laps"]), key=lambda row: row["lap"])
    return arrays, table


def round_summary(
    arrays: dict[str, Any], table: list[dict[str, Any]], steering_mapping: str
) -> dict[str, Any]:
    """Per kind of race: how many finished, where the others ended, the race times, and how
    the steering went to the game (straight, in between, level 126, full lock: the
    EXECUTED steering, after the recipe's steering rate limit, as a league's
    best-lap-inputs.txt records it); and the steering the network asked for, apart."""

    from tmrl_speedrun import distill

    kind_of = {row["lap"]: row["kind"] for row in table}
    state_kinds = np.asarray([kind_of[int(lap)] for lap in arrays["lap"]]) if table else []
    summary: dict[str, Any] = {}
    for kind in sorted({row["kind"] for row in table}):
        rows = [row for row in table if row["kind"] == kind]
        ended = [row for row in rows if not row["finished"]]
        times = [row["race_ms"] for row in rows if row["race_ms"] is not None]
        progress = sorted(row["progress"] for row in ended)
        mask = np.asarray(state_kinds) == kind
        # Where the races that did not finish ended (share of the lap driven).
        ends = None
        if progress:
            ends = {
                "lowest": progress[0],
                "middle": statistics.median(progress),
                "highest": progress[-1],
            }
        summary[kind] = {
            "races": len(rows),
            "finished": sum(1 for row in rows if row["finished"]),
            "states": int(mask.sum()),
            "ended_by": dict(Counter(row["reason"] for row in ended)),
            "ended_at_progress": ends,
            "race_s": (
                {"mean": statistics.fmean(times) / 1000, "fastest": min(times) / 1000}
                if times
                else None
            ),
            "steering": distill.steering_levels(arrays["executed"][mask, 0], steering_mapping),
            "steering_requested": distill.steering_levels(
                arrays["requested"][mask, 0], steering_mapping
            ),
        }
    return summary


def collect_round(
    folder: Path, plan: dict[str, Any], round_number: int, args: argparse.Namespace
) -> dict[str, Any]:
    """Drive and label one round in the simulators, and write it."""

    from tmrl_speedrun import distill

    target = round_file(folder, round_number)
    if target.is_file():
        raise SystemExit(f"{target.name} exists already")
    need_disk(folder)
    student = None
    if round_number > 0:
        path = student_file(folder, round_number)
        if not path.is_file():
            raise SystemExit(
                f"round {round_number} is driven by student-{round_number}: train it first"
            )
        if compare.is_iqn(read_driver_file(path, "student")):
            raise SystemExit(f"{path} is an IQN driver, not a student")
        student = str(path)
    if not 0.0 <= args.point_share <= 1.0:
        raise SystemExit("--point-share must be from 0 to 1")
    specs = lap_specs(
        plan, round_number, teacher_laps=args.teacher_laps, student_laps=args.student_laps,
        point_share=args.point_share,
    )  # fmt: skip
    workers = max(1, min(args.workers, len(specs)))
    jobs = [
        {
            "config": plan["config"], "backend": plan["backend"], "track": plan["track"],
            "teacher": plan["teacher"]["build"], "student": student,
            "exploration": plan["teacher_exploration"], "laps": specs[index::workers],
            "point_first": args.point_first, "point_every": args.point_every,
            "point_decisions": args.point_decisions,
        }
        for index in range(workers)
    ]  # fmt: skip
    driver = "the teacher" if round_number == 0 else f"student-{round_number}"
    say(f"round {round_number}: {len(specs)} races by {driver} in {workers} simulators")
    began = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(collect_part, jobs)
    arrays, table = gather(parts)
    if not len(arrays["obs"]):
        raise SystemExit(f"round {round_number} recorded no states")
    distill.save_round(target, arrays)
    steering_mapping = steering_mapping_of(plan)
    summary = round_summary(arrays, table, steering_mapping)
    lock = None
    if student is not None:
        # Where the student's steering mean sits on the states the teacher labels full lock.
        lock = distill.lock_report(
            plan_actor(plan, Path(student)), arrays["obs"], arrays["label"],
            distill.action_targets(teacher_actions(plan), float(plan["steer_clamp"])),
            steering_mapping, steer_clamp=float(plan["steer_clamp"]),
        )  # fmt: skip
    took = round(time.monotonic() - began, 1)
    record = {
        "round": round_number, "driver": driver, "student_file": student,
        "states": len(arrays["obs"]), "seconds": took, "summary": summary,
        "student_lock": lock, "laps": table, "made_at_utc": now_utc(),
    }  # fmt: skip
    distill.write_json(round_record(folder, round_number), record)
    log_line(folder, {"step": "collect", "round": round_number, "states": len(arrays["obs"]),
                      "seconds": took, "summary": summary})  # fmt: skip
    for kind, numbers in summary.items():
        timing = numbers["race_s"]
        steer = numbers["steering"]
        say(
            f"  {kind}: {numbers['finished']} of {numbers['races']} finished, "
            f"{numbers['states']} states"
            + (f"; races {timing['mean']:.3f} s mean, {timing['fastest']:.3f} s fastest"
               if timing else "")
            + f"; steering at 126+ {100 * (steer['level_126'] + steer['level_127']):.0f} %, "
            f"straight {100 * steer['straight']:.0f} %"
            + (f"; the others ended by {numbers['ended_by']}" if numbers["ended_by"] else "")
        )  # fmt: skip
    if lock is not None:
        say(f"  {describe_lock(lock)}")
    say(f"  wrote {target.name}: {len(arrays['obs'])} states in {took:.0f} s")
    return record


def steering_mapping_of(plan: dict[str, Any]) -> str:
    return str(plan["backend"].get("steering", "live_gamepad_v1"))


def plan_actor(plan: dict[str, Any], path: Path) -> Any:
    """A student's driver network, built for the plan's recipe and inputs, in this process."""

    from tmrl_speedrun import distill

    network = plan["backend"].get("network")
    actor = new_actor(run_config(plan), int(plan["observation_dim"]), network)
    distill.fit_actor(actor, compare.actor_state(path), path.name)
    return actor


def describe_lock(report: dict[str, Any]) -> str:
    if not report.get("states"):
        return "full lock: no state the teacher labels full lock"
    size, goal = report["abs_mean"], report["goal_mean"]
    return (
        f"full lock ({report['states']:,} states the teacher labels so): the student's "
        f"steering mean {size['p10']:.2f} / {size['p50']:.2f} / {size['p90']:.2f} "
        f"(10th / 50th / 90th percentile, goal {'none' if goal is None else f'{goal:.2f}'}), "
        f"{100 * report['level_127']:.1f} % at level 127, "
        f"{100 * report['level_126']:.1f} % at 126, {100 * report['wrong_side']:.1f} % not "
        "steering toward it"
    )


# --------------------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------------------


def hold_weight_of(plan: dict[str, Any], args: argparse.Namespace) -> float:
    from tmrl_speedrun import distill

    given = getattr(args, "hold_weight", None)
    weight = float(plan.get("hold_weight", distill.HOLD_WEIGHT) if given is None else given)
    if not (math.isfinite(weight) and weight >= 0.0):
        raise SystemExit("--hold-weight must be a number of at least 0")
    return weight


def hold_band_of(plan: dict[str, Any], args: argparse.Namespace) -> float:
    """Where the pre-tanh hold begins on a full-lock label (distill.HOLD_BAND; 0 = on every
    one, which also pulls an under-steering copy up to full lock)."""

    from tmrl_speedrun import distill

    given = getattr(args, "hold_band", None)
    band = float(plan.get("hold_band", distill.HOLD_BAND) if given is None else given)
    if not (math.isfinite(band) and 0.0 <= band < 1.0):
        raise SystemExit("--hold-band must be a number from 0 to below 1")
    return band


def soft_pedals_of(args: argparse.Namespace) -> float:
    """The soft pedal goals' scale (``--soft-pedals``; 0: one mode per state, as before)."""

    soft = float(getattr(args, "soft_pedals", 0.0) or 0.0)
    if not (math.isfinite(soft) and soft >= 0.0):
        raise SystemExit("--soft-pedals must be a number of at least 0")
    return soft


def parse_spread(text: str) -> str | float:
    if text in ("formula", "match"):
        return text
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--spread is formula, match or a log-deviation") from exc
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("--spread must be a number")
    return value


def train_student(
    folder: Path, plan: dict[str, Any], number: int, args: argparse.Namespace
) -> dict[str, Any]:
    """Fit student-``number`` on rounds 0 to ``number - 1`` and set its steering spread."""

    import torch

    from tmrl_speedrun import distill

    target = student_file(folder, number)
    if target.is_file():
        raise SystemExit(f"{target.name} exists already")
    rounds = []
    for index in range(number):
        if not round_file(folder, index).is_file():
            raise SystemExit(f"student-{number} learns from rounds 0 to {number - 1}: collect "
                             f"round {index} first")  # fmt: skip
        rounds.append(distill.load_round(round_file(folder, index)))
    config = run_config(plan)
    require_hybrid(config)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    actions = teacher_actions(plan)
    targets = distill.action_targets(actions, float(plan["steer_clamp"]))
    keep = [~distill.held_out_mask(data["lap"]) for data in rounds]
    obs = np.concatenate([data["obs"][mask] for data, mask in zip(rounds, keep, strict=True)])
    labels = np.concatenate(
        [data["label"][mask].astype(np.int64) for data, mask in zip(rounds, keep, strict=True)]
    )
    soft = soft_pedals_of(args)
    mode_goal: Any = targets.mode[labels]
    if soft > 0.0:
        values = np.concatenate([data["q"][mask] for data, mask in zip(rounds, keep, strict=True)])
        mode_goal = distill.soft_modes(values, targets, soft)
        say(f"student-{number}: pedal goals as shares of the four modes (scale {soft:g})")
    network = plan["backend"].get("network")
    actor = new_actor(config, int(plan["observation_dim"]), network)
    if number > 1:
        distill.fit_actor(actor, compare.actor_state(student_file(folder, number - 1)),
                          f"student-{number - 1}")  # fmt: skip
    steps = args.steps or max(3000, math.ceil(8 * len(obs) / args.batch))
    say(f"student-{number}: fitting on {len(obs):,} states of rounds 0 to {number - 1} "
        f"({steps} steps of {args.batch})")  # fmt: skip
    clamp = float(plan["steer_clamp"])
    fitted = distill.fit_student(
        actor, obs, targets.goal[labels], mode_goal, steps=steps,
        batch_size=args.batch, learning_rate=args.lr, final_rate=args.lr_end, clip=args.clip,
        label_smoothing=float(plan["label_smoothing"]), steer_clamp=clamp,
        hold_weight=hold_weight_of(plan, args), hold_band=hold_band_of(plan, args),
        seed=lap_seed(plan["seed"], 1000, number), log=say,
    )  # fmt: skip
    fitted["soft_pedals"] = soft  # recorded with the student (0: one mode per state)
    # The steering spread, from the newest round's states (the student's own driving from
    # round 1 on).
    newest = rounds[-1]
    rng = np.random.default_rng(lap_seed(plan["seed"], 2000, number))
    chosen = rng.choice(len(newest["obs"]), size=min(SPREAD_SAMPLE, len(newest["obs"])),
                        replace=False)  # fmt: skip
    sample = newest["obs"][chosen]
    target_entropy = distill.target_entropy_of(config)
    pedal_nats = distill.pedal_entropy(actor, sample)
    held = False
    if args.spread == "formula":
        spread, held = distill.spread_for(target_entropy, pedal_nats)
        distill.set_constant_spread(actor, spread)
    elif args.spread == "match":
        spread, held = distill.match_spread(actor, sample, target_entropy, seed=number)
    else:
        spread = float(args.spread)
        distill.set_constant_spread(actor, spread)
    realized = distill.realized_entropy(actor, sample, draws=32, seed=number)
    # How it does on laps it was not fitted to.
    held_out = held_out_report(actor, actions, targets, rounds)
    lock = distill.lock_report(
        actor, sample, newest["label"][chosen], targets, steering_mapping_of(plan),
        steer_clamp=clamp,
    )  # fmt: skip
    numbers = {
        "student": number, "rounds": list(range(number)), "states": len(obs), **fitted,
        "spread_mode": args.spread if isinstance(args.spread, str) else "given",
        "log_std": spread, "sigma": math.exp(spread), "spread_held": held,
        "wobble_levels": distill.wobble_levels(spread), "target_entropy": target_entropy,
        "pedal_entropy": pedal_nats, "realized_entropy": realized,
        "held_out": held_out, "lock": lock,
    }  # fmt: skip
    payload = distill.student_payload(
        actor,
        observation_dim=int(plan["observation_dim"]),
        hidden_sizes=config.algorithm.hidden_sizes,
        pedal_modes=config.algorithm.pedal_modes,
        distribution=config.algorithm.hybrid_mode_distribution,
        log_alpha=float(plan["critics"]["log_alpha"]),
        distill={
            **numbers, "teacher": plan["teacher"]["source"],
            "teacher_sha256": plan["teacher"]["sha256"], "folder": str(folder),
            "made_at_utc": now_utc(),
            "ruling": "copying the AI's own driving, owner's ruling of 2026-11-27",
        },
    )  # fmt: skip
    fresh = new_actor(config, int(plan["observation_dim"]), network)
    distill.write_student(target, payload, fresh)
    log_line(folder, {"step": "train", **numbers})
    limit = " [held at a limit]" if held else ""
    say(
        f"  spread: log-deviation {spread:.2f} (sigma {math.exp(spread):.3f}, about "
        f"{distill.wobble_levels(spread):.1f} steering levels){limit}; "
        f"entropy as QR-SAC measures it {realized['total']:.2f} nats (steering "
        f"{realized['steering']:.2f}, pedals {realized['pedal']:.2f}) against the recipe's "
        f"target {target_entropy:.2f}"
    )
    if realized["total"] < target_entropy - 0.5 and config.temperature_control is None:
        say(
            "  note: that is more than 0.5 nats under the recipe's target. A league with a "
            "learned temperature would raise it fast; start the league with a fixed-temperature "
            "recipe (configs/...-fixedtemp.toml). Not --spread match: with on-off steering it "
            "widens the spread on every state that is not at full lock instead"
        )
    say(f"  held out: {describe_agreement(held_out)}")
    say(f"  {describe_lock(lock)}")
    say(f"  wrote {target.name}")
    return numbers


def held_out_report(actor: Any, actions: Any, targets: Any, rounds: list[dict[str, Any]]) -> Any:
    from tmrl_speedrun import distill

    masks = [distill.held_out_mask(data["lap"]) for data in rounds]
    obs = np.concatenate([data["obs"][mask] for data, mask in zip(rounds, masks, strict=True)])
    if not len(obs):
        return {"states": 0}
    q = np.concatenate([data["q"][mask] for data, mask in zip(rounds, masks, strict=True)])
    labels = np.concatenate(
        [data["label"][mask].astype(np.int64) for data, mask in zip(rounds, masks, strict=True)]
    )
    steering, modes = distill.student_choices(actor, obs)
    return distill.agreement(actions, targets, q, labels, steering, modes)


def describe_agreement(report: dict[str, Any]) -> str:
    if not report.get("states"):
        return "no states"
    return (
        f"{report['states']:,} states, the same action on {100 * report['joint']:.1f} % "
        f"(steering level {100 * report['steer_bin']:.1f} %, "
        f"pedals {100 * report['pedal']:.1f} %), steering error {report['steer_mae']:.3f}, "
        f"value given up {report['value_given_up_mean']:.4f} "
        f"(95th percentile {report['value_given_up_p95']:.4f})"
    )


# --------------------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------------------


def lap_numbers(laps: dict[str, Any]) -> dict[str, Any]:
    """distill_compare's laps (A the teacher, B the student) as the check's numbers."""

    starts = [int(start) for start in laps["starts"]]
    times = {
        name: {int(start): value for start, value in laps["times"][name].items()}
        for name in ("a", "b")
    }
    both = [s for s in starts if times["a"].get(s) is not None and times["b"].get(s) is not None]
    differences = [(times["b"][s] - times["a"][s]) / 1000 for s in both]
    numbers: dict[str, Any] = {
        "starts": len(starts), "first": starts[0] if starts else None,
        "teacher_finished": sum(1 for s in starts if times["a"].get(s) is not None),
        "student_finished": sum(1 for s in starts if times["b"].get(s) is not None),
        "both_finished": len(both),
        "difference_s": statistics.fmean(differences) if differences else None,
        "difference_error_s": (
            2 * statistics.stdev(differences) / math.sqrt(len(differences))
            if len(differences) >= 2 else None
        ),
        "teacher_mean_s": statistics.fmean(times["a"][s] / 1000 for s in both) if both else None,
        "student_mean_s": statistics.fmean(times["b"][s] / 1000 for s in both) if both else None,
    }  # fmt: skip
    return numbers


def gate(numbers: dict[str, Any]) -> dict[str, Any]:
    """The go/no-go rule for handing a student to a league: on the check starts, at most
    one more unfinished start than the teacher and at most 0.05 s slower; and on the
    league's own test starts (``numbers["league"]``), every start finished."""

    starts = numbers["starts"]
    teacher_missed = starts - numbers["teacher_finished"]
    student_missed = starts - numbers["student_finished"]
    difference = numbers["difference_s"]
    reasons = []
    if student_missed > teacher_missed + GATE_EXTRA_UNFINISHED:
        reasons.append(
            f"it missed the finish on {student_missed} starts against the teacher's "
            f"{teacher_missed} (at most {GATE_EXTRA_UNFINISHED} more allowed)"
        )
    if difference is None:
        reasons.append("too few starts finished by both to compare")
    elif difference > GATE_SLOWER_S:
        reasons.append(f"it is {difference:+.3f} s against the teacher (at most +{GATE_SLOWER_S})")
    league = numbers.get("league")
    if league is None:
        reasons.append("it was not driven on the league's own test starts")
    elif league["student_finished"] < league["starts"]:
        reasons.append(
            f"it missed {league['starts'] - league['student_finished']} of the league's "
            f"{league['starts']} test starts (delayed starts {league['first']} to "
            f"{league['first'] + league['starts'] - 1}; the teacher missed "
            f"{league['starts'] - league['teacher_finished']}): frozen through the critic "
            "warm-up, it could not become the league's champion"
        )
    return {"passed": not reasons, "why_not": reasons}


def race_against_teacher(
    plan: dict[str, Any], teacher: Path, student: Path, out: Path, *, first: int, starts: int,
    nudged: bool, workers: int,
) -> dict[str, Any]:  # fmt: skip
    """One distill_compare race (A the teacher, B the student), as the check's numbers."""

    argv = [
        "--run", plan["run"], "--a", str(teacher), "--b", str(student),
        "--first", str(first), "--starts", str(starts), "--workers", str(workers),
        "--json", str(out),
    ]  # fmt: skip
    if nudged:
        argv.append("--nudged")
    say(f"  distill_compare {' '.join(argv)}")
    if compare.main(argv) != 0:
        raise SystemExit("the lap check failed")
    return lap_numbers(json.loads(out.read_text(encoding="utf-8")))


def run_lap_check(
    folder: Path, plan: dict[str, Any], number: int, args: argparse.Namespace
) -> dict[str, Any]:
    """Race the student against the ORIGINAL teacher file (so its own league's record is
    checked for its inputs): on the check starts (real laps unless --delayed), and on the
    league's own test starts 0 to 15 (delayed starts, as the league tests; only whether
    each lap finishes counts there, and those starts are not the final race's 16 to 115)."""

    from tmrl_speedrun import distill

    teacher = Path(plan["teacher"]["source"])
    if not teacher.is_file() or distill.sha256_file(teacher) != plan["teacher"]["sha256"]:
        raise SystemExit(f"{teacher} is no longer the teacher this distillation began with")
    student = student_file(folder, number)
    say(f"  timing student-{number} against the teacher:")
    numbers = race_against_teacher(
        plan, teacher, student, folder / f"check-{number}-laps.json", first=CHECK_FIRST,
        starts=args.check_starts, nudged=not args.delayed, workers=args.workers,
    )  # fmt: skip
    numbers["kind"] = "delayed starts" if args.delayed else "real laps (nudged starts)"
    say(f"  on the league's own {LEAGUE_TEST_STARTS} test starts (does each lap finish?):")
    league = race_against_teacher(
        plan, teacher, student, folder / f"check-{number}-league.json", first=0,
        starts=LEAGUE_TEST_STARTS, nudged=False, workers=args.workers,
    )  # fmt: skip
    league["kind"] = "the league's test starts (delayed)"
    numbers["league"] = league
    return numbers


def check_student(
    folder: Path, plan: dict[str, Any], number: int, args: argparse.Namespace, *, laps: bool
) -> dict[str, Any]:
    """How student-``number`` agrees with the teacher on its own states (round
    ``number``, the honest number) and on held-out laps, and, with ``laps``, how it races."""

    from tmrl_speedrun import distill

    path = student_file(folder, number)
    if not path.is_file():
        raise SystemExit(f"{path.name} does not exist")
    config = run_config(plan)
    actor = new_actor(config, int(plan["observation_dim"]), plan["backend"].get("network"))
    distill.fit_actor(actor, compare.actor_state(path), path.name)
    actions = teacher_actions(plan)
    targets = distill.action_targets(actions, float(plan["steer_clamp"]))
    report: dict[str, Any] = {"student": number, "file": str(path),
                              "sha256": distill.sha256_file(path)}  # fmt: skip
    clamp = float(plan["steer_clamp"])
    mapping = steering_mapping_of(plan)
    own_file = round_file(folder, number)
    report["lock"] = None
    if own_file.is_file():
        own = distill.load_round(own_file)
        steering, modes = distill.student_choices(actor, own["obs"])
        report["own"] = distill.agreement(
            actions, targets, own["q"], own["label"].astype(np.int64), steering, modes
        )
        report["own_steering"] = distill.steering_levels(steering, mapping)
        report["lock"] = {"on": f"its own states (round {number})", **distill.lock_report(
            actor, own["obs"], own["label"], targets, mapping, steer_clamp=clamp
        )}  # fmt: skip
        say(
            f"student-{number} on its own states (round {number}): "
            f"{describe_agreement(report['own'])}"
        )
    else:
        report["own"] = None
        say(f"student-{number}: round {number} (its own driving) is not collected yet")
    rounds = [distill.load_round(round_file(folder, index)) for index in range(number)
              if round_file(folder, index).is_file()]  # fmt: skip
    report["held_out"] = held_out_report(actor, actions, targets, rounds) if rounds else None
    if report["held_out"]:
        say(
            f"  held-out laps of rounds 0 to {number - 1}: {describe_agreement(report['held_out'])}"
        )
    if report["lock"] is None and rounds:
        masks = [distill.held_out_mask(data["lap"]) for data in rounds]
        report["lock"] = {"on": "held-out laps", **distill.lock_report(
            actor, np.concatenate([d["obs"][m] for d, m in zip(rounds, masks, strict=True)]),
            np.concatenate([d["label"][m] for d, m in zip(rounds, masks, strict=True)]),
            targets, mapping, steer_clamp=clamp,
        )}  # fmt: skip
    if report["lock"] is not None:
        say(f"  {describe_lock(report['lock'])} (on {report['lock']['on']})")
    if rounds:
        first = rounds[0]
        greedy = first["lap"] == 0
        report["teacher_label_mismatch"] = distill.label_mismatch(
            actions, first["q"][greedy], first["label"][greedy].astype(np.int64),
            first["requested"][greedy],
        )  # fmt: skip
    report["laps"] = run_lap_check(folder, plan, number, args) if laps else None
    if report["laps"] is not None:
        report["gate"] = gate(report["laps"])
        # What the verdict holds for, so that a league starts only on a check still true.
        report["context"] = check_context(plan, starts=args.check_starts, nudged=not args.delayed)
        say(describe_laps(report["laps"], report["gate"]))
    distill.write_json(check_file(folder, number), report)
    log_line(folder, {"step": "check", **{k: v for k, v in report.items() if k != "file"}})
    pick_best(folder, plan)
    return report


def describe_laps(numbers: dict[str, Any], verdict: dict[str, Any]) -> str:
    difference = numbers["difference_s"]
    text = (
        f"  {numbers['kind']}, {numbers['starts']} starts from {numbers['first']}: teacher "
        f"finished {numbers['teacher_finished']}, student {numbers['student_finished']}"
    )
    if difference is not None:
        error = numbers["difference_error_s"]
        text += f"; student minus teacher {difference:+.3f} s" + (
            f" (give or take {error:.3f})" if error is not None else ""
        )
    league = numbers.get("league")
    if league is not None:
        text += (
            f"; on the league's {league['starts']} test starts the teacher finished "
            f"{league['teacher_finished']}, the student {league['student_finished']}"
        )
    if verdict["passed"]:
        return text + "; gate: passed"
    return text + "; gate: not passed: " + "; ".join(verdict["why_not"])


def check_reports(folder: Path) -> list[dict[str, Any]]:
    """Every student's check-K.json in the folder (not the races' own files)."""

    reports = []
    for path in sorted(folder.glob("check-*.json")):
        if not path.stem.removeprefix("check-").isdigit():
            continue
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return reports


def gate_passed(report: dict[str, Any]) -> bool:
    return bool((report.get("gate") or {}).get("passed"))


# What a lap check's verdict holds for, in words, by the key check_context gives it.
CONTEXT_WORDS = {
    "teacher_sha256": "the teacher file",
    "run": "the run",
    "track": "the track",
    "track_record_sha256": "the track's record (its line, kill blocks or map)",
    "map_sha256": "the map file",
    "first": "the starts it was raced on",
    "league_starts": "the league's test starts",
}


def check_context(plan: dict[str, Any], *, starts: int, nudged: bool) -> dict[str, Any]:
    """What a lap check was made under: the teacher, the run, its track's record (the line,
    the kill blocks and the map it names), the map file, and how it was raced. A league
    starts from a student only on a check made under all of it as it is now (student_gate):
    a pass on another line, another block or fewer or delayed starts says nothing of it."""

    from tmrl_speedrun import distill

    track = plan.get("track")
    record = None if track is None else PROJECT_ROOT / "tracks" / str(track) / "track.json"
    map_path = Path(str((plan.get("backend") or {}).get("map_path") or ""))
    return {
        "teacher_sha256": plan["teacher"]["sha256"],
        "run": plan["run"],
        "track": track,
        "track_record_sha256": (
            distill.sha256_file(record) if record is not None and record.is_file() else None
        ),
        "map_sha256": (
            distill.sha256_file(map_path) if map_path.name and map_path.is_file() else None
        ),
        "first": CHECK_FIRST,
        "starts": int(starts),
        "nudged": bool(nudged),
        "league_starts": LEAGUE_TEST_STARTS,
    }


def check_holds(
    report: dict[str, Any], plan: dict[str, Any], *, min_starts: int = CHECK_STARTS
) -> str | None:
    """``None`` when this check-K.json's lap check still counts: its laps were timed, under
    the plan's teacher, run, track record and map as they are now, on real laps from at
    least ``min_starts`` starts (check_context); else why it does not, in words. The one rule
    for resuming (dagger times a student again whose check does not count, with the run's
    own --check-starts), for choosing the best student (pick_best) and for starting a league
    from one (student_gate), those two with CHECK_STARTS."""

    if not report.get("laps"):
        return "its check timed no laps (made with --no-laps, or before --laps-from)"
    made = report.get("context")
    if not isinstance(made, dict):
        return (
            "its lap check is from before checks recorded what they were made under (the "
            "map, line and kill blocks); time it again with 'check'"
        )
    now = check_context(plan, starts=CHECK_STARTS, nudged=True)
    changed = [words for key, words in CONTEXT_WORDS.items() if made.get(key) != now[key]]
    if not made.get("nudged"):
        changed.append("it was raced from delayed starts, not real laps")
    if int(made.get("starts") or 0) < min_starts:
        changed.append(f"it was raced on fewer than {min_starts} starts")
    if changed:
        return (
            "its lap check no longer holds (" + "; ".join(changed) + " changed or differs); "
            "time it again with 'check'"
        )
    return None


def student_gate(folder: Path, student: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """The gate of the lap check of exactly this student file, found by its SHA-256 among
    the folder's check-K.json (so student-best.pt and student-K.pt both find theirs):
    {"student": K, "gate": ...}, or {"gate": None, "note": why there is none}. A check counts
    only if it still holds (check_holds)."""

    from tmrl_speedrun import distill

    digest = distill.sha256_file(student)
    timed = [
        report for report in check_reports(folder)
        if report.get("sha256") == digest and report.get("laps")
    ]  # fmt: skip
    if not timed:
        return {"gate": None, "note": f"no lap check of this file in {folder}"}
    report = timed[-1]
    why = check_holds(report, plan)
    if why is not None:
        return {"gate": None, "note": why}
    return {"student": report.get("student"), "gate": report.get("gate")}


def pick_best(folder: Path, plan: dict[str, Any]) -> dict[str, Any] | None:
    """The best timed student so far: one that passed the gate on a check that still holds
    (check_holds, the rule seed-league starts by) before any other, then any whose check
    still holds, then the most check starts finished, then the smallest same-start
    difference to the teacher. Copied to student-best.pt (even when none passed:
    seed-league refuses it then)."""

    candidates = []
    for report in check_reports(folder):
        numbers = report.get("laps")
        if not numbers or not student_file(folder, int(report["student"])).is_file():
            continue
        difference = numbers["difference_s"]
        holds = check_holds(report, plan) is None
        key = (
            not (holds and gate_passed(report)),
            not holds,
            -numbers["student_finished"],
            math.inf if difference is None else difference,
        )
        candidates.append((key, int(report["student"]), report))
    if not candidates:
        return None
    _key, number, report = min(candidates, key=lambda item: (item[0], item[1]))
    temporary = folder / (BEST_FILE + ".tmp")
    shutil.copyfile(student_file(folder, number), temporary)
    temporary.replace(folder / BEST_FILE)
    best = {"student": number, "sha256": report.get("sha256"), "laps": report["laps"],
            "gate": report.get("gate"), "own": report.get("own"),
            "chosen_at_utc": now_utc()}  # fmt: skip
    from tmrl_speedrun import distill

    distill.write_json(folder / BEST_RECORD, best)
    return best


# --------------------------------------------------------------------------------------
# seed-league
# --------------------------------------------------------------------------------------


# What a league's folder may hold before the league is made: what the control panel puts
# into a new run's folder before it starts the hand-over (it makes the folder first).
HARMLESS_FILES = frozenset({"stop", "console.log", "handover.json"})
# What shows that a folder holds a league or a run: its record, its board, a car's or a
# learner's saved state, or a learner's replay kept in the league's folder (a learner that
# runs on Windows or native Linux keeps it there; tools/shared_learner.py). A learner-state.pt
# that seed-league wrote itself is allowed (``is_seeded_folder``).
RUN_MARKS = (
    "run.json",
    "league-best.pt",
    "trainer-state.pt",
    "learner-state.pt",
    "learner-state.bak.pt",
    "learner-replay",
)


def wsl_cache_roots(homes: Path | None = None) -> tuple[list[Path], str | None]:
    """Where the shared learners keep their replay and finished laps between sessions, when
    this PC runs its GPU learner in WSL (~/tmrl-runs/shared-learner, read through
    \\\\wsl.localhost; ``homes`` stands for WSL's /home); and a note when that place could
    not be looked at. In the download each league's cache there is named after the league's
    whole folder (``wsl_replay_cache.py``), so only a cache of this very folder concerns a
    new league (``league_cache_note``)."""

    if homes is None:
        from train_forever import LEARNER_WSL, THIS_PC, WSL_DISTRO

        if os.name != "nt" or THIS_PC.gpu_learner != LEARNER_WSL:
            return [], None
        homes = Path(rf"\\wsl.localhost\{WSL_DISTRO}\home")
    try:
        found = [
            home / "tmrl-runs" / "shared-learner"
            for home in sorted(homes.iterdir())
            if (home / "tmrl-runs" / "shared-learner").is_dir()
        ]
    except OSError as exc:
        return [], (
            f"could not look in WSL's league caches ({homes}: {type(exc).__name__}), so a "
            "cache left there by an earlier league of this name in this copy was not looked for"
        )
    return found, None


def is_seeded_folder(folder: Path) -> bool:
    """Whether ``folder`` holds this tool's seeded start and no league or run yet."""

    from tmrl_speedrun.shared_learner import LEARNER_STATE_FILE

    return (
        (folder / LEARNER_STATE_FILE).is_file()
        and (folder / START_RECORD).is_file()
        and not (folder / "run.json").exists()
        and not (folder / "trainer-state.pt").exists()
    )


def league_name_problem(name: str, own_root: Path) -> str | None:
    """Why a new league may not have this name, if it may not: its folder in ``own_root``
    (this copy's runs/forever) already holds a league or a run (``RUN_MARKS``; this tool's
    own seeded start, not started yet, is allowed), or a car folder of the name
    (``NAME-mNN``) holds anything but ``HARMLESS_FILES``. A folder that is not there, empty,
    or holding only ``HARMLESS_FILES`` (the control panel makes the run's folder before it
    starts the hand-over) is fine.

    Other code copies are not looked at: in the download a league's WSL replay cache is
    named after its whole folder (``wsl_replay_cache.py``), so a league of the same name in
    another copy keeps its cache apart."""

    from tmrl_speedrun.forever_league import MAX_MEMBERS
    from tmrl_speedrun.shared_learner import LEARNER_STATE_FILE

    valid_name(name, "league")
    folder = own_root / name
    if folder.exists() and not folder.is_dir():
        return f"{folder} is a file, not a league's folder: pick another league name"
    if folder.is_dir():
        found = [mark for mark in RUN_MARKS if (folder / mark).exists()]
        if LEARNER_STATE_FILE in found and is_seeded_folder(folder):
            found.remove(LEARNER_STATE_FILE)  # this tool's own start, not started yet
        if found:
            return (
                f"{folder} already holds a league or a run ({', '.join(found)}): pick a new "
                f"league name (for example {name}-{time.strftime('%m%d')})"
            )
    for index in range(1, MAX_MEMBERS + 1):
        car = own_root / f"{name}-m{index:02d}"
        if not car.exists():
            continue
        held = sorted(
            entry.name for entry in car.iterdir() if entry.name not in HARMLESS_FILES
        ) if car.is_dir() else [car.name]  # fmt: skip
        if held:
            return (
                f"{car} is a car of an earlier league of this name (it holds "
                f"{', '.join(held[:3])}{', ...' if len(held) > 3 else ''}): pick a new league "
                f"name (for example {name}-{time.strftime('%m%d')})"
            )
    return None


def league_cache_note(name: str, caches: list[Path], own_root: Path) -> str | None:
    """A word when WSL holds a replay cache named after this very league folder: left by an
    earlier league of this name in this copy whose folder was deleted. The new league's
    learner takes back no replay from it (that needs the saved state's id, which a seeded
    start has none of), but it does take back the finished laps kept there
    (``SharedLearner.load_finished`` checks only the number of inputs and the kill blocks).
    Caches of other copies' leagues of the name, and caches kept under the name alone (up to
    version 0.5), are never read by this league's learner, so they say nothing here."""

    from train_forever import wsl_path

    from tmrl_speedrun.wsl_replay_cache import wsl_replay_name

    try:
        own = wsl_replay_name(wsl_path(own_root / name))
    except SystemExit:
        return None  # not on a lettered drive: no learner in WSL could have kept one
    for root in caches:
        cache = root / own
        if cache.exists():
            return (
                f"WSL holds a cache of an earlier league of this name in this folder ({cache}). "
                "The new league's learner takes back the finished laps kept there (not its "
                "replay); if that league drove another map or recipe, delete that folder "
                "before the league starts"
            )
    return None


def relative(path: Path) -> str:
    """A path inside this copy as the trainer records a recipe (relative, forward slashes)."""

    with contextlib.suppress(ValueError):
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    return str(path)


def league_command(plan: dict[str, Any], league: str, recipe: str, warmup: int) -> str:
    """The trainer command (PowerShell) for the seeded league: clean1-b's settings, with the
    plan's sight, steering, race seed and network (the ones the seeded state was checked
    with). A plan without sight gets --gym-no-sight: the download's trainer gives a new run
    on a map added with no lap lidar unless told otherwise (train_forever.new_run_sight),
    and the seeded driver would not fit those inputs."""

    backend = plan["backend"]
    sight, network = backend.get("sight"), backend.get("network")
    if " " in recipe:
        recipe = f'"{recipe}"'
    parts = [
        r"& $PY -u tools\train_forever.py train", f"--run-name {league}",
        f"--eval-every 10 --laps-per-side {LEAGUE_LAPS_PER_SIDE} --promote-margin-ms 10",
        "--rollback-after 3",
        f"--track {plan['track']}", "--league-members 10 --shared-learner cuda",
        "--learner-lean --learner-fast --learner-start-tries 0",
        f"--gym-sight {sight}" if sight else "--gym-no-sight",
        f"--gym-steering {steering_mapping_of(plan)} --gym-seed {int(backend.get('seed', 1))}",
        f"--gym-network {network}" if network else "",
        "--learner-batch 1024 --learner-replay-on-card --learner-average 0.995",
        f"--league-config {recipe}", "--fresh --no-learner-explore",
        f"--learner-critic-warmup {warmup}", "--max-minutes 60",
    ]  # fmt: skip
    return " ".join(part for part in parts if part)


def seed_league(folder: Path, plan: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Write a new league's first learner-state.pt: the student as driver, trained critics
    of a QR-SAC league of the same inputs, its temperature; check it by building the
    league's learner on the processor."""

    import torch

    from tmrl_speedrun import distill
    from tmrl_speedrun.safe_load import load_state
    from tmrl_speedrun.shared_learner import LEARNER_STATE_FILE, observation_dim_for

    league = valid_name(args.league, "league")
    student = Path(args.student).resolve() if args.student else folder / BEST_FILE
    saved = read_driver_file(student, "student")
    if compare.is_iqn(saved):
        raise SystemExit(f"{student} is an IQN driver; a QR-SAC league starts from a student")
    if args.critic_warmup < 0:
        raise SystemExit("--critic-warmup cannot be negative")
    verdict = student_gate(folder, student, plan)
    if not gate_passed(verdict):
        why = "; ".join((verdict.get("gate") or {}).get("why_not") or [verdict["note"]])
        if not args.ignore_gate:
            raise SystemExit(
                f"{student.name} has not passed the gate ({why}). A league from it is unlikely "
                "to win back what it lost; --ignore-gate starts one anyway"
            )
        say(f"note: {student.name} has not passed the gate ({why}); going on (--ignore-gate)")
    recipe = args.recipe or plan["config"]
    recipe_path = Path(recipe)
    if recipe_path.is_absolute():
        recipe = relative(recipe_path)
    if not (PROJECT_ROOT / recipe).is_file():
        raise SystemExit(f"recipe not found: {recipe}")
    config = run_config(plan, recipe)
    require_hybrid(config)
    sight = plan["backend"].get("sight")
    ours = compare.road_view(recipe, plan["track"], sight, PROJECT_ROOT)
    theirs = compare.road_view(plan["config"], plan["track"], sight, PROJECT_ROOT)
    differences = compare.road_differences(theirs, ours)
    if differences:
        raise SystemExit(f"the student's inputs are not this recipe's: {'; '.join(differences)}")
    dimension = observation_dim_for(config, sight)
    if dimension != int(plan["observation_dim"]):
        raise SystemExit(
            f"this recipe gives {dimension} inputs; the student takes {plan['observation_dim']}"
        )
    network = plan["backend"].get("network")
    actor = new_actor(config, dimension, network)
    try:
        distill.fit_actor(actor, compare.actor_in(saved, student), f"the student {student.name}")
    except distill.DistillError as exc:
        raise SystemExit(str(exc)) from exc
    critics_path = Path(args.critics_from or plan["critics"]["path"]).resolve()
    if not critics_path.is_file():
        raise SystemExit(f"the critics' file is not there: {critics_path}")
    critics_sha256 = distill.sha256_file(critics_path)
    if critics_sha256 != plan["critics"]["sha256"]:
        if not args.critics_from:
            raise SystemExit(
                f"{critics_path} has changed since the plan was made (its SHA-256 differs; a "
                "league that ran on wrote it again). Give --critics-from on purpose to start "
                "from the critics as they are now"
            )
        say(f"note: {critics_path} is not the critics' file the plan recorded; using it "
            "as given (--critics-from)")  # fmt: skip
    try:
        critics = distill.read_critics_source(load_state(critics_path), critics_path)
    except distill.DistillError as exc:
        raise SystemExit(str(exc)) from exc
    trained = critics["algorithm"] or {}
    for name in ("gamma", "n_step", "num_quantiles", "hidden_sizes"):
        if (
            name in trained
            and trained[name] != getattr(config.algorithm, name)
            and not (
                isinstance(trained[name], list)
                and tuple(trained[name]) == tuple(getattr(config.algorithm, name))
            )
        ):
            say(f"note: the critics learned with {name} {trained[name]}, this recipe has "
                f"{getattr(config.algorithm, name)}; the warm-up re-fits them")  # fmt: skip
    problem = league_name_problem(league, FOREVER_ROOT)
    if problem:
        raise SystemExit(problem)
    caches, cache_note = wsl_cache_roots()
    for note in (cache_note, league_cache_note(league, caches, FOREVER_ROOT)):
        if note:
            say(f"note: {note}")
    state = distill.seeded_learner_state(actor.state_dict(), critics, dimension)
    with tempfile.TemporaryDirectory() as scratch:
        try:
            facts = distill.verify_seeded_learner(
                config, dimension, state, critic_warmup=int(args.critic_warmup),
                folder=Path(scratch), network=network,
            )  # fmt: skip
        except distill.DistillError as exc:
            raise SystemExit(str(exc)) from exc
    target = FOREVER_ROOT / league
    target.mkdir(parents=True, exist_ok=True)
    need_disk(target)
    temporary = target / (LEARNER_STATE_FILE + ".tmp")
    torch.save(state, temporary)
    temporary.replace(target / LEARNER_STATE_FILE)
    record = {
        "league": league, "student": str(student), "student_sha256": distill.sha256_file(student),
        "teacher": plan["teacher"]["source"], "teacher_sha256": plan["teacher"]["sha256"],
        "distill_folder": str(folder), "critics_from": str(critics_path),
        "critics_sha256": critics_sha256, "critics_updates": critics["updates"],
        "gate": verdict.get("gate"), "gate_ignored": not gate_passed(verdict),
        "recipe": recipe, "critic_warmup": int(args.critic_warmup), "check": facts,
        "made_at_utc": now_utc(),
        "ruling": "copying the AI's own driving, owner's ruling of 2026-11-27",
    }  # fmt: skip
    distill.write_json(target / START_RECORD, record)
    log_line(folder, {"step": "seed-league", **record})
    command = league_command(plan, league, recipe, int(args.critic_warmup))
    say(f"wrote {target / LEARNER_STATE_FILE}: the student as driver, the critics of "
        f"{critics_path.parent.name} ({critics['updates']:,} updates), log-temperature "
        f"{critics['log_alpha']:.3f}")  # fmt: skip
    say(f"checked on the processor: the learner continues from it (driver and critics only), "
        f"learning resumes at {facts['learning_resumes_at_rows']:,} rows, then "
        f"{facts['critic_warmup_left']:,} updates teach only the critics"
        + ("; the temperature is fixed" if facts["fixed_temperature"] else
           "; the temperature is learned (the recipe has no [temperature_control])"))  # fmt: skip
    say(
        "start the league with (PowerShell, in this copy's folder; never add --source or "
        "--source-run):"
    )
    say('  $env:TMRL_NO_GAME_KILL_BLOCKS = "1"')
    say(f"  {command}")
    return record


# --------------------------------------------------------------------------------------
# dagger
# --------------------------------------------------------------------------------------


def stop_asked(folder: Path) -> bool:
    if (folder / STOP_FILE).exists():
        say(f"stop file found in {folder}; stopping between steps")
        return True
    return False


def dagger(folder: Path, args: argparse.Namespace) -> int:
    (folder / STOP_FILE).unlink(missing_ok=True)
    if not (folder / PLAN_FILE).is_file():
        make_plan(folder, args)
    plan = open_plan(folder, args)
    if not round_file(folder, 0).is_file():
        if stop_asked(folder):
            return 0
        collect_round(folder, plan, 0, args)
    previous: float | None = None
    for number in range(1, args.rounds + 1):
        if stop_asked(folder):
            return 0
        if not student_file(folder, number).is_file():
            train_student(folder, plan, number, args)
            if stop_asked(folder):
                return 0
        if not round_file(folder, number).is_file():
            collect_round(folder, plan, number, args)
            if stop_asked(folder):
                return 0
        laps = number >= args.laps_from
        report: dict[str, Any] | None = None
        if check_file(folder, number).is_file():
            report = json.loads(check_file(folder, number).read_text(encoding="utf-8"))
            why = check_holds(report, plan, min_starts=args.check_starts) if laps else None
            if why is not None:
                # Checked without laps (an earlier --no-laps), or under another map, line,
                # kill blocks or way of racing: timed again now, by the rule seed-league uses.
                say(f"student-{number}: {why}; timing it again")
                report = None
        if report is None:
            report = check_student(folder, plan, number, args, laps=laps)
        own = (report.get("own") or {}).get("joint")
        flat = args.min_gain > 0 and previous is not None and own is not None
        if flat and own - previous < args.min_gain:
            say(f"agreement on the student's own states went {100 * previous:.1f} % -> "
                f"{100 * own:.1f} %: under {100 * args.min_gain:.1f} points more, so no more "
                "rounds (--min-gain 0 goes on)")  # fmt: skip
            if (
                not args.no_laps
                and check_holds(report, plan, min_starts=args.check_starts) is not None
            ):
                check_student(folder, plan, number, args, laps=True)
            break
        previous = own if own is not None else previous
    best = pick_best(folder, plan)
    if best is None:
        say("no student has been timed yet: run check --student K")
        return 0
    laps = best["laps"]
    verdict = best["gate"] or gate(laps)
    say(f"best student: student-{best['student']} ({BEST_FILE});{describe_laps(laps, verdict)[1:]}")
    return 0


# --------------------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--name", required=True, help="the folder under runs/distill")
    common.add_argument("--workers", type=int, default=10, help="simulators to run at once")
    common.add_argument("--threads", type=int, default=4, help="processor threads for fitting")

    collecting = argparse.ArgumentParser(add_help=False)
    collecting.add_argument(
        "--run",
        default=None,
        help="round 0: the league whose map, recipe "
        "and inputs to drive (a name in this copy, or a league folder)",
    )
    collecting.add_argument("--teacher", default=None, help="round 0: the IQN driver to copy")
    collecting.add_argument(
        "--critics-from",
        default=None,
        help="round 0: a QR-SAC league's learner-state.pt with trained critics of the same "
        "inputs (their temperature too); the league starts with them",
    )
    collecting.add_argument(
        "--teacher-laps",
        type=int,
        default=300,
        help="round 0: the teacher's exploring laps, after its one greedy lap (default 300)",
    )
    collecting.add_argument(
        "--student-laps",
        type=int,
        default=200,
        help="the sampled races of each student round, after its one deterministic lap "
        "(default 200)",
    )
    collecting.add_argument(
        "--point-share",
        type=float,
        default=0.0,
        help="share of a student round driven on from saved points of the teacher's greedy "
        "lap (default 0: off; turn on if the students' training laps end early)",
    )
    collecting.add_argument("--point-first", type=int, default=POINT_FIRST)
    collecting.add_argument("--point-every", type=int, default=POINT_EVERY)
    collecting.add_argument("--point-decisions", type=int, default=POINT_DECISIONS)
    collecting.add_argument(
        "--teacher-epsilon",
        type=float,
        default=None,
        help=f"round 0: IQN's own exploration on the teacher's laps (default {TEACHER_EPSILON}, "
        "its final value)",
    )
    collecting.add_argument(
        "--teacher-boltzmann",
        type=float,
        default=None,
        help=f"round 0 (default {TEACHER_BOLTZMANN})",
    )
    collecting.add_argument(
        "--teacher-tau", type=float, default=None, help=f"round 0 (default {TEACHER_TAU})"
    )
    collecting.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"round 0: the seed of every round (default {DEFAULT_SEED})",
    )

    fitting = argparse.ArgumentParser(add_help=False)
    fitting.add_argument(
        "--steps",
        type=int,
        default=0,
        help="fitting steps (default: max(3000, 8 passes over the states))",
    )
    fitting.add_argument("--batch", type=int, default=1024)
    fitting.add_argument("--lr", type=float, default=1e-3)
    fitting.add_argument("--lr-end", type=float, default=1e-4)
    fitting.add_argument("--clip", type=float, default=10.0)
    fitting.add_argument(
        "--hold-weight",
        type=float,
        default=None,
        help="the pre-tanh hold's weight in the copying loss (default: the plan's, 0.3); it "
        "keeps the steering's mean at full lock near 2.83, at a small cost in agreement",
    )
    fitting.add_argument(
        "--hold-band",
        type=float,
        default=None,
        help="where on a full-lock label the hold begins (default: the plan's, 0.95); 0 holds "
        "every full-lock label, which also pulls a copy that steers short of full lock up to "
        "it (for a teacher that steers at full lock much of the time)",
    )
    fitting.add_argument(
        "--soft-pedals",
        type=float,
        default=0.0,
        help="experimental: learn the teacher's pedal choice as shares of the four modes, by "
        "the softmax of its action values at this many times the states' median gap between "
        "the two best actions (0, the default: one mode per state)",
    )
    fitting.add_argument(
        "--spread",
        type=parse_spread,
        default="formula",
        help="the steering spread: formula (from the recipe's entropy target, the default), "
        "match (the entropy QR-SAC measures meets the target; not for an on-off teacher, "
        "see distill.match_spread) or a log-deviation",
    )

    checking = argparse.ArgumentParser(add_help=False)
    checking.add_argument("--check-starts", type=int, default=CHECK_STARTS)
    checking.add_argument(
        "--delayed",
        action="store_true",
        help="time on the league's delayed starts instead of real laps",
    )

    collect_parser = commands.add_parser("collect", parents=[common, collecting])
    collect_parser.add_argument(
        "--round", type=int, default=None, help="which round (default: the next one)"
    )
    train_parser = commands.add_parser("train", parents=[common, fitting])
    train_parser.add_argument(
        "--student", type=int, default=None, help="which student (default: the next one)"
    )
    check_parser = commands.add_parser("check", parents=[common, checking])
    check_parser.add_argument(
        "--student", type=int, default=None, help="which student (default: the newest)"
    )
    check_parser.add_argument("--no-laps", action="store_true", help="skip the lap check")
    dagger_parser = commands.add_parser("dagger", parents=[common, collecting, fitting, checking])
    dagger_parser.add_argument("--rounds", type=int, default=4)
    dagger_parser.add_argument(
        "--laps-from", type=int, default=2, help="time students from this round on (default 2)"
    )
    dagger_parser.add_argument(
        "--min-gain",
        type=float,
        default=0.005,
        help="stop once a round raises the agreement on the student's own states by less "
        "(default 0.005; 0 never stops early)",
    )
    dagger_parser.add_argument("--no-laps", action="store_true", help="never time the students")
    seed_parser = commands.add_parser("seed-league", parents=[common])
    seed_parser.add_argument("--league", required=True, help="the new league's name (unique)")
    seed_parser.add_argument(
        "--student", default=None, help="the student file (default: the folder's student-best.pt)"
    )
    seed_parser.add_argument(
        "--recipe", default=None, help="the league's recipe (default: the run's)"
    )
    seed_parser.add_argument(
        "--critics-from",
        default=None,
        help="the trained critics' file (default: the plan's, refused if it changed since)",
    )
    seed_parser.add_argument("--critic-warmup", type=int, default=DEFAULT_CRITIC_WARMUP)
    seed_parser.add_argument(
        "--ignore-gate",
        action="store_true",
        help="start the league even from a student whose lap check did not pass the gate "
        "(or that was never timed)",
    )
    return parser


def resolve_paths(args: argparse.Namespace) -> None:
    """Paths the user gave, made absolute before the tool works from the copy's folder."""

    for name in ("teacher", "critics_from", "recipe", "student"):
        value = getattr(args, name, None)
        if isinstance(value, str) and value and not (name == "recipe" and not Path(value).exists()):
            setattr(args, name, str(Path(value).resolve()))
    run = getattr(args, "run", None)
    if isinstance(run, str) and ("/" in run or "\\" in run):
        args.run = str(Path(run).resolve())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    resolve_paths(args)
    os.chdir(PROJECT_ROOT)  # the tracks' reward lines are named relative to the copy
    folder = distill_folder(args.name)
    if args.command == "collect":
        if not (folder / PLAN_FILE).is_file():
            make_plan(folder, args)
        plan = open_plan(folder, args)
        number = rounds_present(folder) if args.round is None else args.round
        collect_round(folder, plan, number, args)
    elif args.command == "train":
        plan = open_plan(folder)
        number = students_present(folder) + 1 if args.student is None else args.student
        if number < 1:
            raise SystemExit("students are numbered from 1")
        train_student(folder, plan, number, args)
    elif args.command == "check":
        plan = open_plan(folder)
        number = students_present(folder) if args.student is None else args.student
        if number < 1:
            raise SystemExit("no student to check yet")
        check_student(folder, plan, number, args, laps=not args.no_laps)
    elif args.command == "dagger":
        if args.rounds < 1:
            raise SystemExit("--rounds must be at least 1")
        if args.no_laps:
            args.laps_from = args.rounds + 1
        return dagger(folder, args)
    else:
        plan = open_plan(folder)
        seed_league(folder, plan, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
