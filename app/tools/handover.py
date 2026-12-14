"""IQN + SAC in one go: the hand-over from an IQN league to a QR-SAC league, step by step.

A new GPU league started with ``train_forever.py train --handover`` (the control panel's
learning method "IQN + SAC") is made in four steps, each one a process of its own:

1. a QR-SAC league ``<run>-sac`` learns the map from scratch for ``--handover-sac-minutes``
   (10 by default: its critics are what the last step starts from, and critics of an
   8-minute league did as well as those of a 105-minute one);
2. an IQN league ``<run>-iqn`` learns the map from scratch for ``--handover-iqn-minutes``;
3. its champion's driving is copied into a QR-SAC driver (``distill_driver.py dagger``:
   the teacher's own laps, then the copy's own laps labelled with the teacher's choices;
   the AI's own driving only, as the owner allowed on 2026-11-27);
4. the league ``<run>`` itself starts from that copy with the critics of step 1
   (``distill_driver.py seed-league``) and trains on like any QR-SAC league, with the
   temperature held (a ``-fixedtemp`` recipe) and the session's own limits.

Tested by hand (night chains 16 to 20, 2026-11-28/29, 100 real laps each, against the same
QR-SAC league carried on for the same 60 minutes from its own champion): faster on Vacanza
(15.897 against 16.107 s), Niflheim (16.732 against 16.854 s) and Bathroom Plunge (13.277
against 13.348 s). Not yet compared at equal TOTAL time (the hand-over also has the IQN
league and the copying on its side), and not compared over many hours.

If IQN finds no lap, or the copy cannot be made, step 4 starts the league as plain QR-SAC
instead (from step 1's champion, or from scratch when step 1 found none), and says so.

A stop (the run's ``stop`` file, as the panel writes it) is passed on to the step that is
running; the next start of the same run carries on with that step (a league step gets the
minutes it has left). Each step's own output is passed on to stderr, marked with the step.
The steps done are kept in ``runs/handover/<run>/handover.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "runs" / "forever"
HANDOVER_ROOT = PROJECT_ROOT / "runs" / "handover"
DISTILL_ROOT = PROJECT_ROOT / "runs" / "distill"
CONFIGS_DIR = PROJECT_ROOT / "configs"
TRAINER = PROJECT_ROOT / "tools" / "train_forever.py"
DISTILLER = PROJECT_ROOT / "tools" / "distill_driver.py"
STATE_FILE = "handover.json"
STOP_FILE = "stop"
RUN_FILE = "run.json"
LEAGUE_BEST_FILE = "league-best.pt"
LEARNER_STATE_FILE = "learner-state.pt"
SESSION_END_FILE = "session-end.json"
EXIT_COMPLETED, EXIT_FAILED, EXIT_INTERRUPTED = 0, 1, 75

# Step 1 only trains the critics step 4 starts from: critics of an 8-minute QR-SAC league
# did as well as those of a 105-minute one (Vacanza, 2026-11-29: 15.839 against 15.897 s on
# 100 real laps, one run each).
DEFAULT_SAC_MINUTES = 10.0
DEFAULT_IQN_MINUTES = 105.0
# A league step with less than this left is counted as done (a session needs a minute or two
# just to start its cars and learner).
MIN_STEP_MINUTES = 2.0
# The copying, as tested: 7 rounds (a round's laps are driven by as many simulators as the
# league has cars), the teacher's 300 exploring laps, the copy's 200 laps a round.
COPY_ROUNDS = 7
TEACHER_LAPS = 300
STUDENT_LAPS = 200
COPY_THREADS = 4
CRITIC_WARMUP = 25_000
LEARNER_AVERAGE = "0.995"
POLL_SECONDS = 2.0

SAC, IQN, COPY, FINAL = "sac", "iqn", "copy", "final"
STEP_LABELS = {
    SAC: "IQN + SAC, step 1 of 4 (QR-SAC learns the map)",
    IQN: "IQN + SAC, step 2 of 4 (IQN learns the map)",
    COPY: "IQN + SAC, step 3 of 4 (copying IQN's driving into QR-SAC)",
    FINAL: "IQN + SAC, step 4 of 4 (the QR-SAC league trains on)",
}
STEP_MARKS = {SAC: "[step 1 SAC]", IQN: "[step 2 IQN]", COPY: "[step 3 copy]", FINAL: ""}

# Options of ``train_forever.py train`` that the steps are built from.
HANDOVER_FLAGS = ("--handover",)
HANDOVER_VALUES = (
    "--handover-sac-minutes", "--handover-iqn-minutes", "--handover-iqn-config",
    "--handover-iqn-cars", "--handover-copy-rounds",
)  # fmt: skip
LIMIT_VALUES = ("--max-laps", "--max-minutes", "--stop-below-seconds", "--polish-when-stalled")
# The Advanced tab's choices for a GPU league that only the last step (a QR-SAC league) takes.
FINAL_ONLY_VALUES = ("--blocks-when-stalled",)
FINAL_ONLY_FLAGS = ("--record-board",)
# What the panel gives every start of a run, new or not: what a league step that is carried
# on is started with.
COMMON_VALUES = (
    "--eval-every", "--laps-per-side", "--promote-margin-ms", "--rollback-after",
    "--torch-threads",
)  # fmt: skip
NEW_RUN_FLAGS = ("--fresh",)
# A new QR-SAC league's options that an IQN league does not take: its recipe is IQN's cars'
# own, and its samples per update and replay size are in IQN's settings.
NOT_FOR_IQN_VALUES = (
    "--league-config", "--learner-batch", "--learner-replay-rows", "--learner-scouts",
    "--learner-noise-scouts", "--learner-noise-sizes", "--learner-start-tries",
    "--gym-network", "--learner-critic-warmup",
)  # fmt: skip
NOT_FOR_IQN_FLAGS = ("--learner-practice",)


class HandoverError(Exception):
    """Why the hand-over cannot go on, in words."""


# --------------------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------------------


def split_options(
    words: Sequence[str], values: Sequence[str] = (), flags: Sequence[str] = ()
) -> tuple[list[str], list[str]]:
    """(the words without the named options, the named options with their values), in
    order. An option with a value is taken as ``--name value`` or ``--name=value``."""

    kept: list[str] = []
    taken: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        name = word.split("=", 1)[0]
        if name in values:
            if "=" in word:
                taken.append(word)
                index += 1
            else:
                taken += list(words[index : index + 2])
                index += 2
            continue
        if word in flags:
            taken.append(word)
            index += 1
            continue
        kept.append(word)
        index += 1
    return kept, taken


def option_value(words: Sequence[str], name: str) -> str | None:
    """The last value given for ``name`` (the trainer takes the last one)."""

    found = None
    for index, word in enumerate(words):
        if word == name and index + 1 < len(words):
            found = words[index + 1]
        elif word.startswith(name + "="):
            found = word.split("=", 1)[1]
    return found


@dataclass(frozen=True)
class Plan:
    """What the steps are started with, worked out from the command the panel gave."""

    run: str
    new_league: list[str]  # a new QR-SAC league's options, without --fresh or limits
    common: list[str]  # what a league carried on is started with
    limits: list[str]  # the session's limits, for the last step only
    final_only: list[str]  # the block step and the record board, for the last step only
    sac_minutes: float
    iqn_minutes: float
    iqn_config: str
    iqn_cars: str
    copy_rounds: int = COPY_ROUNDS

    @property
    def sac_run(self) -> str:
        return f"{self.run}-sac"

    @property
    def iqn_run(self) -> str:
        return f"{self.run}-iqn"

    @property
    def cars(self) -> int:
        return int(option_value(self.new_league, "--league-members") or 10)


def plan_from(run: str, words: Sequence[str]) -> Plan:
    """The plan of a hand-over from the trainer's own options (everything after
    ``train --run-name <run>``)."""

    rest, handover = split_options(words, HANDOVER_VALUES, HANDOVER_FLAGS)
    rest, limits = split_options(rest, LIMIT_VALUES)
    rest, final_only = split_options(rest, FINAL_ONLY_VALUES, FINAL_ONLY_FLAGS)
    new_league, new_run = split_options(rest, ("--source-run",), NEW_RUN_FLAGS)
    if option_value(new_run, "--source-run"):
        raise HandoverError("IQN + SAC learns from scratch: it cannot start from another run")
    if option_value(new_league, "--learner-method"):
        raise HandoverError("IQN + SAC chooses its own learning methods (--learner-method)")
    if not option_value(new_league, "--shared-learner"):
        raise HandoverError("IQN + SAC needs a league with one GPU learner (--shared-learner)")
    common = []
    for name in COMMON_VALUES:
        value = option_value(new_league, name)
        if value is not None:
            common += [name, value]

    def minutes(name: str, default: float) -> float:
        value = option_value(handover, name)
        number = default if value is None else float(value)
        if not number > 0:
            raise HandoverError(f"{name} must be more than 0 minutes")
        return number

    iqn_config = option_value(handover, "--handover-iqn-config") or str(
        CONFIGS_DIR / "iqn" / "linesight-v2-g995.toml"
    )
    iqn_cars = option_value(handover, "--handover-iqn-cars") or str(
        CONFIGS_DIR / "iqn" / "cars-short-g995.toml"
    )
    rounds = int(option_value(handover, "--handover-copy-rounds") or COPY_ROUNDS)
    if rounds < 1:
        raise HandoverError("--handover-copy-rounds must be at least 1")
    return Plan(
        run=run,
        new_league=new_league,
        common=common,
        limits=limits,
        final_only=final_only,
        sac_minutes=minutes("--handover-sac-minutes", DEFAULT_SAC_MINUTES),
        iqn_minutes=minutes("--handover-iqn-minutes", DEFAULT_IQN_MINUTES),
        iqn_config=iqn_config,
        iqn_cars=iqn_cars,
        copy_rounds=rounds,
    )


def train_command(run: str, options: Sequence[str]) -> list[str]:
    return [sys.executable, "-u", str(TRAINER), "train", "--run-name", run, *options]


def sac_options(plan: Plan, minutes: float, *, new: bool) -> list[str]:
    """Step 1: a QR-SAC league from scratch with the panel's settings, or carried on."""

    if new:
        return [*plan.new_league, "--fresh", "--max-minutes", f"{minutes:g}"]
    return [*plan.common, "--max-minutes", f"{minutes:g}"]


def iqn_options(plan: Plan, minutes: float, *, new: bool) -> list[str]:
    """Step 2: an IQN league from scratch with the same cars, sight and learner switches,
    IQN's own settings and its cars' recipe (as the panel makes an IQN league), or carried
    on."""

    if not new:
        return [*plan.common, "--max-minutes", f"{minutes:g}"]
    # What IQN does not take (the panel's check_iqn_choices): it is left to the QR-SAC steps.
    options, _not_iqn = split_options(plan.new_league, NOT_FOR_IQN_VALUES, NOT_FOR_IQN_FLAGS)
    return [
        *options,
        "--league-config", plan.iqn_cars,
        "--learner-method", "iqn",
        "--iqn-config", plan.iqn_config,
        "--fresh", "--max-minutes", f"{minutes:g}",
    ]  # fmt: skip


def final_options(plan: Plan, recipe: str, sight: str | None) -> list[str]:
    """Step 4: the league from the copy, as tested: the fixed-temperature recipe, the
    critics' warm-up, no extra randomness, the averaged driver for the tests; then the
    session's limits and the block step and record board if they were chosen. ``sight`` is
    what step 1's league sees (its record): the copy takes exactly those inputs, so it is
    given in so many words rather than left to the trainer's own rule for a new run."""

    options, _recipe = split_options(plan.new_league, ("--league-config",))
    options, _warmup = split_options(options, ("--learner-critic-warmup",))
    options, _sight = split_options(options, ("--gym-sight",), ("--gym-no-sight",))
    options += ["--gym-sight", sight] if sight else ["--gym-no-sight"]
    extra = ["--league-config", recipe, "--fresh", "--learner-critic-warmup", str(CRITIC_WARMUP)]
    if "--no-learner-explore" not in options:
        extra.append("--no-learner-explore")
    if option_value(options, "--learner-average") is None:
        extra += ["--learner-average", LEARNER_AVERAGE]
    return [*options, *extra, *plan.limits, *plan.final_only]


def fallback_options(plan: Plan) -> list[str]:
    """Step 4 when there is no copy: a new league from step 1's champion (plain QR-SAC), or,
    when step 1 was too short to find one, a new QR-SAC league from scratch."""

    if not (RUNS_ROOT / plan.sac_run / LEAGUE_BEST_FILE).is_file():
        return [*plan.new_league, "--fresh", *plan.limits, *plan.final_only]
    options, _flags = split_options(plan.new_league, (), ("--no-learner-explore",))
    return [*options, "--source-run", plan.sac_run, *plan.limits, *plan.final_only]


def fixed_temperature_recipe(league_recipe: str) -> str:
    """The recipe the last step learns with: the slow version of step 1's recipe with the
    temperature held (``<name>-slow-fixedtemp.toml``), as tested. A copy of IQN's on-off
    steering has far less steering spread than QR-SAC's target, and a learned temperature
    would then climb and make the training laps ever more random."""

    path = Path(league_recipe)
    stem = path.stem
    if not stem.endswith("-slow"):
        stem += "-slow"
    candidate = CONFIGS_DIR / f"{stem}-fixedtemp.toml"
    if not candidate.is_file():
        raise HandoverError(
            f"there is no fixed-temperature version of the recipe {path.name} "
            f"({candidate.name}); IQN + SAC works with the Standard and the Short look-ahead "
            "reward"
        )
    return candidate.relative_to(PROJECT_ROOT).as_posix()


def league_record(run: str) -> dict[str, Any]:
    try:
        record = json.loads((RUNS_ROOT / run / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HandoverError(f"league '{run}' has no readable record ({exc})") from exc
    if not isinstance(record, dict):
        raise HandoverError(f"league '{run}' has no readable record")
    return record


def league_sight(run: str) -> str | None:
    """What a league's cars see besides the road ahead (lidar), as its record keeps it."""

    backend = league_record(run).get("backend")
    sight = backend.get("sight") if isinstance(backend, dict) else None
    return sight if isinstance(sight, str) and sight else None


def league_recipe(run: str) -> str:
    """The recipe a league's cars drive with, as its record keeps it."""

    recipe = league_record(run).get("config")
    if not isinstance(recipe, str) or not recipe:
        raise HandoverError(f"league '{run}' records no recipe")
    return recipe


# --------------------------------------------------------------------------------------
# the record of the steps
# --------------------------------------------------------------------------------------


def state_path(run: str) -> Path:
    return HANDOVER_ROOT / run / STATE_FILE


def read_state(run: str) -> dict[str, Any]:
    try:
        data = json.loads(state_path(run).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"run": run, "steps": {}}
    if not isinstance(data, dict) or not isinstance(data.get("steps"), dict):
        return {"run": run, "steps": {}}
    return data


def write_state(run: str, state: dict[str, Any]) -> None:
    path = state_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def step_record(state: dict[str, Any], step: str) -> dict[str, Any]:
    record = state["steps"].setdefault(step, {})
    record.setdefault("minutes", 0.0)
    record.setdefault("done", False)
    return record


def in_progress(run: str) -> bool:
    """Whether ``run`` is a hand-over whose last step has not started yet."""

    state = read_state(run)
    return bool(state["steps"]) and not step_record(state, FINAL).get("started", False)


# --------------------------------------------------------------------------------------
# running the steps
# --------------------------------------------------------------------------------------


Say = Callable[[str], None]


def say_to_stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def run_step(
    command: list[str],
    *,
    mark: str,
    stop_file: Path | None,
    pass_stop: Callable[[], None],
    say: Say = say_to_stderr,
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    keep_in: Path | None = None,
) -> tuple[int, float, bool]:
    """Run one step; pass its output on, marked; pass a stop on (none when ``stop_file`` is
    None: the step reads the run's stop file itself, or is too short to stop). A league
    step's output is not passed on but kept in the file ``keep_in``: the panel shows that
    league itself while it runs (its console log), and its lines would come twice.
    (exit code, minutes it ran, whether a stop was passed on)."""

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    began = time.monotonic()
    child = popen(
        command,
        cwd=PROJECT_ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )

    def relay() -> None:
        assert child.stdout is not None
        kept = None
        if keep_in is not None:
            keep_in.parent.mkdir(parents=True, exist_ok=True)
            kept = keep_in.open("a", encoding="utf-8")
        try:
            for raw in iter(child.stdout.readline, b""):
                text = raw.decode("utf-8", errors="replace").rstrip()
                if not text:
                    continue
                if kept is not None:
                    kept.write(text + "\n")
                    kept.flush()
                else:
                    say(f"{mark} {text}" if mark else text)
        finally:
            if kept is not None:
                kept.close()

    reader = threading.Thread(target=relay, daemon=True)
    reader.start()
    stopped = False
    while child.poll() is None:
        if not stopped and stop_file is not None and stop_file.exists():
            stopped = True
            say(f"{mark} stop asked: passing it on, the step saves and ends ...".strip())
            pass_stop()
        time.sleep(POLL_SECONDS)
    reader.join(timeout=10.0)
    return int(child.returncode), (time.monotonic() - began) / 60.0, stopped


def write_league_stop(run: str) -> Callable[[], None]:
    def stop() -> None:
        folder = RUNS_ROOT / run
        folder.mkdir(parents=True, exist_ok=True)
        (folder / STOP_FILE).write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")

    return stop


def write_copy_stop(run: str) -> Callable[[], None]:
    def stop() -> None:
        folder = DISTILL_ROOT / run
        folder.mkdir(parents=True, exist_ok=True)
        (folder / STOP_FILE).write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")

    return stop


def pass_on_session_end(step_run: str, run: str) -> None:
    """A league step's record of how it ended, copied to the run the panel watches, so the
    panel can say why (for example that the PC ran out of memory)."""

    source = RUNS_ROOT / step_run / SESSION_END_FILE
    if source.is_file():
        target = RUNS_ROOT / run / SESSION_END_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


class Handover:
    def __init__(self, plan: Plan, *, say: Say = say_to_stderr, runner: Any = None) -> None:
        self.plan = plan
        self.say = say
        self.runner = runner or run_step
        self.state = read_state(plan.run)
        self.stop_file = RUNS_ROOT / plan.run / STOP_FILE

    # The state is written after every step, so a stop or a crash loses at most that step.
    def save(self) -> None:
        self.state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_state(self.plan.run, self.state)

    def league_step(self, step: str, run: str, minutes: float, build: Any) -> int | None:
        """Run a league step until its minutes are used. None when it is done, else the
        exit code to end the hand-over with."""

        record = step_record(self.state, step)
        if record["done"]:
            return None
        left = minutes - float(record["minutes"])
        if left < MIN_STEP_MINUTES:
            record["done"] = True
            self.save()
            return None
        new = not (RUNS_ROOT / run / RUN_FILE).is_file()
        # Saved as the step begins: the panel shows the league of the step under way from its
        # record (handover_step_to_show), and a step's record was saved only as it ended.
        self.save()
        how = f"from scratch for {left:g} minutes" if new else f"on for {left:.0f} more minutes"
        self.say(f"{STEP_LABELS[step]}: league '{run}' {how}")
        (RUNS_ROOT / run / STOP_FILE).unlink(missing_ok=True)
        code, ran, stopped = self.runner(
            train_command(run, build(self.plan, left, new=new)),
            mark=STEP_MARKS[step], stop_file=self.stop_file, pass_stop=write_league_stop(run),
            say=self.say, keep_in=HANDOVER_ROOT / self.plan.run / f"{run}.out",
        )  # fmt: skip
        record["minutes"] = float(record["minutes"]) + ran
        if code == EXIT_COMPLETED and not stopped:
            record["done"] = True
            self.save()
            return None
        self.save()
        pass_on_session_end(run, self.plan.run)
        if stopped or code == EXIT_INTERRUPTED:
            self.say(f"{STEP_LABELS[step]} stopped; Start carries it on.")
            return EXIT_INTERRUPTED
        self.say(f"{STEP_LABELS[step]} failed (exit code {code}); Start tries it again.")
        return EXIT_FAILED

    def copy_step(self) -> tuple[int | None, bool]:
        """Step 3. (None to go on, else the exit code; whether a copy was made)."""

        record = step_record(self.state, COPY)
        if record["done"]:
            return None, bool(record.get("copied"))
        teacher = RUNS_ROOT / self.plan.iqn_run / LEAGUE_BEST_FILE
        critics = RUNS_ROOT / self.plan.sac_run / LEARNER_STATE_FILE
        if not teacher.is_file():
            self.say(
                f"{STEP_LABELS[COPY]}: IQN found no lap ('{self.plan.iqn_run}' has no champion), "
                f"so there is nothing to copy. The league starts as plain QR-SAC instead."
            )
            record.update(done=True, copied=False, why="no IQN champion")
            self.save()
            return None, False
        if not critics.is_file():
            raise HandoverError(f"step 1's league '{self.plan.sac_run}' kept no learner state")
        self.say(f"{STEP_LABELS[COPY]}: about half an hour; it drives {self.plan.cars} simulators.")
        (DISTILL_ROOT / self.plan.run / STOP_FILE).unlink(missing_ok=True)
        code, ran, stopped = self.runner(
            [
                sys.executable, "-u", str(DISTILLER), "dagger", "--name", self.plan.run,
                "--run", self.plan.sac_run, "--teacher", str(teacher),
                "--critics-from", str(critics), "--rounds", str(self.plan.copy_rounds),
                "--teacher-laps", str(TEACHER_LAPS), "--student-laps", str(STUDENT_LAPS),
                "--workers", str(self.plan.cars), "--threads", str(COPY_THREADS),
                "--min-gain", "0",
            ],
            mark=STEP_MARKS[COPY], stop_file=self.stop_file,
            pass_stop=write_copy_stop(self.plan.run), say=self.say,
        )  # fmt: skip
        record["minutes"] = float(record["minutes"]) + ran
        if stopped:
            self.save()
            self.say(f"{STEP_LABELS[COPY]} stopped; Start carries it on.")
            return EXIT_INTERRUPTED, False
        student = DISTILL_ROOT / self.plan.run / "student-best.pt"
        copied = code == 0 and student.is_file()
        if not copied:
            self.say(
                f"{STEP_LABELS[COPY]}: no copy was made (exit code {code}). The league starts "
                "as plain QR-SAC instead."
            )
        record.update(done=True, copied=copied)
        self.save()
        return None, copied

    def seed(self, recipe: str) -> bool:
        """Write the league's first learner state from the copy; past the gate if need be
        (in the tests the copies that missed the gate still won)."""

        base = [
            sys.executable, "-u", str(DISTILLER), "seed-league", "--name", self.plan.run,
            "--league", self.plan.run, "--recipe", recipe,
            "--critic-warmup", str(CRITIC_WARMUP),
        ]  # fmt: skip
        for extra in ([], ["--ignore-gate"]):
            if extra:
                self.say(
                    f"{STEP_LABELS[FINAL]}: the copy missed the gate's bar; starting from it "
                    "anyway (copies that missed it still won in the tests)."
                )
            code, _ran, _stopped = self.runner(
                [*base, *extra], mark=STEP_MARKS[COPY], stop_file=None,
                pass_stop=lambda: None, say=self.say,
            )  # fmt: skip
            if code == 0:
                return True
        return False

    def run(self) -> int:
        plan = self.plan
        if (RUNS_ROOT / plan.run / RUN_FILE).is_file():
            raise HandoverError(
                f"'{plan.run}' is already a league; Start carries it on as one (IQN + SAC is "
                "only for a new run)"
            )
        self.state.setdefault("run", plan.run)
        self.state.setdefault("started_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        self.state["sac_minutes"], self.state["iqn_minutes"] = plan.sac_minutes, plan.iqn_minutes
        self.save()
        (RUNS_ROOT / plan.run / STOP_FILE).unlink(missing_ok=True)
        for step, run, minutes, build in (
            (SAC, plan.sac_run, plan.sac_minutes, sac_options),
            (IQN, plan.iqn_run, plan.iqn_minutes, iqn_options),
        ):
            code = self.league_step(step, run, minutes, build)
            if code is not None:
                return code
        code, copied = self.copy_step()
        if code is not None:
            return code
        recipe = fixed_temperature_recipe(league_recipe(plan.sac_run))
        final = step_record(self.state, FINAL)
        seeded = copied and self.seed(recipe)
        if copied and not seeded:
            self.say(
                f"{STEP_LABELS[FINAL]}: the copy could not start a league; starting as plain "
                "QR-SAC instead."
            )
        options = (
            final_options(plan, recipe, league_sight(plan.sac_run))
            if seeded
            else fallback_options(plan)
        )
        final.update(started=True, from_copy=seeded)
        self.save()
        if seeded:
            start = "the copy of IQN's driving"
        elif "--source-run" in options:
            start = f"QR-SAC's champion ('{plan.sac_run}')"
        else:
            start = "scratch, as plain QR-SAC (step 1 found no champion either)"
        self.say(f"{STEP_LABELS[FINAL]}: league '{plan.run}' from {start}")
        # The league reads the run's own stop file, the one the panel writes.
        code, _ran, _stopped = self.runner(
            train_command(plan.run, options), mark="", stop_file=None,
            pass_stop=lambda: None, say=self.say,
            keep_in=HANDOVER_ROOT / plan.run / f"{plan.run}.out",
        )  # fmt: skip
        return code


def run_from_trainer(run: str, words: Sequence[str]) -> int:
    """What ``train_forever.py train --run-name <run> --handover ...`` does; ``words`` are the
    trainer's command-line words as given."""

    options = list(words)
    if options and options[0] == "train":
        options = options[1:]
    options, _run = split_options(options, ("--run-name",))
    try:
        plan = plan_from(run, options)
        return Handover(plan).run()
    except HandoverError as exc:
        say_to_stderr(f"IQN + SAC: {exc}")
        return EXIT_FAILED
