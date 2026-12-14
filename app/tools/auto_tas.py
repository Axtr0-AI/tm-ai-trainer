"""Auto TAS: every TAS step in turn on a map, from the AI's lap (the panel's Auto TAS button).
A TAS tool: what it finds is kept apart from the AI and never trained on.

The steps, each with its share of the time (--hours, 5 by default) and each ending sooner
when it finds nothing more (the order is what worked on Jingle, 2026-12-07: 15.861 s of the
AI to 15.645 s):
  1. TICK's brute force from the AI's fastest kept lap. It finds route changes such as a
     finish shortcut, and it finds them from the AI's own lap (on Jingle in 2 minutes) where
     it did not from a lap already changed early on.
  2. The input beam (tools/beam_search.py) on the map's best: fine polish.
  3. The driven beam (tools/driven_beam.py): the AI's network drives every try, which finds
     early gains (a better launch, a shorter corner) the blind searches miss. Needs the lap
     driver the polish kept for the run.
  4. Path following (src/tmrl_speedrun/path_follow.py): the driven beam's lap follows the
     best lap's path a few ticks early, and TICK's finish search repairs each joined lap's
     touchy end. Follows are tried with new seeds while the time lasts.
  5. TICK's brute force on the map's best, until a round gains nothing.

Everything goes where Brute force keeps its finds (runs/brute/<map uid>/; the driven beam's
own lap in driven/auto/): the map's best is only ever replaced by a faster lap. Only while
nothing else of this project uses TICK. Stop (the panel's, or a file "stop" in runs/brute/ or
the map's folder) ends the step that runs and skips the rest; what was found is kept.

    python tools/auto_tas.py run --map-uid UID --run-name RUN [--hours 5] [--workers N]
The panel runs it as: tools/brute_force.py run --map-uid UID --run-name RUN --auto
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from tmrl_speedrun.brute_force import TICK_MS, BruteForceError  # noqa: E402
from tmrl_speedrun.path_follow import (  # noqa: E402
    FollowSettings,
    PathFollow,
    StepLap,
    TickMatcher,
    lead_profile,
    plan_follows,
    step_ticks,
)
from tmrl_speedrun.tick_optimizer import (  # noqa: E402
    TickSearch,
    TickSearchSettings,
    TickUnavailable,
    tick_optimizer_available,
)

_spec = importlib.util.spec_from_file_location(
    "brute_force_tool", PROJECT_ROOT / "tools" / "brute_force.py"
)
assert _spec is not None and _spec.loader is not None
tool = sys.modules.get(_spec.name) or importlib.util.module_from_spec(_spec)
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = tool
    _spec.loader.exec_module(tool)

# Each step's share of the time.
SHARES = {"brute": 0.15, "beam": 0.10, "driven": 0.15, "follow": 0.45, "final": 0.15}
STEPS = 5
DRIVEN_NAME = "auto"  # the driven beam's own folder: driven/auto/
FINISH_MINUTES = 6.0  # TICK's finish search on each joined lap
FINISH_LAPS = 2  # of each follow's laps that finish, the fastest this many are repaired
SLOWEST_STEP_S = 40.0  # a follow whose steps would get less time than this is not tried
# The tools' lines the panel's log does without (one every second of the lap).
QUIET = ("Beam round", "Driven beam round")


def say(line: str) -> None:
    """A line for the panel's log: it shows lines starting "Brute force" as news."""

    print(f"Brute force (auto): {line}", file=sys.stderr, flush=True)


def not_started(line: str) -> None:
    print(f"Brute force not started (Auto TAS): {line}", file=sys.stderr, flush=True)


def ended(line: str) -> None:
    print(f"Brute force ended (Auto TAS): {line}", file=sys.stderr, flush=True)


def relay(line: str) -> None:
    if not line.startswith(QUIET):
        say(line)


class Stopper:
    """The panel's Stop: a stop file in runs/brute/ or in the map's folder, written after
    this started. Once seen it stays seen."""

    def __init__(self, root: Path, clock: Callable[[], float] = time.time) -> None:
        self.files = (root / tool.STOP_FILE, root.parent / tool.STOP_FILE)
        self.began = clock()
        self.stopped = False

    def __call__(self) -> bool:
        if not self.stopped:
            for path in self.files:
                with contextlib.suppress(OSError):
                    if path.stat().st_mtime >= self.began:
                        self.stopped = True
        return self.stopped


@contextlib.contextmanager
def passing_stop(stopper: Stopper, stop_file: Path, every_s: float = 0.5) -> Iterator[None]:
    """While a tool with its own stop file runs, the panel's Stop is written there too."""

    done = threading.Event()

    def watch() -> None:
        while not done.wait(every_s):
            if stopper():
                with contextlib.suppress(OSError):
                    stop_file.parent.mkdir(parents=True, exist_ok=True)
                    stop_file.write_text("stop\n", encoding="utf-8")
                return

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def finish_search(workers: int) -> TickSearchSettings:
    """TICK's search for a joined lap's end: windows of its last 3, 6 and 12 s only (the
    checkpoints before were the followed lap's)."""

    return TickSearchSettings(checkpoints=False, back_s=(3.0, 6.0, 12.0), workers=workers)


def beam_driver(run: str, project_root: Path = PROJECT_ROOT) -> tuple[Path, str] | None:
    """The network the driven beam drives, and what it is in words: the run's fine-tuned lap
    driver (the polish keeps one), else the run's champion. A run never fine-tuned has only
    its champion (map 5, 2026-12-07: steps 3 and 4 were left out for want of a lap driver).
    The driven beam drives QR-SAC networks only, so an IQN champion does not count."""

    import driven_beam
    from compare_drivers import driver_settings

    tuned = driven_beam.fastest_lap_driver(run)
    if tuned is not None:
        return tuned, "the fine-tuned lap driver"
    champion = project_root / "runs" / "forever" / run / "champion-actor.pt"
    if not champion.is_file():
        return None
    try:
        iqn = driver_settings(champion) is not None
    except Exception:  # an unreadable file is no driver
        return None
    return None if iqn else (champion, "the run's champion (it has no fine-tuned lap driver)")


def budgets(hours: float) -> dict[str, float]:
    """Each step's minutes."""

    return {step: hours * 60 * share for step, share in SHARES.items()}


def map_best_ms(root: Path) -> int | None:
    record = tool.read_json(root / tool.BEST_RECORD)
    finish = record.get("finish_ms")
    return finish if isinstance(finish, int) and (root / tool.BEST_INPUTS).is_file() else None


class Auto:
    """The steps on one map (see the module's words)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.map_uid = args.map_uid
        self.run_name = args.run_name or ""
        self.root = tool.brute_root(PROJECT_ROOT, self.map_uid)
        self.root.mkdir(parents=True, exist_ok=True)
        self.workers = max(1, int(args.workers or os.cpu_count() or 4))
        self.minutes = budgets(float(args.hours))
        self.stopper = Stopper(self.root)
        self.map_name = self.map_uid
        self.map_file: Path | None = None
        self.start_ms: int | None = None
        self.step_words = ""
        self.step_number = 0

    # ------------------------------------------------------------ status for the panel

    def status(self, *, running: bool = True, result: str = "") -> None:
        best = map_best_ms(self.root)
        data: dict[str, Any] = {
            "running": running, "pid": os.getpid(), "map_uid": self.map_uid,
            "map_name": self.map_name, "run": self.run_name, "engine": "auto",
            "auto_step": self.step_words, "auto_step_number": self.step_number,
            "auto_steps": STEPS, "updated_utc": tool.utc_now(), "result": result,
            "start_ms": self.start_ms, "best_ms": best if best is not None else self.start_ms,
            "map_best_ms": best,
        }  # fmt: skip
        with contextlib.suppress(OSError):
            tool.write_json(self.root / tool.STATUS_FILE, data)

    def begin(self, number: int, words: str) -> None:
        self.step_number = number
        self.step_words = f"step {number} of {STEPS}: {words}"
        best = map_best_ms(self.root)
        now = "" if best is None else f" (the map's best is {best / 1000:.3f} s)"
        say(f"step {number} of {STEPS}, {words}{now}.")
        self.status()

    def deadline(self, step: str) -> float:
        return time.monotonic() + self.minutes[step] * 60

    # ------------------------------------------------------------ TICK's searches

    def tick_search(
        self,
        start: Path,
        start_words: str,
        settings: TickSearchSettings,
        until: float,
        driver: Any = None,
    ) -> str:
        """TICK's brute force on one lap until ``until`` (time.monotonic()), done, or Stop;
        its finds go to the map's best when faster. A gym of the caller's (``driver``: its
        TickDriver) or one of its own."""

        recorder = tool.Recorder(
            self.root, map_uid=self.map_uid, map_name=self.map_name, run_name=self.run_name,
            start_words=start_words,
        )  # fmt: skip
        recorder.extra.update({
            "auto_step": self.step_words, "auto_step_number": self.step_number,
            "auto_steps": STEPS,
        })  # fmt: skip
        assert self.map_file is not None
        session = None
        gyms: list[Any] = []
        if driver is None:
            session, gyms, _drivers = tool.open_drivers(self.map_file, 1)
            gym = gyms[0]
        else:
            gym = driver.gym
        search: TickSearch | None = None
        try:
            lap = tool.read_start(start, self.map_file)
            search = TickSearch(
                gym, lap, settings,
                should_stop=lambda: self.stopper() or time.monotonic() > until,
                on_find=recorder.find, on_note=lambda line: say(f"{line}."),
            )  # fmt: skip
            finish = search.check_start()
            result, _note = tool.run_tick(
                search, recorder, map_name=self.map_name, start_words=start_words, shown="",
                finish=finish, start_is_map_best=start_words == tool.MAP_BEST_WORDS, push=False,
            )  # fmt: skip
            return str(result)
        finally:
            if search is not None:
                search.close()
            tool.close_all(session, gyms)
            self.status()

    # ------------------------------------------------------------ the steps

    def step_brute(self, ai_lap: Path, ai_words: str) -> None:
        self.begin(1, "TICK's brute force from the AI's lap")
        settings = TickSearchSettings(workers=self.workers)
        self.tick_search(ai_lap, ai_words, settings, self.deadline("brute"))

    def step_beam(self) -> None:
        import beam_search

        self.begin(2, "the input beam on the map's best")
        setattr(beam_search, "say", relay)  # noqa: B010 (its lines into the panel's log)
        args = argparse.Namespace(
            map_uid=self.map_uid, run_name=self.run_name, inputs="", width=100, chunk=10,
            judge=100, rounds=3, minutes=self.minutes["beam"], workers=self.workers, from_s=0.0,
            seed=1, speed_weight=2.0, off_m=6.0, across=0.1, lead_slots=0, lead_tries=0,
            finish_ticks=0,
        )  # fmt: skip
        with passing_stop(self.stopper, self.root / beam_search.BEAM_FOLDER / tool.STOP_FILE):
            beam_search.run(args)
        self.status()

    def step_driven(self) -> Path | None:
        """The driven beam; its lap when it found one faster than the network's own."""

        import driven_beam

        self.begin(3, "the driven beam (the AI's network drives every try)")
        if not self.run_name:
            say("the driven beam needs the panel's run of this map; it is left out.")
            return None
        found = beam_driver(self.run_name)
        if found is None:
            say(f"the driven beam has no network to drive: run {self.run_name} has no fine-tuned "
                "lap driver and no QR-SAC champion; it is left out.")  # fmt: skip
            return None
        driver, driver_words = found
        say(f"the driven beam drives {driver_words}.")
        setattr(driven_beam, "say", relay)  # noqa: B010 (its lines into the panel's log)
        folder = self.root / driven_beam.FOLDER / DRIVEN_NAME
        began = time.time()
        args = argparse.Namespace(
            run=self.run_name, driver=str(driver), actions="", width=30, chunk=2, judge=20,
            rounds=3,
            minutes=self.minutes["driven"], workers=min(16, self.workers), from_s=0.0, seed=1,
            speed_weight=0.3, off_m=12.0, across=0.25, lead_slots=5, samples=2, finish_s=0.0,
            name=DRIVEN_NAME,
        )  # fmt: skip
        with passing_stop(self.stopper, folder / tool.STOP_FILE):
            code = driven_beam.run(args)
        self.status()
        lap = folder / tool.BEST_INPUTS
        with contextlib.suppress(OSError):
            if code == 0 and lap.stat().st_mtime >= began:
                return Path(lap)
        if code == 0:
            say("the driven beam found nothing faster than the network's own lap.")
        return None

    def step_follow(self, a_path: Path) -> None:
        self.begin(4, "path following (the driven lap on the best lap's path, ticks early)")
        until = self.deadline("follow")
        b_path = self.root / tool.BEST_INPUTS
        assert self.map_file is not None
        session, gyms, drivers = tool.open_drivers(self.map_file, 1)
        try:
            driver = drivers[0]
            a = tool.read_start(a_path, self.map_file)
            b = tool.read_start(b_path, self.map_file)
            b_finish = driver.drive(b, None, b.ticks - 1)
            if b_finish is None:
                say("the map's best does not finish in the simulator; path following is left out.")
                return
            a_states = driver.trace(a, a.ticks - 1)
            b_states = driver.trace(b, b.ticks - 1)
            profile = lead_profile(
                [state.position for state in a_states], [state.position for state in b_states]
            )
            plans = plan_follows(profile, b_finish // TICK_MS)
            if not plans:
                say("the driven lap is never two ticks ahead on the best lap's line; path "
                    "following is left out.")  # fmt: skip
                return
            furthest = max(profile, key=lambda point: point.lead)
            say(
                f"the driven lap is up to {furthest.lead:.1f} ticks ahead at "
                f"{furthest.tick * TICK_MS / 1000:.2f} s; following "
                + ", ".join(f"{p.lead} early from {p.start * TICK_MS / 1000:.2f} s" for p in plans)
                + "."
            )
            settings = FollowSettings(workers=self.workers)
            matcher = TickMatcher(gyms[0], b, settings, should_stop=self.stopper)
            tried = 0
            while not self.stopper():
                plan = plans[tried % len(plans)]
                seed = 1 + tried
                tried += 1
                count = len(step_ticks(plan, b_finish // TICK_MS, settings))
                left = until - time.monotonic() - FINISH_LAPS * FINISH_MINUTES * 60
                step_s = min(FollowSettings().step_s, left / max(1, count))
                if step_s < SLOWEST_STEP_S:
                    if tried == 1:
                        say("too little time is left for a follow (more --hours gives it "
                            "time); path following is left out.")  # fmt: skip
                    break
                settings = FollowSettings(workers=self.workers, step_s=step_s)
                matcher.settings = settings
                follow = PathFollow(
                    a, b, b_finish, matcher, driver, settings, should_stop=self.stopper,
                    on_step=self._said_step,
                )  # fmt: skip
                start_s = plan.start * TICK_MS / 1000
                say(f"follow {tried}: {plan.lead} ticks early from {start_s:.2f} s, {count} "
                    f"steps of {step_s:.0f} s.")  # fmt: skip
                laps = follow.run(plan, seed)
                if not laps:
                    say(f"follow {tried}: none of its laps finishes.")
                for number, step in enumerate(laps[:FINISH_LAPS], start=1):
                    if self.stopper():
                        break
                    path = self.root / "auto" / f"follow-{tried}-{number}.txt"
                    last = (step.finish_ms or 0) // TICK_MS + 5
                    tool.write_text(path, tool.input_text(step.lap, last))
                    self.tick_search(
                        path, f"path following ({plan.lead} ticks early), step lap {path.name}",
                        finish_search(self.workers),
                        min(until, time.monotonic() + FINISH_MINUTES * 60), driver=driver,
                    )  # fmt: skip
        finally:
            tool.close_all(session, gyms)
            self.status()

    def _said_step(self, step: StepLap) -> None:
        match = step.match
        where = (
            "" if match.distance_m is None
            else f" {match.distance_m:.2f} m, {match.rotation_deg:.1f} deg, "
            f"{match.velocity_mps:.2f} m/s from the best lap's state;"
        )  # fmt: skip
        finish = (
            "does not finish" if step.finish_ms is None
            else f"finishes in {step.finish_ms / 1000:.3f} s"
        )  # fmt: skip
        say(f"follow step to {step.b_tick * TICK_MS / 1000:.2f} s:{where} with the best lap's "
            f"inputs on, it {finish}.")  # fmt: skip

    def step_final(self) -> None:
        self.begin(5, "TICK's brute force on the map's best")
        self.tick_search(
            self.root / tool.BEST_INPUTS, tool.MAP_BEST_WORDS,
            TickSearchSettings(workers=self.workers), self.deadline("final"),
        )  # fmt: skip

    # ------------------------------------------------------------ all of it

    def run(self) -> int:
        for stop_file in self.stopper.files:
            stop_file.unlink(missing_ok=True)
        busy = tool.tick_users()
        if busy:
            not_started("TICK is in use by " + ", ".join(busy) + ". It only runs while the AI "
                        "is stopped.")  # fmt: skip
            return int(tool.EXIT_BUSY)
        self.map_name, self.map_file = tool.map_name_and_file(PROJECT_ROOT, self.map_uid)
        if self.map_file is None:
            not_started(f"no file of the map {self.map_name} was found.")
            return int(tool.EXIT_NO_LAP)
        ai = tool.ai_fastest_lap(PROJECT_ROOT, self.map_uid)
        if ai is None:
            not_started(f"no lap of the AI on {self.map_name} has its inputs kept. Train the "
                        "AI until it finishes a lap first.")  # fmt: skip
            return int(tool.EXIT_NO_LAP)
        if not tick_optimizer_available():
            not_started("it needs TICK's own brute force (tickgym 1.2 and TICK 3.5).")
            return int(tool.EXIT_FAILED)
        ai_path, ai_s, ai_words = ai
        before = map_best_ms(self.root)
        self.start_ms = min(round(ai_s * 1000), before) if before else round(ai_s * 1000)
        hours = float(self.args.hours)
        say(
            f"Auto TAS on {self.map_name} from {ai_words}, {ai_s:.3f} s"
            + ("" if before is None else f"; the map's best is {before / 1000:.3f} s")
            + f". Five steps in about {hours:g} hours, each ending sooner when it finds nothing "
            "more; Stop keeps what was found."
        )
        result = "error"
        try:
            self.step_brute(ai_path, ai_words)
            if not self.stopper():
                self.step_beam()
            driven = None if self.stopper() else self.step_driven()
            if driven is not None and not self.stopper() and map_best_ms(self.root):
                self.step_follow(driven)
            if not self.stopper():
                self.step_final()
            result = "stopped" if self.stopper() else "done"
        except TickUnavailable as exc:
            ended(f"{exc}: it needs TICK 3.5 or newer.")
            return int(tool.EXIT_FAILED)
        except BruteForceError as exc:
            ended(str(exc))
            return int(tool.EXIT_FAILED)
        except KeyboardInterrupt:
            result = "stopped"
        finally:
            self.step_words = ""
            self.step_number = 0
            self.status(running=False, result=result)
            for stop_file in self.stopper.files:
                stop_file.unlink(missing_ok=True)
        after = map_best_ms(self.root)
        if after is not None and (before is None or after < before):
            gained = (
                "" if before is None else f", {(before - after) / 1000:.3f} s faster than before"
            )
            say(f"Auto TAS {result}: the map's best is now {after / 1000:.3f} s{gained}. Send to "
                "TICK puts it in TICK.")  # fmt: skip
        else:
            say(f"Auto TAS {result}: nothing faster than the map's best"
                + ("" if after is None else f" ({after / 1000:.3f} s)") + ".")  # fmt: skip
        return 0


def run_auto(args: argparse.Namespace) -> int:
    return Auto(args).run()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="every TAS step in turn on a map")
    go.add_argument("--map-uid", required=True)
    go.add_argument("--run-name", default="", help="the panel's run of the map (the driven beam's)")
    go.add_argument("--hours", type=float, default=5.0, help="about how long all steps take")
    go.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args(argv)
    return run_auto(args)


if __name__ == "__main__":
    sys.exit(main())
