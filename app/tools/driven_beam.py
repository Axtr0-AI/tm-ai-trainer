"""Whole-lap beam search where the AI's own network drives every try, in TICK's headless
simulator (src/tmrl_speedrun/driven_beam.py). A TAS tool: what it finds is kept apart from
the AI and never trained on.

Starts from the network's own lap from the standard start (the driver given, or the fastest
lap driver the polish kept for the run), or from a lap this tool found before (--actions).
Only while nothing else of this project uses TICK (it refuses to start otherwise). The panel
does not know this tool: do not press Start or Brute force while it runs.

Writes into runs/brute/<map uid>/driven/ (or driven/<name>/ with --name, so that two
searches can run side by side, each on its own simulator session):
  best-inputs.txt   the fastest lap found (TICK input text, seed first)
  best-actions.json what the network side asked for in that lap, decision by decision
                    (--actions starts a later search from it)
  finds.jsonl       one line per faster lap
  status.json       where it stands (rewritten every few seconds)
  stop              write this file to stop it: it ends and keeps what it found
A lap faster than the map's brute-force best also becomes that best (runs/brute/<map uid>/
best-inputs.txt and best.json), so the panel's Brute force starts from it next time.

    python tools/driven_beam.py run --run RUN [--driver FILE] [--actions FILE]
        [--width 30] [--chunk 2] [--judge 20] [--rounds 3] [--minutes 0] [--workers 16]
        [--from-s 0] [--seed 1] [--speed-weight 0.3] [--off-m 12] [--across 0.25]
        [--lead-slots 5] [--samples 2] [--finish-s 0] [--name NAME]
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from tmrl_speedrun.brute_force import (  # noqa: E402
    TICK_MS,
    BruteForceError,
    CarState,
    TickDriver,
    input_text,
)
from tmrl_speedrun.driven_beam import (  # noqa: E402
    CarStep,
    DrivenBeam,
    DrivenFind,
    DrivenProgress,
    DrivenSettings,
    Inputs,
    lap_inputs,
)

_spec = importlib.util.spec_from_file_location(
    "brute_force_tool", PROJECT_ROOT / "tools" / "brute_force.py"
)
assert _spec is not None and _spec.loader is not None
tool = sys.modules.get(_spec.name) or importlib.util.module_from_spec(_spec)
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = tool
    _spec.loader.exec_module(tool)

FOLDER = "driven"
BEST_ACTIONS = "best-actions.json"
SAY_EVERY_TICKS = 100  # a progress line for every second of the lap the beam gets through
ENGINE = "driven beam search (tools/driven_beam.py)"


def say(line: str) -> None:
    print(time.strftime("%H:%M:%S"), line, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- cars in the simulator


class _Recorder:
    """A gym that remembers what the last decision sent it."""

    def __init__(self, gym: Any) -> None:
        self._gym = gym
        self.last: Inputs | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._gym, name)

    def step(self, ticks: int, *args: Any, **kwargs: Any) -> Any:
        if "steer" in kwargs:
            self.last = (
                int(ticks), int(kwargs["steer"]), bool(kwargs["accelerate"]),
                bool(kwargs["brake"]),
            )  # fmt: skip
        return self._gym.step(ticks, *args, **kwargs)


class _Lent:
    """The search's one simulator session, lent to every car's environment: each connects
    its own gym on it (a point one saves, another can drive on from), and an environment
    closing it leaves it open; the tool closes it once at the end."""

    def __init__(self, session: Any) -> None:
        self.session = session
        self.id = session.id
        self.made: list[_Recorder] = []

    def connect(self, *args: Any) -> _Recorder:
        gym = _Recorder(self.session.connect(*args))
        self.made.append(gym)
        return gym

    def close(self) -> None:
        pass


class _Lender:
    """Stands in for a tickgym client: every map it opens is the lent session."""

    def __init__(self, lent: _Lent) -> None:
        self.lent = lent

    def open_map(self, _path: Any) -> _Lent:
        return self.lent


class GymCar:
    """A car of the search: the run's own environment (what the network sees, decision by
    decision, as in training), on a gym of the shared session."""

    def __init__(self, environment: Any, gym: _Recorder, seed: int) -> None:
        from tmrl_speedrun.types import Action

        self.environment = environment
        self.gym = gym
        self.seed = seed
        self._action = Action
        self._raw = TickDriver(gym)
        self._last: Any = None

    def reset(self) -> np.ndarray:
        self._last = self.environment.reset()
        return np.asarray(self._last.observation, dtype=np.float32)

    def restore(self, point: Any) -> np.ndarray:
        self._last = self.environment.restore_point(point)
        return np.asarray(self._last.observation, dtype=np.float32)

    def step(self, action: np.ndarray) -> CarStep:
        result = self.environment.step(self._action(*(float(value) for value in action[:3])))
        self._last = result
        frame = result.frame
        finish = int(frame.race_time_ms) if frame.finished else None
        state = CarState(
            finish, tuple(frame.position), float(frame.speed_mps), int(frame.checkpoint_count),
            tuple(frame.velocity),
        )  # fmt: skip
        sent = self.gym.last
        assert sent is not None
        ended = bool(result.terminated or result.truncated)
        return CarStep(np.asarray(result.observation, dtype=np.float32), state, ended, sent)

    def save(self) -> Any:
        return self.environment.save_point(self._last)

    def drop(self, point: Any) -> None:
        with contextlib.suppress(Exception):  # a point the session lost is gone anyway
            self.environment.discard_point(point)

    def replay(self, inputs: Sequence[Inputs]) -> int | None:
        lap = lap_inputs(inputs, self.seed, extra_ticks=5)
        return self._raw.drive(lap, None, lap.ticks - 1)

    def trace(self, inputs: Sequence[Inputs]) -> list[CarState]:
        lap = lap_inputs(inputs, self.seed, extra_ticks=5)
        return self._raw.trace(lap, lap.ticks - 1)


def fastest_lap_driver(run: str) -> Path | None:
    """The lap driver the polish kept for the run whose lap is fastest."""

    best: tuple[int, Path] | None = None
    for record in (PROJECT_ROOT / "runs" / "polish" / "auto" / run).glob("*/lap/lap.json"):
        with contextlib.suppress(OSError, ValueError):
            finish = json.loads(record.read_text(encoding="utf-8")).get("finish_ms")
            driver = record.parent / "lap-driver.pt"
            if isinstance(finish, int) and driver.is_file() and (best is None or finish < best[0]):
                best = (finish, driver)
    return None if best is None else best[1]


def open_cars(run: str, driver: Path, workers: int) -> tuple[Any, list[GymCar], Any, Any, str]:
    """The run's map in one simulator session, ``workers`` cars on it, and the network:
    (session, cars, policy, track, map file)."""

    import tickgym
    import torch

    torch.set_num_threads(1)
    from compare_drivers import actor_state, driver_settings, run_setup
    from train_forever import load_run_config

    from tmrl_speedrun.forever_training import _new_learner
    from tmrl_speedrun.shared_learner import observation_dim_for
    from tmrl_speedrun.tick_maps import open_gym_map
    from tmrl_speedrun.tickgym_environment import TickGymEnvironment, TickGymSettings
    from tmrl_speedrun.tracks import read_track

    if driver_settings(driver) is not None:
        raise BruteForceError(f"{driver} is an IQN driver; this tool drives QR-SAC drivers only")
    _root, config_name, backend_raw, track_name = run_setup(run)
    track = None if track_name is None else read_track(PROJECT_ROOT / "tracks", track_name)
    config = load_run_config(PROJECT_ROOT / config_name, track)
    backend = TickGymSettings.from_json(backend_raw)
    learner = _new_learner(config, observation_dim_for(config, backend.sight), backend.network)
    learner.actor.load_state_dict(actor_state(driver))
    learner.actor.eval()
    actor = learner.actor

    def policy(observations: np.ndarray, deterministic: bool) -> np.ndarray:
        with torch.inference_mode():
            tensor = torch.as_tensor(np.asarray(observations, dtype=np.float32))
            actions, _ = actor.sample(tensor, deterministic=deterministic)
        return actions.numpy().astype(np.float64)

    try:
        session = open_gym_map(tickgym.Client(), backend.map_path)
    except tickgym.TickError as exc:
        hint = " Start TICK and try again." if getattr(exc, "code", None) == "unreachable" else ""
        raise BruteForceError(f"TICK could not open the map: {exc}.{hint}") from exc
    lent = _Lent(session)
    cars: list[GymCar] = []
    try:
        for _ in range(max(1, workers)):
            # No kill blocks and no fall rule: a TAS drives the plain map.
            environment = TickGymEnvironment(
                config, backend, client=_Lender(lent), best_lap_dir=None, log=lambda _text: None
            )
            try:
                environment.start()
            except tickgym.TickError:
                if not cars:
                    raise
                break
            cars.append(GymCar(environment, lent.made[-1], backend.seed))
    except BaseException:
        close_cars(session, cars)
        raise
    return session, cars, policy, track, str(backend.map_path)


def close_cars(session: Any, cars: Sequence[GymCar]) -> None:
    for car in cars:
        with contextlib.suppress(Exception):
            car.environment.close()
    if session is not None:
        with contextlib.suppress(Exception):
            session.close()


# ---------------------------------------------------------------- what it keeps


class Keeper:
    """Writes what the search finds and how it stands."""

    def __init__(
        self, root: Path, *, map_uid: str, map_name: str, run_name: str, start_words: str,
        driver: str, name: str = "",
    ) -> None:  # fmt: skip
        self.root = root  # runs/brute/<map uid>
        self.folder = root / FOLDER / name if name else root / FOLDER
        self.folder.mkdir(parents=True, exist_ok=True)
        self.map_uid = map_uid
        self.map_name = map_name
        self.run_name = run_name
        self.start_words = start_words
        self.driver = driver
        self.started_utc = tool.utc_now()
        self.progress: DrivenProgress | None = None
        self.settings: dict[str, Any] = {}
        self.last_status = 0.0
        self.said_tick = -SAY_EVERY_TICKS

    def find(self, find: DrivenFind) -> None:
        progress = self.progress
        start_ms = progress.start_ms if progress else find.finish_ms
        low, high = find.window
        say(
            f"Driven beam: {find.finish_ms / 1000:.3f} s ({(start_ms - find.finish_ms) / 1000:.3f}"
            f" s faster than the start lap's {start_ms / 1000:.3f} s), parted at "
            f"{low * TICK_MS / 1000:.2f}-{(high + 1) * TICK_MS / 1000:.2f} s, after "
            f"{find.tries:,} tries; it finishes in the same time from the race start."
        )
        text = input_text(find.lap, find.finish_ms // TICK_MS + 5)
        tool.write_text(self.folder / tool.BEST_INPUTS, text)
        tool.write_text(self.folder / f"lap-{find.finish_ms / 1000:.3f}s.txt", text)
        tool.write_json(
            self.folder / BEST_ACTIONS,
            {
                "finish_ms": find.finish_ms, "run": self.run_name, "driver": self.driver,
                "actions": [[round(float(v), 7) for v in row] for row in find.actions],
            },
        )  # fmt: skip
        line = {
            "time_utc": tool.utc_now(), "finish_ms": find.finish_ms, "start_ms": start_ms,
            "window_s": [low * TICK_MS / 1000, (high + 1) * TICK_MS / 1000],
            "tries": find.tries, "from": self.start_words,
            "round": progress.round if progress else 1,
        }  # fmt: skip
        with (
            contextlib.suppress(OSError),
            (self.folder / tool.FINDS_LOG).open("a", encoding="utf-8") as handle,
        ):
            handle.write(json.dumps(line) + "\n")
        kept = tool.read_json(self.root / tool.BEST_RECORD).get("finish_ms")
        if (
            isinstance(kept, int)
            and (self.root / tool.BEST_INPUTS).is_file()
            and find.finish_ms >= kept
        ):
            return  # the map's brute-force best is as fast or faster
        tool.write_text(self.root / tool.BEST_INPUTS, text)
        tool.write_json(
            self.root / tool.BEST_RECORD,
            {
                "map_uid": self.map_uid, "map_name": self.map_name,
                "finish_ms": find.finish_ms, "start_ms": start_ms, "from": self.start_words,
                "run": self.run_name, "found_utc": tool.utc_now(), "tries": find.tries,
                "seed": find.lap.seed, "engine": ENGINE,
                "note": "A searched list of inputs (TAS), not the AI. Simulator time.",
            },
        )  # fmt: skip
        say(f"Driven beam: {find.finish_ms / 1000:.3f} s is now the map's brute-force best.")

    def status(self, *, force: bool = False, running: bool = True, result: str = "") -> None:
        now = time.monotonic()
        if not force and now - self.last_status < tool.STATUS_EVERY_S:
            return
        self.last_status = now
        data: dict[str, Any] = {
            "running": running, "pid": os.getpid(), "map_uid": self.map_uid,
            "map_name": self.map_name, "run": self.run_name, "from": self.start_words,
            "driver": self.driver, "started_utc": self.started_utc,
            "updated_utc": tool.utc_now(), "result": result, "settings": self.settings,
        }  # fmt: skip
        progress = self.progress
        if progress is not None:
            data.update({
                "start_ms": progress.start_ms, "best_ms": progress.best_ms,
                "round": progress.round, "at_s": round(progress.tick * TICK_MS / 1000, 2),
                "runs": progress.width, "tries": progress.tries,
                "tries_per_s": round(progress.tries_per_second(), 1),
                "decisions_per_s": round(progress.decisions_per_second(), 1),
                "finds": progress.finds, "mismatches": progress.mismatches,
                "lead_ticks": progress.lead_ticks, "ahead_ticks": progress.ahead_ticks,
                "start_lap_mark": progress.pure_mark, "finished_tries": progress.finished,
            })  # fmt: skip
        with contextlib.suppress(OSError):
            tool.write_json(self.folder / tool.STATUS_FILE, data)

    def on_progress(self, progress: DrivenProgress) -> None:
        self.progress = progress
        self.status()
        if progress.tick < self.said_tick:  # a new round
            self.said_tick = -SAY_EVERY_TICKS
        if progress.tick - self.said_tick >= SAY_EVERY_TICKS:
            self.said_tick = progress.tick
            lead = "none" if progress.lead_ticks is None else f"{progress.lead_ticks:+.2f}"
            own = "none" if progress.pure_mark is None else f"{progress.pure_mark:+.2f}"
            ahead = "none" if progress.ahead_ticks is None else f"{progress.ahead_ticks:+.2f}"
            say(
                f"Driven beam round {progress.round} at {(progress.tick + 1) * TICK_MS / 1000:.1f}"
                f" s: {progress.width} runs, best mark {lead} ticks (the start lap's own {own}), "
                f"furthest ahead {ahead} ticks, {progress.tries:,} tries "
                f"({progress.decisions_per_second():,.0f} decisions/s), "
                f"{progress.finished:,} finished this round, best {progress.best_ms / 1000:.3f} s."
            )


def read_actions(path: Path) -> np.ndarray:
    raw = json.loads(path.read_text(encoding="utf-8"))
    actions = np.asarray(raw["actions"] if isinstance(raw, dict) else raw, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 3 or not len(actions):
        raise BruteForceError(f"{path} holds no actions (rows of steering, gas, brake)")
    return actions


def run(args: argparse.Namespace) -> int:
    from compare_drivers import run_setup

    from tmrl_speedrun.tracks import read_track

    busy = tool.tick_users()
    if busy:
        say("Driven beam not started: TICK is in use by " + ", ".join(busy) + ".")
        return tool.EXIT_BUSY
    _root, _config, _backend, track_name = run_setup(args.run)
    if track_name is None:
        say(f"Driven beam not started: run {args.run} has no track, so no map to file finds under.")
        return tool.EXIT_NO_LAP
    map_uid = read_track(PROJECT_ROOT / "tracks", track_name).map_uid
    map_name, _map_file = tool.map_name_and_file(PROJECT_ROOT, map_uid)
    driver = Path(args.driver) if args.driver else fastest_lap_driver(args.run)
    if driver is None or not driver.is_file():
        say(f"Driven beam not started: no driver for {args.run} (give one with --driver).")
        return tool.EXIT_NO_LAP
    anchor = read_actions(Path(args.actions)) if args.actions else None
    start_words = (
        f"the lap in {Path(args.actions).name}" if anchor is not None
        else f"the network's own lap ({driver.parent.parent.name})"
    )  # fmt: skip
    root = tool.brute_root(PROJECT_ROOT, map_uid)
    keeper = Keeper(
        root, map_uid=map_uid, map_name=map_name, run_name=args.run, start_words=start_words,
        driver=str(driver), name=args.name,
    )  # fmt: skip
    stop_file = keeper.folder / tool.STOP_FILE
    began = time.time()
    deadline = time.monotonic() + args.minutes * 60 if args.minutes > 0 else None

    def should_stop() -> bool:
        with contextlib.suppress(OSError):
            if stop_file.stat().st_mtime >= began:  # an older one is left from before
                return True
        return deadline is not None and time.monotonic() > deadline

    import torch

    torch.manual_seed(args.seed)
    session = None
    cars: list[GymCar] = []
    search: DrivenBeam | None = None
    result = "error"
    try:
        session, cars, policy, _track, _map_path = open_cars(args.run, driver, args.workers)
        width = args.width
        info = getattr(cars[0].gym, "info", None)
        limit = int(getattr(info, "max_snapshots_per_session", 0) or 0)
        if limit and 2 * width + 4 > limit:
            width = max(1, (limit - 4) // 2)
            say(f"Driven beam: the simulator holds {limit} saved races; {width} runs are kept.")
        tps = cars[0].environment.ticks_per_step
        settings = DrivenSettings(
            width=width, chunk=args.chunk, judge=args.judge, speed_weight_s=args.speed_weight,
            off_m=args.off_m, across_share=args.across, lead_slots=args.lead_slots,
            samples=args.samples, from_decision=round(args.from_s * 1000 / (TICK_MS * tps)),
            seed=args.seed, finish_s=args.finish_s,
        )  # fmt: skip
        keeper.settings = {
            "width": width, "chunk": args.chunk, "judge": args.judge, "rounds": args.rounds,
            "from_s": args.from_s, "seed": args.seed, "speed_weight_s": args.speed_weight,
            "off_m": args.off_m, "across": args.across, "lead_slots": args.lead_slots,
            "samples": args.samples, "finish_s": args.finish_s, "gyms": len(cars),
            "snapshot_limit": limit, "ticks_per_decision": tps,
        }  # fmt: skip
        search = DrivenBeam(
            cars, policy, settings, seed=cars[0].seed, ticks_per_decision=tps, anchor=anchor,
            should_stop=should_stop, on_find=keeper.find, on_progress=keeper.on_progress,
            on_note=lambda line: say(f"Driven beam: {line}."),
        )  # fmt: skip
        finish = search.check_start()
        keeper.progress = search.progress
        say(
            f"Driven beam on {map_name}: from {start_words}, {finish / 1000:.3f} s in the "
            f"simulator, {len(cars)} gyms, {width} runs kept after every "
            f"{args.chunk * tps * TICK_MS} ms stretch, tries judged "
            f"{args.judge * tps * TICK_MS / 1000:.1f} s on with the network driving; up to "
            f"{args.rounds} rounds over the lap."
        )
        keeper.status(force=True)
        result = search.run(args.rounds)
        progress = search.progress
        gained = (progress.start_ms - progress.best_ms) / 1000
        note = (
            f"{progress.best_ms / 1000:.3f} s, {gained:.3f} s faster than the start lap"
            if gained > 0
            else f"nothing faster than the start lap's {progress.start_ms / 1000:.3f} s"
        )
        words = {"stopped": "stopped", "dry": "done (a round found nothing)", "done": "done"}
        say(
            f"Driven beam {words.get(result, result)}: {note}, after {progress.tries:,} tries "
            f"in {progress.round} round(s); {progress.mismatches} laps did not finish the "
            "same from the race start."
        )
        return 0
    except BruteForceError as exc:
        say(f"Driven beam ended: {exc}")
        return tool.EXIT_FAILED
    except KeyboardInterrupt:
        result = "stopped"
        return 0
    finally:
        if search is not None:
            search.close()
        close_cars(session, cars)
        keeper.status(force=True, running=False, result=result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="search a run's map with its network driving")
    go.add_argument("--run", required=True, help="the league whose map, recipe and network")
    go.add_argument("--driver", default="", help="the network (default: the fastest lap driver)")
    go.add_argument("--actions", default="", help="start from this best-actions.json")
    go.add_argument("--width", type=int, default=30, help="runs kept after each stretch")
    go.add_argument("--chunk", type=int, default=2, help="decisions in a stretch (50 ms each)")
    go.add_argument("--judge", type=int, default=20, help="decisions driven before judging")
    go.add_argument("--rounds", type=int, default=3, help="rounds over the whole lap at most")
    go.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0: never)")
    go.add_argument("--workers", type=int, default=16, help="gyms (cars) on the session")
    go.add_argument("--from-s", type=float, default=0.0, help="search from this time on")
    go.add_argument("--seed", type=int, default=1, help="for the random tries")
    go.add_argument("--speed-weight", type=float, default=0.3,
                    help="seconds of extra speed a try's mark counts")  # fmt: skip
    go.add_argument("--off-m", type=float, default=12.0,
                    help="metres off the start lap's path a car may be")  # fmt: skip
    go.add_argument("--across", type=float, default=0.25,
                    help="share of its speed a car may have across it")  # fmt: skip
    go.add_argument("--lead-slots", type=int, default=5, help="runs kept for being furthest ahead")
    go.add_argument("--samples", type=int, default=2,
                    help="tries with the network's own random choices")  # fmt: skip
    go.add_argument("--finish-s", type=float, default=0.0,
                    help="this close to the finish, tries are driven to it and judged by it, "
                    "some holding their wheel")  # fmt: skip
    go.add_argument("--name", default="", help="its own folder under driven/ (side by side)")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
