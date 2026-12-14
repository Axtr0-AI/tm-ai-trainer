"""Whole-lap beam search on a map in TICK's headless simulator
(src/tmrl_speedrun/beam_search.py). A TAS tool: what it finds is kept apart from the AI and
never trained on.

Starts from the same lap as the brute force: the faster of the map's brute-force best and
the AI's fastest kept lap, or a file given with --inputs. Only while nothing else of this
project uses TICK (it refuses to start otherwise). The panel does not know this tool: do
not press Start or Brute force while it runs.

Writes into runs/brute/<map uid>/beam/:
  best-inputs.txt   the fastest lap this search found (TICK input text, seed first)
  finds.jsonl       one line per faster lap
  status.json       where it stands (rewritten every few seconds)
  stop              write this file to stop it: it ends and keeps what it found
A lap faster than the map's brute-force best also becomes that best (runs/brute/<map uid>/
best-inputs.txt and best.json), so the panel's Brute force starts from it next time.

    python tools/beam_search.py run --map-uid UID [--run-name RUN] [--inputs FILE]
        [--width 100] [--chunk 10] [--judge 100] [--rounds 3] [--minutes 0]
        [--workers N] [--from-s 0] [--seed 1] [--speed-weight 2.0] [--off-m 6]
        [--across 0.1] [--lead-slots 0] [--lead-tries 0] [--finish-ticks 0]
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tmrl_speedrun.beam_search import BeamProgress, BeamSearch, BeamSettings  # noqa: E402
from tmrl_speedrun.brute_force import TICK_MS, BruteForceError, Find, input_text  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "brute_force_tool", PROJECT_ROOT / "tools" / "brute_force.py"
)
assert _spec is not None and _spec.loader is not None
tool = sys.modules.get(_spec.name) or importlib.util.module_from_spec(_spec)
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = tool
    _spec.loader.exec_module(tool)

BEAM_FOLDER = "beam"
SAY_EVERY_TICKS = 100  # a progress line for every second of the lap the beam gets through


def say(line: str) -> None:
    print(time.strftime("%H:%M:%S"), line, file=sys.stderr, flush=True)


class Keeper:
    """Writes what the search finds and how it stands."""

    def __init__(
        self, root: Path, *, map_uid: str, map_name: str, run_name: str, start_words: str
    ) -> None:
        self.root = root  # runs/brute/<map uid>
        self.folder = root / BEAM_FOLDER
        self.folder.mkdir(parents=True, exist_ok=True)
        self.map_uid = map_uid
        self.map_name = map_name
        self.run_name = run_name
        self.start_words = start_words
        self.started_utc = tool.utc_now()
        self.progress: BeamProgress | None = None
        self.settings: dict[str, Any] = {}
        self.last_status = 0.0
        self.said_tick = -SAY_EVERY_TICKS

    def find(self, find: Find) -> None:
        progress = self.progress
        start_ms = progress.start_ms if progress else find.finish_ms
        low, high = find.window
        say(
            f"Beam search: {find.finish_ms / 1000:.3f} s ({(start_ms - find.finish_ms) / 1000:.3f}"
            f" s faster than the start lap's {start_ms / 1000:.3f} s), the last change at "
            f"{low * TICK_MS / 1000:.2f}-{(high + 1) * TICK_MS / 1000:.2f} s, after "
            f"{find.tries:,} tries; it finishes in the same time from the race start."
        )
        text = input_text(find.lap, find.finish_ms // TICK_MS + 5)
        tool.write_text(self.folder / tool.BEST_INPUTS, text)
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
                "seed": find.lap.seed, "engine": "beam search (tools/beam_search.py)",
                "note": "A searched list of inputs (TAS), not the AI. Simulator time.",
            },
        )  # fmt: skip
        say(f"Beam search: {find.finish_ms / 1000:.3f} s is now the map's brute-force best.")

    def status(self, *, force: bool = False, running: bool = True, result: str = "") -> None:
        now = time.monotonic()
        if not force and now - self.last_status < tool.STATUS_EVERY_S:
            return
        self.last_status = now
        data: dict[str, Any] = {
            "running": running, "pid": os.getpid(), "map_uid": self.map_uid,
            "map_name": self.map_name, "run": self.run_name, "from": self.start_words,
            "started_utc": self.started_utc, "updated_utc": tool.utc_now(), "result": result,
            "settings": self.settings,
        }  # fmt: skip
        progress = self.progress
        if progress is not None:
            data.update({
                "start_ms": progress.start_ms, "best_ms": progress.best_ms,
                "round": progress.round, "at_s": round(progress.tick * TICK_MS / 1000, 2),
                "runs": progress.width, "tries": progress.tries,
                "tries_per_s": round(progress.tries_per_second(), 1),
                "finds": progress.finds, "mismatches": progress.mismatches,
                "lead_ticks": progress.lead_ticks, "start_lap_mark": progress.pure_mark,
                "finished_tries": progress.finished,
            })  # fmt: skip
        with contextlib.suppress(OSError):
            tool.write_json(self.folder / tool.STATUS_FILE, data)

    def on_progress(self, progress: BeamProgress) -> None:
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
                f"Beam round {progress.round} at {progress.tick * TICK_MS / 1000:.1f} s: "
                f"{progress.width} runs, best mark {lead} ticks (the start lap's own {own}), "
                f"furthest ahead {ahead} ticks, "
                f"{progress.tries:,} tries ({progress.tries_per_second():,.0f}/s), "
                f"{progress.finished:,} finished this round, best {progress.best_ms / 1000:.3f} s."
            )


def run(args: argparse.Namespace) -> int:
    project_root = PROJECT_ROOT
    map_uid = args.map_uid
    busy = tool.tick_users()
    if busy:
        say("Beam search not started: TICK is in use by " + ", ".join(busy) + ".")
        return tool.EXIT_BUSY
    map_name, map_file = tool.map_name_and_file(project_root, map_uid)
    if map_file is None:
        say(f"Beam search not started: no file of the map {map_name} was found.")
        return tool.EXIT_NO_LAP
    start = tool.starting_lap(project_root, map_uid, Path(args.inputs) if args.inputs else None)
    if start is None:
        say(f"Beam search not started: no finished lap on {map_name} has its inputs kept.")
        return tool.EXIT_NO_LAP
    start_path, _start_s, start_words = start
    root = tool.brute_root(project_root, map_uid)
    keeper = Keeper(
        root, map_uid=map_uid, map_name=map_name, run_name=args.run_name or "",
        start_words=start_words,
    )  # fmt: skip
    stop_file = keeper.folder / tool.STOP_FILE
    began = time.time()
    deadline = time.monotonic() + args.minutes * 60 if args.minutes > 0 else None

    def should_stop() -> bool:
        with contextlib.suppress(OSError):
            if stop_file.stat().st_mtime >= began:  # an older one is left from before
                return True
        return deadline is not None and time.monotonic() > deadline

    session = None
    gyms: list[Any] = []
    search: BeamSearch | None = None
    result = "error"
    try:
        lap = tool.read_start(start_path, map_file)
        session, gyms, drivers = tool.open_drivers(map_file, args.workers)
        width = args.width
        limit = int(getattr(getattr(gyms[0], "info", None), "max_snapshots_per_session", 0) or 0)
        if limit and 2 * width + 4 > limit:
            width = max(1, (limit - 4) // 2)
            say(f"Beam search: the simulator holds {limit} saved races; {width} runs are kept.")
        settings = BeamSettings(
            width=width, chunk_ticks=args.chunk, judge_ticks=args.judge,
            from_tick=round(args.from_s * 1000 / TICK_MS), seed=args.seed,
            speed_weight_s=args.speed_weight, off_m=args.off_m, across_share=args.across,
            lead_slots=args.lead_slots, lead_tries=args.lead_tries,
            finish_judged_ticks=args.finish_ticks,
        )  # fmt: skip
        keeper.settings = {
            "width": width, "chunk_ticks": args.chunk, "judge_ticks": args.judge,
            "rounds": args.rounds, "from_s": args.from_s, "seed": args.seed,
            "speed_weight_s": args.speed_weight, "off_m": args.off_m, "across": args.across,
            "lead_slots": args.lead_slots, "lead_tries": args.lead_tries,
            "finish_ticks": args.finish_ticks,
            "gyms": len(drivers), "snapshot_limit": limit,
        }  # fmt: skip
        search = BeamSearch(
            drivers, lap, settings, should_stop=should_stop, on_find=keeper.find,
            on_progress=keeper.on_progress, on_note=lambda line: say(f"Beam search: {line}."),
        )  # fmt: skip
        finish = search.check_start()
        keeper.progress = search.progress
        say(
            f"Beam search on {map_name}: from {start_words}, {finish / 1000:.3f} s in the "
            f"simulator, {len(drivers)} gyms, {width} runs kept after every "
            f"{args.chunk * TICK_MS} ms stretch, tries judged {args.judge * TICK_MS / 1000:.1f} s "
            f"on; up to {args.rounds} rounds over the lap."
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
            f"Beam search {words.get(result, result)}: {note}, after {progress.tries:,} tries "
            f"in {progress.round} round(s); {progress.mismatches} laps did not finish the "
            "same from the race start."
        )
        return 0
    except BruteForceError as exc:
        say(f"Beam search ended: {exc}")
        return tool.EXIT_FAILED
    except KeyboardInterrupt:
        result = "stopped"
        return 0
    finally:
        if search is not None:
            search.close()
        tool.close_all(session, gyms)
        keeper.status(force=True, running=False, result=result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="search a map's lap")
    go.add_argument("--map-uid", required=True)
    go.add_argument("--run-name", default="")
    go.add_argument("--inputs", default="", help="start from this file instead")
    go.add_argument("--width", type=int, default=100, help="runs kept after each stretch")
    go.add_argument("--chunk", type=int, default=10, help="ticks in a stretch (10 ms each)")
    go.add_argument("--judge", type=int, default=100, help="ticks after a stretch a try is judged")
    go.add_argument("--rounds", type=int, default=3, help="rounds over the whole lap at most")
    go.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0: never)")
    go.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    go.add_argument("--from-s", type=float, default=0.0, help="search from this time on")
    go.add_argument("--seed", type=int, default=1, help="for the random tries")
    go.add_argument(
        "--speed-weight",
        type=float,
        default=2.0,
        help="seconds of extra speed a try's mark counts (0: only how far along it is)",
    )
    go.add_argument(
        "--off-m", type=float, default=6.0, help="metres off the start lap's path a car may be"
    )
    go.add_argument(
        "--across", type=float, default=0.1, help="share of its speed a car may have across it"
    )
    go.add_argument("--lead-slots", type=int, default=0, help="runs kept for being furthest ahead")
    go.add_argument(
        "--lead-tries", type=int, default=0, help="more, bigger tries for each of those runs"
    )
    go.add_argument(
        "--finish-ticks",
        type=int,
        default=0,
        help="only this close to the finish are tries judged by it (0: once it is in reach)",
    )
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
