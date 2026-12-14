#!/usr/bin/env python3
"""Link this PC to the web panel: send it what the control panel shows, and do what it asks.

Start it with PANEL_LINK.cmd (Linux: bash panel_link.sh). The first time it shows a short
code; type the code on the website (My PCs -> Link a PC) while signed in, and this PC is
yours there. After that it connects by itself every time it is started, and keeps trying
when the internet drops.

It connects OUT to the website; nothing on this PC is opened to the internet. The website
can ask for exactly four things, and each is done the way the control panel does it:

    start training    the run chosen in the panel's settings, with its stop rules
    stop              the safe stop: controls released, everything saved
    play champion     as the panel's Play champion button
    change a setting  one of the settings this helper has listed, within its limits

Anything else the website sends is ignored. The link token lives in Windows' Credential
Manager, not in a file. ``--dry-run`` shows and answers everything but starts, stops and
saves nothing.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tmrl_speedrun.forever_league import EXIT_INTERRUPTED  # noqa: E402
from tmrl_speedrun.forever_training import NONFINISH_SCORE_MS  # noqa: E402
from tmrl_speedrun.kill_blocks import block_corners, read_line_points  # noqa: E402
from tmrl_speedrun.panel_lap import read_lap  # noqa: E402
from tmrl_speedrun.panel_link import (  # noqa: E402
    NEW_RUNS_PER_HOUR,
    STATUS_EVERY_S,
    UNLINKED_HERE,
    Command,
    EventWatch,
    History,
    Link,
    LinkError,
    Message,
    RunFacts,
    TokenStore,
    charts_message,
    event_message,
    lap_message,
    maps_message,
    nonfinish_score_ms,
    pair,
    read_history,
    result_message,
    setting,
    settings_message,
    site_origin,
    status_message,
    tests_message,
    valid_setting_value,
)
from tmrl_speedrun.panel_queues import scan_queues  # noqa: E402
from tmrl_speedrun.panel_records import (  # noqa: E402
    IMPROVING_WITHIN_MIN,
    STUCK_AFTER_MIN,
    ago_words,
    fastest_lap_from_start_s,
    furthest_tile,
    map_records,
    read_furthest_record,
    scan_runs,
)

LINK_FILE = PROJECT_ROOT / "runs" / "forever" / "panel-link.json"  # the site's address only
HEAVY_EVERY_S = 30.0  # charts, the lap, the settings: looked at this often, sent when changed
TESTS_EVERY_S = 60.0
MAPS_EVERY_S = 300.0
HISTORY_EVERY_S = 60.0
STDERR_FILE = "panel-link-stderr.log"
# The helper runs below normal priority so it never takes time from training. Windows
# hands a low priority down to what such a program starts, so training it starts is given
# normal priority by name.
NORMAL_PRIORITY_CLASS = 0x00000020


def load_panel() -> Any:
    """The control panel's own module: its settings, its runs and how it starts training."""

    spec = importlib.util.spec_from_file_location(
        "forever_control_panel", PROJECT_ROOT / "tools" / "forever_control_panel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def stamp(path: Path) -> tuple[int, int] | None:
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_mtime_ns, found.st_size


def lap_seconds(value_ms: Any, nonfinish_ms: float = NONFINISH_SCORE_MS) -> float | None:
    """A lap time in seconds; None for no time or a score of a lap not finished (the run's
    own ``nonfinish_ms``: a long map's finished laps take more than two minutes)."""

    if isinstance(value_ms, bool) or not isinstance(value_ms, (int, float)):
        return None
    return value_ms / 1000 if 0 < value_ms < nonfinish_ms else None


def duration(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)) or seconds < 0:
        return "-"
    minutes = int(seconds // 60)
    return f"{minutes // 60} h {minutes % 60:02d} m" if minutes >= 60 else f"{minutes} min"


# The settings the website may change, as (group, key, words, kind). Limits come from the
# panel's own table; the choices of the three "choice" settings are worked out when asked.
SETTINGS = (
    ("Training session", "stop_mode", "Stop training", "choice"),
    ("Training session", "stop_laps", "Laps before it stops (when set to laps)", "int"),
    ("Training session", "stop_minutes", "Minutes before it stops (when set to minutes)", "int"),
    ("Training session", "stop_at_pb", "Also stop when the champion beats my best", "bool"),
    ("Training session", "polish_when_stalled", "Fine-tune when a league stalls", "bool"),
    ("Training session", "polish_stall_minutes", "Minutes stalled before fine-tuning", "int"),
    ("Your best", "pb_seconds", "Your best time on this map, in seconds", "float"),
    ("Champion testing", "eval_every", "Test against the champion every (training laps)", "int"),
    ("Champion testing", "laps_per_side", "Test laps per driver", "int"),
    ("Champion testing", "promote_margin_ms", "Promote only if faster by (ms)", "int"),
    ("Champion testing", "rollback_after", "Roll back after tests without a win", "int"),
    ("Champion play", "play_laps", "Laps to drive (0 = until stopped)", "int"),
    ("Map and run", "track", "Map", "choice"),
    ("Map and run", "run_name", "Run (the last choice is a new run)", "choice"),
    ("Map and run", "follow_game_map", "Follow the map I am on in the game", "bool"),
    ("New runs", "new_run_backend", "A new run drives", "choice"),
    ("New runs", "league_cars", "Cars in a new league", "int"),
    ("New runs", "new_run_reward", "Reward in a new GPU league", "choice"),
    ("New runs", "new_run_fresh", "A new run learns from scratch", "bool"),
    ("New runs", "new_run_source", "Otherwise it starts from the champion of", "choice"),
    ("New runs", "new_run_config", "Recipe of a new run (not a GPU league)", "choice"),
)  # fmt: skip
STOP_MODES = ("never", "laps", "minutes")
ORIGINAL_SOURCE = "original"  # the panel's "" (its first driver), as a word the site accepts


def to_site(key: str, value: Any) -> Any:
    """A setting's value as the site is told it: two of them hold what the site would not
    accept as a choice (an empty name, a file name with a dot)."""

    if key == "new_run_source":
        return value or ORIGINAL_SOURCE
    if key == "new_run_config":
        return str(value).removesuffix(".toml")
    return value


def from_site(key: str, value: Any) -> Any:
    if key == "new_run_source":
        return "" if value == ORIGINAL_SOURCE else value
    if key == "new_run_config":
        return f"{value}.toml"
    return value


def other_copy_words(process: Any) -> str:
    """What the website is told about a session of another copy of the trainer on this PC
    (the panel's TrainerProcess). Unlike the panel's own words, the folder it runs from is
    not named: this PC's folders are not for the website."""

    doing = {"train": "training", "brute": "brute forcing a lap of"}.get(
        process.kind, "playing the champion of"
    )
    return (
        f"another copy of the trainer on this PC (another folder) is {doing} run "
        f"'{process.run}'; it is not this folder's, so stop it from that copy"
    )


def handover_step_words(run: str, shown: str) -> str:
    """The words before the state's detail while IQN + SAC shows one of its first steps
    (``shown`` is ``<run>-sac`` or ``<run>-iqn``); empty for any other run."""

    if shown == run:
        return ""
    if shown.endswith("-sac"):
        return "SAC step (1 of 4) · "
    try:
        from handover import COPY, IQN, read_state, step_record

        state = read_state(run)
        if step_record(state, IQN)["done"] and not step_record(state, COPY)["done"]:
            return "copying IQN's driving (3 of 4) · "
    except Exception:  # a record that cannot be read must not break the link
        pass
    return "IQN step (2 of 4) · "


class PanelSource:
    """What the website is shown about this PC, and what its four commands do here."""

    def __init__(self, panel: Any, *, dry_run: bool = False, say: Any = print) -> None:
        self.panel = panel
        self.dry_run = dry_run
        self.say = say
        self.child: subprocess.Popen[bytes] | None = None
        self.child_kind: str | None = None
        self.child_run = ""
        self.child_failed = False
        # It stopped early, to be carried on (train_forever.py's EXIT_INTERRUPTED: too little
        # disk space, or a frozen learner it ended): not an error.
        self.child_interrupted = False
        self.watch = EventWatch()
        self._sent: dict[str, str] = {}  # type -> the last message sent, as text
        self._due = {"status": 0.0, "heavy": 0.0, "tests": 0.0, "maps": 0.0}
        self._history: tuple[Any, History] | None = None
        self._history_read = 0.0
        self._tests_done: set[tuple[str, str, str]] | None = None
        self._maps: Message | None = None
        self._tests: Message | None = None
        self._new_runs: list[float] = []  # when the site last began brand-new runs

    # ------------------------------------------------------------------ what is going on

    def settings(self) -> Any:
        return self.panel.PanelSettings.from_json(self.panel.load_panel_file().get("settings"))

    def running(self) -> tuple[bool, str | None, str | None]:
        """(something is driving, "train" or "play", the run), as the panel sees it: a
        session this helper started, or one of this folder's trainer started anywhere else
        on this PC. Another copy's session is not counted (``look``)."""

        return self.look()[0]

    def look(self) -> tuple[tuple[bool, str | None, str | None], list[Any]]:
        """What ``running`` says, and the sessions of other copies of the trainer on this PC
        (the panel's ``find_trainer_processes``). Those are not this folder's: the website
        never shows one as this PC's own session, and Stop never writes this folder's stop
        file for one, as it would not reach it. They are known only when this helper has
        no session of its own running."""

        if self.child is not None:
            code = self.child.poll()
            if code is None:
                return (True, self.child_kind, self.child_run), []
            self.child_interrupted = self.child_kind == "train" and code == EXIT_INTERRUPTED
            self.child_failed = code != 0 and not self.child_interrupted
            self.child = None
        chosen = self.settings().run_name
        found = self.panel.find_trainer_processes()
        own = [each for each in found if each.own]
        others = [each for each in found if not each.own]
        for each in own:
            if each.run == chosen:
                return (True, each.kind, each.run), others
        if own:
            return (True, own[0].kind, own[0].run), others
        return (False, None, None), others

    def facts(self, now_s: float | None = None) -> tuple[RunFacts, dict[str, Any]]:
        """The status of the run chosen in the panel, and what the event watch needs."""

        panel = self.panel
        now_s = time.time() if now_s is None else now_s
        settings = self.settings()
        run = settings.run_name
        # While IQN + SAC runs a step before its last, the step's league is what is shown
        # (the run's own folder is empty until then), as on the panel; Start and Stop still
        # act on the run as a whole.
        shown = self.shown_run(run)
        root = panel.RUNS_ROOT / shown
        status = read_json(root / panel.STATUS_FILE)
        counters = status.get("counters") if isinstance(status.get("counters"), dict) else {}
        league = status.get("league") if isinstance(status.get("league"), dict) else {}
        session = status.get("session") if isinstance(status.get("session"), dict) else {}
        (running, kind, running_run), others = self.look()
        live = running and running_run == run and kind == "train"
        cars = panel.league_size(shown)
        step = handover_step_words(run, shown)
        tuning = panel.fine_tuning_state(run, panel.parse_utc(status.get("updated_at_utc"))) or {}
        note = str(status.get("note", ""))
        error = (not running and self.child_failed) or note.startswith("error")
        if running and kind == "brute":
            # A brute force of a map's best lap (the panel's Brute force), not the AI.
            state = ("Brute forcing", panel.brute_status_words(), "good")
        elif running and running_run != run:
            what = "training" if kind == "train" else "playing its champion"
            state = ("Busy", f"'{running_run}' is {what}", "warning")
        elif running and kind == "play":
            state = ("Playing", "champion, no learning", "good")
        elif live and tuning.get("state") in panel.FINE_TUNING_STATES:
            state = ("Fine-tuning", str(tuning.get("step") or "the champion").split(":")[0], "good")
        elif live and note == "stopping":
            state = ("Stopping", "saving", "warning")
        elif live and step.startswith("copying"):
            # The copy drives no league of its own: the IQN step's league is shown meanwhile.
            state = ("Training", step.removesuffix(" · "), "good")
        elif live and cars:
            driving = league.get("running_members")
            state = (
                ("Training", f"{step}{driving} of {cars} cars", "good")
                if status.get("running") is True and driving
                else ("Preparing", f"{step}starting {cars} cars", "warning")
            )
        elif live:
            state = ("Training", f"{step}learning" if step else "learning", "good")
        elif others:
            # As the panel shows it: Start and Play wait for it, and Stop does not reach it.
            doing = {"train": "training", "brute": "brute forcing"}.get(others[0].kind, "playing")
            state = ("Busy", f"another copy is {doing}", "warning")
        elif error:
            state = ("Error", "see the log on the PC", "error")
        elif not running and self.child_interrupted:
            state = ("Stopped", "start it again to carry on", "warning")
        elif tuning.get("state") == "done":
            state = ("Stopped", "fine-tuning finished", "idle")
        else:
            state = ("Stopped", "ready", "idle")

        nonfinish = nonfinish_score_ms(status)
        champion = lap_seconds(status.get("champion_mean_ms"), nonfinish)
        best = float(settings.pb_seconds)
        changed = self._champion_changed(root)
        since = None if changed is None else max(0.0, now_s - changed)
        trend = ("none", "")
        stuck = False
        if champion is not None and since is not None:
            if not live:
                when = datetime.fromtimestamp(now_s - since)
                trend = ("idle", f"Last faster champion {when:%d %b %H:%M}")
            elif since < IMPROVING_WITHIN_MIN * 60:
                trend = ("improving", f"Improving  ·  last faster champion {ago_words(since)} ago")
            elif since < STUCK_AFTER_MIN * 60:
                trend = ("slowing", f"Slowing  ·  no faster champion for {ago_words(since)}")
            else:
                stuck = True
                trend = ("stuck", f"Stuck  ·  no faster champion for {ago_words(since)}")

        limits = settings.limits()
        if limits.max_training_laps is not None:
            rule = f"after {limits.max_training_laps:,} laps"
        elif limits.max_minutes is not None:
            rule = f"after {duration(limits.max_minutes * 60)}"
        else:
            rule = "when you stop it"
        if limits.stop_below_ms is not None:
            rule += ", or at your best"
        tune = "off"
        if limits.polish_after_stall_minutes is not None and cars:
            tune = f"after {duration(limits.polish_after_stall_minutes * 60)} stalled"
        started = panel.parse_utc(session.get("started_at_utc"))
        elapsed = (
            (datetime.now(UTC) - started).total_seconds()
            if live and started is not None
            else session.get("elapsed_s")
        )
        session_laps = int(session.get("training_laps") or 0)
        config_name, _origin = panel.run_config(shown, panel.new_run_config_name(settings))
        recipe = config_name.removeprefix("tmrl-train-qrsac-forever-").removesuffix(".toml")
        # Short values: the site shows each fact in a narrow column.
        facts = (
            ("Session" if live else "Last session", duration(elapsed)),
            ("Laps in it", f"{session_laps:,}"),
            ("Stops", rule),
            ("Fine-tune", tune),
            ("Setup", f"{cars} cars" if cars else "one driver"),
            ("Recipe", recipe),
        )

        def count(key: str) -> int:
            value = counters.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) else 0

        rate = status.get("training_finish_rate")
        recent = lap_seconds(status.get("recent_training_mean_ms"), nonfinish)
        best_lap = lap_seconds(counters.get("best_training_finish_ms"), nonfinish)
        # With a champion test's lap or the champion's own lap from the start, as the panel.
        kept = fastest_lap_from_start_s(root)
        if kept is not None and (best_lap is None or kept < best_lap):
            best_lap = kept
        replay = int(status.get("replay_rows") or 0)
        speed = league.get("combined_speed") if live else None
        # Before the first finish: the furthest any car got, as on the panel's tile.
        best_tile = (
            (f"{best_lap:.3f} s", f"{best_lap - best:+.2f} s against your best")
            if best_lap is not None
            else furthest_tile(read_furthest_record(root), None) or ("-", "")
        )
        tiles = (
            ("Training laps", f"{count('training_episodes'):,}",
             f"{rate:.0%} finished" if isinstance(rate, (int, float)) else ""),
            ("Recent average", "-" if recent is None else f"{recent:.2f} s",
             "recent laps, with exploration"),
            ("Fastest lap", *best_tile),
            ("Training speed", f"{speed:.0f}x" if isinstance(speed, (int, float)) else "-",
             "against real time" + (f"  ·  {cars} cars" if cars else "")),
            ("Champion tests", f"{count('eval_blocks'):,}",
             f"{count('promotions')} faster champions found"),
            ("Learning", f"{count('online_updates'):,}", f"updates  ·  {replay:,} replay rows"),
        )  # fmt: skip
        history = self.history(root)
        run_facts = RunFacts(
            run_name=run,
            map_name=panel.track_labels().get(settings.track, settings.track),
            state=state,
            champion_s=champion,
            best_s=best,
            first_champion_s=history.first_champion_s,
            trend=trend,
            facts=facts,
            tiles=tiles,
        )
        # The league shown: when IQN + SAC moves to its next step, the watch starts afresh
        # instead of reading the new step's first champion as a change.
        seen = {
            "run": shown, "map_name": run_facts.map_name, "champion_s": champion, "best_s": best,
            "training": live, "stuck": stuck, "error": error,
            "stop_reason": str(session.get("stop_reason") or "") if not live else "",
        }  # fmt: skip
        return run_facts, seen

    def shown_run(self, run: str) -> str:
        """The league whose files show ``run``: the step IQN + SAC is in, or the run."""

        return self.panel.handover_step_to_show(run) or run

    def _champion_changed(self, root: Path) -> float | None:
        """When the run's champion last got faster, in seconds since 1970."""

        published = read_json(root / self.panel.LEAGUE_BEST_FILE).get("published_at_utc")
        when = self.panel.parse_utc(published)
        if when is not None:
            return when.timestamp()
        try:
            return (root / self.panel.CHAMPION_ACTOR_FILE).stat().st_mtime
        except OSError:
            return None

    def history(self, root: Path) -> History:
        """The run's laps and champions for its charts, read again only when its log grew."""

        # A champion's time counts below the run's own score for a lap not finished.
        nonfinish = nonfinish_score_ms(read_json(root / self.panel.STATUS_FILE))
        key = (str(root), nonfinish, stamp(root / "events.jsonl"))
        now = time.monotonic()
        stale = self._history is None or self._history[0][:2] != key[:2]
        # While training the log grows all the time: once a minute is often enough.
        if stale or (self._history[0] != key and now - self._history_read >= HISTORY_EVERY_S):
            self._history = (key, read_history(root / "events.jsonl", nonfinish_ms=nonfinish))
            self._history_read = now
        return self._history[1]

    # ------------------------------------------------------------------ messages

    def heavy(self) -> list[Message]:
        """The charts, the lap seen from above and the settings."""

        panel = self.panel
        settings = self.settings()
        root = panel.RUNS_ROOT / self.shown_run(settings.run_name)
        history = self.history(root)
        lap = read_lap(root / panel.BEST_LAP_PATH_FILE)
        track = panel.find_track(settings.track)
        line = [] if track is None else read_line_points(PROJECT_ROOT / track.centerline)
        blocks = [] if track is None else [block_corners(block) for block in track.kill_blocks]
        return [
            charts_message(history.laps, history.champions, lap),
            lap_message(lap, line, blocks),
            settings_message(self.descriptors()),
        ]

    def tests(self) -> tuple[Message, list[Message]]:
        """The Tests table, and an event for each setting that got its result since the
        last look."""

        queues = scan_queues(PROJECT_ROOT)
        done = {
            (queue.tree, queue.name, entry.name): entry
            for queue in queues
            for entry in queue.entries
            if entry.state == "done" and entry.usual_s is not None
        }
        events = []
        if self._tests_done is not None:
            for key in sorted(set(done) - self._tests_done):
                entry = done[key]
                events.append(
                    event_message(
                        "test_finished",
                        f"Test {key[1]}, setting {entry.name}: usual lap {entry.usual_s:.3f} s"
                        + (f" ({entry.finished} finished)." if entry.finished else "."),
                    )
                )
        self._tests_done = set(done)
        return tests_message(queues, self.panel.track_labels()), events

    def maps(self) -> Message:
        # With the project's folder, so that a champion's own lap from the start counts as
        # a single lap too (as on the panel's Maps page).
        records = map_records(
            self.panel.tracks(), scan_runs(PROJECT_ROOT), PROJECT_ROOT, pbs=self.panel.player_pbs()
        )
        return maps_message(records)

    def everything(self) -> list[Message]:
        facts, seen = self.facts()
        self.watch.observe(**seen, now=time.monotonic())
        if self._tests is None:
            self._tests, _events = self.tests()
        if self._maps is None:
            self._maps = self.maps()
        messages = [status_message(facts), *self.heavy(), self._maps, self._tests]
        self._sent = {message["type"]: json.dumps(message, sort_keys=True) for message in messages}
        now = time.monotonic()
        self._due = {
            "status": now + STATUS_EVERY_S, "heavy": now + HEAVY_EVERY_S,
            "tests": now + TESTS_EVERY_S, "maps": now + MAPS_EVERY_S,
        }  # fmt: skip
        return messages

    def _fresh(self, messages: list[Message]) -> list[Message]:
        """Those of the messages that differ from what the site was last sent."""

        fresh = []
        for message in messages:
            text = json.dumps(message, sort_keys=True)
            if self._sent.get(message["type"]) != text:
                self._sent[message["type"]] = text
                fresh.append(message)
        return fresh

    def changes(self, now: float) -> list[Message]:
        out: list[Message] = []
        if now >= self._due["status"]:
            self._due["status"] = now + STATUS_EVERY_S
            facts, seen = self.facts()
            status = status_message(facts)
            self._sent["status"] = json.dumps(status, sort_keys=True)
            out.append(status)  # always: it is also the sign that this PC is still there
            out += self.watch.observe(**seen, now=now)
        if now >= self._due["heavy"]:
            self._due["heavy"] = now + HEAVY_EVERY_S
            out += self._fresh(self.heavy())
        if now >= self._due["tests"]:
            self._due["tests"] = now + TESTS_EVERY_S
            self._tests, events = self.tests()
            out += self._fresh([self._tests]) + events
        if now >= self._due["maps"]:
            self._due["maps"] = now + MAPS_EVERY_S
            self._maps = self.maps()
            out += self._fresh([self._maps])
        return out

    # ------------------------------------------------------------------ settings

    def descriptors(self) -> list[Message]:
        panel = self.panel
        current = self.settings()
        limits = panel.PanelSettings.LIMITS
        runs = panel.selectable_runs(current.run_name, current.track)
        fresh_name = panel.first_run_name(current.track)
        choices = {
            "stop_mode": list(STOP_MODES),
            "track": sorted(panel.track_labels()),
            # The map's runs, and a name no run has yet: choosing it and pressing Start
            # makes a new run with the choices under "New runs".
            "run_name": runs if fresh_name in runs else [*runs, fresh_name],
            # Driving the visible game moves a virtual controller on the PC: that choice is
            # made at the PC, never from the website (it is listed only if it is already set).
            "new_run_backend": [
                backend
                for backend in panel.BACKEND_LABELS
                if backend != panel.BACKEND_LIVE or backend == current.new_run_backend
            ],
            "new_run_reward": list(panel.REWARD_LABELS),
            "new_run_source": [ORIGINAL_SOURCE, *panel.champion_runs()],
            "new_run_config": [to_site("new_run_config", name) for name in panel.forever_configs()],
        }
        described = []
        for group, key, words, kind in SETTINGS:
            value = to_site(key, getattr(current, key))
            if kind == "int":
                low, high = limits[key]
                described.append(
                    setting(key, words, kind, int(value), group=group, low=low, high=high)
                )
            elif kind == "float":
                low, high = panel.PB_RANGE_S
                described.append(
                    setting(
                        key, words, kind, round(float(value), 3), group=group, low=low, high=high
                    )
                )
            elif kind == "choice":
                described.append(
                    setting(key, words, kind, value, group=group, options=choices[key])
                )
            else:
                described.append(setting(key, words, kind, bool(value), group=group))
        return described

    def change_setting(self, key: str, value: Any) -> tuple[bool, str]:
        """Change one of the listed settings the way the panel's Save settings does."""

        panel = self.panel
        described = {item["key"]: item for item in self.descriptors()}.get(key)
        if described is None or not valid_setting_value(described, value):
            return False, "That value is not allowed for this setting."
        previous = self.settings()
        kind = described["kind"]
        shown = value  # as the site names it; the panel's own value may differ
        value = int(value) if kind == "int" else float(value) if kind == "float" else value
        value = from_site(key, value)
        updates: dict[str, Any] = {key: value}
        running, running_kind, running_run = self.running()
        if key in ("track", "run_name") and running:
            return False, f"Stop '{running_run}' before switching the map or the run."
        saved = panel.load_panel_file()
        last_runs = dict(saved["last_runs"]) if isinstance(saved.get("last_runs"), dict) else {}
        if key == "track":
            # Another map: its last run (or its first), and its own best time.
            runs = panel.selectable_runs("", value)
            runs = [run for run in runs if run]
            remembered = last_runs.get(value)
            updates["run_name"] = (
                remembered
                if remembered in runs
                else runs[0]
                if runs
                else panel.first_run_name(value)
            )
            track = panel.find_track(value)
            if track is not None and track.pb_seconds is not None:
                updates["pb_seconds"] = float(track.pb_seconds)
        updated = panel.PanelSettings.from_json({**dataclasses.asdict(previous), **updates})
        if dataclasses.asdict(updated).get(key) != value:
            return False, "The panel did not accept that value."
        words = f"{described['label']}: {shown}"
        if self.dry_run:
            return True, f"Dry run: would set {words}."
        last_runs[previous.track] = previous.run_name
        last_runs[updated.track] = updated.run_name
        panel.save_panel_file(settings=dataclasses.asdict(updated), last_runs=last_runs)
        track = panel.find_track(updated.track)
        if track is not None and key == "pb_seconds" and track.pb_seconds != updated.pb_seconds:
            try:
                panel.write_track(
                    panel.TRACKS_ROOT, dataclasses.replace(track, pb_seconds=updated.pb_seconds)
                )
            except (OSError, panel.TrackError):
                words += " (the map's own record was not updated)"
        if running and running_run == updated.run_name and running_kind == "train":
            # As in the panel: stop rules reach a running session at once.
            updated.limits().write(panel.RUNS_ROOT / updated.run_name / panel.SESSION_LIMITS_FILE)
        return True, f"Set {words}."

    # ------------------------------------------------------------------ commands

    def _spawn(self, kind: str, run: str, arguments: list[str]) -> tuple[bool, str]:
        panel = self.panel
        what = "training" if kind == "train" else "champion play"
        if self.dry_run:
            return True, f"Dry run: would start {what} of '{run}'."
        root = panel.RUNS_ROOT / run
        root.mkdir(parents=True, exist_ok=True)
        command = [
            str(panel.trainer_python()),
            "-u",
            str(panel.TRAINER_SCRIPT),
            kind,
            "--run-name",
            run,
        ]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        try:
            with (root / STDERR_FILE).open("ab") as errors:
                self.child = subprocess.Popen(
                    command + arguments,
                    cwd=PROJECT_ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=errors,
                    env=env,
                    creationflags=(panel.CREATE_NO_WINDOW | NORMAL_PRIORITY_CLASS)
                    if os.name == "nt"
                    else 0,
                )
        except OSError as exc:
            return False, f"Could not start: {exc}"
        self.child_kind, self.child_run, self.child_failed = kind, run, False
        self.child_interrupted = False
        return True, f"Started {what} of '{run}'."

    def start_training(self) -> tuple[bool, str]:
        panel = self.panel
        (running, kind, run), others = self.look()
        if running:
            doing = {"train": "training", "brute": "brute forcing"}.get(
                kind or "", "playing its champion"
            )
            return False, f"Not started: '{run}' is already {doing} on this PC."
        if others:
            # As in the panel: it shares this PC's processor, graphics card and TICK.
            return False, f"Not started: {other_copy_words(others[0])}, then start here."
        settings = self.settings()
        limits = settings.limits()
        arguments = [
            "--eval-every", str(settings.eval_every),
            "--laps-per-side", str(settings.laps_per_side),
            "--promote-margin-ms", str(settings.promote_margin_ms),
            "--rollback-after", str(settings.rollback_after),
        ]  # fmt: skip
        if limits.max_training_laps is not None:
            arguments += ["--max-laps", str(limits.max_training_laps)]
        if limits.max_minutes is not None:
            arguments += ["--max-minutes", f"{limits.max_minutes:g}"]
        if limits.stop_below_ms is not None:
            arguments += ["--stop-below-seconds", f"{limits.stop_below_ms / 1000:.3f}"]
        if limits.polish_after_stall_minutes is not None:
            arguments += ["--polish-when-stalled", f"{limits.polish_after_stall_minutes:g}"]
        arguments += panel.session_arguments(settings, settings.run_name)
        try:
            # The Advanced tab's block step and record board, for a GPU league, as the
            # panel's Start passes them.
            arguments += panel.one_learner_arguments(settings, settings.run_name)
        except ValueError as exc:
            return False, f"Not started: {exc}."
        name, origin = panel.run_config(settings.run_name, settings.new_run_config)
        if origin == "new":
            # A brand-new run is gigabytes on the disk: the site may begin only a few an hour.
            moment = time.monotonic()
            self._new_runs = [at for at in self._new_runs if moment - at < 3600.0]
            if len(self._new_runs) >= NEW_RUNS_PER_HOUR:
                return False, (
                    f"Not started: {NEW_RUNS_PER_HOUR} new runs were already begun from the "
                    "website in the last hour. Start it from the control panel on the PC."
                )
            try:
                arguments += panel.new_run_arguments(settings, name)
            except ValueError as exc:
                return False, f"Not started: {exc}."
            done = self._spawn("train", settings.run_name, arguments)
            if done[0] and not self.dry_run:
                self._new_runs.append(moment)
            return done
        return self._spawn("train", settings.run_name, arguments)

    def stop(self) -> tuple[bool, str]:
        panel = self.panel
        (running, _kind, run), others = self.look()
        if not running or run is None:
            if others:
                # Its stop file is in its own folder: one written here would not reach it.
                return False, f"Not stopped: {other_copy_words(others[0])}."
            return False, "Nothing is running."
        if _kind == "brute":
            # The brute force has its own stop file, apart from the runs.
            if self.dry_run:
                return True, "Dry run: would stop the brute force."
            panel.BRUTE_ROOT.mkdir(parents=True, exist_ok=True)
            (panel.BRUTE_ROOT / panel.BRUTE_STOP_FILE).write_text(
                datetime.now().isoformat() + "\n", encoding="utf-8"
            )
            return True, "Stop requested for the brute force: it saves its best and ends."
        root = panel.RUNS_ROOT / run
        if not (root / panel.RUN_FILE).is_file() and run != self.child_run:
            # A league of a test queue lives in another folder: a stop file here would not
            # reach it, and would only leave an empty run behind.
            return (
                False,
                f"'{run}' was started by a test on the PC, not by the panel; stop it there.",
            )
        if self.dry_run:
            return True, f"Dry run: would stop '{run}'."
        root.mkdir(parents=True, exist_ok=True)
        (root / panel.STOP_FILE).write_text(datetime.now().isoformat() + "\n", encoding="utf-8")
        return True, f"Stop requested for '{run}': releasing controls and saving."

    def play_champion(self) -> tuple[bool, str]:
        panel = self.panel
        (running, kind, run), others = self.look()
        if running:
            doing = {"train": "training", "brute": "brute forcing"}.get(
                kind or "", "playing its champion"
            )
            return False, f"Not started: '{run}' is already {doing} on this PC."
        if others:
            # As in the panel: it may hold the game, and shares the PC with what would start.
            return False, f"Not started: {other_copy_words(others[0])}, then play here."
        settings = self.settings()
        if not (panel.RUNS_ROOT / settings.run_name / panel.CHAMPION_ACTOR_FILE).exists():
            return False, "No champion yet: train first."
        laps = settings.play_laps
        return self._spawn(
            "play", settings.run_name, ["--laps", str(laps if laps > 0 else 100_000)]
        )

    def obey(self, command: Command) -> list[Message]:
        if command.name == "start_training":
            ok, text = self.start_training()
        elif command.name == "stop":
            ok, text = self.stop()
        elif command.name == "play_champion":
            ok, text = self.play_champion()
        elif command.name == "set_setting":
            ok, text = self.change_setting(command.key, command.value)
        else:  # parse_command lets nothing else through
            ok, text = False, "Unknown command."
        self.say(f"  -> {'done' if ok else 'refused'}: {text}")
        facts, seen = self.facts()
        self.watch.observe(**seen, now=time.monotonic())
        return [
            result_message(command.id, ok, text),
            status_message(facts),
            *self._fresh([settings_message(self.descriptors())]),
        ]


def build_parser() -> argparse.ArgumentParser:
    """The helper's command line (``--dry-run --minutes N`` among it)."""

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--site", help="the website's address, https://...; remembered after the first time"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="answer commands without starting, stopping or saving",
    )
    parser.add_argument(
        "--unlink", action="store_true", help="forget this PC's link token and exit"
    )
    parser.add_argument(
        "--minutes", type=float, help="stop after this many minutes (default: run until closed)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(PROJECT_ROOT)
    try:  # never compete with training for the processor
        import psutil

        if os.name == "nt":
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(5)
    except Exception:  # without psutil, or where the priority cannot be set: normal priority
        pass
    try:
        origin = site_origin(args.site or str(read_json(LINK_FILE).get("site") or ""))
    except LinkError:
        start = "PANEL_LINK.cmd" if os.name == "nt" else "bash panel_link.sh"
        print(f"Tell me the website once:  {start} --site https://your-panel-address")
        return 2
    token: str | None = None
    try:
        store = TokenStore(origin)
        if args.unlink:
            store.delete()
            window = "PANEL_LINK" if os.name == "nt" else "panel_link.sh"
            print(
                f"This PC's link token is forgotten. Close any {window} window that is still "
                "open (a helper that is running stops by itself within a minute or so), and "
                "unlink the PC on the website too."
            )
            return 0
        print(f"AI Training Panel helper  ·  {origin}" + ("  ·  DRY RUN" if args.dry_run else ""))
        token = store.read()
        if token is None:
            token = pair(origin)
            store.write(token)
            print("  Linked. This PC will connect by itself from now on.")
        LINK_FILE.parent.mkdir(parents=True, exist_ok=True)
        LINK_FILE.write_text(json.dumps({"site": origin}, indent=2), encoding="utf-8")
        source = PanelSource(load_panel(), dry_run=args.dry_run)
        until = None if args.minutes is None else time.monotonic() + args.minutes * 60
        # With the store, the helper stops once this PC no longer keeps its token.
        Link(origin, token, source, store=store).run(until)
    except KeyboardInterrupt:
        print("Helper closed. The website will show this PC as offline.")
    except LinkError as error:
        if str(error) == UNLINKED_HERE:
            print(
                "This PC's link token was forgotten here (or the PC was linked again), so "
                "this helper has stopped. Start the helper again to link it anew."
            )
            return 1
        if str(error) == "unlinked":
            # Forgotten only while it is still this helper's own: a new link is kept.
            if token is None or store.read() == token:
                store.delete()
            print("This PC was unlinked on the website. Start the helper again to link it anew.")
            return 1
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
