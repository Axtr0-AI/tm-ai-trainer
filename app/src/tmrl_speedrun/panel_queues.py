"""The test queues (tools/settings_queue.py) as the control panel lists them: what is
running, what waits, and what each finished test found.

Read from the queues' own files: the plan (``runs/queue/plans/<name>.json``), and in the
queue's folder its log and results. Times in a queue's log are the PC's local time, so
everything here uses local time without a zone. Nothing is written.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from tmrl_speedrun.panel_records import code_trees

LOG_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)  (.*)$")
LEAGUE_LINE = re.compile(r"^league '([^']+)' for ([0-9.]+) minutes$")
VERDICT_LINE = re.compile(r"^'([^']+)': (trial \d+): (.*): (kept|dropped)$")
# A plan this fresh with no folder yet is taken to be waiting for its turn.
WAITING_DAYS = 2.0
# A queue whose last line is this far past what it announced has ended without saying so.
GRACE_MIN = 15.0
NOTE_LIMIT = 230


@dataclass(frozen=True, slots=True)
class EntryView:
    name: str
    state: str  # "done", "running", "waiting" or "no result"
    usual_s: float | None = None  # the mean of its champion's timed laps
    finished: str = ""  # timed laps finished, as "100/100"
    board_s: float | None = None
    note: str = ""


@dataclass(frozen=True, slots=True)
class QueueView:
    name: str
    tree: str  # "" for the project itself, else the code copy's folder name
    track: str  # the track id; several, with ", " between them, when its entries differ
    note: str
    state: str  # "running", "waiting", "finished", "stopped" or "ended early"
    started: datetime | None
    ended: datetime | None
    entries: tuple[EntryView, ...]
    league: str = ""  # the league training now
    league_started: datetime | None = None
    league_minutes: float = 0.0
    planned_minutes: float = 0.0
    known: int = 0  # how many of the plan's entries the queue's own files mention

    def league_ends(self) -> datetime | None:
        if self.league_started is None:
            return None
        return self.league_started + timedelta(minutes=self.league_minutes)

    def ends_about(self) -> datetime | None:
        """When the whole queue should be through, by its plan."""

        if self.started is None or self.planned_minutes <= 0:
            return None
        return self.started + timedelta(minutes=self.planned_minutes)


def short_note(note: str, limit: int = NOTE_LIMIT) -> str:
    """The start of a plan's note: whole sentences up to ``limit`` letters, without the
    date and time such notes begin with."""

    text = re.sub(r"^\d{4}-\d\d-\d\d(?:,? \d\d:\d\d)?[.:]?\s*", "", " ".join(note.split()))
    if len(text) <= limit:
        return text
    cut = max(text.rfind(mark, 0, limit) for mark in (". ", "? ", "! "))
    if cut >= limit // 3:
        return text[: cut + 1]
    return text[:limit].rsplit(" ", 1)[0] + " ..."


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def planned_minutes(plan: dict[str, Any]) -> float:
    """The training time a plan asks for, all entries together."""

    total = 0.0
    entries = plan.get("entries")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        first = _number(entry.get("first_minutes", plan.get("first_minutes"))) or 0.0
        second = _number(entry.get("second_minutes", plan.get("second_minutes"))) or 0.0
        carried = entry.get("carry_on")
        before = _number(carried.get("minutes")) if isinstance(carried, dict) else None
        total += max(0.0, first - (before or 0.0)) + second
    return total


def read_log(path: Path) -> list[tuple[datetime, str]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        match = LOG_LINE.match(line)
        if match:
            try:
                found.append((datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S"), match[2]))
            except ValueError:
                continue
    return found


def read_queue(tree_root: Path, plan_path: Path, now: datetime, tree: str = "") -> QueueView | None:
    """One queue, from its plan and what it has written; ``None`` for a plan that is
    neither fresh nor ever started, and for a queue that was withdrawn before it ran."""

    plan = _read_json(plan_path)
    listed = plan.get("entries")
    kept = [
        entry
        for entry in (listed if isinstance(listed, list) else [])
        if isinstance(entry, dict) and entry.get("name")
    ]
    names = [str(entry["name"]) for entry in kept]
    if not names:
        return None
    track_ids: list[str] = []
    for entry in kept:
        track = str(entry.get("track") or plan.get("track") or "")
        if track and track not in track_ids:
            track_ids.append(track)
    name = str(plan.get("name") or plan_path.stem)
    folder = tree_root / "runs" / "queue" / name
    common = {
        "name": name,
        "tree": tree,
        "track": ", ".join(track_ids),
        "note": short_note(str(plan.get("note") or "")),
        "planned_minutes": planned_minutes(plan),
    }
    if not folder.is_dir():
        try:
            written = datetime.fromtimestamp(plan_path.stat().st_mtime)
        except OSError:
            return None
        if now - written > timedelta(days=WAITING_DAYS):
            return None
        entries = tuple(EntryView(entry, "waiting") for entry in names)
        return QueueView(state="waiting", started=None, ended=None, entries=entries, **common)
    log = read_log(folder / "queue.log")
    if not log:
        return None  # a folder with no log: the queue was withdrawn before it ran
    last_at, last_text = log[-1]
    league, league_started, league_minutes = "", None, 0.0
    for at, text in log:
        match = LEAGUE_LINE.match(text)
        if match:
            league, league_started, league_minutes = match[1], at, float(match[2])
    if last_text == "queue finished":
        state = "finished"
    elif last_text == "stopped":
        state = "stopped"
    else:
        expected = last_at
        if LEAGUE_LINE.match(last_text):
            expected += timedelta(minutes=league_minutes)
        running = now <= expected + timedelta(minutes=GRACE_MIN)
        state = "running" if running else "ended early"
    results = _read_json(folder / "results.json")
    verdicts: dict[str, list[str]] = {}
    for _at, text in log:
        match = VERDICT_LINE.match(text)
        if match:
            verdicts.setdefault(match[1], []).append(f"{match[2]} {match[4]}")
    entries_list = []
    current_given = False
    for entry in names:
        result = results.get(entry)
        note = ", ".join(verdicts.get(entry, []))
        if isinstance(result, dict):
            champion = result.get("champion") if isinstance(result.get("champion"), dict) else {}
            finished, starts = champion.get("finished"), champion.get("starts")
            entries_list.append(
                EntryView(
                    entry,
                    "done",
                    usual_s=_number(champion.get("mean_s")),
                    finished=f"{finished}/{starts}" if starts else "",
                    board_s=_number(result.get("board_s")),
                    note=note or str(result.get("error") or ""),
                )
            )
        elif state == "running" and not current_given:
            current_given = True
            entries_list.append(EntryView(entry, "running", note=note))
        else:
            entries_list.append(
                EntryView(entry, "waiting" if state == "running" else "no result", note=note)
            )
    running_now = state == "running"
    said = " ".join(text for _at, text in log)
    known = sum(1 for entry in names if entry in results or f"'{entry}'" in said)
    return QueueView(
        known=known,
        state=state,
        started=log[0][0],
        ended=None if running_now else last_at,
        entries=tuple(entries_list),
        league=league if running_now else "",
        league_started=league_started if running_now else None,
        league_minutes=league_minutes if running_now else 0.0,
        **common,
    )


STATE_ORDER = {"running": 0, "waiting": 1}


def scan_queues(project_root: Path, now: datetime | None = None) -> list[QueueView]:
    """Every queue of the project and its code copies: the running ones first, then the
    waiting ones, then the others with the newest first."""

    now = now or datetime.now()
    found: list[QueueView] = []
    for tree, root in code_trees(project_root):
        try:
            plans = sorted(
                (root / "runs" / "queue" / "plans").glob("*.json"),
                key=lambda path: path.stat().st_mtime,
            )
        except OSError:
            continue
        # Two plan files can carry one queue's name (a plan written again under another
        # file name): the one whose entries the queue's own files mention is the one
        # that ran; between equals, the newer file.
        by_name: dict[str, QueueView] = {}
        for plan_path in plans:
            view = read_queue(root, plan_path, now, tree)
            if view is None:
                continue
            other = by_name.get(view.name)
            if other is None or view.known >= other.known:
                by_name[view.name] = view
        found.extend(by_name.values())
    oldest = datetime.min
    found.sort(key=lambda view: view.ended or view.started or oldest, reverse=True)
    found.sort(key=lambda view: STATE_ORDER.get(view.state, 2))
    return found
