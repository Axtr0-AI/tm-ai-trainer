#!/usr/bin/env python3
"""Look for a new version of the trainer, install it, or go back to the one before.

    Windows:  UPDATE.cmd [check | apply | rollback] [--yes]
    Linux:    bash update.sh [check | apply | rollback] [--yes]

    check      ask the trainer's website which version it offers; changes nothing
    apply      (the default) the same look, and when there is a newer version: download
               it, check it and put it in place, after asking
    rollback   put the folders and files back as they were before the last update

An update replaces the trainer's own code, recipes, documents and start files. It never
touches your runs (``runs/``), your maps' tracks, ``this-pc.json``, ``.venv`` or
``.python``. What it replaces is kept in ``.update/backup-.../``. Training has to be
stopped first. ``--yes`` answers the question beforehand.

For a program that starts this one: ``check`` prints a line that begins "Version X is
available" when there is a newer version, and ends with 0 when the website could be asked
(1 when not). ``apply`` and ``rollback`` end with 0 only when they changed the folder;
``apply`` ends with 2 when the website offers nothing newer, and with 1 when it was
refused, failed or not confirmed.

How a download is checked, and what is refused, is written in
``src/tmrl_speedrun/updates.py``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tmrl_speedrun import updates  # noqa: E402
from tmrl_speedrun.this_pc import launcher  # noqa: E402

KEPT = (
    "Kept as they are: your runs, your maps' tracks, your own recipes in configs, and this "
    "PC's setup (this-pc.json, .venv, .python)."
)
AS_THEY_WERE = " The trainer's files are as they were."
NOTHING_NEWER = 2  # what "apply" ends with when there was nothing to put in place
Say = Callable[[str], None]
Ask = Callable[[str], str]


def this_version(root: Path) -> str:
    version = updates.installed_version(root)
    return f"version {version}" if version else "a version without a number"


def confirmed(question: str, yes: bool, ask: Ask) -> bool:
    if yes:
        return True
    try:
        return ask(f"{question} Type yes to go on: ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def look(root: Path, opener: updates.Opener, say: Say) -> updates.CheckResult:
    """Ask the website which version it offers, and say what it answered."""

    result = updates.check(root, opener=opener)
    update = result.update
    if result.problem:
        say(f"Could not look for a new version. {result.problem}")
        say(f"This folder has {this_version(root)}. Nothing was changed.")
    elif update is None:
        say(f"This folder has {this_version(root)}. The website offers nothing newer.")
    else:
        made = f", made {update.made}" if update.made else ""
        say(
            f"Version {update.version} is available ({updates.megabytes(update.size_bytes)}"
            f"{made}). This folder has {this_version(root)}."
        )
        if update.notes:
            say(f"What is new: {update.notes}")
    return result


def apply(root: Path, opener: updates.Opener, say: Say, ask: Ask, yes: bool) -> int:
    result = look(root, opener, say)
    update = result.update
    if update is None:
        return 1 if result.problem else NOTHING_NEWER
    running = updates.busy(root)
    if running:
        say(
            "Training is running from this folder (" + ", ".join(running[:4]) + "). Stop it "
            f"first ({launcher('STOP_FOREVER')}), then run this again. Nothing was changed."
        )
        return 1
    say("The update replaces the trainer's own code, recipes, documents and start files.")
    say(KEPT)
    say(
        "The old code is kept as a backup in the folder .update. Close the control panel "
        "and the PANEL_LINK window first if they are open."
    )
    if not confirmed(f"Update to version {update.version} now?", yes, ask):
        say("Not updated. Nothing was changed.")
        return 1
    try:
        done = updates.install(update, root, opener=opener, say=say)
    except updates.UpdateError as exc:
        say(f"Not updated: {exc}" + (AS_THEY_WERE if exc.intact else ""))
        return 1
    say(f"Updated to version {done.version}. The old code is in {done.backup}.")
    if done.left_out:
        say(
            f"{len(done.left_out)} file(s) of the download were left out: an update may not "
            "put them in place (" + ", ".join(done.left_out[:5]) + ")."
        )
    say(
        f"Open the control panel again. If it does not start, run {launcher('SETUP')} once "
        f"(a new version can need new packages). To go back: {launcher('UPDATE')} rollback"
    )
    return 0


def rollback(root: Path, say: Say, ask: Ask, yes: bool) -> int:
    kept = updates.backups(root)
    if not kept:
        say("There is no backup to go back to. Nothing was changed.")
        return 1
    say(
        "This puts the trainer's code back as it was before the last update (backup "
        f"{kept[0].name}). This folder now has {this_version(root)}."
    )
    say(KEPT)
    if not confirmed("Go back now?", yes, ask):
        say("Nothing was changed.")
        return 1
    try:
        done = updates.rollback(root)
    except updates.UpdateError as exc:
        say(f"Not done: {exc}" + (AS_THEY_WERE if exc.intact else ""))
        return 1
    back = f"version {done.version}" if done.version else "the version before"
    say(f"Back on {back}. What was taken out is in {done.undone}.")
    say(
        "The control panel will offer the newer version again; that look can be switched "
        "off on its Settings tab."
    )
    return 0


def main(
    argv: list[str] | None = None,
    *,
    root: Path = PROJECT_ROOT,
    opener: updates.Opener = updates.open_site,
    say: Say = print,
    ask: Ask = input,
) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "command", nargs="?", default="apply", choices=("check", "apply", "rollback")
    )
    parser.add_argument("--yes", action="store_true", help="do not ask before changing files")
    args = parser.parse_args(argv)
    if args.command == "check":
        return 1 if look(root, opener, say).problem else 0
    if args.command == "rollback":
        return rollback(root, say, ask, args.yes)
    return apply(root, opener, say, ask, args.yes)


if __name__ == "__main__":
    sys.exit(main())
