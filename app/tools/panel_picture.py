"""Open the control panel just to take pictures of it, and close it again.

Usage: panel_picture.py RUN OUT_FOLDER [WAIT_SECONDS]
(PANEL_PICTURE_SETTINGS, a JSON object, sets settings to picture it with.)

The panel is built as usual but changes nothing: no hotkeys, no saving of the window's
place or settings, no following of the game's map, no kill-block syncing, no look for
running trainers, no look on the website for a new version. It shows RUN, takes one
picture per page (the window only, not the screen) and exits.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
run_name, out = sys.argv[1], Path(sys.argv[2])
wait_s = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
out.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "forever_control_panel", ROOT / "tools" / "forever_control_panel.py"
)
panel = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = panel
spec.loader.exec_module(panel)

from PIL import ImageGrab  # noqa: E402

# Nothing is to be written or acted on.
panel.save_panel_file = lambda **_updates: None
# The panel looks for running trainers (its own and other copies') with the first.
panel.find_trainer_processes = lambda: []
panel.find_driver_processes = lambda: []
panel.keep_panel_log_line = lambda *_args, **_kwargs: None
panel.ControlPanel._follow_game_map = lambda self: None
panel.ControlPanel._sync_kill_blocks = lambda self, force=False: None
panel.ControlPanel._follow_outside_run = lambda self, now: None
panel.ControlPanel._look_for_update = lambda self: None  # nothing is asked of the website

saved = panel.load_panel_file()
settings = dict(saved.get("settings") or {})
settings["run_name"] = run_name
# Settings to picture the panel with, such as {"new_run_backend": "league_gpu"}.
settings.update(json.loads(os.environ.get("PANEL_PICTURE_SETTINGS") or "{}"))
_track = panel.find_track(panel.run_track(run_name))
if _track is not None and _track.pb_seconds:
    settings["pb_seconds"] = _track.pb_seconds
panel.load_panel_file = lambda: {"settings": settings, "learning_charts": False}

panel.enable_dpi_awareness()
root = tk.Tk()
root.geometry("1720x1010+60+20")
app = panel.ControlPanel(root, hotkeys=False)
print("showing run", app.run_name, "track", app.settings.track, flush=True)


def window_handle() -> int:
    import ctypes

    return ctypes.windll.user32.GetAncestor(root.winfo_id(), 2)  # GA_ROOT


def grab(name: str) -> None:
    root.update()
    picture = ImageGrab.grab(window=window_handle())
    path = out / f"{name}.png"
    picture.save(path)
    print("saved", path, picture.size, flush=True)


def pump(seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        root.update()
        time.sleep(0.05)


# Let the run's history load (a long run has hundreds of megabytes of events).
started = time.monotonic()
last = -1
while time.monotonic() - started < wait_s:
    pump(1.0)
    count = len(app.monitor.laps)
    if count == last and count > 0 and time.monotonic() - started > 4:
        break
    last = count
print("laps read:", len(app.monitor.laps), "tests:", len(app.monitor.tests), flush=True)
app._charts_stale, app._next_chart_draw = True, 0.0
pump(3.0)
grab("dashboard")
for page in ("maps", "tests", "settings", "advanced"):
    app._show_page(page)
    pump(6.0 if page not in ("settings", "advanced") else 1.5)
    grab(page)
# The Advanced page folds: it is also pictured with two sections open, and with the recipe
# maker open (at its top and at its end).
folds = app.advanced_folds
for key in ("sight", "learning"):
    folds[key].set_open(True)
pump(1.0)
grab("advanced-open")
for fold in folds.values():
    fold.set_open(False)
folds["recipe"].set_open(True)
method = app.recipe_method.get()
for name, chosen, maker in (
    ("advanced-recipe", method, False),
    ("advanced-recipe-tqc", panel.METHOD_LABELS[panel.METHOD_TQC], False),
    ("advanced-recipe-end", method, True),
):
    app.recipe_method.set(chosen)
    app.show_recipe_maker(maker)
    pump(1.0)
    app.advanced_scroll.canvas.yview_moveto(1.0)
    pump(1.0)
    grab(name)
folds["recipe"].set_open(False)
app.show_recipe_maker(False)
app.advanced_scroll.canvas.yview_moveto(0.0)
app._show_page("dashboard")
app.toggle_learning_charts()
pump(2.0)
grab("dashboard-learning")
root.destroy()
print("done", flush=True)
