# Forever training (start/stop any time)

*This guide was written for the project the trainer comes from, where training drove the
live game. In the download you start everything from the AI Trainer window and the control
panel; some files it names (such as `TRAIN_FOREVER.cmd` and `tools\make_panel_icon.py`) are
not in the download.*

`TRAIN_FOREVER.cmd` runs QR-SAC on TMRL-TRAIN until you stop it. Every start continues from
the last save. It never loses the best driver: it keeps a protected **champion** and only
replaces it when a newer driver proves faster in head-to-head test laps.

## Before you start

1. Start Trackmania, load **TMRL-TRAIN** in a local race, and make sure the
   TMRLSpeedrunBridge Openplanet plugin is running (Developer mode, as usual).
2. Keep the game window in front. The trainer releases the controls whenever it loses focus.
3. Close any other trainer, collector or play session. Only one thing may drive at a time.

## Trackmania AI Control Panel (recommended)

Double-click `FOREVER_CONTROL_PANEL.cmd`. The window opens on the right-most monitor (it
remembers where you leave it).

Its icon and the logo in its top bar are drawn by `tools/make_panel_icon.py` into
`tools/assets/`; change the drawing there and run it to get a new picture. To give a
shortcut the icon: right-click it, Properties, Change Icon, and pick
`tools/assets/trackmania-ai.ico`. The rounded cards, buttons and check boxes are drawn with
Pillow (`pip install pillow`, or the `panel` extra); without it the panel still works and
draws plainer shapes.

**Dashboard tab**
- *Road to your PB*: the champion's latest test time, the gap to your PB, and a progress
  bar from the first test to your PB.
- *This session*: time and laps so far, the automatic stop rule with its progress, and how
  many training laps remain until the next champion test.
- Tiles, live charts (lap times with the champion line, champion tests with ↑ promoted /
  ↺ rolled back, critic value and loss; hover for exact values) and the training log.

**Settings tab** (press *Save settings*)
- *Training session*: train until stopped, stop after N training laps, or stop after N
  minutes, and optionally also stop when the champion beats your PB. These apply
  immediately, even to a session that is already running.
- *Your PB*: used for the progress bar and the PB stop.
- *Champion testing*: test every N laps, laps per driver, the promotion margin, and how many
  tests without a win before rolling back. These apply the next time training starts.
- *Champion play*: how many laps the Play champion button drives (0 = until stopped).
- *Hotkeys and sounds*: turn global hotkeys on or off, pick Ctrl+Alt+F1 to F12 for start/stop
  and stop, and turn the confirmation beep on or off.
- *Run*: switch between runs, or name a new one and pick the config it is created with (a new
  run starts again from source397b). The card shows which config the chosen run uses.
- *Learning setup*: the fixed learning settings of the config, shown for reference.

**Controls**
- *Start training / Stop / Play champion* buttons.
- Hotkeys (defaults): **Ctrl+Alt+F9** starts training, or stops it if it is running;
  **Ctrl+Alt+F10** always stops. They work while Trackmania is the active window, and the
  panel never takes focus away from the game.
- After you press Start (button or hotkey), the trainer waits up to 2 minutes for
  Trackmania to be in front; just click on the game if it is not.
- Closing the panel while it is running something it started asks to stop it safely first.
  Sessions started from the `.cmd` files are shown too and keep running if you close it.

The same stop rules exist on the command line:
`TRAIN_FOREVER.cmd --max-laps 100`, `--max-minutes 90`, or `--stop-below-seconds 49.313`.

Leagues have one more rule, on by default (Settings, "Fine-tune the champion after N
minutes without a faster one"; `--polish-when-stalled 120`): when a league has gone that
long in one session without a faster champion, it stops training and fine-tunes the
champion on lap time by itself. See "Fine-tuning by itself when a league stalls" in
`docs/TICKGYM_TRAINING.md`. Untick it to train until you stop it, as before.

## Buttons

| File | What it does |
| --- | --- |
| `FOREVER_CONTROL_PANEL.cmd` | Open the control panel described above. |
| `TRAIN_FOREVER.cmd` | Train until stopped. Resumes automatically. |
| `STOP_FOREVER.cmd` | Stop safely (or press Ctrl+C in the training window). |
| `FOREVER_STATUS.cmd` | Show progress, the last test result, promotions and rollbacks. |
| `PLAY_FOREVER_CHAMPION.cmd` | Drive the champion without learning, e.g. to attempt a PB. |

Stopping releases the controls at the next 50 ms decision, then saves everything, including
the replay buffer. Closing the window also triggers a save, but Windows only allows a few
seconds; prefer STOP or Ctrl+C. If the PC crashes, the run resumes from its last automatic
save (every 5 episodes and after each test) and loses only recent replay rows.

## What happens while it runs

- **First start only:** the trainer copies the preserved source397b actor and critics,
  reuses its 40,000 replay rows, and re-fits the critics for the new settings for about
  80 seconds before the car moves. The actor then stays frozen for 5,000 updates (about
  4 minutes of driving) while the critics adapt.
- **Training:** stochastic laps; one learning update per 20 Hz step on the CPU.
- **Every 10 training episodes** (changeable on the Settings tab): a test block of 3 deterministic laps each for the current
  driver and the champion, alternating. If the current driver is faster, a second block
  re-tests it at once. It is promoted only if it is at least 100 ms faster over all 6+6 laps
  and finishes every lap.
- **Rollback:** if the current driver is more than 0.75 s slower, fails to finish while the
  champion finishes, or goes 3 test blocks without a promotion, the learner is restored to
  the champion (replay is kept). Long runs therefore cannot drift into the slow regressions
  seen in earlier 100k–250k continuations.

## Configs and runs

Each run is created with one config file from `configs/tmrl-train-qrsac-forever-*.toml`
and records it in `runs/forever/<run>/run.json`; it always resumes with that config. Pick
the config for a new run on the Settings tab (*New runs use config*), or on the command line
with `TRAIN_FOREVER.cmd --run-name my-run --config configs/<file>.toml`. To try different
learning values, copy a config, edit the copy, and start a new run with it.

**forever-v1** (run `main`), compared with the earlier QR-SAC recipe:

- discount 0.999 → 0.995 (about a 10 s horizon);
- fixed entropy temperature (the automatic target ran away in the long 250k run);
- an episode that ends by sustained reversing pays the stuck penalty.

Result of the first 4-hour v1 session (201 laps): the safety net worked (1 promotion,
5 rollbacks), but every 20-lap stretch made the deterministic driver 0.5–1.0 s slower; it
drifted toward braking and coasting less. The champion stayed around 53.7 s.

**forever-v2** (run `v2`), changed from v1 in response:

- discount back to 0.999;
- tether to the champion 0.1 → 0.5 (`policy_guard.kl_coefficient`), so pedal habits drift less
  between tests;
- champion tests every 10 training laps instead of 20 (a panel / command-line setting).

These are informed bets, not proven improvements; the champion tests decide what is kept.

**forever-tickgym-v1** (run `tickgym-v1`) keeps v3-steer16's learning settings and drives a
headless tickgym gym instead of the visible game: no game window, about 5 times real time.
See [TICKGYM_TRAINING.md](TICKGYM_TRAINING.md).

### Reward time clock

The shared pipeline charges the reward's time penalty with Python's `time.monotonic`, which
ticks every 15.6 ms on this PC, so each 50 ms step reads as 47 or 63 ms (see
`docs/HOST_CLOCK_QUANTIZATION.md`). With `race_time_v1` the trainer charges the game's own
race-timer difference between the two observed frames instead. That is exact, and the
penalty then adds up to the lap time.

- New runs use `race_time_v1` by default; `--reward-dt received_monotonic_v1` keeps the old
  charge.
- An existing run switches at its next start, from the panel, the shortcut or the command
  line. This command does not drive the game and refuses while a session is running:

  ```bash
  .venv\Scripts\python.exe tools\train_forever.py set-timebase --run-name v2 --reward-dt race_time_v1
  ```

- The switch is recorded in `run.json`, the saved state and a `timebase_changed` event.
  `status` shows which clock a run uses.

## Files

Everything for a run lives in `runs/forever/<run-name>/` (default `main`):
`trainer-state.pt` (learner, champion, counters), `replay.pt`, `champion-actor.pt`,
`status.json`, `events.jsonl` (every episode, test and decision), and `console.log`.

Lap times come from the project's first terminal race timer. They are useful for
comparisons but are not official PB evidence.
