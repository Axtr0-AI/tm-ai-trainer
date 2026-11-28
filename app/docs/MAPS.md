# Training on more than one map

Each map is a **track**: a folder `tracks/<id>/` with `track.json` and the map's reward line
(`centerline.csv`). A run is created for one track and keeps it for good, so every map has
its own runs, drivers, champions and history, and nothing from one map is saved over
another.

## The short version

1. Load the TMRL plugins in the game (F3, Openplanet > Signature Mode > Developer, then
   load TMRLSpeedrunBridge from the Developer menu). They need Openplanet and Club access;
   the AI Trainer window installs them. TICK must be running too.
2. Open the control panel and drive into a map.
3. A map the panel knows: it switches to that map and its last run.
4. A map it has never seen: it asks for one lap. Restart the race, drive one full lap down
   the middle of the road, and the map is set up with a first run ready to start.
5. Press Start training. Going back to another map later brings back that map's run.

Without the plugins the panel cannot see which map the game is on; pick the map yourself
under Settings, *Map and run*.

## What a track holds

| Field | Meaning |
|---|---|
| `map_path` | the `.Map.Gbx` file (a path under your home folder is stored with `~`) |
| `map_uid` | the map's identity; a run refuses to drive any other map |
| `centerline` | the reward line: the route as points 4 m apart |
| `pb_seconds` | your best time, for the panel's progress bar and "stop at PB" |
| `episode_timeout_s` | the longest a training lap may take on this map |
| `reference_time_s` | the time of the lap the line was made from |
| `kill_blocks` | boxes where a training race ends if the car drives in (see "Kill blocks") |
| `reward` | reward values this map changes from the recipe's (see "A map with a hard start") |

The recipes in `configs/` stay free of any map. When a run starts, its recipe gets the
track's reward line, map identity, time limit and changed reward values put in
(`tracks.apply_track`). A run made
before tracks existed has no record, belongs to TMRL-TRAIN and loads its recipe unchanged.

## The reward line

The reward pays for progress along the line, and the driver sees the next points of the line
as its view of the road ahead. So the line should follow the **middle of the road**.

A line is made from one lap driven on the map. Only the car's positions are kept, smoothed
over 12 m and spaced 4 m apart; no speed and no inputs are stored, and the file says so in
its header (`contains_speed_or_inputs=false`). The line then runs straight on for 30 m past
where the lap ended, so progress keeps counting until a car is through the finish wherever
it crosses.

For the lap:

- drive down the middle, at any speed; slow is fine;
- do not cut corners or follow a racing line, because the driver would be shown that line;
- finish the lap in one go, without reversing or respawning.

Two ways to give the lap:

- **Drive it in the game** (the panel records it, see below). Positions come from the
  bridge plugin's telemetry.
- **A TICK input file** of a lap. It is replayed in a headless gym, which gives the exact
  position on every tick.

Other sources, and why they are not used by default:

- **The map's blocks** (how TMRL-TRAIN's line was made): no driving, but it needs the
  TMRLMapGeometryExtractor plugin and only understands plain road blocks.
- **The AI's own first finish**: no human input at all, but the AI would have to reach the
  finish with checkpoints as its only reward first. Not built.

## Following the game's map

With *Follow the map I am on in the game* ticked (Settings, *Map and run*; on by default),
the panel reads Openplanet's log every two seconds. The TMRL plugins write the map's UID
there whenever the game enters or leaves a map, so the panel needs no telemetry connection
for this.

- On a map with a track, the panel switches to it: that map's last run, its PB, its charts.
- While a session started from the panel is running, it does not switch. It says so once
  and switches when the session stops.
- A map shared by several tracks keeps the one in use.
- On a map with no track, it looks for the map's file (by the UID in each file's header)
  and starts recording a lap. It looks under `Documents/Trackmania/Maps` first, then among
  the maps the game has downloaded (`C:\ProgramData\Trackmania\Cache`), which is where a
  campaign, Weekly Shorts or club map is once it has been played. A downloaded map is
  copied to `runs/maps/<uid>.Map.Gbx`, because the game may empty its cache, and its track
  records `"downloaded": true`.

## Setting up a new map from a lap you drive

When the game is on a map with no track, the panel asks for one lap and reads the game's
telemetry until it has a clean one:

- the lap must be seen from its start, so restart the race first;
- a respawn, or a jump of more than 30 m between two packets, discards the attempt. A
  jump in the lap's first 1.5 s is the restart itself (the game sets the new race's clock
  a few packets before it puts the car back on the start line) and only starts the line
  again from where the car lands;
- the lap ends when the game reports the finish, or when the car reaches the finish
  trigger's shape (taken from a gym on the same map). The second matters with TICK
  attached, which can keep the race going past the line.

The lap's positions become the track's reward line, the track is saved, and the panel
switches to it with a first run proposed: a headless league with one GPU learner that
learns the map from scratch (see TICKGYM_TRAINING.md; choose *Headless league (several
cars)* under *New runs drive* to learn on the CPU instead). Nothing trains until Start is
pressed.

Only one program can read the plugin's telemetry at a time. The recording stops as soon as
the lap is done, the game leaves the map, or training or Play is started.

When a lap is not accepted, two files say why. `runs/control-panel.log` keeps every line
the panel's log has shown. `runs/lap-capture-trace.csv` holds what the last recording
attempt saw: one line per telemetry packet (race time, position and race state, no inputs
or speed) and a `#` line whenever the recorder's message changed. A complete lap in that
file can be made into the track afterwards without driving it again.

First real use (2026-11-13, Weekly Shorts map "4 - Two Taps Four Luck", TICK attached):
every attempt was discarded as a jump at the restart until the rule above was added. The
game never reported the finish; the finish trigger's shape ended the lap at 15.050 s. The
track `4-two-taps-four-luck` was then built from the saved trace.

## Where the line ends, and cars that leave the route

Two things about a line made from a lap came out of that map (measured 2026-11-13).

**The line ends in the middle of the finish.** A map's finish is one or more triggers; on
that map three rings, each 26 m across and under a metre thick. The lap reached the one
beside the end of the last straight, which faces sideways, 2.5 m inside its edge and off a
wall. A line that copied the lap ran on past the ring's edge, so cars following it drove
past the finish: from scratch, a 10-car league reached 99 % of the lap within two minutes
and then finished 4 of about 17,000 laps in 28 minutes, and no test lap. The builder now
takes the trigger the lap reached (`finish_gates`, `finish_gate_reached`), moves the
line's last 100 m over gradually so that it ends in the trigger's middle, and runs the
30 m after the finish through the trigger instead of straight on (`steer_to_gate`). The
map's geometry decides this, not how anyone drove.

**A car far under the line has left the route.** Progress is measured along the line
wherever beside or under it the car is, so a car that dropped off the road and stopped
under the line was credited with the stretch above it, up to the whole lap. A track can
set `fall_below_m`: a car more than that far under the line ends its race as a stuck car
does, and the fall earns no progress (in the gym; `TickGymEnvironment`). Tracks made from
a lap since version 0.5 get 25 to 30 m: at least 25 m, more where the line itself drops
further (its largest drop within 24 m plus 6 m), at most 30 m; the value is logged when
the track is made. Before 0.5 they got 6 m, which ended most races on maps with drops and
had to be raised by hand on four of seven test maps; tracks made then keep their value.
`4-two-taps-four-luck` has 12 m, because its finish ring hangs beside the road and a car
dropping into its lower half is still finishing. TMRL-TRAIN has none: its runs began
without the rule.

Since 0.5 a lap given as a PB replay, a game replay or a TICK input file gets the same
finish fix as a lap captured in the game (the line's end moved into the finish trigger);
if the line into the trigger's middle does not follow the lap, the plain end is kept. A
map added with no lap gets a 120 s race limit (60 s before 0.5; add such a map again to
get the new limit), and a new track whose line carries checkpoint numbers (from a
replay, a scan or the no-lap stage) accepts a checkpoint taken earlier than the setup lap
did instead of freezing the car's progress (`checkpoint_regression_tolerance` 1).

With both, and the learner changes in TICKGYM_TRAINING.md (finished laps kept apart, more
randomness until the first champion), the same league from scratch:

| Minute | Laps finished |
| --- | --- |
| 1 to 4 | 13 of 1,772 |
| 5 | 42 of 630 (7 %) |
| 6 | 261 of 751 (35 %) |
| 7 | 492 of 828 (59 %) |
| 8 | 82 % |

Its first champion (every lap of a test finished) was timed at 17.178 s after 5.9 minutes;
the lap the line was made from took 15.050 s. The four changes were tested together, so
which of them is needed is not established; the three learner and fall changes without the
new line end finished no training lap in 11 minutes.

The game's checkpoint counter is not the gym's, so a line recorded this way carries no
checkpoint labels; the progress search then works on position alone, as on TMRL-TRAIN.

## Adding a map by hand

In the control panel: Settings, *Map and run*, **Add a map ...**. While the game is on a
map with no track, that button sets up that map from a lap you drive, exactly as following
the game's map does, with no files to pick. When the game is on no map, it asks for the map
file and a lap's TICK input file. Or from the command line:

```
.venv\Scripts\python.exe tools\train_forever.py track-add ^
    --map "<path>\My Map.Map.Gbx" --lap "<path>\my-lap.txt" --pb 61.25
```

`--id` and `--name` override the names taken from the map file. Without `--pb` the lap's own
time stands in until you set a real one in the panel. The command checks the line by
following the lap along it the way training does, and refuses a lap that does not finish.

A track is never replaced: its runs depend on its line. To change a line, add the map again
under another `--id`.

`train_forever.py tracks` lists the tracks and the runs on each.

## Training on a map

In the control panel, choose the map under *Map and run* (or let it follow the game). Only
that map's runs are offered, and the PB switches with it. For a map with no runs yet the
form proposes a first run: a headless league that learns from scratch.

From the command line, a new run takes `--track <id>` and then drives a headless gym on that
track's map (`--backend live` drives the game instead):

```
.venv\Scripts\python.exe tools\train_forever.py train --run-name my-map-1 ^
    --track my-map --league-members 10 --league-recipe calm ^
    --fresh --no-rollback --adopt-margin-ms 1000
```

An existing run needs no `--track`; giving a different one is refused.

What the panel sends for a new league:

- **One GPU learner** (the default for a map with no runs): `--shared-learner cuda`, with
  `--fresh` or `--source-run <a champion of the larger driver>`.
- **From scratch on the CPU**: recipe `calm` (two big-a cars and eight calm ones), `--fresh
  --no-rollback`, cars adopt the leader when more than 1 s behind.
- **From a champion of the larger driver** (any map): recipe `calm-only`, `--no-rollback`,
  adopt at 0.3 s. Starting a new map from another map's champion is allowed, since the
  driver's inputs are relative to the car and the line, but it has not been tried.

## Kill blocks: ruling a route out (2026-11-14)

A kill block is a box you place where you do not want the AI to drive. In headless
training a car that enters one has its race ended there, with the penalty of a crash and no
progress for the step that took it in. A block counts as entered when the car's body
touches it (1.2 m to either side of the car's middle, not in height), anywhere on the
stretch driven since the last decision. At first only the car's middle was checked, 20
times a second, and a lap at 286 km/h cut 0.8 m through a block's corner between two
checks without being ended. The driver learns to keep out and has to find and
learn another way round by its own driving. A block says where not to drive, never where to.

It was built for "4 - Two Taps Four Luck", where the driver settled on a route over the
lower floor and never took the stronger boost pad on the lane above it (see "Scouting cars"
in TICKGYM_TRAINING.md).

**In the control panel:** *Settings*, *Map and run*, **Kill blocks ...**. The window lists
the map's blocks and shows the map from above: the map's own line in grey, a lap by the AI
of the run on screen in orange, the blocks in red. *Add at the car* puts a block where your
car is in the game, lying along the way it faces (32 m long and wide, 16 m high, reaching
3 m under the car); *Move to the car* moves the selected one. Name, centre, length, width,
height and direction can be typed. *Save* writes them to the track's record
(`track.json`: `kill_blocks`, at most 32). Saving warns when a block covers part of the
map's own line, since races that follow the line would end there.

**In the game:** the Openplanet plugin `TMRLKillBlocks` draws the blocks of the map you
are on (red boxes with their names). With the Openplanet overlay open (F3) click a block's
name to pick it, drag the round handles to move it along its three directions and the
square handles to size it; the plugin's window (Plugins menu, *TMRL Kill Blocks*) has
*Add at my car*, exact numbers, the direction slider and *Delete*. Install it by copying
the folder `openplanet\TMRLKillBlocks` into Openplanet's `Plugins` folder
(`%USERPROFILE%\OpenplanetNext\Plugins`), and load it like the telemetry plugin
(Developer signature mode, then load the folder plugin, or restart the game). It only
draws and edits boxes; it touches nothing of the race.

The plugin keeps a map's blocks in `OpenplanetNext\PluginStorage\TMRLKillBlocks\<map
uid>.json`. While the panel is open it keeps that file and the track's record the same:
whichever was changed last wins, so a block dragged in the game is in the record two
seconds later, and a block changed in the panel shows in the game.

**When they apply:** the next time training on that map starts. A session that is running
keeps the blocks it started with. A driver trained before a block was placed on its route
ends every race there until it learns another way; it is low on randomness by then, so a
new run from scratch is the surer start.

**A league that already has a champion (2026-11-16).** Its champion and fastest lap stand
for the old route, and a league only replaces a champion with a faster one, so left alone
they would stay on show however well the cars learned the new route. When a league starts
and a block has been added, moved or resized since its records were made (or its fastest
lap's path passes through a block), `forever_league.set_aside_records` moves them into
`<run>/before-new-blocks/<date>/`: the league's champion files and fastest lap, and each
car's fastest lap. Nothing is deleted. Each car's champion loses its time until its next
test, and the first driver to finish every test lap under the present blocks becomes the
champion, even if it is slower than the old one. The blocks a league's records were made
under are kept in `<run>/kill-blocks.json`. Taking a block away sets nothing aside. A GPU
league's learner does not go back to its random "no champion yet" setting for this.
Checked by tests and on a copy of the Vacanza league's files (36 files moved, 10 cars
told); not yet seen through a real restart.

**A GPU league's saved rows (2026-11-28).** The shared learner saves the map's kill blocks
with its kept finished laps and with its replay. The kept laps are left out when a block was
added, moved or resized; the replay after any change, a block taken away included, as it
holds races that ended in the old blocks. The learner then starts with an empty replay and
waits for fresh rows before it learns again, as after any restart with few rows. Rows saved
before the blocks went with them (by version 0.5) are taken back on a map with blocks only
if they were saved after the track's record (`track.json`, where the league copies blocks
moved in the game before the learner starts) was last written, and left out otherwise;
either way the learner's log says so, and their next save records the blocks. An update of
the trainer rewrites the record of a track that comes with it, so on such a track with
blocks the first start after the update leaves them out. On a map with no blocks they are
taken back as before. Checked by tests only.

The simulator also now keeps the path of a run's fastest lap (`best-lap-path.csv`, the
car's position at each decision), which is what the editor draws in orange.

Checked (2026-11-14):

- On the real simulator the league's driver finished its lap with a block 200 m above the
  road and had its race ended, as a stuck car's is, on entering a block placed on its route
  (decision 107 of 317).
- The plugin loaded in the game without errors; a block was added at the car, dragged,
  turned and sized there, and read back by the panel and the trainer.
- A league from scratch with one block on the old driver's route (`two-taps-blocks-1`, 10
  cars, one GPU learner, block 66 x 32 x 16 m at about (1064, 47, 802)). In its first two
  minutes 38 % of the races that ended stuck ended in the block's stretch of the lap;
  after that none did. After 15 minutes it finished 98 % of its laps, its champion was
  17.351 s, and its fastest lap (17.124 s) crossed the stronger boost pad on the lane
  (z 751 to 754, height 42) where the old driver passed 37 m to the side on the lower
  floor. Its cars were 3 m from the map's line at 30 % and 40 % of the lap, where the old
  driver was 30 to 36 m from it.

Not established: whether that league ends up faster than the old one (15.837 s after
about two hours). At 15 minutes it gained 71 km/h at the pad but then slowed to 310 to
320 km/h where the old driver did 344 to 368.

## A map with a hard start: paying more for new ground (2026-11-15)

A track can change values of the recipe's `[reward]` section for its own runs, in
`track.json`:

    "reward": { "new_max_progress_per_m": 0.1 }

Only names of that section are accepted. A run reads them when it is created, so they
belong to a new run; do not change them under a run that has already learned.

**Why it exists.** The recipe pays 0.06 for each new metre of the lap (0.05 for progress,
0.01 for new ground), takes 1 per second, and takes 10 when a race ends in a crash or a
fall. A car that will fall anyway therefore gains from staying in the race only while it
covers more than 16.7 m a second (60 km/h). Below that, every second costs more than it
earns, and the cheapest race is the one that ends at once.

On TMRL-TRAIN and on "4 - Two Taps Four Luck" this never showed: an untrained car gets far
quickly (36 % of the lap in the first minute on Two Taps). On "2 - Vacanza" it did. Its
start is a platform with open edges: a car at full gas with no steering falls off 25 m
after the start, 2.2 s into the race, and a car in reverse falls off the back in 1.5 s.
The first league there (10 cars, one GPU learner, recipe values) went like this:

| Minutes | What the cars did |
|---|---|
| 0 to 1 | sat at the start line until the 60 s limit (typical race 0 %) |
| 2 to 3 | drove a little (typical race 4 to 8 %, best 16 %) |
| 4 to 8 | reversed off the platform: every race ended in 1.5 to 1.7 s at 0 %, about 6,000 a minute |

It was stopped after 8 minutes and is kept in
`runs/archive/2026-11-15-vacanza-first-reward/`.

**The change.** Vacanza's track sets `new_max_progress_per_m` to 0.10, so a new metre pays
0.15 in all and staying in the race pays from 24 km/h. The extra is paid for new ground
only, so driving back and forth earns none of it.

**What was measured.** One league with that value and nothing else changed
(`runs/lab/expL`, `l1-newground`, from an untrained driver):

| Minute | Typical race | Races that finished |
|---|---|---|
| 1 | 14 % | 0 |
| 2 to 6 | 16 % (every car stopped at the same place) | 3 in all |
| 7 | 30 % | 32 of 1,283 |
| 8 | 100 % | 397 of 611 |

When it was stopped at 9.3 minutes its champion was 25.258 s and its fastest lap 22.931 s.
One run of each kind; the user's PB on the map is 16.190 s.

**What it costs.** A crash now also loses the pay of the metres not driven: up to 119 on
this map instead of up to 48. The driver should be somewhat more careful for it. Whether
that slows the last tenths has not been measured.

**Not explained.** Cars in both leagues stopped at 16 % of the lap for minutes. A plain
aim-at-the-line probe at full gas loses speed there (123 to 80 km/h within a quarter of a
second) and then drives on to the finish in 17.65 s, so something on the road slows a car
at that place; what it is was not looked at.

When a new map's cars reach 0 % for minutes, look at how the races end before anything
else (`episode_timeout` at 0 %: sitting still; `stuck` after one or two seconds: ending
the race on purpose).

## What has been checked (2026-11-13)

- **Line from an input file.** The builder was run on TMRL-TRAIN with one of the AI's own
  laps. It took 1.5 s and gave a 2,656 m line that starts on the same point as the
  block-built 3,000 m line and stays within 12 m of it (the AI cuts the corners the block
  line follows).
- **Training on a built line.** One calm2 car trained from scratch on that line, as a run on
  its own throwaway track, reached 95 % of the lap on its 25th lap and finished its 29th,
  3.9 minutes in. That was before the 30 m run-out was added; three of its last six laps
  stopped at 99–100 % without finishing, which the run-out is meant to prevent.
- **Reading the game's map.** With the plugins loaded, the watcher read the map's UID from
  the real Openplanet log, and the UID was matched to its file among 22 maps in 18 ms.
- **Ending a lap by the finish's shape.** The AI's 48.474 s lap was fed to the recorder as
  if it were telemetry in which the game never reports a finish; the recorder ended it at
  48.440 s using the trigger read from the real gym.
- **The panel.** Started hidden with a pretend game: it followed the map, waited while a run
  was training, proposed a from-scratch league for a map without runs, and began recording
  for a map without a track. The settings page needs 1,001 px of height.

## Not checked yet

- **A lap you drive.** The recording has only seen replayed positions, never live telemetry
  from a person driving. This is the part most likely to need a fix.
- **The 30 m run-out** on a real run.
- **A map other than TMRL-TRAIN.** Checkpoints, several laps, other surfaces, jumps and
  respawns are handled in code but have not been driven.
- Whether the reward's constants, tuned on TMRL-TRAIN, suit longer or slower maps. On
  Vacanza they did not (see "A map with a hard start"); a new map made from a lap still
  starts with the recipe's values.
