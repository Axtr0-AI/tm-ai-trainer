# Headless training with tickgym

*This guide was written for the project the trainer comes from. A few tools it names
(settings_queue.py, branch_audit.py, check_card_replay.py, check_fast_learner.py) are not in
the download; the control panel does what most people need.*

A forever run can drive a [tickgym](https://tm.achepta.com/tickgym/) gym instead of the
visible game. TICK simulates the game's own physics with no window, so the run needs no
gamepad, no focused window and no real-time clock. Everything else is the forever trainer
described in [FOREVER_TRAINING.md](FOREVER_TRAINING.md): the same learner, tests against the
champion, promotions, rollbacks, session limits and control panel.

Training on maps other than TMRL-TRAIN, and how a map's reward line is made, is in
[MAPS.md](MAPS.md).

## Before you start

- TICK 3.0 or newer is running (it starts the Optimizer service tickgym talks to).
- `tickgym` is installed in the project environment: `.venv\Scripts\python.exe -m pip install tickgym`.
- Trackmania does not have to be on the map, or open at all.
- The panel's Brute force and Auto TAS use TICK's own brute force, which needs tickgym 1.2 or
  newer and TICK 3.5 or newer: every attempt is timed at the finish, to fractions of a
  millisecond, and the best lap is added to the input collection open in TICK when that is the
  map's. With an older tickgym or TICK, Brute force falls back to the project's own search
  (`tools/brute_force.py run --engine ours` picks that one) and Auto TAS does not start. To
  get tickgym 1.2 in a trainer set up earlier: `.venv\Scripts\python.exe -m pip install -U tickgym`
  (on Linux `.venv/bin/python -m pip install -U tickgym`).

## Start, stop, watch

The run `tickgym-v1` already exists. Any of these starts or resumes it:

- Control panel: on the Settings tab choose *Use run* `tickgym-v1`, save, then Start.
- `TRAIN_TICKGYM.cmd` (stop with `STOP_TICKGYM.cmd` or Ctrl+C).
- `.venv\Scripts\python.exe tools\train_forever.py train --run-name tickgym-v1`

To see a lap in the real game, load one of these files in TICK's input editor on the map:

- `runs/forever/tickgym-v1/best-lap-inputs.txt`: the fastest lap driven so far, training
  laps included. `best-lap.json` next to it records its time.
- `runs/forever/tickgym-v1/champion-lap-inputs.txt`: the champion's lap, written by
  `train_forever.py play --run-name tickgym-v1` (the panel's Play button).

Play on a headless run then shows the same driver in the real game: one lap (or `--laps`)
through the live path, so Trackmania must be on the map with the bridge plugin running and
its window clicked when asked. `--no-demo` skips that. The shown lap is driven live, with
the game's real-time delays, so its time differs a little from the exact headless lap.

These files are for watching locally. They are the AI's own driving and are never read back
as training data.

## In the control panel

A headless run starts, stops and plots like any other. The panel shows `headless` next to
the run name, and the Play champion button drives one lap and writes
`champion-lap-inputs.txt`. The *Training speed* tile shows race time driven per second of
real time over the last 20 training laps (about 1.0x for the live game).

To create a headless run from the panel, on the Settings tab type a new run name and set:

- *New runs use config*: `tmrl-train-qrsac-forever-tickgym-v1.toml` (or a copy of it);
- *New runs drive*: `Headless (tickgym)`;
- *New runs start from the champion of*: an existing run, or the original source397b driver.

The map file is the one an earlier headless run used. These three choices only apply when a
run is created.

A run that was started somewhere else (a queue of leagues from `tools/settings_queue.py`, a
command) is put on screen by itself while it trains, with its own map name and PB; the
header says `started outside this panel`. Only what is shown changes: the settings, the
kill blocks, Start and Play keep to the map and run chosen in the panel, and saving the
settings does not touch the other run's stop rules. Stop does end it. The panel goes back
to the chosen run ten minutes after that run has ended, so a queue's pause between two
leagues does not flip the screen. Before 2026-11-20 such a run could not be looked at
while it trained: the panel showed `Busy` and refused to switch runs.

## Creating another gym run from the command line

Only a new run can choose what it drives; the choice is recorded in the run's `run.json`.

```
.venv\Scripts\python.exe tools\train_forever.py train --run-name <name> ^
    --backend tickgym --map "<path>\tmrl-train.Map.Gbx" ^
    --config configs\tmrl-train-qrsac-forever-tickgym-v1.toml ^
    --source runs\forever\sources\v3-steer16-champion-20261112.pt ^
    --source-sha256 269fb5a154f68d8d4e51cae6968efcb7e3036f36d66a0282037f7c6e23377330
```

`--source-run <run>` starts from that run's champion instead of `--source`; the trainer
packages it into `runs/forever/sources/`. `--gym-steering direct_v1` rounds steering to the
nearest of the 127 levels instead of reproducing the live gamepad's dead zone. `--gym-seed`
sets the race seed.

## What the gym changes

| | Live game | Gym |
|---|---|---|
| Car | visible game, virtual gamepad | TICK's headless physics |
| Decision | every 50 ms of real time | every 5 physics ticks (50 ms of race time) |
| Telemetry | Openplanet bridge, about 20 frames/s | returned by each step |
| Restart | restart key, countdown, about 2 s | instant |
| Timing noise | host clock, frame arrival | none: time is the race clock |
| Repeat laps | differ by a few hundredths | identical for the same inputs |

Observation, progress, reward and episode rules are the shared pipeline's, unchanged
([tickgym_environment.py](../src/tmrl_speedrun/tickgym_environment.py) translates each gym
sample into the bridge's frame layout). The translation was fitted on the 100,000 live rows
of the v3-steer16 replay:

- **Axes.** X left, Y up, Z forward: the bridge's left/up/forward are the rotation's columns.
- **Steering.** Negative is left. The live game applies a rescaled 3 % dead zone to the
  gamepad stick and truncates to 127 levels; `live_gamepad_v1` reproduces that (99.8 % of
  steady live rows match exactly).
- **Engine RPM** is not in the physics state tickgym publishes. It is rebuilt from gear and
  speed with a per-gear linear fit. With the rebuilt value the v3 champion's steering moves
  by 0.005 on average and 1.1 % of its pedal choices change.
- **First decision.** The reset state is the one before the first race tick (race time
  -10 ms), so the first action applies from tick 0 and no time is lost at the start.
- **Flags.** The bridge's touching-ground and in-air flags were never set in live play and
  stay false. Off-zone is always false.

## Champion tests: several starts, not one lap

A gym lap is exactly repeatable, but one lap time is a poor measure of a driver. Measured
on the league's champion (2026-11-12), deterministic laps from starts delayed by 0 to 7
ticks of no input, each timed from its own start:

    52.714  53.499  52.744  52.749  52.844  52.829  52.794  52.749   (mean 52.865, sd 243 ms)

Weight noise of one part in ten thousand moved its lap by as much (sd 398 ms). Most drivers
have a fast pace and an occasional lap about 0.7 s slower, and which one a single lap shows
is chance. With one lap per test the ratchet was mostly promoting lucky laps: in 112 tests
the new driver was faster 7 % of the time and never by 100 ms, and the "champion" it was
measured against was itself the luckiest lap so far (52.714 s against its own 52.865 s
average), which is why new drivers looked 0.14 s slower.

So in a gym, lap `n` of a test block starts with `n` ticks of no input
(`TickGymEnvironment.delay_start`) and is timed from that start:

- Both drivers face the same starts. *Test laps per driver* is how many: 8 is a good value
  (the average of 8 laps moves about a third as much as one lap).
- A candidate that wins the first block is re-tested on fresh starts (8 to 15 for 8 laps),
  and is promoted if it leads over both blocks by the promotion margin.
- A champion's time is its average over the first block's starts. That is the number a
  league compares between cars. The champion's laps are driven once and remembered until
  the champion changes, so a test usually costs only the candidate's laps.
- League cars only compare times measured the same way: the board records the protocol
  (`start_variants_v1x<laps>`), and a champion timed another way is simply replaced. On a
  map whose race limit is over 2 minutes, a lap that does not finish scores that limit
  instead of 120 s, and the protocol says so (`..._nf<ms>`). The record board (the fastest
  driver from the real start, an Advanced option) has its own protocol,
  `standard_start_v1`: its time is one lap from the real start, whatever the number of
  test laps.

The fastest single lap any car has driven is still kept as `best-lap-inputs.txt`. Expect a
champion's averaged time to be slower than its luckiest lap. One test lap per driver
(`--laps-per-side 1`) is the old behaviour: it hunts for one fast lap from the standard
start, which is a real, replayable lap but says little about the driver.

**What the fair test showed (league, 8 minutes, 64 tests of 8 starts each).** The league's
champion, 52.594 s on its luckiest lap, averages 52.878 s. Every car's new driver averaged
slower than it, by a median of 146 ms; one of 64 led its first block (by 9 ms) and lost the
re-test. So 10 to 30 laps of learning make this driver slightly worse on average, not
better. The champion gains before this (52.859 to 52.594 s on single laps) were faster
laps found by chance, not better driving. A tenth of a second of lap time is about 0.04 %
of an episode's reward, which is below what this critic can tell apart; fine-tuning with
these settings has reached its limit near 52.9 s. Closing the remaining 3.5 s to the PB
needs a different driver (network size, look-ahead, exploration), not more laps of this.

## Results (2026-11-12)

- The v3-steer16 champion, trained only in the live game, finished its first gym lap in
  **53.664 s** (its live test laps averaged about 53.5 s). A second lap was identical.
- One gym simulates about 4,600 five-tick steps per second with no lidar, about 230 times
  real time. With the policy in the loop a deterministic lap takes about 0.9 s.
- Training runs at about **5 times real time**: one learner update per decision takes about
  10 ms, so a 54 s lap takes about 10 s. The simulator is idle most of that time.
- First session of run `tickgym-v1`: 30 training laps and 2 test blocks in 5 min 11 s, every
  lap finished. Training laps ranged from 52.904 s to 54.579 s; the best is faster than any
  training lap of the live v3-steer16 run (53.060 s). Both tests kept the champion (the
  candidate was 215 ms and 305 ms slower), so nothing has been promoted yet.
- Its first promotion came at the test after lap 60: 53.664 s to 53.254 s.

## League: several cars at once

The fastest way to train on this PC is a league
([forever_league.py](../src/tmrl_speedrun/forever_league.py)): several headless trainers
running at the same time, one per CPU core, that share the fastest champion any of them
finds. A learner this small cannot use more than a core or two, so the other cores are
better spent on more learners than on one bigger one (see *Training speed* below).

Every car is an ordinary forever run with its own gym, replay, random stream and learning
settings. A gym lap is exactly repeatable, so a champion's lap time means the same thing in
every car. After each of its champion tests a car

- publishes its champion to the league when it is the fastest so far, and
- adopts the league's champion when that beats its own by the promotion margin. It keeps
  its own replay, learning settings and entropy temperature, and starts with fresh
  optimizers, as a newly seeded run does.

The league folder `runs/forever/<league>` looks like one run: its status, event log and
console log merge every car's laps and tests, `champion-actor.pt` is the league's fastest
champion, and `best-lap-inputs.txt` is the fastest lap any car has driven. The cars' own
runs are `<league>-m01`, `<league>-m02` and so on.

**Use it** like any run: in the control panel choose *Use run* `tickgym-league`, save and
press Start (or `TRAIN_LEAGUE.cmd` / `STOP_LEAGUE.cmd`). Start and Stop act on every car, a
stop saves each of them, and the next start resumes them. Stop any single run first: runs
that train at the same time slow each other down.

**Create one** from the panel (Settings: a new run name, *New runs drive* `Headless league`,
the number of cars, and the run whose champion it starts from) or from the command line:

```
.venv\Scripts\python.exe tools\train_forever.py train --run-name <league> ^
    --league-members 10 --backend tickgym --map "<path>\tmrl-train.Map.Gbx" ^
    --source-run tickgym-v2-fast
```

`--source-run` may also name a league, meaning its fastest champion.

A new league's cars follow a fixed mix (`DEFAULT_RECIPE`), so the champion tests can show
which way of learning finds faster laps: most use `tickgym-v2-fast`, some
`tickgym-v2-fast-bold` (a looser tether to the champion and a faster actor), some
`tickgym-v1` (one small update per decision), and some run a 2 or 4 times higher entropy
temperature. `--league-config <file>` gives every car the same config instead. Configs in
one league must agree on driving, reward and network shape (`check_compatible`).
`train_forever.py status --run-name <league>` lists every car with its champion, speed,
promotions and adoptions.

Measured on the Ryzen 7800X3D (8 cores, 16 threads), 2026-11-12, with a single run training
alongside:

| Cars at once | Each car | Combined |
|---|---|---|
| 1 (tickgym-v2-fast, 2 threads) | 17.6x | 18x |
| 6 (fast, 1 thread each) | 13.6x | 81x |
| 10 (fast, 1 thread each) | 12.0x | 120x |
| 14 (fast, 1 thread each) | 9.3x | 130x |
| 12 (tickgym-v1, 1 thread each) | 4.8x | 57x |

Run `tickgym-league` (10 cars, the default mix, seeded from the `tickgym-v2-fast` champion
at 52.859 s) ran at about 78 times real time combined while that single run and the test
suite were also running, and at 83 to 93 with nothing else running. Every car measured the
seed champion at exactly 52.859 s. In its first ten minutes (829 laps, 12 hours of racing)
one `tickgym-v2-fast-bold` car found a 52.794 s and then a 52.714 s champion, and each time
the other cars adopted it at their next test. Stopping saves all ten cars in about 3 s.
Started, stopped and played from the control panel's own code with the window off-screen.

What a league does not do: its cars do not share driving data, and nothing here says yet
which recipe learns best. That is what the per-car promotion counts are for.

## A new driver from scratch (the "big" recipes)

Fine-tuning the 64x64 driver stopped near 52.9 s (see *Champion tests* above), so the
`tmrl-train-qrsac-forever-tickgym-big-*.toml` configs change the driver itself and train it
from nothing, which a gym makes affordable:

- network 64x64 -> 256x256;
- look-ahead 4 points to 60 m -> 9 points to 200 m (136 inputs instead of 106);
- no tether to a champion and a learned entropy temperature (it starts at 0.1, forty times
  the old driver's fixed value), so the driver explores properly;
- replay 100,000 -> 200,000 rows.

Driving, reward and episode rules are unchanged. The four recipes (a to d) differ only in
how they learn: update size and cadence, step sizes, target smoothing.

Two trainer options make a from-scratch run possible, both chosen when a run is created:

- `--fresh` starts from an untrained driver and an empty replay (no `--source`).
- `--no-rollback` never returns the learner to its champion. An untrained driver's first
  champion cannot drive, so a rollback would undo everything; the champion is then simply
  the best driver tested so far (first: the first one that finishes every test lap).

Run `tickgym-big` is a league of ten such cars (`--league-recipe big`):

```
.venv\Scripts\python.exe tools\train_forever.py train --run-name tickgym-big ^
    --league-members 10 --league-recipe big --backend tickgym ^
    --map "<path>\tmrl-train.Map.Gbx" --fresh --no-rollback --adopt-margin-ms 1000
```

A car whose champion cannot finish yet continues from the league's champion as soon as
there is one, and afterwards whenever it is more than `--adopt-margin-ms` behind. The cars
log how far each unfinished lap got (`stuck at 23%`), and the panel shows that until the
first finish.

First session (2026-11-12, 14 minutes, about 49 times real time combined): a single car had gone from 6 % to 92 % of the lap in 4 minutes; in the league every car was finishing laps within about 6 minutes, the first champion (all 8 test starts finished) was timed at 69.847 s after 5.5 minutes and the next at 65.692 s after 12.7 minutes, and the other cars adopted each. Whether this driver passes the old one's 52.9 s average needs hours, not minutes.

Later sessions the same day: the champion passed the old driver's 52.878 s after 96 minutes (52.052 s) and reached 50.596 s after about 3.8 hours. Then it stalled: in the last 90 minutes it gained 0.28 s, the typical training lap stayed at 54.4 s, and no car found a faster champion in the final 53 minutes. Of the 41 league champions, the three big-a cars found 34, big-b 3, big-c 4 and big-d none.

## Less forced randomness (the "calm" recipes)

The stall has a measurable cause. With `target_entropy = "auto"` the trainer holds the driver's randomness at -1 nat for steering plus 0.98 x ln 4 for the four pedal modes, +0.359 nats in total, and the stalled drivers sat exactly on it (0.365 measured over 20,000 replayed states of the champion's car):

- where the driver preferred full gas (85 % of states) it did something else one decision in five (coast 8 %, gas and brake together 9 %, brake 2 %);
- its steering had a standard deviation of 0.31 of full lock;
- its training laps took 54.4 s while the same driver without the randomness took about 51.1 s.

The driver learns from the random laps, so what it learns is a line that survives its own wobble. `tmrl-train-qrsac-forever-tickgym-big-calm{1,2,3}.toml` are big-a with the target set to -1, -2 and -3 nats and nothing else changed; the temperature is still learned, so it falls on its own until the randomness matches the target.

League recipe `calm` runs three calm1, three calm2 and two calm3 cars next to two unchanged big-a cars, all continuing from the from-scratch league's champion, so the fair tests show which target, if any, gets past the stall:

```
.venv\Scripts\python.exe tools\train_forever.py train --run-name tickgym-calm ^
    --league-members 10 --league-recipe calm --backend tickgym ^
    --map "<path>\tmrl-train.Map.Gbx" --source-run tickgym-big --no-rollback ^
    --adopt-margin-ms 300
```

A saved run refuses a changed config, which is why this is a new league and not a change to `tickgym-big`.

Result (2026-11-12, one 25-minute session of `tickgym-calm`, about 60 times real time combined, tests of 8 starts with a 30 ms margin):

| Recipe (cars) | Entropy target | Training laps, last 10 | Newest test averages | League champions found |
|---|---|---|---|---|
| big-a (2) | +0.359 (auto) | 54.85 s | 51.27 s | 0 |
| big-calm1 (3) | -1 | 49.90 s | 49.99 s | 2 |
| big-calm2 (3) | -2 | 49.83 s | 50.28 s | 4 |
| big-calm3 (2) | -3 | 49.78 s | 49.36 s | 2 |

The league champion went from 50.596 s to 49.058 s in eight steps (50.276, 49.845, 49.447, 49.318, 49.268, 49.218, 49.140, 49.058) and was still improving when the session ended; the fastest single training lap was 48.839 s. The unchanged cars found nothing and their training laps did not move, so the entropy target was the stall. 49.058 s is under the 49.314 s human PB on the gym's race timer, as an average over 8 starts; it has not been driven in the real game. Which calm target is best is not settled by 25 minutes: calm3 had the fastest tests at the end, with two cars.

## Training speed

In a gym the learner sets the speed, not the simulator. Per decision, `tickgym-v1` spends
about 9 ms on one batch-32 learner update, 0.3 ms choosing the action and well under 1 ms
simulating. Measured on the Ryzen 7800X3D (2026-11-12, another training running alongside):

| Batch | Best thread count | One update | Samples learned per second |
|---|---|---|---|
| 32 | 1 | 7.3 ms (9.0 ms on 8 threads) | 4,400 |
| 128 | 2 | 9.5 ms | 13,400 |
| 256 | 2 | 12.6 ms | 20,200 |
| 1024 | 8 | 23.4 ms | 43,800 |

Most of an update is fixed overhead, so two things follow:

- **Threads.** The networks are too small to share across cores. `train_forever.py` now
  picks one thread up to batch 64 and two up to batch 256 (`--torch-threads` overrides it;
  0 means every core). A run picks this up the next time it starts.
- **Fewer, larger updates.** `tmrl-train-qrsac-forever-tickgym-v2-fast.toml` does one
  batch-256 update every 8 decisions: the same 32 samples learned per decision in about a
  sixth of the time. Run `tickgym-v2-fast` (seeded from the `tickgym-v1` champion) trained
  40 laps at **15.5 times real time** with the critic stable. Its three tests left the
  champion in place (+245, +75 and +115 ms), which says nothing yet about whether it
  learns as well per lap as `tickgym-v1`; that needs hours, not minutes.

Two trainings at once slow each other down: `tickgym-v1` dropped from 5.7 to 5.0 times real
time while the test ran.

### Would the GPU help?

Not at these batch sizes. Measured on the RX 7900 XTX (PyTorch 2.9.1 on ROCm 7.2.1 in WSL2,
2026-11-12), one learner update costs about 20 ms on the GPU whatever the batch size, and
choosing one action costs 1.5 ms there against 0.3 ms on the CPU:

| Batch | CPU update | GPU update |
|---|---|---|
| 32 | 7 to 10 ms | 18 ms |
| 256 | 13 to 19 ms | 20 ms |
| 1024 | 23 to 41 ms | 20 ms |
| 4096 | 127 ms | 22 ms |
| 16384 | 731 ms | 34 ms |

(The CPU range is Windows `.venv` to WSL.) The GPU only wins from about batch 1024, and at
batch 4096 it learns about 187,000 samples per second against the CPU's best of about
44,000. That much learning is only needed once several gyms drive at the same time, so the
GPU is the last step of that rebuild, not a switch for today's trainer. It would also mean
splitting the trainer: the GPU build of PyTorch lives in WSL and tickgym runs on Windows.

### The larger driver: one GPU learner fed by every gym (measured 2026-11-13)

The numbers above are for the 64x64 driver. For the 256x256 driver (136 inputs), with the
real learner and replay of `tickgym-calm-m04`, one step being a batch drawn from replay
plus one update:

| Batch | CPU, 1 thread (a league car) | CPU, 8 threads | GPU |
|---|---|---|---|
| 256 | 31.9 ms, 8,000 samples/s | 23.4 ms, 11,000 | 25.8 ms, 9,900 |
| 1024 | 109 ms, 9,400 | 51.6 ms, 19,800 | 28.5 ms, 36,000 |
| 4096 | 543 ms, 7,500 | 169 ms, 24,200 | 35.4 ms, 115,800 |
| 16384 | 2,276 ms, 7,200 | 760 ms, 21,500 | 64.7 ms, 253,200 |
| 65536 | - | 3,117 ms, 21,000 | 201 ms, 326,400 |

And how fast gyms drive when nothing learns in their process (the real driver choosing
actions on one CPU thread each): 1 gym 925 decisions a second (46 times real time), 10 gyms
7,881 (394x), 14 gyms 9,518 (476x), 16 gyms 10,198 (510x).

The league today drives about 1,240 decisions a second (62x) and learns from 32 samples per
decision, about 39,700 samples a second over ten cores. Keeping 32 samples per decision, one
GPU learner would allow:

| GPU batch | Samples/s | Decisions/s it can keep up with | Against today |
|---|---|---|---|
| 4096 | 115,800 | 3,620 (181x real time) | 2.9 times |
| 16384 | 253,200 | 7,910 (396x) | 6.4 times |
| 65536 | 326,400 | 10,200 (510x), the most 16 gyms can drive | 8.2 times |

So the hardware supports roughly three to six times today's speed. What this does not show
is how well it learns: a few very large updates are not the same as many small ones, and a
single shared learner gives up the league's ten independent tries. Only a real run can
answer that. It needs the trainer split in two, gyms on Windows and the learner in WSL.

### The shared GPU learner, built and tested (2026-11-13)

A league created with `--shared-learner cuda` has one learner for every car
(`src/tmrl_speedrun/shared_learner.py`, started through `tools/shared_learner.py`). The
cars only drive: each sends its replay rows to the learner and takes the learner's newest
driver before every lap. A few cars (`--learner-testers`, default 2) also test the driver
against the champion; the others never test, because every car has the same driver.

```
.venv\Scripts\python.exe tools\train_forever.py train --run-name <name> ^
    --league-members 10 --backend tickgym --map "<path>\tmrl-train.Map.Gbx" ^
    --fresh --shared-learner cuda --learner-batch 4096
```

- The learner runs in WSL through `tools/wsl_rocm721_exec.sh`; `--shared-learner cpu` runs
  it next to the cars instead, which is only useful for trying things out.
- Cars and learner talk over a localhost socket. Passing files through the shared folder
  was tried first and managed about 15 MB a second, which left the learner reading files
  most of the time (2 updates a second); the socket carries about 600 MB a second.
- Every car gets the same recipe (`--league-config`, default big-calm2).
- The learner saves itself every two minutes and when it stops. If it stops by itself the
  controller stops the cars.
- The recipe's `max_actor_step_kl` is switched off in the shared learner (see below).

Three leagues of ten cars, each from an untrained driver on TMRL-TRAIN for 30 minutes, with
tests of 8 starts and a 30 ms margin:

| Minutes | Ten learners on CPU (recipe calm) | GPU learner, step limit on | GPU learner, step limit off |
|---|---|---|---|
| 6 | 69.847 s | 72.322 s | 64.927 s |
| 10 | 69.120 s | 65.341 s | 60.574 s |
| 15 | 63.044 s | 62.236 s | 55.993 s |
| 20 | 61.176 s | 62.236 s | 53.574 s |
| 25 | 58.154 s | 62.236 s | 51.263 s |
| 30 | 57.476 s | 62.236 s | 50.563 s (at 27.5 min) |
| Driving done | 23 hours | 139 hours | 132 hours |
| Training laps | 1,194 | 7,451 | 8,058 |

With the limit off the GPU league reached the CPU league's final 57.476 s in 13.8 minutes
(the CPU league took 27.8) and was 6.9 s ahead at the end, still finding a new champion
about once a minute. Its learner held about 21 to 25 updates a second (86,000 to 100,000
samples) while the ten gyms drove at about 320 times real time. That run ended 1.5 minutes
early because the PC was put to sleep; nothing in it failed.

The first GPU run froze. `max_actor_step_kl` (0.05 in big-calm2) undoes any update that
moves the driver further than that, and with batches of 4096 every update did: from minute
15 on all of them were undone, the driver stopped changing, every test gave the same
62.236 s, and the entropy temperature fell to 0.00002 because the randomness could no
longer follow it down. The same limit undid 36 to 46 of every 120 sampled updates in the
CPU league's cars, so loosening it there may help too; that has not been tried.

Continuing from a champion (run `tickgym-gpu`, the same day): started with
`--source-run tickgym-calm --shared-learner cuda`, the learner took the 48.419 s champion's
networks and its car's 200,000 replay rows, waited for 200,000 fresh rows, and then learned.
The cars lapped at 48.58 s from their first lap, the champion tested at 48.419 s as in its
own league, and in 30 minutes it came down to 47.625 s in 13 steps (48.068 s after 3
minutes, 47.843 s after 10, 47.729 s after 17). The CPU league had needed 18 minutes for
its last 0.64 s. Stopped and started again, the learner continued from its saved state and
the cars lapped at 47.8 s at once.

Two things make such a start safe:

- a learner that starts from trained networks holds 200,000 rows before its first update
  (`WARM_START_ROWS`), so a few seconds of driving cannot pull its critics off course;
- a car waits for the learner's first driver before it drives (up to 5 minutes), so its own
  untrained driver never fills the learner's replay.

Stopping and starting: the learner saves its networks and optimizers every two minutes and
when it stops, and at a clean stop it also writes its replay to its own side's disk (in WSL:
`~/tmrl-runs/shared-learner/<run>-<10 hex digits>/`, because gigabytes through the shared
folder take minutes). Since version 0.5.1 the folder is named after the league's whole
folder (`wsl_replay_cache.py`: the run's name and the start of the SHA-256 of its folder as
WSL sees it), so two copies of the trainer with a league of the same name never read, clear
or end each other's; up to 0.5 it was `<run>/` alone. Such an old folder is moved to the
new name at the league's next start if it was saved with the learner's own saved state,
and left where it is (with a line in the learner's log) if not, since it may be another
copy's. The next start takes all of it back and learns on at once. Without that the
learner came back with an empty replay and fresh optimizers, and in the first session after
such a restart its driver tested 1.4 to 1.6 s slower for about a minute before recovering.
If the learner is ended from outside (the PC sleeping), only the last two-minute save
exists; it then waits for 200,000 fresh rows before learning, as on a first start.

The panel's critic charts and its Learning tile show the learner's numbers: the learner
sends them with every driver, the cars record them with their laps, and the league's status
takes the update count and replay size from the learner. They appear once the learner has
made its first update of a session.

In the control panel a new run can choose *Headless league, one GPU learner* under *New
runs drive*, from scratch or from a champion of the larger driver; a map with no runs yet
proposes it. An existing GPU league starts and stops like any other run.

A GPU league has one recipe for every car, so *New runs use config* does not apply to it.
Its recipe follows *Reward in a new GPU league* (added 2026-11-20): *Standard* is
`big-calm2`, *Short look-ahead* is `big-calm2-short` (the reward of "A reward that looks
ten seconds ahead", passed as `--league-config`). The line under the run, the panel's
subtitle and the "Learning setup" card show the recipe the league will get. The short
reward had only been tried on a league that already drove Vacanza. One from-scratch check
(Fall 2026 - 01, 1,636 m, 10 cars, 4 minutes, a throwaway league removed afterwards):
first champion 46.926 s after 80 seconds, 25.335 s at 3.7 minutes, so on a map with an
easy start it learns to finish without the finish bonus. Not compared with the standard
reward from scratch, and not tried on a map with a hard start (Vacanza needed more pay
per new metre there).

**Other starts** (`start_tries.py`, added 2026-11-20; `--learner-start-tries SHARE` for a
new league, `start_tries` in a league's `shared_learner` record). On Fall 2026 - 01 two
separate from-scratch leagues held brake and gas together for a lap's first two decisions
(0.1 s). Measured on the champion of `fall-2026-01-2` from the standard start and from
the eight test starts: with the brake held off for its first four decisions it was 117 to
151 ms faster on every one (132 ms on average; 20.317 to 20.177 s from the standard
start). Its pedal scores at the first decision put gas 3 to 8 below gas with brake: with
a temperature near 0.0008 that is a difference of a few thousandths in what the critic
thinks the two are worth, so the critic sees no difference where there is 0.13 s. The
champions of `2-vacanza-1` and `tickgym-gpu` do not do it. With the setting on, a share of
the training laps of the cars that do not test begin with the pedals held at one of the
four choices, picked at random, for 1 to 8 decisions; the steering stays the driver's
and what is driven is what is recorded. First six minutes on `fall-2026-01-2` at 0.2
(from 04:19): the driver's own laps 20.32 to 20.33 s; laps begun on gas for three or more
decisions 20.17 to 20.18 s (about 20 a minute); gas for one or two decisions 20.305 s;
coast or brake slower the longer they were held; laps finish as often as before. Seven
minutes after it was turned on the driver dropped the habit: champions of 20.174, 20.170,
20.144 and 20.140 s between 04:26 and 04:27, where the champion had been 20.280 s, and the
20.140 s champion scores gas 13.6 above gas with brake at the first decision. One league
on one map; how much the setting costs or gives where there is no such habit has not been
measured. The league's state
from before is in its `before-start-tries-2026-11-20/` and, for the replay, in WSL under
`~/tmrl-runs/shared-learner/archive/`.

**Sight** (`sight.py`, added 2026-11-20; `--gym-sight rays-v1` for a NEW headless run or
league; recorded as `sight` in the run's backend record). A driver's 136 inputs show it
the road only as nine points of its reward line. With sight the gym casts 32 rays on
every sample and 53 numbers are added after the usual inputs: 11 level rays from straight
right to straight left (distance to the nearest wall, d / (d + 20 m), open is 1), and 21
rays looking down from 3 m above the car at spots 12, 30 and 60 m ahead and up to 20 m to
each side (is there ground about where a flat road would be; is it the same material as
the ground just ahead). The rays come with the gym's sample (tickgym 1.1.0: distance,
material id, point and normal per ray), so there is no extra round trip; a gym decision
took 1.19 ms with them against 0.82 ms without. Every program that sizes a driver takes
the sight from the run's backend record (the cars, the learner in WSL through `--sight`,
`polish_driver.py`, `compare_drivers.py`, `branch_audit.py`). Only the simulator has the
rays: Play drives such a driver in the gym and does not show it in the live game.

Why: on Fall 2026 - 01 four leagues, two of them from scratch, ended within a few
hundredths of 20.07 s, every driver on the same line at the same speeds within 1 km/h.
Rays cast along a champion's lap showed it 4 to 8 m from the outer wall of the long
right-hander (13 to 18 s, full lock, sliding) with 20 m of road free on the inside. A
driver that cannot see the road's width has nothing to tell it that there is room.
Checked: the unit tests; a real gym (189 inputs; walls 13 m to each side at the start);
and a 4-minute league of 3 cars from scratch, cars and GPU learner together, which had a
champion after about 250,000 decisions (the 10-car leagues without sight needed 500,000
or more; one run each, different numbers of cars). Whether it ends on a faster lap is
what the first full league (`fall-2026-01-5`) is for.

Not established: these are single runs, so the sizes of the gaps are single samples; where
the GPU league levels off; and runs longer than 30 minutes. After 47.625 s the next two
sessions (about 12 minutes of training between restarts) found no faster champion, with the
driver testing around 47.8 to 47.9 s. The replay kept across a restart has been tested on
the CPU only, not yet with the full 3,000,000 rows on the GPU.

### Past 47.5 s: smaller learning steps (measured 2026-11-13)

By 47.432 s the league `tickgym-gpu` was slowing: its driver typically tested at 47.57 to
47.70 s and single tests swung 0.1 to 0.4 s, with outliers a second slower. Five leagues
were then run one after another for 12 minutes each, every one continuing the same saved
learner with 10 cars, 5 of them testing. The first 3 minutes of each are left out.

| Change | Typical test | Swing between tests | Slowest test | Fastest champion |
| --- | --- | --- | --- | --- |
| none | 47.573 s | 0.218 s | 48.552 s | 47.448 s |
| testing cars drive an averaged driver (`--learner-average 0.995`) | 47.512 s | 0.033 s | 47.582 s | 47.453 s |
| lower learning rates (`...big-calm2-slow.toml`: actor 1e-4, critic 3e-4, entropy 1e-4) | 47.414 s | 0.047 s | 47.557 s | 47.322 s |
| entropy target -3 (`...big-calm3.toml`) | 47.533 s | 0.201 s | 48.431 s | 47.417 s |
| averaged driver and lower learning rates | 47.408 s | 0.057 s | 47.626 s | 47.353 s |

- Lower learning rates are the clear gain: 0.16 s on the typical test and five new
  champions in 12 minutes, with the typical test still falling at the end (47.53 s in the
  first minutes, 47.38 s in the last).
- The averaged driver (the learner keeps a running average of its driver's weights and the
  testing cars drive that one; the other cars drive the newest driver) removes the slow
  outlier tests. Added to the lower rates it changed nothing that 12 minutes can show.
- Entropy target -3 is within luck of no change.
- A test is repeatable: cars that test the same version of the driver get the same time to
  the millisecond. The swing between tests is the driver changing between versions, so a
  champion is partly the luckiest version tested.

`tickgym-gpu` now runs the lower rates with the averaged driver and 5 testing cars. These
are settings of the league in its `run.json` (`league.members[].config` is the learner's
recipe; `league.shared_learner.testers` and `.average_decay`); the cars' own folders keep
the recipe they were created with, which only matters to the learner. Its learner continues
the last of the five leagues, and its champion (47.322 s) is the fastest any of them found;
the files it had before are in `runs/forever/tickgym-gpu/before-tests-2026-11-13/`. In the
first 6 minutes afterwards its driver tested at 47.38 s with a swing of 0.02 s.

Not established: each row is one 12-minute run; whether the lower rates also help a driver
from scratch (new GPU leagues still start with `...big-calm2.toml`); and whether still
lower rates gain more.

### The same change on a short map did not help (measured 2026-11-16)

League `2-vacanza-1` ("2 - Vacanza", a 16 s lap) had found no champion for 9 hours: typical
test 15.95 to 16.03 s, champion 15.888 s. Of 6,913 tests in that time none was 30 ms ahead
of its champion over 16 starts, 3 were 20 ms ahead and 32 were 10 ms ahead, so a 30 ms
promote margin was above any step the driver still made. In a league with a shared learner
the champion is only a record (nothing learns from it), so the margin changes what is
shown, not how fast the driver learns.

Two copies of the league were then run for 30 minutes each (`runs/lab/expM`), both from the
learner and the 3,000,000 replay rows the league saved when it stopped, 10 cars, 2 testing.
The first 10 minutes are left out.

| Recipe | Typical test | Middle half of the tests | Best test | Tests with a lap not finished | Typical training lap |
| --- | --- | --- | --- | --- | --- |
| unchanged (`...big-calm2.toml`) | 16.017 s | 15.998 to 16.101 s | 15.948 s | 14 of 237 | 16.04 s |
| lower learning rates (`...big-calm2-slow.toml`) | 16.040 s | 16.023 to 16.055 s | 15.982 s | 7 of 224 | 16.05 to 16.07 s |

- The lower rates made the tests steadier and not faster, with fewer fast tests for a
  champion to come from. One 30-minute run each.
- Before this test the league itself ran on the lower rates for 90 minutes and got worse
  (typical test 16.10 to 16.24 s, about a quarter of the tests with a lap not finished).
  Seven minutes into it the policy entropy fell from -2.0 to -3.1 and the critic loss rose
  from about 0.5 to 8, and it had not recovered when the league was put back. What set that
  off is not known. The unchanged recipe has shorter upsets of the same kind by itself
  (three in the 12 hours before, critic loss 2 to 4, 10 to 25 minutes each), so the lower
  rates may only have made one of those last.
- A learner that restarts without its replay (a learner file put back from a backup, whose
  saved replay then belongs to another save) is upset for about six minutes: tests near
  16.2 s and a fifth of them with a lap not finished. With its replay kept, neither copy
  showed any upset at the start.

### A finish that is hard to reach (2026-11-13)

On a map whose finish a learning driver rarely hits (see "Where the line ends" in MAPS.md)
a league from scratch finished 4 laps in its second minute and then none: the ring holds
about eight minutes of rows, so those four were gone before they taught anything, and by
minute 15 the driver's randomness had fallen to almost nothing (temperature 0.0006). The
shared learner now does three things about that:

- **Finished laps are kept apart.** A car marks the rows of a lap that reached the finish;
  the learner puts them in the ring like any others and also in a second, smaller buffer
  (200,000 rows) that the ring cannot push out. A batch takes one row from it for every 50
  it holds, up to a tenth of the batch. It is written at every save (to the folder the
  replay cache uses) and comes back at the next start.
- **Test laps that finish count too.** A testing car used to throw its test laps away;
  with a shared learner the ones that reach the finish are sent the same way.
- **More randomness until the first champion.** A league created with `--fresh` records
  `explore_until_champion`: while it has no champion (no driver has finished every lap of a
  test) the learner uses the recipes' "auto" entropy target (0.359) instead of the recipe's
  own (-2 for big-calm2), and switches to the recipe's when `league-best.json` appears.
  `--no-learner-explore` turns this off.

Together with the line and fall changes in MAPS.md the same league finished 82 % of its
laps in minute 8 and had its first champion after 5.9 minutes. They were tested together,
not one at a time, and not yet on TMRL-TRAIN from scratch.

In the control panel a champion that does not finish every test lap is no longer shown as
"120.000 s" (the stand-in score of an unfinished lap): the panel shows no time and says
how many test laps the best driver finishes, and such tests are left off the charts.

### Scouting cars (2026-11-13 and 14): they reach the faster line; the driver has not taken it

Once it finished every lap, the driver on "4 - Two Taps Four Luck" settled 0.8 s behind the
lap its line was made from, on a different line. The cause is two boost pads. The lap
takes one at about (1090, 42, 754) and gains 95 km/h in 0.7 s (266 to 360 km/h). The
driver's line passes that point 35 m to the side; it takes a weaker one earlier, at about
(942 to 981, 42, 816), for 35 km/h, and is 60 to 95 km/h slower from there to the finish.
With its randomness low (entropy target -2) it only refines the line it has.

What was built to let a league find such a line itself (`scout.py`; all off unless asked
for):

- **Scouts** (`--learner-scouts N`): the last N cars that do not test take one detour per
  race. Three detours in four hold the steering at one value, anywhere from full left to
  full right, for 0.4 to 1.6 s; the rest add a wandering push to the driver's steering.
  What is driven is what is recorded.
- **Practice from saved points** (`--learner-practice`): a scout saves moments of its races
  in the simulator (one per 40 m by 15 m place, the faster one kept) and takes 70 % of its
  races up from them. Places few races pass through are picked most.
- **Promising points.** A moment at least 6 % and 3 m/s faster than three quarters of the
  car's own whole laps are at that point of the lap, for half a second in a row, is kept
  apart, with the moments of the six seconds that led up to it. 60 % of practice is from
  those: with no detour where the driver gets to the fast stretch and finishes by itself,
  with a detour the more often the less it does (up to 70 %). A point the driver alone
  never succeeds from in 12 tries is dropped.
- **Sharing.** Each promising point is also written to the league's `promising-points`
  folder as the actions from the start of the race to that moment. Other scouts, and the
  same league after a restart, drive those actions once and have the same moment (checked
  on the real simulator: the copy continues identically). So a boost needs finding once.
- **What a practice race is worth.** A race taken up at a saved point counts among lap
  times as the car's usual time to that point plus what it took from there.
- **The kept laps become the fastest ones.** The buffer of finished laps kept apart takes
  every finished lap while it has room, then only laps within 1 % of the fastest.

What was measured, 10 cars with one GPU learner:

| What the scouts did | Minutes | Races that took the stronger pad | Driver laps that took it | Champion at the end |
| --- | --- | --- | --- | --- |
| no scouts | 20 | 0 | 0 | 15.837 s |
| 3 scouts, pushes only | 20 | 0 | 0 | 15.837 s |
| 3 scouts, pushes and practice | 20 | 0 | 0 | 15.717 s |
| 4 scouts, holds and practice | 25 | 4 | 0 | 15.555 s |
| 5 scouts, holds, practice from rare and fast places | 34 | about 180 | 0 of about 16,000 | 15.459 s |
| 5 scouts, promising points and sharing | 21 | 0 | 0 | 15.423 s |

Later runs continued earlier runs' learners, so the champion column shows the driver
getting faster on its old line over two hours, not what the scouts added.

What the 34-minute run showed:

- A push added to a trained driver's steering is cancelled (99 % of such laps stayed within
  8 m of the usual line). A held steering value is not: it reached the lane and the pad.
- Reaching the pad the first time is rare: twice in that run, and not once in three later
  runs of 9, 13 and 21 minutes. Nearly all of the 180 races were practice from the points
  those two finds left.
- Races that took the pad then crashed before the finish 23 % of the time, against almost
  none of the usual laps, and the ones that finished took about as long from where they
  began as the usual line does (7.4 to 7.7 s against 7.55 s from a third of the way
  round). With the finish worth 100 and a second worth 1, the learner rightly rated the pad
  a bad deal. From a moment on the lane before the pad the driver steered off it 88 % of
  the time.

Promising points, sharing and the fair worth were built to answer that: drill the stretch
after the pad until it is safe, then the lane before it. They have not been seen at work,
because in the runs since no scout reached the pad. Two faults found on the way: the
usual speeds were worked out at every decision, which made scouts drive 2.5 times fewer
races, and points wrongly found promising in a league's first minutes took 60 % of its
practice for twenty minutes (both fixed; the second after the last run).

Not established: whether the driver ever adopts the pad this way. A kill block on the
route it takes now (see MAPS.md) rules that route out directly instead.

### A kill block on a trained driver's own line (measured 2026-11-17)

On "2 - Vacanza" the driver was level with the player's best lap (15.786 s) everywhere but
the finish. Both laps were replayed from their inputs and compared place by place (the
player's inputs read out of the game's own replay file; they are for comparing only). The
driver's fastest lap (15.815 s) was 0.05 s ahead at 15.0 s and lost 0.08 s in the last
0.8 s: it took the last corner 5 km/h faster and crossed the line 9.6 m further out, over a
raised strip. Its laps differ by about 1 m sideways, so it never tried the tight exit; and
from its own lap, 0.05 s more steering lock gains 0.01 s while 0.2 s more crashes unless
the following inputs change too.

One kill block was placed over the wide exit (centre 852, 157, 888.2; 40 by 24 by 14 m;
direction 90: a car whose middle is at z of 875 or more between x 831 and 873 is ended;
the player's line clears it by 4.6 m) and a copy of the league continued from the league's
learner and replay, recipe unchanged:

| Minutes with the block | What happened |
|---|---|
| 0 to 18 | every race ended in the block; the place where races ended crept forward |
| 18 to 30 | races began to clear it, then all did; usual lap 21 s |
| 30 to 90 | usual lap about 18 s: full speed for 80 % of the lap, then 197 km/h (239 before) into the last corner |
| 90 to 120 | usual lap back to 16.1 s |
| 120 to 300 | usual test 15.85 to 15.92 s (15.95 to 16.03 s before the block), champion 15.777 s (15.888 s), fastest lap 15.764 s (15.815 s) |

On 100 starts that neither league's tests use, the block copy's champion finished every
lap between 15.757 and 15.800 s (mean 15.772 s); the champion from before the block
finished 81 with a mean of 16.070 s. That driver and the block are now league
`2-vacanza-1`'s. The kept finished laps were left out of the copy, since every one of them
finished through the block. One run.

What it shows: a block next to the line a trained driver drives is costly first (ending in
a block loses the finish, so the driver slows right down there for over an hour) and pays
after. It took about five hours in all.

### Comparing two drivers on the same starts (`tools/compare_drivers.py`)

A league's own test gives a driver 16 starts. `compare_drivers.py --run <league> --a <file>
--b <file>` drives two saved drivers on the same 100 starts (numbers 16 to 115, which the
league's tests do not use) and judges the differences start by start. A driver file is a
`league-best.pt`, a `champion-actor.pt` or a learner's `learner-state.pt`; `--no-blocks`
times a driver from before a block was placed. With the present Vacanza drivers one
start's difference varies by about 0.02 s, so 100 starts resolve about 0.005 s. It takes
about a minute with the league stopped.

### A longer n-step did not help (measured 2026-11-17)

The learner accepts an n-step of 1, 3, 5 or 10. Two copies of `2-vacanza-1` from the same
learner and replay, 40 minutes each, one after the other:

| | n-step 5 (unchanged) | n-step 10 (`...big-calm2-n10.toml`) |
|---|---|---|
| Usual test, minutes 0-5 | 15.82 s | 15.85 s |
| Usual test, minutes 30-35 | 15.82 s | 15.83 s |
| Champion | 15.785 s | 15.807 s |
| Fastest lap | 15.755 s | 15.765 s |
| Final driver on the same 100 starts | 15.779 s | 15.792 s |

Start by start the n-step 10 driver was 0.014 s slower, give or take 0.005 s (slower on
70 starts of 100), and its champion 0.021 s slower. It dipped for ten minutes while its
critic took in the longer returns and had nearly, not fully, come back at 40 minutes. One
run each; the league stays at 5.

For this test a restore under a changed recipe was made to keep the saved optimizers'
running averages, with the learning rates of the new recipe (`SharedLearner.restore`);
before, a changed recipe started the optimizers from nothing.

### Where the GPU learner's time goes (measured 2026-11-17)

Published learners of this size make 70 to 150 updates a second; this one makes about 20.
Timed on the RX 7900 XTX (batch 4096, the league's learner):

- Alone, one update takes 26 ms. Starting one small operation on the card costs 4
  microseconds and reading one number back costs 150. An update is about 2,300 operations
  and, in `SACLearner`, 103 read-backs (a finite check for every tensor, gradient and
  parameter, and the metrics): about 15 of the 26 ms.
- `lean_learner.py` (`LeanSACLearner`, `--learner-lean`, or `"lean_update": true` under a
  league's `shared_learner`) notes those checks and reads them back four times per update,
  once before each optimizer step and once at the end. Its weights after an update are bit
  for bit the plain learner's (`tests/test_lean_learner.py`). Alone it takes 20 ms.
- Inside a league an update takes far longer: 62 to 71 ms plain, 46 ms lean (the learner's
  status now reports `seconds_updating`, `seconds_drawing`, `seconds_publishing` and
  `seconds_ingesting`). So the lean update is worth about a quarter more updates a second
  there (16-18 to 19-22), and `2-vacanza-1` uses it.
- The cause is the simulators. A fixed bundle of card calls took 23 ms with nothing else
  running and 26, 30, 34 and 39 ms with 4, 6, 8 and 10 simulators driving: about 1.6 ms
  more per simulator, so fewer cars helps only in proportion. Data streaming into WSL at
  7 MB/s changed nothing. Lowering the cars' priority, or keeping them off one processor
  core, changed nothing either.
- Leaving WSL does not help. AMD's PyTorch for Windows (ROCm 7.2.1) ran the same update in
  31 ms against WSL's 27 ms alone, and 44 against 42 ms with ten simulators driving.

What is left is fewer calls per update (for example both critics as one network, metrics
read every so many updates): a rewrite of the update, not a setting.

### A reward that looks ten seconds ahead (measured 2026-11-17)

`configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml` is `big-calm2` with gamma
0.995 in place of 0.999 (the driver weighs about the next 10 seconds, not the next 50) and
no bonus for the finish, a checkpoint or a new farthest point. What is left pays 0.05 per
metre along the line and costs 1 per second, so a lap's pay is its time and nothing else.
On the old recipe the finish bonus of 100 made up most of every value the critics had to
learn, and 0.01 s of lap time was a difference in the fourth digit of it.

Tried on a copy of `2-vacanza-1` (lab `runs/lab/expR`, same kill block, lean update):

- The copy starts from the league's learner with an **empty replay** (rows paid under the
  old reward would teach the wrong values) and the track's own reward change taken out.
- **Critic warm-up** (`--learner-critic-warmup 20000`, or `critic_warmup_updates` under a
  league's `shared_learner`): the first updates go to the critics alone
  (`critic_only_update`) and the driver, its temperature and the update count stay as
  they are. What is left of a warm-up is saved with the learner, so a later start of the
  same league does not warm up again. Here it took 11 minutes, replay filling included.
- When the driver was let go it wobbled for two minutes (67 % of races finished, usual
  test 16.3 s) and was back to finishing every race four minutes later.

Usual test (8 laps a side) by time, against 15.80 to 15.86 s on the old reward:

| Minutes | 20-30 | 40-50 | 60-70 | 80-90 | 100-110 | 120-130 | 140-150 | 160-170 | 170-180 |
|---|---|---|---|---|---|---|---|---|---|
| Usual test, s | 16.03 | 15.93 | 15.87 | 15.88 | 15.88 | 15.85 | 15.81 | 15.785 | 15.784 |

For two hours it was at or behind the old reward (15.85 to 15.91 s from minute 60 to 120,
and flat), and then went past. After three hours: champion **15.735 s** (the league's was 15.779 s)
and fastest lap 15.713 s. On the same 100 fresh starts the new champion took 15.742 s and
the league's 15.792 s: faster on every one of the 100, by 0.050 s give or take 0.006 s.

What this does not show: the learner's driver of one moment against the next still swings.
The last 60 tests ran from 15.73 to 16.13 s (three did not finish every lap), and the
driver saved at the stop took 15.899 s over the 100 starts, the same as the driver the
copy started from (15.897 s). The gain is in how fast its good moments are, which is what
a champion is made from, not in every driver it publishes. One run. The copy was then
continued overnight as the same league (its own learner, replay and champion board), with
`2-vacanza-1` itself left stopped and unchanged.

Continued, it went flat: no new champion from 22:48 until it was stopped at 01:09 (five
hours in all), the usual test stayed at 15.78 to 15.84 s, and the fastest lap came down only
to 15.695 s.

### A second kill block: the cut in the middle (measured 2026-11-18)

Beside the player's PB (15.786 s; its inputs read from the game's replay, for comparison
only), the 15.695 s lap drove 5 m outside the PB's line at the kink in the middle (6.2 to
6.9 s), was 0.075 s behind at 7.25 s and had won that back by 8.5 s through the bend after
it: a tie over the section. The player said their own cut there was not driven well, so the
inside line could be worth more than their lap showed. Hours of training had not moved the
driver onto it.

Lab test `runs/lab/expS`, league `expS-mid`: the short-reward copy as saved at its stop
(learner, 3,000,000 replay rows; the kept finished laps left out, since every one of them
drove through the new block), plus a second kill block over the outside of the kink:

```json
{"name": "Middle outside", "center": [862.3, 187.4, 903.3], "length_m": 32.0,
 "width_m": 30.0, "height_m": 14.0, "heading_deg": 50.1}
```

It ends a car whose middle is more than 2 m outside the PB's line at the kink's tightest
point. The PB itself never enters it; every earlier AI lap entered it at 6.25 to 6.35 s.
The block says where not to drive. Nothing about the PB's line is given to the driver.

| minutes | laps finished | usual test | best test |
|---|---|---|---|
| 0 to 60 | 69% | 16.05 s | 15.87 s |
| 60 to 120 | 100% | 15.85 s | 15.75 s |
| 120 to 180 | 100% | 15.78 s | 15.69 s |
| 180 to 240 | 100% | 15.77 s | 15.66 s |
| 240 to 300 | 100% | 15.73 s | 15.67 s |
| 300 to 360 | 100% | 15.72 s | 15.64 s |
| 360 to 420 | 100% | 15.74 s | 15.65 s |
| 420 to 448 | 100% | 15.76 s | 15.69 s |

For the first ten minutes nearly every car ended at the block (a quarter of the way round);
by minute 15 every lap finished. It passed the no-block driver's usual test (15.78 to
15.80 s) after about two and a half hours. Champion **15.636 s** (found after six hours),
fastest lap 15.628 s. On the same 100 fresh starts the cut champion took 15.632 s and the
no-block champion 15.742 s: faster on every one of the 100, by 0.111 s give or take 0.004 s.

What this does not show: one run, stopped after 448 minutes; the usual test was best in
hours five and six and 0.02 to 0.04 s slower in the last ninety minutes. Whether that is the
swing seen before or the start of a slide is not known. The no-block copy was not run for
the same extra hours, but it had been flat for two.

The league `2-vacanza-1` was then made the continuation of this test (below) and restarted
at 08:43: champion 15.636 s on its board, both blocks on the map.

### Moving a league to another recipe, or onto a test's driver

A league cannot simply be pointed at another recipe file. What holds it to one:

- the league's `run.json` names the recipe (`config`, and once per car under
  `league.members`), and so does each car's own `run.json`;
- each car's `trainer-state.pt` carries the recipe's fingerprint (a car refuses to open a
  state saved under another: "the config file changed since this run started"), and the
  settings stored with its learner and its champion must equal the recipe's (gamma among
  them: "checkpoint SAC configuration mismatch");
- a map's own reward change in `track.json` (`reward`) is merged over the recipe, so it
  is part of what a car fingerprints. Vacanza's (`new_max_progress_per_m` 0.1) had to be
  taken out for the short recipe; it is parked in `tracks/2-vacanza/parked-reward.json`
  and a from-scratch league on that map needs it back;
- the shared learner's saved state and its replay in WSL belong together by `state_id`.
  The replay's `replay.json` only gets the learner's id at a clean stop.

When the map's kill blocks change, the league's start sets the champion and fastest lap
aside and each car's champion loses its time (`set_aside_records`), because they may drive
where no car is allowed now. To carry a test's champion over instead, the league's
`kill-blocks.json` must already list the new blocks, and the champion and fastest lap in
the league folder must be ones driven under them. Only the first cars of a shared-learner
league test (`testers`, two here); the others never time a champion.

`runs/lab/expS/switch_to_mid_block.py` did all of this for `2-vacanza-1` (no flag: read-only
check; `--rehearse`: the whole change on throwaway copies, opening every car's state;
`--apply`). Everything it replaced is in
`runs/forever/2-vacanza-1/before-middle-block-2026-11-18-084249/` with the steps to undo it,
and the league's old replay is in the WSL archive. The map's record must be written last and
not have its time stamp put back: the newer of it and the game plugin's block file wins, and
the new block has to reach the game, not be overwritten from it.

### Where a car's time goes (measured 2026-11-18)

Asked after another player's panel showed 1,459x real time from 9 cars (162x a car) in a
one-minute-old run; this league does about 311x from 10 cars (31x a car, 577 decisions a
second each). `runs/lab/expS/profile_car.py` builds one more car exactly as the league does
(the real trainer class, one CPU thread, the league's champion as its driver, rows packed
but not sent) and times 40 training laps beside the running league. It drove 571 decisions
a second, the same as a league car, so the split is a league car's:

| per decision | microseconds | share |
|---|---|---|
| choosing the action (`learner.act`) | 558 | 32% |
| the simulator's five ticks (a round trip to TICK) | 459 | 26% |
| observation and reward (`_Pipeline.transition`) | 413 | 24% |
| rest of the car's step (frame, limits, kill blocks) | 125 | 7% |
| stop check (one file look-up per decision) | 74 | 4% |
| everything else (records, logs, n-step rows, packing) | 122 | 7% |

- The driver's network is five small matrix products (about 80 microseconds). The rest of
  the 558 is the sampling code, which also works out the action's log-probability; a car
  never uses that.
- The observation step looks up the route line nine times, one call each.
- The simulator alone did 2,180 steps a second here. Alone on a quiet PC it did 4,600:
  ten cars are ten Python processes plus ten simulations in TICK, on 8 cores.

So a car could be made about 1.5 to 2 times faster in code (an action-only path for cars,
one route look-up for all nine points, a stop check every so many decisions), and not five
times: with everything but the simulator free it would be 3.8 times. Not built. What it would
do for lap times is not known: the learner already draws each row about 17 times
(about 104,000 samples a second from 6,300 new rows), and it is the learner's update rate
that has limited training so far.

### Polishing a champion directly on lap time (`tools/polish_driver.py`, measured 2026-11-18)

After the switch above, the Vacanza league gave one new champion in 35 minutes (15.620 s)
and then none for two hours; its usual test stayed at 15.69 to 15.77 s. The polish goes on
from a champion with a second kind of learning from the AI's own driving, with no critic
and no reward: it measures lap time. Each round it makes 40 copies of the driver with
slightly changed weights (20 random changes and their opposites), drives every copy on the
same 5 to 8 starts, and moves the driver toward the changes of the faster half, the fastest
counting most (an evolution strategy). No human lap, optimiser output or hand-made input
goes in, and the result is a driver, not a list of inputs.

By default only 257 of the driver's 102,406 weights may change: the last layer's row that
turns the driver's features into steering (`--part steer`). The row for how random the
steering is in training is never touched.

**What size of change matters** (`scan`, champion, 6 starts a copy): copies changed by
0.003 to 0.01 of the weights' typical size differed from the champion by 10 to 18 ms either
way; 0.03 cost 35 ms (steering row) to 144 ms (all weights) on average; 0.1 made half the
copies crash. So 0.02, then 0.015, then 0.01 were used.

**Result** (league stopped, 12 simulators, about 25 laps a second; run folders
`runs/polish/vac-a` and `vac-b`). "Fresh starts" are 100 starts the search never used:

| driver | 100 fresh test starts | 100 fresh real laps | standard start: usual lap | fastest of the copies |
|---|---|---|---|---|
| league champion | 15.640 s | 15.655 s | 15.654 s | 15.596 s (of 1,000) |
| after 12 minutes | 15.581 s | | | |
| after 42 minutes | 15.539 s | | 15.572 s | 15.537 s (of 2,000) |
| after 67 minutes | 15.529 s | 15.564 s | 15.562 s | 15.528 s |
| 25 more minutes on real-lap starts | | 15.547 s | 15.548 s | 15.523 s |
| an hour more (changes of 0.01, 8 starts) | | 15.542 s | 15.540 s | 15.513 s |
| 30 minutes on `biases` (769 weights, changes of 0.004) | | 15.516 s | 15.517 s | 15.495 s |
| an hour more on `biases` (best driver; the average one 15.511 s) | | 15.504 s | 15.511 s | 15.492 s |

- Against the champion on the same starts: the 67-minute driver is 0.110 s faster on the
  test starts, and the last driver 0.107 s faster on real laps, each give or take 0.006 s
  and faster on 100 of 100. The slowest of the last driver's 100 real laps (15.580 s) beats
  the fastest of the champion's (15.604 s).
- "Usual lap" is the middle of 1,000 or 2,000 near-identical copies of the driver (changed
  by 0.003) driven from the standard start, and "fastest" is the fastest of those: a picked
  lap, the way a league's fastest lap is the luckiest of its training laps. The league's own
  fastest lap in 625,000 finished laps was 15.605 s.
- The gain is spread over the lap (24 real laps each, time lost or gained by the share of
  the lap covered): 9 ms in the first 2 s, 38 ms between 7.0 and 8.6 s (the turn after the
  second checkpoint), 9 ms between 14.9 and 15.5 s, the rest a few ms per stretch. The two
  lines are 0.3 to 1.3 m apart.
- Gains slowed: 59 ms in the first 12 minutes, 42 ms in the next 30, 10 ms in the 25 after
  that; on real laps 16 ms in 25 minutes and then 6 ms in an hour (give or take 3). The
  steering row alone seems to end near 15.54 s for a usual lap here.
- Widening the search then paid again: `--part biases` (the steering row plus every hidden
  unit's bias, 769 weights) from that driver gained 26 ms on 100 fresh real laps in 30
  minutes (15.542 to 15.516 s, faster on 95 of 100) and was still improving. An hour more
  gained 5 to 11 ms (average driver 15.511 s, best driver 15.504 s, faster on 90 of 100;
  `runs/polish/vac-c/final2/`): slowing, not finished. The fastest picked lap moved only
  3 ms (15.495 to 15.492 s) while the usual lap moved 6 ms. Widening again did not pay:
  30 minutes on `--part top` (66,049 weights, changes of 0.003, `runs/polish/vac-d/`) from
  that best driver gave -0.001 s, give or take 0.003, on the 100 fresh real laps (no
  difference the test can see), where `biases` was still gaining about 6 ms per 30
  minutes. With 40 copies a round the 66,049-weight search learns too slowly here; more
  weights is not automatically better. 30 minutes on `--part heads` (1,542 weights,
  changes of 0.003, `runs/polish/vac-e/`) from the same driver found no better driver
  either (+0.002 s, give or take 0.003). Read with the last half hour of `biases` (about
  2 ms on the per-round check), the polish has about run out near 15.50 s on this map
  with these settings. A scan had
  suggested little there (changes of 0.003 moved laps by 5 ms, nearly all for the worse),
  so a scan's spread says what size to use, not how much there is to gain.
  The polished driver is also touchier than the champion: changing all its weights
  by 0.015 makes some copies crash, and the champion's copies all finished at twice that.

**The league's test starts flatter a driver by about 0.02 s.** A test start waits N ticks
and takes the wait off the race time. The gym's clock reads -10 ms after a reset, so that
takes off 10 ms too much; and a car that has waited three ticks or more gets away better
(5.2 against 3.8 km/h after the first decision, 0.48 m ahead after a second). Between two
drivers the test is fair. Against a stopwatch, or a human's time, it is not: the champion's
15.640 s on test starts is 15.655 s on real laps. The polish tool therefore times drivers
on "nudged" starts: real laps driven from the first tick, in which the steering of the
third to fifth decisions (at 10 to 25 km/h) is moved by up to 15 of the game's 127 levels.
Nudging the first two decisions was not enough (steering does nothing to a car that is
barely rolling: 116 starts gave about 25 different lap times). A driver polished on the test
starts had fitted their launch: 0.110 s faster there, 0.091 s on real laps; 25 minutes on
nudged starts gave another 0.016 s on real laps. `compare_drivers.py --nudged` judges on
the nudged starts. The league's own tests still use the waiting starts.

A second map and recipe (2026-11-19): the same polish on league `tickgym-gpu`'s champion
(map `tmrl-train`, recipe calm2-slow, board 47.154 s), `--part steer --size 0.012`, 45
minutes, 109 rounds at 7 laps a second (`runs/polish/gpu-a/`). 100 fresh real laps: 47.179
to 47.073 s, 0.105 s faster give or take 0.005, faster on 100 of 100. Standard start: the
champion drives 47.184 s; the polished driver's usual lap is 47.079 s and the fastest of
1,000 near-identical copies 47.059 s. Its scan had shown the room beforehand (changes of
0.005 to 0.01 made 11 of 16 copies faster), and it was still gaining slowly at the end.
45 minutes on `--part biases` (changes of 0.005, `runs/polish/gpu-b/`) then gave another
0.013 s, give or take 0.003 (47.073 to 47.061 s, faster on 88 of 100); that driver's own
standard-start lap is 47.054 s, and no copy of 1,000 beat it.

Not known: what a longer or wider polish gives on that second map; whether the picked
laps finish at the same time in the real game. The largest parts (`top`, `all`) added
nothing on Vacanza in one 30-minute trial of `top` with 40 copies a round; more copies were
not tried. The polished drivers are not on the leagues' boards, and the leagues learn
nothing from them.

```
tools/polish_driver.py scan   --run 2-vacanza-1
tools/polish_driver.py polish --run 2-vacanza-1 --name vac-c --size 0.015 --starts 6 --minutes 30
tools/compare_drivers.py --run 2-vacanza-1 --nudged --a runs/forever/2-vacanza-1/league-best.pt \
                         --b runs/polish/vac-c/average-actor.pt
tools/polish_driver.py lap    --run 2-vacanza-1 --driver runs/polish/vac-c/average-actor.pt \
                              --out runs/polish/vac-c/lap --copies 2000
```

### Fine-tuning by itself when a league stalls (`tools/auto_polish.py`, 2026-11-19)

The steps above were chosen by hand. `tools/auto_polish.py run --run <league>` makes the
same choices by rule, and a league can hand over to it by itself.

**The handover.** A league's session limits have one more entry,
`polish_after_stall_minutes` (`train_forever.py train --polish-when-stalled MINUTES`; in the
control panel, Settings, "Fine-tune the champion after N minutes without a faster one",
on by default at 120). Once the league has a champion and this session has gone that many
minutes without a faster one, the league stops the usual way (cars and learner save and
close), and the same `train` process then runs the fine-tuning. Its lines go to the run's
`console.log`, so the panel shows them; the run stays locked; the usual Stop ends it after
the round it is driving. Stopped part-way, it goes on from where it was the next time the
league stalls. A champion that already has a finished fine-tuning is not done twice: the
league then trains on until there is a faster champion. Only leagues act on the setting.

**The rules** (their numbers come from Vacanza and tmrl-train only):

1. Parts in order: `steer`, then `biases`. (`heads` and `top` gave nothing on Vacanza.)
2. Size: scan sizes 0.002 to 0.03 and take the largest, going up from the smallest, whose
   copies (all but one in sixteen) finish every start and lose at most 0.05% of the lap
   (at least 8 ms) on average beyond what the smallest size loses. (A lab league's
   champion lost 37 ms to changes of 0.002 and little more up to 0.01: the smallest
   size's loss says how special the champion's own laps are, not how large a step is safe.)
3. Polish at that size until the driver's time over 100 rounds is not better than over the
   100 before by 0.015% of the lap (at least 2 ms), or for two hours. The last part then
   goes on at 0.6 of the size, three sizes at most; a size that gained nothing ends the
   part. The parts before it keep their one size. (Both changed 2026-11-19 after the full
   runs below: the window was 50 rounds and every part went through smaller sizes. The
   last part holds the earlier parts' numbers too.)
4. Carry on with the fastest of the part's saved drivers (best, average, last) and the
   driver it started from, timed on 100 nudged starts kept for this choice (164 to 263).
5. At the end: the result against the champion on the 100 held-out starts (16 to 115),
   and the fastest standard-start lap among 2,000 near-identical copies.

Everything goes to `runs/polish/auto/<league>/champion-<n>/` (n is the champion's number
on the board): `status.json`, `auto.log`, a folder per part, `polished-actor.pt`,
`lap/lap-<time>s.txt` (TICK input text) and `result.json`. The league's own files are only
read. `auto_polish.py status --run <league>` and `stop --run <league>` report and stop it;
`run --quick` drives the whole sequence in a few minutes with tiny settings.

What was checked (2026-11-19): the rules' unit tests; a `--quick` run from start to
`result.json` on Vacanza; a run stopped part-way (it ended two seconds after the stop
request) and started again (it went on from its saved search and finished); and the real
handover on a lab copy of a league (`zz-exp-control`, `--polish-when-stalled 2`): the
league stopped itself after two minutes without a faster champion, the fine-tuning
started in the same process and wrote to the run's log, and `train_forever.py stop` ended
it with exit code 0. Not checked: the handover from the control panel's own Start button
(the panel was only built off-screen to read the setting back).

**The first full-length run** (Vacanza's champion, `runs/polish/auto/2-vacanza-1/champion-26/`,
2026-11-19, paused once and resumed; 132 minutes of searching, 12 simulators): on the 100
held-out real laps the champion's 15.655 s became 15.544 s (-0.111 s, give or take 0.006;
faster on 100 of 100), and the fastest standard-start lap among 2,000 copies was 15.530 s.
By hand the same champion had reached 15.504 s and a best lap of 15.492 s, so the rules got
about three quarters of what the hand run got.

- Step 1 (`steer`, sizes 0.01, 0.006, 0.0036; 110 minutes) did as well as the hand run's
  steering step: 15.649 to 15.542 s on the 100 pick starts, where the hand run needed about
  150 minutes for the same level.
- Step 2 (`biases`, size 0.003) gained nothing in 100 rounds and the flat rule ended it
  after 21 minutes. By hand this step gave 0.038 s. A scan afterwards shows why the search
  had nothing to work with: of 32 copies of the driver step 2 started from (step 1's
  "best" driver), 0 to 3 were faster at any size from 0.002 to 0.007 and none by more than
  1 ms, and a change of 0.002 already cost 6 ms. The driver the hand run's step 2 started
  from (the average driver of a steering search that stayed at size 0.01) had 14 or 15 of
  32 copies faster, by up to 7 ms, and lost only 1 to 3 ms to changes up to 0.005. Step 1's
  own average and last drivers lie between the two (11 and 20 of 32 faster).
- Was it rule 4 (carrying on with the single fastest saved driver)? No: step 2 run by hand
  for 30 minutes from step 1's average driver instead (`runs/polish/vac-f`, size 0.003,
  141 rounds) gained nothing either (15.544 s against 15.541 to 15.544 s for its three
  saved drivers on the 100 held-out laps; the copies' middle time did not move in 141
  rounds, where in the hand run it fell 13 ms in as many).
- Was it step 1's shrinking sizes? The hand run's steering search never went below size
  0.01; the automatic one went to 0.006 and 0.0036. Rule 3 was changed the same day (only
  the last part shrinks its size) and **a second full run** made from the same champion
  (`runs/polish/auto/2-vacanza-1/driver-champion-b0f371b0/`, 95 minutes of searching):
  15.655 to 15.557 s on the 100 held-out laps (-0.098 s, give or take 0.007; 99 of 100),
  fastest lap of 2,000 copies 15.538 s. That is 0.013 s slower than the first run, not
  faster. Half the reading held: step 1's driver at one size was tolerant again (changes
  up to 0.007 cost at most 3 ms; 6 to 11 of 16 copies faster) and step 2 did gain
  (15.567 to 15.556 s on the pick starts, sizes 0.007 and 0.0042). But the flat rule ended
  step 1 after 50 minutes at 15.567 s, 0.025 s short of where the first run's step 1 and
  the hand run's got to, and step 2 did not make that up.
- The three runs side by side, by how far the search at the first, large size got before
  anything smaller was tried: by hand 832 rounds to 15.542 s, then -0.038 s from the
  finer search; first automatic run 448 rounds to 15.562 s, then -0.018 s; second 367
  rounds to 15.567 s, then -0.010 s. The flat rule (2.3 ms over 50 rounds) cut the large
  size while it was still gaining 2 to 3 ms per 50 rounds.
- So the large size has to run out before a smaller one is tried, and a 100-round window
  lets it. The second run's step 1 was searched on at size 0.01 with that window
  (`runs/polish/vac-g`, 8 starts a round): the rule ended it at round 791 (424 more
  rounds; 140 minutes of step 1 in all) at 15.542 s on the 100 held-out laps, the level
  the hand run's steering step reached, and its driver was tolerant (changes of 0.002 to
  0.004 cost 2 to 4 ms; 8 to 18 of 32 copies faster). Step 2 from that driver by the
  rules with the same window (`runs/polish/auto/2-vacanza-1/driver-average-actor-f52279be/`;
  size 0.005 for 391 rounds, then 0.003 for 195, ended by the two-hour limit with the
  last size flat): 15.542 to 15.519 s (-0.023 s, give or take 0.002; 99 of 100).
- Against the champion that is 15.655 to 15.519 s (-0.136 s, give or take 0.005; 100 of
  100; fastest lap of 2,000 copies 15.506 s): 0.025 s better than the first run and
  0.038 s better than the second, for about 4.4 hours of searching against 2.2 and 1.6.
  The 100-round window became the default that evening. The hand driver is still 0.014 s
  faster on the same laps (give or take 0.003; faster on 93 of 100): its step 2 gave
  0.038 s where this one gave 0.023 s. With one run of each, whether that is the size
  (0.004 throughout by hand) or the luck of one search is not known.
- **The default in one go** (`runs/polish/auto/2-vacanza-1/driver-champion-b1f1d6c1/`,
  the evening of 2026-11-19, paused for half a minute; 169 minutes of searching): 15.655
  to 15.538 s (-0.116 s, give or take 0.006; 99 of 100), fastest lap of 2,000 copies
  15.530 s. Step 1 (size 0.01, 5 starts a round, 786 rounds, ended by the two-hour limit):
  15.649 to 15.549 s on the pick starts. Step 2 (sizes 0.005, 0.003, 0.0018; two hours):
  15.549 to 15.537 s. So in one go the default did about what the first rules did
  (15.544 s; the difference is within the noise) for 37 minutes more, 0.020 s worse than
  the pieced-together result (give or take 0.003; slower on 99 of 100) and 0.034 s behind
  the hand driver. The pieced-together 15.519 s was not repeated.
- What differs between those two is again step 2 (0.012 s here, 0.023 s there) and the
  driver it began from. Here it was the rule's pick, step 1's "best" driver (0.002 s
  ahead of the average driver on the pick starts, which is less than the noise): of 16
  changed copies 3 or 4 were faster at sizes 0.003 to 0.005. There it was the average
  driver of a search whose last 424 rounds used 8 starts a round, chosen by hand: 8 to
  14 of 32 copies faster at those sizes. Step 2's gain over the five runs, by the driver
  it began from: average 0.038 s (by hand) and 0.023 s; last 0.011 s; best 0.012 s and
  none. A lead, not a finding: the starts per round differ too, and step 2 from the first
  run's average driver gained nothing (`vac-f`). The direct test (step 2 again from this
  run's `steer/average-actor.pt`, all else the same) has not been run.

**A third map** (Fall 2026 - 01, 20 s, league `fall-2026-01-2`, 2026-11-20; the default
rules, 12 simulators, `runs/polish/auto/fall-2026-01-2/champion-72/`). The league had gone
flat at 20.085 s (0.015 s in 2.4 hours) without tripping the stall rule, because it kept
finding champions a few milliseconds faster; it was stopped by hand and the fine-tuning
started. 112 minutes: 20.086 to 20.042 s on the 100 held-out real laps (-0.044 s, give or
take 0.012; faster on 98 of 100; middle lap 20.035 s, but one of the two slower laps took
20.651 s, where the champion's slowest was 20.097 s), fastest lap of 2,000 copies 20.032 s.
Step 1 (`steer`, size 0.03, the largest scanned; 266 rounds, 50 minutes) gave 0.047 s;
step 2 (`biases`, size 0.003, 200 rounds, 58 minutes) gave 0.004 s and its first size
ended the part. That is less than half of what Vacanza gave (0.10 to 0.14 s). Two things
to take from it: the stall rule should look at the gain per hour, not at whether any
faster champion came; and the result's mean hides a rare slow lap that the middle does
not show.

**After a code review** (`reports/Trackmania-AI-review-2026-11-20.md`, 2026-11-20). Checked
in the code and changed the same day:

- *The score of an unfinished lap.* It was 30,000 ms less 10,000 times the share of the
  lap driven, so on a 47 s map a crash at 90 % counted as a 21 s lap and beat a finish,
  and on a 20 s map a crash in the last 0.3 % did. It is now 10,000,000 ms less 100,000
  times the share: one more unfinished lap is always worse. A round in which every copy
  scores the same no longer moves the driver. The searches run before this are not
  redone; their final checks counted finished laps and stand.
- *Trying other choices along a lap* (`tools/branch_audit.py`). Drives a driver's lap from
  the same starts again and again, each time holding one other choice (a steering offset,
  full lock, or other pedals) for 1 to 8 decisions at one moment, and compares the finish
  with the undisturbed lap. On the fine-tuned Fall 2026 - 01 driver (81 moments, 28
  choices, 3 starts, 6,804 laps in 6 minutes): no choice anywhere was more than 3 ms
  faster on every start; small steering offsets cost 4 ms in the middle, pedal changes
  half a second. So no habit like the start brake is left, and what remains to gain is in
  the line itself, which short changes cannot show.
- *Where a line ends on a wide finish* (`track_builder.well_inside_finish`). A line used
  to end in the middle of the finish trigger its lap reached. Fall 2026 - 01's finish is
  three triggers side by side, 96 m across, with the road arriving at an angle: the
  "middle" was 10 m further along the wall than where the lap crossed. A lap that crossed
  at least 5 m inside the finish to both sides now keeps its own crossing; a lap that
  clipped the edge is led to the middle as before (the Two Taps case). Track
  `fall-2026-01-b` is that map with such a line (5.6 m shorter). Shown the new line, the
  league's 20.085 s champion drove 20.058 s at once (6 starts, crossing at x 773.5); the
  fine-tuned driver, which had found the left end by itself (x 772, with full lock for
  the last 1.5 s and 10 km/h lost), does not finish on it, as it was tuned to the first.
- New GPU leagues from the panel get the lean update (`--learner-lean`); they did not.
  Since 2026-11-22 they also keep their replay on the graphics card
  (`--learner-replay-on-card`), and the existing GPU leagues were switched to both in
  their `run.json` (the records as they were are in
  `runs/archive/pre-speedup-merge-2026-11-22/run-json/`).

Not done: the polished driver is not on the league's board, and Play still drives the
league's champion (the lap's inputs can be loaded in TICK instead). In the panel the
status badge reads "Fine-tuning" with the step, the line under the session time says
which part is being polished and the driver's usual lap, and the log carries a line every
five minutes; the tiles and charts stay as the league left them.

### Faster learning for the shared learner: three options (2026-11-21 and 22)

All three are off unless a league asks for them, and a league records what it asked for
under `league.shared_learner` (and `backend.network`) in its `run.json`.

- **Replay on the graphics card** (`card_replay.py`, `--learner-replay-on-card`,
  `"replay_on_card": true`, settings-queue key `replay_on_card`). The learner's 3 million
  remembered rows are kept in the card's memory next to the networks, so a batch no longer
  travels from RAM for every update. The rows drawn are the same ones (the row numbers still
  come from the same NumPy generator): on the RX 7900 XTX 25 batches of 4096 were identical
  and the weights after 40 updates were identical (`tools/check_card_replay.py equal`).
  Measured in a real 10-car league (same recipe twice, 15 + 6 minutes): 30.7 updates a second
  from RAM against 40.9 from the card, the cars' rows a second unchanged, and the PC's free
  memory at its lowest 2.2 GB against 10.6 GB (the learner's process holds 1.7 GB instead of
  6.2 GB; the card holds 4.8 GB of its 24 GB). If the card has no room the learner says so
  and keeps the replay in RAM. A saved replay loads back row for row either way.
- **The fast learner** (`fast_learner.py`, `--learner-fast`, `"fast_update": true`,
  settings-queue key `fast`). With the leagues' recipe a lean update still waited for the
  card about 50 times: the guard on the driver's step asks one question per gradient and per
  weight tensor, the metrics are read one by one, and after any load Adam's step counters
  sit on the card and are read once per weight tensor. `FastSACLearner` groups these into 5
  waits and keeps the counters on the processor. The arithmetic is unchanged: on the
  processor every weight comes out bit for bit as from the lean learner
  (`tests/test_fast_learner.py`). On the card an update by itself took 15.8 ms against 21.4
  ms lean (23.7 ms lean after a load) at batch 4096, and 12.1 ms against 17.0 (20.5) at
  batch 1024 (`tools/check_fast_learner.py speed`). That first measurement was made with a
  further saving switched on (targets judged only for the pedal choice that is drawn), which
  the card rounds differently in the last bit; it is now off by default
  (`judge_drawn_choice_only`). Checked again on the card on 2026-11-22 with that default
  (`tools/check_fast_learner.py equal`): the weights are the lean learner's to the last bit,
  also after a save and a load, and an update by itself took 17.3 ms against 23.0 ms lean
  (26.7 ms lean after a load) at batch 4096. A real 10-car league with it and the replay on
  the card (12 + 5 minutes, batch 4096) made 43.8 updates a second, against 40.9 for the
  lean learner in the league measured above: about 7 % more, because most of a league's
  update time is not the waits. Its champion finished 100 of 100 timed starts. Since
  2026-11-22 the control panel starts new GPU leagues with all of `--learner-lean
  --learner-replay-on-card --learner-fast`.
- **Another network** (`networks.py`, `--gym-network simba-v1`, settings-queue key
  `network`): SimBa's residual blocks with layer normalisation in place of the plain layers,
  for the critics and the driver. With batch 1024 it makes about as many updates a second as
  the plain network does at batch 4096. One run each on two maps (2026-11-21 and 22): on
  Fall 2026 - 01 it learned the lap sooner and polished it worse (usual lap 20.116 s against
  20.072 s); on City Hopping it found a faster line through the first 350 m and ended at
  17.995 s against 18.879 s. Play in the live game builds plain layers only and refuses a
  run recorded with a network.

## Known limits

- **The learner still sets the speed.** At 15 times real time a decision costs about 3 ms:
  half learning, the rest choosing the action, building the observation and bookkeeping.
  Going well beyond that needs several gyms feeding one learner with larger batches.
- **Not yet checked in the game:** that an exported input file gives the same lap time when
  TICK plays it in the real game. tickgym states the physics is the game's own.
- **RPM is an estimate**, and steering has 127 levels here against the game's finer stick.
- **Other maps** still need a track line (see `map_geometry.py`); the gym does not change that.
