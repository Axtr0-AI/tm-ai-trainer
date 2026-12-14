# Trackmania AI trainer

This trains an AI driver for one Trackmania 2020 map on your own PC. The AI starts knowing
nothing and learns only from its own driving: several cars drive the map thousands of times
in a simulator, far faster than real time, and one learner improves the driver from what
they did. A control panel starts and stops the training and shows the laps getting faster.

**State of this version (2026-11-25).** It is a first version for other people's PCs. It
was built and used on one PC (AMD graphics card). The setup for NVIDIA cards and for PCs
without a graphics card is written but has not yet been run on such a PC. If a step fails,
the message on the screen is what the person who gave you this needs to see.

**New since the first version:**
- Python no longer has to be installed: the setup fetches its own copy into this folder.
- A map can be added with no lap at all (step 5). In tests on six maps the cars found a
  way to the finish in 1 to 6 minutes. Their laps stay slower than a
  league that was given a driven lap: several seconds slower after 20 minutes on the two
  maps where that was measured.
- The trainer can update itself: the panel says when a newer version is on the website
  and installs it at a click, keeping your runs and maps (see "Updating").

## What you need

| | |
|---|---|
| Windows 10 or 11, or Linux | Linux: Mint or Ubuntu, with TICK already running there. The steps differ a little: see "Linux (Mint, Ubuntu)" |
| Trackmania 2020 | any edition, the free Starter one too: TICK needs the game installed. Also for the maps, and to watch the AI's laps |
| Openplanet | **not needed** for training. Only the optional game plugins use it, and they need Club access (see "The optional game plugins") |
| **TICK 3.0 or newer** (3.5 for Brute force and Auto TAS) | its simulator does all the driving. TICK is its own author's program and is **not included**: get it, for Windows or Linux, at <https://tmtas.exchange/tas-tools>, and start it once together with the game |
| Python | nothing to install: the setup fetches its own copy into this folder |
| Processor | each car uses one thread. 8 threads gives 4 cars, 16 threads gives 10 |
| Memory | 16 GB or more |
| Graphics card | optional. NVIDIA: used straight away. AMD: see "AMD graphics cards". None: training still works, slower |
| Disk | about 5 GB for the setup with an NVIDIA card (1 GB without), plus a few GB for each league you train |

## Setting up (once)

1. **Get TICK** from <https://tmtas.exchange/tas-tools> and start it once together with
   the game, so it learns where the game is. TICK has to be running whenever you train.
   The game does not.
2. **Unzip the download** somewhere simple, for example `C:\TM-AI`, and leave it there.
   You see three things: **AI Trainer** (the one thing to double-click), a short read-me,
   and the folder `app`, which holds this guide and everything else. (If you move the
   folder later, set up again: the setup notices that its Python environment no longer
   works there and makes it again.)
3. **Double-click `AI Trainer`.** The first time, a small black window fetches the folder's
   own copy of Python (22 MB, about a minute; no Python has to be installed on the PC).
   Then the **AI Trainer window** opens. Click **Set up this PC**: it downloads the
   packages the trainer needs (about 0.5 GB, or about 3 GB with an NVIDIA card), shows how
   far it is, and then says what it found:

   ```
   This PC is set up      Trains on the graphics card, 6 cars at once
   TICK is running        The simulator the cars drive in
   Version 0.2            Up to date
   ```

   It changes nothing outside this folder (except the game plugins, and only when you
   click *Install plugins*) and needs no administrator rights. From then on
   the same double-click opens the window straight away. It is the front door: it starts
   TICK, opens the control panel, says when a newer version is out and installs it, links
   this PC to the website, and can put a shortcut on your Desktop. **Check this PC** looks
   at the PC again, for example after changing the graphics card.

   Without the window: in the `app` folder, `SETUP.cmd` does the same setup in a console
   and `CHECK_PC.cmd` shows what it found.

## Training on a map

4. **Click *Open the control panel*** in the AI Trainer window (or open
   `FOREVER_CONTROL_PANEL.cmd` in the `app` folder). This is the control panel, a program
   on your own PC. Everything is done from it: adding maps, starting and stopping training, watching
   the laps get faster. It needs no account and no internet. (The website in step 8 is an
   optional extra for looking in from a phone. With internet, the panel also asks the
   website once a day whether there is a newer version: see "Updating".)
5. **Add your map.** The easiest way: drive the map once in the game, to the finish in one
   go (a first finish is a personal best, and the game saves its replay). Then in the panel:
   Settings, *Map and run*, **Add a map ...**. It sees your newest PB of the last day on a map
   that is not set up yet and asks whether to add that map with it. Yes, and that is all.
   Otherwise, or if you answer *No*, it asks for the map's file (`.Map.Gbx`). Maps you built or saved are in `Documents\Trackmania\Maps`;
   maps the game downloaded are in `C:\ProgramData\Trackmania\Cache`. Then it offers your
   PB on that map if the game saved one, else asks whether you have a lap. None of this needs
   Openplanet. There are three ways:

   **With no lap (the easy way).** Answer *No*. Nothing else is needed: the cars start
   with no idea where the road goes and find their own way to the finish, from the map's
   checkpoints and their own driving. The first minutes look aimless; that is the search.
   - What you give up: the AI keeps the first way to the finish that it finds. On some
     maps that is the fast route. On others it is a detour, and it then polishes the
     detour instead of looking for the shorter road. If the laps end up clearly slower
     than you would drive, add the map again with a lap.
   - When the map is added, the trainer first reads the map's ground in TICK (a few
     seconds) to learn which order the road takes the checkpoints in. Without that the
     search can run into a later checkpoint first and never get out again. On a map with
     big jumps or drops it cannot read the order, and the search then runs without it.
   - On such a map the driver gets lidar by itself: it sees the walls and the road's
     edges. Without it the search often stood still in tests. A driver with lidar cannot
     be driven in the live game; you watch its laps in TICK from the saved inputs.
   - It also learns with the short look-ahead reward (it weighs about the next 10 seconds
     instead of 50) and smaller batches (1024 samples per update instead of 4096). With
     the standard ones the two hardest test maps had no finished lap after 30 minutes;
     with these they finished after 5 to 6 minutes.
   - How long: in tests on six maps the first finished lap came after 1 to 6 minutes.
     Give it half an hour before you call it stuck.
   - This way is newer and less tried than the other.

   **With your PB (the quickest way, when you have one).** The game saves a replay of every
   personal best you set, in `Documents\Trackmania\Replays\Autosaves`. When it finds one for
   the map you add, the panel asks first whether to use it. Answer *Yes* and that is all:
   no plugin, no recording, no file to pick. A PB with a respawn in it cannot be used (the
   line would jump), so the panel does not offer that one.

   **With one lap of yours (the surer way).** Answer *Yes* to "do you have a lap?" and choose
   the lap: a **replay** the game saved (`.Replay.Gbx`, from `Documents\Trackmania\Replays`)
   or a TICK input file (`.txt`). The panel reads your inputs from it, replays them in the
   simulator and keeps only where the car went, to draw a line down the road so the AI knows
   which way the route goes. Your speed and your inputs are thrown away, and the AI never
   copies your driving. For a lap driven for this:
   - drive down the **middle of the road**; slow is fine;
   - no shortcuts and no racing line (the AI would be shown that line as "the road");
   - finish in one go, with no respawn, then save the replay in the game.

   A PB works too: the AI is then shown the way your PB went, with its shortcuts, as "the
   road". It still learns its own driving along it.

   Without the panel: `tools\train_forever.py track-add --map <map file> --no-lap`,
   `... --my-pb`, or `... --lap <replay or input file>`.
6. **Press *Start training*.** For a map nobody has trained on, the panel proposes a new
   league that learns from scratch, with the number of cars the setup found room for.
   - In the first minutes the cars crash a lot. That is normal.
   - On a short map (15 to 20 seconds) the first finished laps usually come within some
     minutes, and good laps within an hour or two with a graphics card. Without one,
     expect it to take several times longer.
   - **Stop** saves everything. *Start training* later carries on from where it was.
   - Everything a run saves is in `runs\forever\<run name>\`.
   - While it trains, the PC is kept from going to sleep (the screen may still turn off). On
     Linux this needs `systemd-inhibit`; without it, set sleep to *Never* yourself. If the PC
     sleeps anyway, the time asleep does not count towards the run's time limits.
   - A league with a graphics card needs room on the disk for its memory of past driving
     (3.5 to 5 GB). It does not start with less than 10 GB free, warns below 20 GB, and
     below 10 GB it stops by itself after saving everything.
   - If the learner ever stops writing for 4 minutes (frozen), the league stops by itself
     and says so. *Start training* carries on from its last save.
7. **Watching a lap in the game.** The fastest lap's inputs are saved in the run's folder
   as a TICK input file (`best-lap-inputs.txt`), which TICK can play back in the game. The
   panel's **Maps** page has a card *Inputs of the fastest lap*: for each map, the fastest
   lap the AI drove (a training lap or a fine-tuned champion's), with **Copy inputs** (puts
   them on the clipboard, to paste into TICK's input editor) and **Show file**.
8. **Watching from your phone (optional).** Double-click **`PANEL_LINK.cmd`** (Linux:
   `bash panel_link.sh`). The first time it shows a code. On the AI Training Panel website (where this download came
   from), sign in, open *Link a PC* and type the code. From then on the site shows this
   PC's laps and charts and can start and stop training, for your account only.
   - It is linked while that window is open; close the window to end it.
   - The link goes out from your PC to the site. Nothing on your PC is opened to the
     internet.
   - What goes to the site: this PC's training numbers, charts, map names, the fastest
     lap's path and the panel's settings. No files, and nothing else from your PC.
   - The panel's footer has a **Turn on website link** button that opens that window for you.
9. **A TAS from the AI's lap (optional).** While nothing trains, **Brute force** (top right)
   searches the inputs of the map's fastest AI lap for a faster lap, and **Auto TAS** runs
   every TAS step in turn from it (TICK's brute force, input searches, the AI's own driver
   trying changes, following the AI's path), for up to 5 hours. **Stop** ends either and keeps
   what was found. The result is a list of inputs, shown on the Maps page in its own column
   and never used for training. Both need **TICK 3.5** and **tickgym 1.2** (a setup made
   before December 2026: close the panel, then run
   `.venv\Scripts\python.exe -m pip install -U tickgym` in this folder); with older ones,
   Brute force uses the trainer's own slower search and Auto TAS does not start. **Send to
   TICK** on the Maps page puts a lap into the inputs you have open in TICK for that map.

## The Settings tab

The panel's **Settings** tab is laid out like the Advanced tab: one column of sections, each
folded to one line; click a section to open or close it, and the **?** next to a setting
shows more. *Map and run* and *When to stop* are open when the panel starts. A folded
section's line says how it is set (the map and run, the stop rule, what new runs drive,
and so on). A box you change turns blue, its section says how many changes are not saved,
and the top of the tab lists them until you press **Save settings**.

- **Map and run**: the map (and *Add a map*; *Line from my PB* gives a map you added already a new reward line from your PB or another lap, as a new version of the map), its kill blocks, following the map the game
  is on, which of the map's runs to use, or a name for a new one.
- **When to stop**: when you stop it, or after a number of training laps or minutes; your
  personal best (for the progress bar and the PB stop); stopping when the champion beats
  it; and fine-tuning a league's champion once it has stopped getting faster. These apply
  at once, even while training.
- **How a new run is made**: what drives it (the live game, one headless car, a league on
  the processor, or a league with one GPU learner), how many cars a league has, what a GPU
  league is paid for, the config of the other kinds of run, and what a run starts from.
  Only the choices that mean something for the kind of run you pick are shown.
- **This run's learning setup**: the numbers the chosen run learns with. They are fixed
  once a run is made.
- **Champion tests**: how often the learning driver races the champion, how many laps each
  drives, how much faster it must be, and when it goes back to the champion. These apply
  the next time training starts.
- **Play, hotkeys and updates**: how many laps *Play champion* drives, the keyboard
  shortcuts (Ctrl+Alt+F9 to start or stop, Ctrl+Alt+F10 to stop) and the new-version
  check.

## Advanced settings

The panel's **Advanced** tab has the settings most people never need. It opens as a short
list of sections, each folded to one line that says what is inside and whether anything in
it differs from the tested setup; click a section to open it. Every setting has one plain
sentence under its name, and the **?** next to the name shows the details. A changed
setting turns blue and gets a **Reset** link, and the top of the page lists everything you
changed. Only the settings for the kind of run you train (chosen on the Settings tab) are
shown. You do not need the command line or to edit files for any of them.

- **What the driver sees**: lidar (Auto, On or Off), the steering mapping and the race
  seed.
- **How a league learns**: samples per update, the size of the replay, how many cars also
  test the driver, extra randomness until the first champion, a running average of the
  driver, a critic warm-up, and (for a league without a GPU learner) how far behind the
  champion a car takes it over.
- **Trying other lines**: detour scouts, and practice from moments the scouts saved.
  **Forced random start pedals** forces inputs on the AI, so it is off (0) by default and
  the tested setup never uses it. Two experimental settings for GPU leagues only, both off
  by default:
  - **Noise scout cars** (with **Noise sizes**, default 0.01, 0.02, 0.04): some cars drive
    their training races with slightly changed copies of the driver's weights. Nothing is
    forced on the driver, and test laps always use the driver itself. One run each so far:
    Niflheim 16.741 s against 16.852 s without them and Bathroom Plunge 13.194 s against
    13.348 s, both on the same route; on Vacanza 2 of 5 runs fell into a slow braking style
    (23.4 s against 16.2 s). A comparison on a new seed is running. A league keeps the
    noise scouts it was made with.
  - **Kill blocks when training stalls** (minutes, Off by default): after that many minutes
    without a faster champion, a box is placed by rule on the driver's own approach to its
    slowest corner, and only where it ends no car on the reward line. A copy of the league
    trains with the box, and its driver is kept only if it is faster on the real track; the
    league then trains on without the box. One real run so far: on City Hopping it kept one
    box and the league went from 18.4 s to 17.828 s. Not for maps added with no lap.

  A third, under *How a league learns*: **Keep the fastest driver from the real start
  (record board)**, experimental and off by default. It keeps the driver whose test lap
  from the real start was the fastest seen, as `record-actor.pt` with its time in
  `record.json` in the league's folder; training is not changed by it. In old logs the
  league kept a driver up to 0.013 to 0.022 s slower from the real start than one it had
  seen (3 of 3 leagues). It has not yet been tried as part of a real run in this trainer.
- **Speed and memory**: where the replay is kept, the fast and lean learner, and the CPU
  threads of a single run. These change speed, never what is learned.
- **When to stop**: stop once the champion's test average is under a time you choose.
- **Learning method and recipe**: first the **learning method**, QR-SAC (the tested one)
  or TQC (QR-SAC that leaves its critics' most hopeful guesses out; it was the best on one
  of the test maps). The recipe menus then list only that method's recipes, and for a GPU
  league only the recipes of the larger driver it learns; a line under the menu says what
  the chosen recipe is (its network, how far ahead it looks, its randomness and bonuses).
  Then the **network**: plain layers (tested), SimBa or SimBaV2's network. Then **Make your
  own recipe**: pick a recipe, change its numbers, give it a name and save it as
  `configs/custom-<name>.toml`. It shows the main numbers first (tick *Show every number*
  for the rest); point at a number to see what it does, and a number you changed turns
  blue. *Top quantiles dropped* above 0 makes a recipe TQC, and it is listed under that
  method once saved. Only the numbers you changed differ from the recipe you started from,
  the trainer's own checks must accept it before it is kept, and the recipes that came with
  the trainer are never changed. A run that continues from a champion needs the same
  network and look-ahead points as the champion's recipe. Plain SAC is only in the old
  live-game trainer; CrossQ and REDQ are learning methods (below), not recipes.

A third learning method, **IQN (Linesight's method, experimental)**, is offered for a
headless league with one GPU learner only. It is the method the Linesight project used for
Trackmania: one network judges 12 key presses and the car takes the best one. It brings its
own settings (`configs/iqn/linesight-v2-g995.toml`) and cars' recipe
(`configs/iqn/cars-short-g995.toml`), so the recipe and network menus are hidden while it is
chosen. Those settings are version 2 (schedules that follow the learning done, a memory of
the newest 200,000 rows, the driver sent to the cars every 50 updates) with QR-SAC's
look-ahead, gamma 0.995, in place of Linesight's 7-second mini race. It is not proven here:
in 15-minute trials on Vacanza from scratch (one run each), Linesight's own settings and
three other versions finished no lap, and this one did, with a fastest lap at minute 15 of
16.87 s against QR-SAC's 17.25 s at the same minute (both with lidar and the short
look-ahead). In 105-minute runs (one run per map, lidar), raced against QR-SAC's champion
on the same 116 starts, **it was 0.22 s faster on Vacanza but lost on Niflheim**, and its
champions missed the finish on 1 to 11 % of starts where QR-SAC's finished them all.
QR-SAC stays the tested method. IQN refuses scouts, practice, forced start pedals and SimBa,
and *Play champion* is for QR-SAC drivers only.

Next to IQN, **Rainbow (experimental)** is offered for a headless league with one GPU
learner only. It is IQN with the three parts of Rainbow DQN (Hessel et al., 2018) that this
IQN does not use: **prioritized replay** (the rows the network got most wrong are drawn more
often, and each counts for less, so the learning stays fair), **noisy nets** (the last layers
carry random noise whose size they learn, and the cars explore by that noise instead of by
random key presses) and **double DQN** (the newest network chooses the next key press and
the target network, a lagging copy of it, says what it is worth, which keeps the values from
running too high). Everything else is IQN's: it brings `configs/iqn/rainbow-g995.toml` and
the same cars' recipe, the trainer makes it an IQN league with those settings, and it
refuses what IQN refuses. It starts from scratch or continues another Rainbow league; an IQN
and a Rainbow league cannot continue each other, as their networks differ. Try it and see
how it does on your maps.

Two more learning methods, **CrossQ (experimental)** and **REDQ (experimental)**, are also
offered for a headless league with one GPU learner only. In a first 15-minute trial on Vacanza
from scratch (one run each), **CrossQ finished no lap**, and REDQ's fastest lap at minute 15
(19.87 s) was behind QR-SAC's (18.76 s); neither has had a longer run. CrossQ (Bhatt et al., 2024) has no target critics: its two wide critics normalise each layer
by the batch and judge a state and the next one in the same pass, with a higher learning
rate and one update per row. REDQ (Chen et al., 2021; what the TMRL project uses) has ten
critics, takes each target from the smaller of two of them drawn at random, and allows up to
20 updates per row. Ten cars drive far more rows than either can make updates for, so in a
league the learner simply learns as fast as the graphics card lets it.

Both keep QR-SAC's driver: the cars drive it as always, and scouts, practice and *Play
champion* work as with QR-SAC; only the network menu (plain layers only) is hidden. The
recipe you choose still sets the cars' reward, inputs and rows, but of its learning numbers
only the driver's size, gamma, the steps per row and the randomness target are used; the
critics, learning rates and update numbers come from `configs/crossq/league.toml` and
`configs/redq/league.toml` (a league keeps its own copy). TQC recipes and the SimBa networks
are refused, and such a league starts from scratch or continues a league of the same method.

One more, **PPO (experimental)**, is also offered for a GPU league only. It is the widely
used Proximal Policy Optimization: the cars drive the learner's newest driver, the learner
takes a batch of their fresh driving, learns from it in a few passes and then throws it away;
driving by an older driver is dropped, and it keeps no memory of past laps. **It finds the
finish soonest, but it did not end faster than QR-SAC.** In two 15-minute trials on Vacanza from
scratch its first lap came after 1.7 and 2.8 minutes (QR-SAC: 6.2), and its fastest lap at
minute 15 was 15.97 and 16.52 s against QR-SAC's 18.76 s. In 105-minute runs from scratch (one
run per map, lidar, the short look-ahead reward) it stopped improving after about 45 minutes:
raced on the same 116 starts, its champion was level with QR-SAC's on Vacanza (16.23 s each,
with 8 of PPO's laps unfinished) and 0.17 s slower on Niflheim. Its steering randomness grows to
near the network's limit, which seems to stop it refining a line. It teaches the same driver
network as QR-SAC (with the reward chosen
on the Settings tab), so *Play champion* and the record board work with it, and it brings its
own settings (`configs/ppo/ppo.toml`, the usual PPO numbers, none tuned here). It keeps no
replay and learns only from its own driver's driving, so it refuses samples per update,
replay size, a running average, detour and noise scouts, practice, forced start pedals,
kill blocks when training stalls and SimBa, and it starts from scratch or from another PPO
league.

**IQN + SAC (experimental)** is offered for a new GPU league from scratch. It is not a learner
of its own but four steps in a row, all started by one press of *Start training*:
1. a QR-SAC league `<run>-sac` learns the map for 10 minutes (it only trains the critics
   step 4 starts from; critics of an 8-minute league did as well as those of a 105-minute
   one in a test on Vacanza);
2. an IQN league `<run>-iqn` learns it for 105 minutes;
3. IQN's driving is copied into a QR-SAC driver (about half an hour): the copy drives its own
   laps and learns which choice the IQN driver would make for what it sees. Only the AI's own
   driving is used;
4. the league `<run>` itself starts from that copy with the critics of step 1, and trains on
   as an ordinary QR-SAC league (with the temperature held, `-slow-fixedtemp` recipes).

The stop rule on the Settings tab applies to step 4 only. *Stop* ends the step that is
running, and *Start training* carries on with it (a league step gets the minutes it has
left). If IQN finds no lap, or the copy cannot be made, step 4 starts as plain QR-SAC
instead (from step 1's champion if it has one) and the log says so. The panel's log shows each step's lines, marked `[step 1 SAC]`,
`[step 2 IQN]` or `[step 3 copy]`; the step leagues are runs of their own on the map, and
`runs/handover/<run>/handover.json` keeps which steps are done. In tests on three maps (100
real laps each), the league after the copy was 0.07 to 0.21 s faster than the same QR-SAC
league given the same 60 minutes from its own champion; that is not the same total time (the
IQN league and the copying come on top), and it has not been compared over many hours. It
takes the reward chosen on the Settings tab on plain layers, with no recipe of your own and
no forced start pedals.

The defaults are the tested setup: leave them alone unless you want to experiment. The
settings apply when a new run or league is made, so a run that exists keeps what it was
made with (only the stop rule, the CPU threads, the kill blocks when training stalls and
the record board apply each time training starts). A
choice that cannot work, such as lidar in the live game or practice without scouts, is
refused with a message before the trainer starts. Your own recipes are kept when the
trainer updates.

## Linux (Mint, Ubuntu)

The trainer runs on Linux next to TICK, as long as TICK itself runs on your system (it does
all the driving). The steps are the same as above with these differences.

**TICK on Linux.** The page in step 1 has a Linux version of TICK (the file `tick`; run
`chmod +x tick` once before opening it).

**Setting up.** Open a terminal in the unzipped folder and run:

```
bash start.sh
```

It fetches the folder's own copy of Python (35 MB) and opens the AI Trainer window, as
on Windows; **Set up this PC** there downloads what the trainer needs and says what it
found. (Without the window: `bash setup.sh` in the `app` folder does the same in the
terminal.) It needs no `sudo` and changes
nothing outside the folder. (To use the system's own Python instead, run
`TMRL_SYSTEM_PYTHON=1 bash setup.sh`; Mint and Ubuntu then need
`sudo apt install python3-venv python3-tk` first.)

**The start files** end in `.sh` on Linux:

| Windows | Linux |
|---|---|
| `AI Trainer` | `bash start.sh` |
| `SETUP.cmd` | `bash setup.sh` |
| `CHECK_PC.cmd` | `bash check_pc.sh` |
| `FOREVER_CONTROL_PANEL.cmd` | `bash control_panel.sh` (leave its terminal open) |
| `FOREVER_STATUS.cmd` | `bash status.sh` |
| `STOP_FOREVER.cmd` | `bash stop.sh` |
| `PANEL_LINK.cmd` | `bash panel_link.sh` (leave its terminal open) |
| `UPDATE.cmd` | `bash update.sh` |

**Graphics cards.** On Linux the learning library uses NVIDIA and AMD cards directly:

- NVIDIA: needs NVIDIA's own driver (the command `nvidia-smi` should list the card).
- AMD: the setup installs the AMD build (ROCm) of the learning library by itself. The card
  is used through the system's normal `amdgpu` driver; your user has to be in the groups
  `render` and `video` (`sudo usermod -aG render,video $USER`, then log out and in).
- If the setup ends with `Learner  on the processor`, training still works, only slower.

**The game's folders.** On Linux the game runs on Wine: through Steam's Proton, Lutris or
Bottles. Each keeps a Windows-like folder of its own, and the game's `Documents/Trackmania`
(maps and replays), its download cache and Openplanet's folder are inside it. The trainer
finds that folder by itself: Steam's (also the Flatpak Steam's and any other Steam library
folder), `~/Games/*` (Lutris), Bottles' and `~/.wine`. So "use my PB", "the map of my newest
PB", finding a map's file and **Install plugins** work as on Windows. If your game is
somewhere else, tell the trainer where: start it with `TM_AI_WINE_PREFIX=<the folder that
holds drive_c> bash start.sh`. (Should TICK ever be unable to open a map file by its path,
the trainer sends TICK the file itself; there is nothing for you to do.)

**Openplanet on Linux** (only for the optional game plugins): its own page
<https://openplanet.dev/docs/linux> says how to install it under Proton, Lutris or Bottles
(a `dinput8` setting, and its installer run inside the game's Wine folder); the AI Trainer
window links to it.

**The website link.** `bash panel_link.sh` links this PC to the website as in step 8. The
link's key is kept in a file that only your own account can read
(`~/.config/ai-training-panel/`), not in the trainer's folder. `bash panel_link.sh --unlink`
forgets it.

**You do not need the website.** The control panel on the PC (`bash control_panel.sh`)
starts, stops and shows everything by itself, with no account and no internet.

**Not on Linux:** the panel's hotkeys and sounds, training in the live game, and showing a
lap in the game (they press the game's keys, which works on Windows only). Headless
training needs none of them. The game plugins' other extras (following the map you are on,
recording a lap you drive, kill blocks shown in the game) read Openplanet's files and the
plugin's data on this PC and should work under Wine; they have not been tried on Linux.

**How far this has been tried.** On Ubuntu 24.04 (which Linux Mint 22 is built on): the
trainer's own code passes its checks, the setup fetches its Python, and that Python opens
a window. Finding the game's folders was checked with made-up Proton, Lutris and Bottles
folders, not with a real game on Linux. The control panel itself and a real training run
with TICK on Linux have **not** been tried yet: you would be the first. If something fails,
the lines in the terminal are what the person who gave you this needs.

## Updating

When the website has a newer version, the control panel shows one line at the bottom of its
window: **Version 0.3 is available**, a few words on what is new, and an **Update** button.
(This folder's own version is written in `version.json`.)

- **What the button does.** It asks first. Then it downloads the new version from the
  website this download came from, checks it, unpacks it into a side folder, and swaps the
  trainer's own folders for the new ones. When it is done, close the panel and open it
  again. If the panel does not start then, run `SETUP.cmd` once (a new version can need
  new packages).
- **Stop training first.** Nothing is replaced while a run trains or plays from this
  folder; the button tells you so. Close the `PANEL_LINK` window too.
- **What is replaced:** the trainer's own code and papers: `src`, `tools`, `configs`,
  `docs`, `openplanet`, the two tracks that come with the trainer (`tracks\tmrl-train`,
  `tracks\simple`), and the start files and documents in this folder.
- **What is kept:** everything of yours. `runs\` (every run, driver and setting), the
  tracks of your own maps, `this-pc.json`, `.venv` and `.python` are never touched.
  Recipes you made yourself in `configs\` are carried over, and so are your best time and
  your kill blocks on TMRL-TRAIN. One thing to know: a recipe that came with the trainer
  and that you edited in place is replaced by the new version's (yours is in the backup).
  Copy a recipe under a new name before you change it.
- **Going back.** What was replaced is kept in `.update\backup-<old version>-<time>\files`
  (the two newest backups are kept). `UPDATE.cmd rollback` puts the newest one back. If
  nothing starts any more, move the folders from there back into this folder by hand.
- **How a download is checked.** Its size and its fingerprint (SHA-256) must be exactly
  what the website announced, an older version is never installed, a zip with even one
  file name that points outside the trainer's own folders is refused whole, and nothing
  from it is run during the update. What this does not cover: the fingerprint comes from
  the same website as the download, so it catches a damaged or cut-off download, not a
  website that somebody has taken over.
- **Switching it off.** The panel asks the website for its version number when it opens
  and once a day; it sends no data from your PC, and it installs nothing by itself.
  Settings, *New versions*, switches the look off.
- **Without the panel:** `UPDATE.cmd` (Linux: `bash update.sh`) looks, asks, and updates.
  `UPDATE.cmd check` only looks. `UPDATE.cmd rollback` goes back.

## What to expect, honestly

- The times are **simulator laps**. They use the game's own physics through TICK, but a
  lap is only a real lap once you have seen it played back in the game.
- The AI gets fast; it is not at world-record pace. It can also settle on a route that is
  not the fastest one.
- It is a hobby research project. Things can break, and settings you do not understand are
  best left as they are.

## Rules

- **Do not submit the AI's laps to leaderboards**, and do not use it online. It is for
  private, local play. A lap driven by a program is not your lap.
- TICK and Trackmania have their own terms. This folder contains neither of them.

## Safety

What the trainer does to keep other people's files and the website from harming your PC,
and what is left to you.

- **Files from other people.** Driver files and run folders (`.pt` files) are read in a
  way that cannot run code hidden in them; a file that holds anything but plain numbers is
  refused. A track folder is checked before its map and line are used. Even so, take run
  folders and tracks only from people you trust: a bad one can still fail to train or
  waste your time.
- **Maps and laps** are opened by TICK. Use maps from the game and laps you drove.
- **The website link is optional, and it is a remote control.** While `PANEL_LINK` is
  open, the website, and anyone who gets into your account there, can start and stop
  training on this PC, choose among your maps and runs, and change the settings it lists,
  within their limits. It cannot run other programs, read your files or change anything
  else. Close its window when you do not need it; `PANEL_LINK.cmd --unlink` (Linux:
  `bash panel_link.sh --unlink`) forgets the link.
- **The pairing code is a key for ten minutes.** Type it into the website yourself and
  do not show it on a shared screen: whoever enters it first links your PC to their
  account. If that ever happens, close the helper and run it with `--unlink`.
- **A PC several people use at once.** The cars and the learner talk to each other over a
  local port with no password. Do not train on a PC where other people are signed in at
  the same time.
- **The setup downloads other people's code,** over a secure connection: Python itself
  (one fixed build from github.com/astral-sh/python-build-standalone, checked against a
  fingerprint written in the setup file before it is unpacked), Python packages from
  pypi.org and PyTorch from pytorch.org.
- **An update is new code from the website** this download came from, and it runs on your
  PC like the first download did. Nothing is installed without your click. "Updating"
  says how a download is checked and what that check does not cover.
- **What is written outside this folder:** nothing by the setup. Later only these: the
  link's key if you link the PC (Windows keeps it with its saved passwords; Linux in
  `~/.config/ai-training-panel/`); with the kill-block plugin, its file in Openplanet's
  own folder; and on Windows with an AMD card, the learner's saved laps inside WSL.

## AMD graphics cards

On Windows, PyTorch (the learning library) cannot use an AMD card directly. The PC this was
built on uses its AMD card through WSL (the Linux layer of Windows) with AMD's ROCm version
of PyTorch. That setup is done by hand and is for people who are comfortable with Linux:

- WSL with Ubuntu 24.04, AMD's ROCm, and a Python environment at `~/venvs/tmrl-rocm721`
  holding AMD's PyTorch build (another place: set `TMRL_WSL_VENV` inside WSL);
- then run `SETUP.cmd` again. If PyTorch in WSL reaches the card, the setup says
  `Learner  on the graphics card, through WSL`.

Until then the setup chooses training on the processor, which works without any of this.

## If something goes wrong

| What you see | What to do |
|---|---|
| `TICK does NOT answer` | Start TICK and leave it open (not installed yet: <https://tmtas.exchange/tas-tools>). If TICK was just updated and no longer starts, look in your antivirus's quarantine: on the PC this was built on, Windows Defender removed TICK's program file after TICK updates |
| `Python could not be fetched automatically` | Check the internet connection and run the setup again. Or install Python 3.12 from python.org yourself; the setup then uses that one |
| `The file that arrived is not the one expected` | The Python download was damaged or changed on the way, so the setup threw it away. Run the setup again; if it keeps happening, do not go on, and tell the person who gave you this |
| An NVIDIA card is there but the setup says "on the processor" | Update the card's driver and set up again: the setup tries a small calculation on the card and picks the PyTorch build that suits it. To choose one yourself: `SETUP.cmd --torch cu126` (GTX 10 series and older) or `SETUP.cmd --torch cu130` (the newest cards); setting up again with a different choice now really switches it |
| The setup says the card's test was unclear | The card may have been busy (a game or another program using its memory). Close it and set up again |
| The league stopped saying only a little space is free | Free some space on that drive (on Windows also the one holding WSL's disk, if the learner runs there), then *Start training* again |
| The PC is slow while training | Lower the number of cars: Settings, *Cars in a new league*, before creating a run |
| `could not find TMRL-TRAIN` when starting | No map is chosen yet: add your map first (step 5) |
| The lap is refused when adding a map | The lap has to finish the map in one go. Drive it again without a respawn |
| Added with no lap, and still no finished lap after half an hour | Some maps are too hard to find a way through by search alone. Add the map again with a lap of yours |
| Added with no lap, and the laps are far slower than your own | The AI settled on a detour (see step 5). Add the map again with a lap of yours |
| Linux, with the system's own Python: `No module named 'tkinter'`, or the setup says `Panel NOT ready` | `sudo apt install python3-tk` |
| Linux, with the system's own Python: `The environment could not be made` | `sudo apt install python3-venv`, then `bash setup.sh` again |
| Linux, AMD card, but `Learner on the processor` | Check the groups (see "Linux"), log out and in, run `bash setup.sh` again |

## What is in this folder

| | |
|---|---|
| `AI Trainer.cmd`, `start.sh` | the AI Trainer window: the front door to everything below |
| `SETUP.cmd`, `CHECK_PC.cmd` | set this PC up; look at it again (the window does both) |
| `setup.sh`, `check_pc.sh`, `control_panel.sh`, `status.sh`, `stop.sh`, `panel_link.sh`, `update.sh` | the same start files for Linux |
| `FOREVER_CONTROL_PANEL.cmd` | the control panel |
| `FOREVER_STATUS.cmd`, `STOP_FOREVER.cmd` | a run's state, and a safe stop, without the panel |
| `PANEL_LINK.cmd` | links this PC to the website, to watch and control from a phone (optional) |
| `UPDATE.cmd`, `version.json` | fetches a newer version of the trainer (see "Updating"); which version this folder is |
| `.update\` | made by an update: the old code as a backup. Safe to delete once the new version works |
| `configs\` | the training recipes |
| `src\`, `tools\` | the trainer itself |
| `openplanet\` | two optional game plugins (see below) |
| `docs\` | the builder's own long notes on maps, training and results |
| `tracks\`, `runs\` | your maps' lines and your training runs; empty at first |
| `this-pc.json` | what the setup found on this PC |
| `.python\`, `.venv\` | made by the setup: the folder's own Python and the packages. Safe to delete; the setup makes them again |

### The optional game plugins

The `openplanet` folder holds two plugins for Openplanet, a plugin loader for the game made
by other people. **Training needs neither, and neither needs Openplanet.** Without them
everything else works: headless training, adding a map from its file (with or without a
lap), kill blocks edited in the panel, champion laps saved for TICK.

- `TMRLSpeedrunBridge` sends the game's data to the panel. It is needed to train a run
  that drives the live game (not headless), for the panel to follow the map the game is
  on, to record the lap for a new map while you drive it (no input file needed), and for
  *Play champion* to show a lap in the game.
- `TMRLKillBlocks` shows a map's kill blocks in the game and lets you move them there.
  The panel's *Kill blocks ...* window edits them without it.

**They need Club access.** Openplanet runs on every edition of the game, but on the Starter
and Standard editions it loads only plugins it has signed itself, and these are not signed.

**Installing them (Windows):**
1. Openplanet: in the AI Trainer window, the line *Openplanet is not installed* has a
   *Get Openplanet* link to its page (<https://openplanet.dev/download>). Its installer
   asks for the folder where `Trackmania.exe` is. Windows may warn that the installer is
   not signed (Openplanet's page says so too). Start the game once afterwards.
2. The plugins: the same line then says *Game plugins are not installed*; click **Install
   plugins**. It asks first, then copies the two folders into
   `%USERPROFILE%\OpenplanetNext\Plugins` and checks them. After an update of the trainer
   that brings newer plugins, the line says *out of date* and the button installs them again.
3. In the game press F3, choose *Openplanet > Signature Mode > Developer*, then load the
   plugins from the *Developer* menu (or restart the game).

Developer mode lets Openplanet run plugins that are not signed, and it also turns on
Openplanet's **School Mode**: no online play and no leaderboard times on most maps while it
is on. Switch back to *Regular* to play online. The trainer never downloads or installs
Openplanet itself; it is another author's program. On Linux, Openplanet runs inside the
game's Wine folder, and *Install plugins* copies the plugins there (see "Linux").
`docs\MAPS.md` says more.
