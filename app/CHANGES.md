# What's new

## 0.6.3 (2026-12-13)
- New "Brute force" button (top right, only while nothing trains): it searches the inputs of the map's fastest AI lap for a faster lap and keeps it as the map's own TAS time (Maps page). Never used for training. With tickgym 1.2 and TICK 3.5 it uses TICK's own brute force.
- New "Auto TAS" button: every TAS step in turn from the AI's fastest lap (TICK's brute force, input searches, the AI's own driver trying changes, following the AI's path, a last brute force), up to 5 hours, each step ending sooner when it finds nothing more. Needs tickgym 1.2 and TICK 3.5.
- "Send to TICK" on the Maps page puts a lap into the input collection open in TICK (needs tickgym 1.2 and TICK 3.5, and that map's inputs open in TICK).
- To get tickgym 1.2 in a trainer set up before: close the panel, then in the trainer's folder run: .venv\Scripts\python.exe -m pip install -U tickgym (on Linux: .venv/bin/python -m pip install -U tickgym), and update TICK to 3.5.
- Maps of several laps can be added from one driven lap: the line is repeated for every lap, and training races are the whole race. A fresh league on such a map gets lap-relative inputs (where the car is in its lap).
- If TICK stops answering in the middle of training, the cars wait for it and carry on instead of the league ending. The panel shows whether TICK answers, can start it, and starts no headless run while it is off.
- The champion is now timed on fresh starts, so the shown time is what it really drives (it may read a little slower than before). Long races (over 60 s) are not fine-tuned and training goes on, and the panel says so.
- Lap times are written as Trackmania does (0:15.655), times over two minutes are counted right on the Maps page, and the panel no longer freezes when a long map gets a new fastest lap.
- The Dashboard's "Fastest lap" counts every lap from the standard start (champion tests, the champion's own lap, the fine-tuned driver's lap), and Play champion drives the fine-tuned driver when it was timed faster.
- The "Fastest lap from above" picture dashes the stretches where the lap leaves the map's line, and says when a kill block there may help.
- Lines made from your lap mark every checkpoint, so the AI is no longer paid for going round one it skipped.
- New runs can steer at full lock (before, the very last steering step was never used).
- Practice from saved moments aims at the places where most time is lost, and a car that gets stuck practises from just before that spot.
- The control panel has a "Turn on website link" button in its footer. While IQN + SAC runs its first steps, the website shows the step that is running, and the panel follows the steps of a run started outside it too.
- The lap's speed chart no longer dips at the finish.

## 0.6.2 (2026-11-29)
- The Maps page shows your real PB on each map, read from the game's PB replays (a map with none shows the time of the lap its reward line was made from, and says so), and it no longer flashes: it redraws only when something changed.
- The Maps page also finds the AI's fastest laps from lap searches and from fine-tunes of test copies, and the fastest single lap counts a fine-tuned driver's lap.
- While IQN + SAC runs its first steps, the dashboard shows the league of the step that is running, and Stop stops the whole run; its progress lines are no longer shown as errors.
- IQN + SAC's copy step can learn the IQN driver's pedal choice as shares instead of one choice (experimental, distill_driver.py --soft-pedals).

## 0.6.1 (2026-11-29)
- IQN + SAC reaches its last step about 1.5 hours sooner: its first QR-SAC league now learns for 10 minutes instead of 105 (it only trains the critics the last step starts from, and in a test on Vacanza critics from 8 minutes did as well as those from 105).
- If neither the QR-SAC nor the IQN step finds a lap, IQN + SAC now starts a plain QR-SAC league from scratch instead of failing.

## 0.6 (2026-11-29)
- New learning method, IQN + SAC (experimental, Advanced tab, GPU league from scratch): one Start runs a QR-SAC league, then an IQN league, then copies IQN's driving into QR-SAC, and the league trains on from that copy. Stop and Start carry on with the step that was running.
- A PC that sleeps in the middle of training no longer gets its learner stopped as "frozen", and champion numbers keep counting after a kill-block change (the fine-tuner files its work by them).
- The control panel keeps refreshing after an unexpected error (it is written to runs/forever/control-panel-errors.log), "Reset to defaults" keeps your map, run, PB and new-run choices, and the panel and PANEL_LINK never overwrite each other's half-saved settings.
- The website helper ignores one odd message from the site instead of dropping the connection.

## 0.5.4 (2026-11-28)
- Before any car finishes a lap, the trainer keeps the furthest run with its inputs: the Training page and the website show how far it got (share of the lap and checkpoint), and the Maps page lets you copy it into TICK to watch where it gets stuck.
- Kill blocks can be added without the game: in the Kill blocks window, press "Add on the map" and click a spot on the map picture. The block sits on the road there and lies along it. "Move on the map" moves the chosen block the same way.

## 0.5.3 (2026-11-28)
- Training no longer runs out of memory on PCs with less RAM: the learner's replay is sized to fit the PC, and a saved replay that is too big is read back in parts (only the newest that fit). If the system ever ends the learner for lack of memory, the panel says so.
- A map you added already can get a reward line from your PB: Settings, Map and run, "Line from my PB ..." (or from another lap of yours). The map's old line stays for its runs; a new version of the map is added with the new line, ready for a new run.
- A champion's own lap from the real start is now kept beside it, with its exact inputs. The Maps page shows and copies whichever is fastest of the training lap, the champion's lap and the fine-tuned laps, and says which kind it is. The website shows the same fastest lap.
- If adding a map from a lap fails while training is running, the panel now says why: stop training first (the lap is replayed in TICK, which training is using).

## 0.5.2 (2026-11-28)
- Long maps: a test lap that does not finish now scores the run's own race limit (at least 2 minutes), so a car that crashes no longer ranks ahead of one that finishes. The panel, the Maps page and the website show times over two minutes.
- Long maps added with no lap: races grow longer as the trail grows, up to 10 minutes, so the AI can reach the finish on its own (short maps still end races at 2 minutes). A finished lap of any length goes to the learner whole.
- A league whose learner stops by itself now says it ended with an error, instead of looking like it finished. One stopped to save disk space or to end a frozen learner says it can be carried on.
- Kill blocks: the automatic block step hands over exactly the driver it timed, removes only the trial runs it made itself, and always ends when you stop it.
- After a map's kill blocks change, old records are put aside in a safe order, and a car that learns by itself leaves out a replay driven under other blocks.
- Champions and records: a damaged newest champion file no longer leaves the board stuck, the record board has its own test protocol, and a test lap from a delayed start is no longer saved as the fastest training lap.
- The Maps page matches each run to its map by the map's id, so two maps whose files have the same name no longer share times, laps or copied inputs.
- Fine-tuning no longer crashes when only the driver itself finishes from the standard start, and a stop or power cut while it saves can no longer break its resume file.
- Updates hold their lock from before the download until they have cleaned up, install exactly the file whose signature they checked, and refuse to run if your tracks folder is a link to somewhere else.
- On a PC with more than one NVIDIA card, setup picks, tests and records one card (the one with the most memory), and training uses that same card.
- Learning methods: an IQN or Rainbow league can only carry on another whose network fits it, large IQN batches move the target network as often as asked, and a CrossQ or REDQ league that could never start learning is refused with an explanation.
- Unlinking this PC with PANEL_LINK --unlink now also stops a helper that is still running, within about a minute.
- The older live-game trainer refuses a resume checkpoint that is anything but plain saved data, before opening it.

## 0.5.1 (2026-11-28)
- Training learns only from laps the AI drove from the real start. Test laps that wait a few ticks before driving are only timed: they no longer go to the learner, and on maps added with no lap they no longer move the trail or the routes the cars follow.
- After a kill block is added, moved or taken away, the learner leaves out its old saved replay instead of learning from races that ended under the old blocks. The driver and its critics are kept.
- Two copies of the trainer with a league of the same name no longer share, overwrite or delete each other's saved replay in WSL. Replays saved before are moved over by themselves.
- Ending a frozen kill-block trial now really ends its learner.

## 0.5 (2026-11-27)
- The Maps page shows the fastest lap the AI drove on each map, with buttons to copy its inputs into TICK or open the file.
- Five more learning methods to try on the Advanced tab, all experimental: IQN (Linesight's), Rainbow (IQN with prioritized replay, noisy nets and double DQN), CrossQ, REDQ and PPO. QR-SAC stays the tested one until longer runs are in.
- Each new method is labelled with how it did in trials on Vacanza. In 15 minutes PPO found the finish soonest and IQN came second, REDQ was behind QR-SAC and CrossQ finished no lap; in 105-minute runs PPO was not faster than QR-SAC.
- New Advanced options, off unless you turn them on: noise scout cars, kill blocks tried when training stalls, and a record board that keeps the fastest driver from the real start.
- Linux: the trainer finds the game's folders inside Proton, Lutris or Bottles, so your PBs, map files and the plugin install work there too.
- Training keeps the PC from going to sleep (the screen may still turn off), does not count time the PC slept, watches free disk space, and stops by itself with a clear message if the learner freezes. The learner's saves now keep a backup.
- More maps train well: tracks made from a lap end a race 25 to 30 m under the line instead of 6 m, laps from a PB replay get the finish fix, and maps added with no lap get 120 s races instead of 60 s.
- Setup tries a small calculation on the graphics card before trusting it, picks the PyTorch build that suits the card, finds a Documents folder kept in OneDrive, and remakes a broken Python environment by itself.
- New leagues test a new champion over 8 laps a side and need it to win by 10 ms (3 laps and 100 ms before), which keeps faster champions. Runs made before keep their own rule.
- Continuing from another run is safer: a lidar or network mismatch is refused before anything is made, and the panel no longer takes training started from another copy of the trainer for its own.

## 0.4 (2026-11-27)
- Easier settings: both settings tabs fold into sections with one plain sentence per setting, and changes not yet saved show in blue.
- A new Advanced tab: lidar, the network, the learning method (QR-SAC or TQC), learner and scout options, and recipes of your own.
- Maps added with no lap get a recipe that found the finish on the two hardest test maps in 5 to 6 minutes, where the old one found none in 30.
- A map can be added from your PB: the game saves a replay of every PB, and the panel offers it as the lap that shows the AI the way round. Any replay of a lap works too, so your own line needs no plugin.
- Drive a new map to the finish once, then press Add a map: the panel offers that map with your lap, with no plugin and no files to pick.
- The AI Trainer window installs the optional game plugins at a click and opens Openplanet's page when it is missing. Without Openplanet everything else works, and Play champion no longer waits for a game plugin that is not there.

## 0.3 (2026-11-26)
- The AI Trainer window now lists what each version brought: click "What's new" beside the version.
- An update on offer shows what it holds before you take it.
- After an update the window says once which version it is on.

## 0.2 (2026-11-26)
- A starter window, AI Trainer: one double-click sets the PC up, starts TICK and opens the control panel.
- Updates at a click, from this version on. Your runs, maps and settings are kept.
- A new logo.
- Python no longer has to be installed: the folder brings its own.
- A map can be added with no lap of your own. The AI then gets lidar and is told the order of the checkpoints.

## 0.1 (2026-11-25)
- The first version for other people's PCs.
