# What's new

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
