#!/usr/bin/env python3
"""The shared learner of a league: learns from every car's driving and gives them its driver.

Started by ``train_forever.py`` for a league created with ``--shared-learner``. On the GPU it
runs inside WSL, where the GPU build of PyTorch lives; the league's folder is the only thing
it shares with the cars (see ``src/tmrl_speedrun/shared_learner.py``).

It stops when ``learner-stop`` appears in the league's folder, or when the league's
controller stops touching its heartbeat file.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tmrl_speedrun.wsl_replay_cache import WSL_REPLAY_FOLDER, wsl_replay_name  # noqa: E402

# Without a heartbeat for this long the controller is gone, and so is the reason to learn.
HEARTBEAT_TIMEOUT_S = 90.0
HEARTBEAT_FILE = "heartbeat"


class Console:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, text: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')}  {text}"
        print(line, flush=True)
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass


class StopWatch:
    """Stop on the stop file, or once the controller's heartbeat stops changing.

    When the PC wakes from sleep, the heartbeat has not changed for as long as the sleep
    lasted until the controller's next pass touches it, and on Windows the clock this watch
    counts with keeps counting during sleep. A learner that looked first would take the
    controller for gone and end the whole league. So a look that comes longer than
    ``timeout_s`` after the one before (the clock jumped, or the learner was held up that
    long) judges the heartbeat from that moment on instead, as the cars do
    (``forever_league.ControllerWatch``). Once per wake: a new grace only once the heartbeat
    has changed since the last one began, so a controller that is really gone is still
    noticed ``timeout_s`` later, also by a learner that only ever looks rarely.
    """

    def __init__(
        self,
        root: Path,
        *,
        timeout_s: float = HEARTBEAT_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stop_file = root / "learner-stop"
        self.heartbeat = root / HEARTBEAT_FILE
        self.timeout_s = timeout_s
        self.clock = clock
        self.reason = ""
        self._seen: float | None = None
        self._changed = clock()
        self._next = 0.0
        self._last_look: float | None = None
        self._woke_at: float | None = None

    def __call__(self) -> bool:
        if self.reason:
            return True
        now = self.clock()
        if now < self._next:
            return False
        self._next = now + 1.0
        if self.stop_file.exists():
            self.reason = "stop requested"
            return True
        try:
            stamp = self.heartbeat.stat().st_mtime
        except OSError:
            stamp = None
        jumped = self._last_look is not None and now - self._last_look > self.timeout_s
        self._last_look = now
        # The two sides' clocks need not agree, so only a change of the stamp counts.
        if stamp != self._seen:
            self._seen, self._changed = stamp, now
            return False
        if jumped and (self._woke_at is None or self._changed > self._woke_at):
            self._woke_at = now
        since = self._changed if self._woke_at is None else max(self._changed, self._woke_at)
        if now - since > self.timeout_s:
            self.reason = "the league controller is gone"
            return True
        return False


def replay_cache_for(root: Path, requested: str | None) -> Path:
    """Where this league's replay is kept between sessions.

    From WSL the league's folder is reached through the slow shared-folder path, where
    writing gigabytes takes minutes; the home folder is on WSL's own disk. There it is named
    after the league's whole folder (``wsl_replay_cache.py``): every copy of the trainer
    keeps its leagues' replays in that one place, and two copies may each have a league of
    the same name. ``root`` is ``--run`` as given, which is ``train_forever.wsl_path`` of
    the league's folder: the Windows side names the same folder from that same text. A
    learner on native Linux, or on Windows, keeps it in the league's folder.
    """

    if requested:
        return Path(requested)
    if root.as_posix().startswith("/mnt/"):
        return Path.home() / WSL_REPLAY_FOLDER / wsl_replay_name(root.as_posix())
    return root / "learner-replay"


def replay_kept_by_name(root: Path, requested: str | None) -> Path | None:
    """Where a learner in WSL kept this league's replay before replays were named after the
    league's whole folder (up to version 0.5): under its name alone. ``None`` where that
    never applied."""

    if requested or not root.as_posix().startswith("/mnt/"):
        return None
    return Path.home() / WSL_REPLAY_FOLDER / root.name


def take_over_replay_kept_by_name(
    old: Path, cache: Path, state_id: str, log: Callable[[str], None]
) -> bool:
    """Move a replay kept under the league's name alone to the league's own folder name,
    once, if it is this league's: saved with the very state the learner is about to go on
    from (a state's id is new at every save, so another copy's league of the same name can
    never pass for this one). Anything else is left where it is. Returns whether it moved."""

    if cache.exists() or not old.is_dir():
        return False
    try:
        # The replay's meta file (shared_learner.REPLAY_CACHE_META), written with its state.
        meta = json.loads((old / "replay.json").read_text(encoding="utf-8"))
        saved = meta.get("state_id") if isinstance(meta, dict) else None
    except (OSError, ValueError):
        saved = None
    if not state_id or saved != state_id:
        log(
            f"A replay kept under this league's name alone ({old}) was not saved with this "
            "league's saved state, so it may belong to another copy's league of the same "
            "name: it is left where it is."
        )
        return False
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        old.rename(cache)  # the same disk: at once
    except OSError as exc:
        log(f"This league's replay could not be moved from {old} to {cache.name}: {exc}")
        return False
    log(f"This league's replay was moved from {old} to {cache.name} (named after its folder).")
    return True


def replay_capacity(
    args: argparse.Namespace,
    config: Any,
    root: Path,
    log: Callable[[str], None],
    *,
    total_bytes: int | None = None,
    card_free_bytes: float | None = None,
) -> int:
    """How many rows this session's replay holds: what fits the memory where the learner
    runs (``replay_budget.replay_rows_for``: in WSL, WSL's own; with the replay on the
    graphics card, its free memory too), at most 3,000,000, when the league records no size
    of its own. A size it records (set by the person) is kept unless this PC's memory could
    not hold it at all (``HARD_SHARE``): the system would end the learner as it filled, and
    again at every start while it read the replay back. Said in words when it is less than
    asked. IQN keeps the size in its settings, and PPO no replay."""

    from tmrl_speedrun.forever_league import read_league_spec
    from tmrl_speedrun.forever_training import RUN_FILE
    from tmrl_speedrun.replay_budget import (
        GB,
        HARD_SHARE,
        describe_rows,
        replay_row_bytes,
        replay_rows_for,
        running_in_wsl,
        total_memory_bytes,
    )
    from tmrl_speedrun.shared_learner import DEFAULT_CAPACITY, observation_dim_for

    asked = args.capacity
    if args.method in ("iqn", "ppo"):
        return DEFAULT_CAPACITY if asked is None else int(asked)
    total = total_memory_bytes() if total_bytes is None else total_bytes
    if total is None:
        return DEFAULT_CAPACITY if asked is None else int(asked)  # nothing to go by
    try:
        spec = read_league_spec(root / RUN_FILE)
    except Exception:  # an unreadable record: count the most cars a league has
        spec = None
    cars = 10 if spec is None else len(spec.members)
    if card_free_bytes is None and args.replay_on_card and args.device == "cuda":
        with contextlib.suppress(Exception):
            import torch

            card_free_bytes = float(torch.cuda.mem_get_info()[0])
    row = replay_row_bytes(observation_dim_for(config, args.sight), config.replay.storage_dtype)
    wsl = running_in_wsl()
    where = (
        f"{total / GB:.0f} GB in WSL"
        if wsl
        else f"{total / GB:.0f} GB, with {cars} car{'s' if cars != 1 else ''} beside the learner"
    ) + (", and the replay on the graphics card" if card_free_bytes is not None else "")
    if asked is None:
        rows = replay_rows_for(total, row, cars=cars, in_wsl=wsl, card_free_bytes=card_free_bytes)
        if rows < DEFAULT_CAPACITY:
            log(
                f"This PC's memory ({where}) holds a replay of {describe_rows(rows, row)}, "
                f"rows of {row:,} bytes: the league's replay is that size, not "
                f"{DEFAULT_CAPACITY:,} rows, so that the system does not end the learner "
                "(exit code -9) as it fills."
            )
        return rows
    most = replay_rows_for(
        total, row, cars=cars, in_wsl=wsl, card_free_bytes=card_free_bytes,
        share=HARD_SHARE, most=None,
    )  # fmt: skip
    if int(asked) > most:
        log(
            f"The league's replay is set to {int(asked):,} rows, but this PC's memory ({where}) "
            f"holds about {most:,}: it holds {describe_rows(most, row)} this session, so "
            "that the system does not end the learner (exit code -9) as it fills."
        )
        return most
    return int(asked)


def run_ppo_learner(args: argparse.Namespace, config: Any, root: Path, log: Console) -> int:
    """The learner of a PPO league (algorithms/ppo.py, experimental). It keeps no replay, so
    there is none to bring back or wait for: it goes on from its own saved state (driver,
    value network, optimiser, driver version), or starts from an untrained driver."""

    import torch

    from tmrl_speedrun.algorithms.ppo import load_settings_file
    from tmrl_speedrun.shared_learner import (
        LEARNER_STOP_FILE,
        SharedLearner,
        observation_dim_for,
        read_learner_state,
    )

    if not args.method_settings:
        log("A PPO learner needs --method-settings (the league's ppo-settings.json).")
        return 2
    if args.source:
        log(
            "A PPO learner starts from an untrained driver or from a PPO learner's own saved "
            "state, not from a packaged champion (it would have no value network)."
        )
        return 2
    settings = load_settings_file(Path(args.method_settings))
    # The QR-SAC options are passed on so that the learner refuses them in words.
    learner = SharedLearner(
        config,
        observation_dim_for(config, args.sight),
        root,
        device=args.device,
        batch_size=args.batch,
        average_decay=args.average,
        explore_until_champion=args.explore,
        lean_update=args.lean_update,
        fast_update=args.fast_update,
        graph_update=args.graph_update,
        network=args.network,
        replay_on_card=args.replay_on_card,
        critic_warmup_updates=args.critic_warmup,
        method="ppo",
        log=log,
        ppo_settings=settings,
    )
    where = torch.cuda.get_device_name(0) if args.device == "cuda" else "the CPU"
    # The newest save, or the one before it when the newest will not load.
    state = read_learner_state(root, log)
    if state is not None:
        exact, _rows = learner.restore(state)
        start = (
            "continuing from its saved state"
            + (
                ""
                if exact
                else " (other PPO settings or device: driver and value network kept"
                + (", optimizer too)" if learner.optimizers_carried else ")")
            )
            + f" at driver version {learner.version}"
        )
    else:
        start = "starting from an untrained driver"
    log(
        f"Shared learner on {where}: PPO (experimental, algorithms/ppo.py), {start}. Batches "
        f"of {settings.rollout_rows:,} fresh rows, {settings.epochs} passes each in steps of "
        f"{settings.minibatch_rows} rows, clip {settings.clip:g}, gamma {settings.gamma:g}, "
        f"GAE lambda {settings.gae_lambda:g}; rows from a driver more than "
        f"{settings.max_version_lag} version(s) older than the newest are dropped."
    )
    (root / LEARNER_STOP_FILE).unlink(missing_ok=True)
    stop = StopWatch(root)
    learner.run(stop)  # no replay cache: a PPO learner keeps none
    log(f"Shared learner stopped ({stop.reason}); {learner.describe()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="the league's folder")
    parser.add_argument("--config", required=True, help="the cars' config, relative to the project")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument(
        "--capacity",
        type=int,
        default=None,
        help=(
            "the replay's rows, as the league records them (default: what fits this PC's "
            "memory, at most 3,000,000; replay_budget.py)"
        ),
    )
    parser.add_argument("--track", default=None, help="the league's track, if it has one")
    parser.add_argument(
        "--sight", default=None, help="the sight the league's cars have, if any (sight.py)"
    )
    parser.add_argument(
        "--network",
        default=None,
        help="the network the league's drivers and critics are built as, if not plain layers "
        "(networks.py)",
    )
    parser.add_argument("--source", default=None, help="a packaged champion to start from")
    parser.add_argument(
        "--average",
        type=float,
        default=None,
        help="also keep a running average of the driver with this decay, for the testing cars",
    )
    parser.add_argument(
        "--explore",
        action="store_true",
        help=(
            "keep the driver more random until the league has a champion (a driver that "
            "finishes every lap of a test), then use the recipe's own target"
        ),
    )
    parser.add_argument(
        "--fast-update",
        action="store_true",
        help=(
            "also group the guard on the driver's step and the metrics, and judge only the "
            "drawn pedal choice in the targets: the same learning, with still more updates "
            "a second"
        ),
    )
    parser.add_argument(
        "--graph-update",
        action="store_true",
        help=(
            "record the fast update on the graphics card once and replay it (CUDA/HIP "
            "graphs): the processor stops waiting for the card each update; the same "
            "learning to rounding (tools/check_graph_learner.py)"
        ),
    )
    parser.add_argument(
        "--lean-update",
        action="store_true",
        help=(
            "read the update's safety checks back from the graphics card in groups: the "
            "same learning, with more updates a second"
        ),
    )
    parser.add_argument(
        "--replay-on-card",
        action="store_true",
        help=(
            "keep the replay on the learner's device instead of in RAM: the same rows and "
            "batches (card_replay.py); without room there it stays in RAM"
        ),
    )
    parser.add_argument(
        "--critic-warmup",
        type=int,
        default=0,
        help=(
            "after a change of reward or discount: this many first updates teach only the "
            "critics, with the driver held as it is"
        ),
    )
    parser.add_argument(
        "--method",
        choices=("qrsac", "iqn", "crossq", "redq", "ppo"),
        default="qrsac",
        help=(
            "how the league's driver learns: QR-SAC (the default), or IQN set up the way "
            "Linesight uses it (algorithms/iqn.py; needs --iqn-settings), or, experimental, "
            "CrossQ or REDQ with QR-SAC's driver (algorithms/league_methods.py; needs "
            "--method-settings), or PPO with QR-SAC's driver network (algorithms/ppo.py; "
            "needs --method-settings)"
        ),
    )
    parser.add_argument(
        "--iqn-settings",
        default=None,
        help="with --method iqn: the league's IQN settings file (iqn-settings.json)",
    )
    parser.add_argument(
        "--method-settings",
        default=None,
        help=(
            "with --method crossq, redq or ppo: the league's settings file "
            "(crossq-settings.json, redq-settings.json or ppo-settings.json)"
        ),
    )
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: PyTorch's choice)")
    parser.add_argument(
        "--replay-cache",
        default=None,
        help=(
            "where the replay is kept between sessions (default: a folder on this side's own "
            "disk, since it is gigabytes and the shared folder is slow from WSL)"
        ),
    )
    args = parser.parse_args(argv)

    os.chdir(PROJECT_ROOT)
    if args.device == "cuda":
        from tmrl_speedrun.this_pc import ThisPC

        # The card this PC's setup chose and tested, when it has more than one (a learner
        # started by train_forever has it from there already).
        ThisPC.load(PROJECT_ROOT).use_card()
    import torch

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    # The driver's Normal distributions check their arguments when made (scale > 0, ...),
    # and on the graphics card each check waits for the card: several waits an update
    # (review of 2026-12-04, item 13). The arguments come from the networks, never from
    # outside, and the checks only ever raise: without them the update is the same.
    torch.distributions.Distribution.set_default_validate_args(False)
    from tmrl_speedrun.config import load_config
    from tmrl_speedrun.safe_load import load_state
    from tmrl_speedrun.shared_learner import (
        LEARNER_LOG_FILE,
        LEARNER_STOP_FILE,
        SOURCE_CRITIC_WARMUP_UPDATES,
        WARM_START_ROWS,
        SharedLearner,
        critics_trained_by,
        observation_dim_for,
        read_learner_state,
        warm_start_rows,
    )
    from tmrl_speedrun.tracks import TRACK_FILE, apply_track, read_track

    # As given, never resolved: the Windows side names the replay's folder from this text.
    root = Path(args.run)
    root.mkdir(parents=True, exist_ok=True)
    log = Console(root / LEARNER_LOG_FILE)
    try:
        config = load_config(PROJECT_ROOT / args.config)
        # The map's kill blocks go with the finished laps the learner keeps and with its saved
        # replay, so that neither is taken back after a block changed (a league without a
        # track has none). Read from the track's record, which the league's main process
        # has just brought up to date with the game, the same way in WSL as on Windows. The
        # record's own file goes with them: a save from before blocks were kept with it is
        # judged by whether it is newer than the record (``SharedLearner.track_record``).
        kill_blocks: tuple[Any, ...] = ()
        track_record: Path | None = None
        if args.track:
            track = read_track(PROJECT_ROOT / "tracks", args.track)
            config = apply_track(config, track)
            kill_blocks = tuple(track.kill_blocks)
            track_record = PROJECT_ROOT / "tracks" / args.track / TRACK_FILE
        if args.device == "cuda" and not torch.cuda.is_available():
            log(
                "The graphics card is not available to PyTorch here. On Windows that needs an "
                "NVIDIA card and PyTorch's CUDA build (SETUP.cmd installs it); in WSL the "
                "learner must be started through tools/wsl_rocm721_exec.sh."
            )
            return 2
        iqn_settings = None
        if args.method == "iqn":
            from tmrl_speedrun.algorithms.iqn import load_settings_file

            if not args.iqn_settings:
                log("An IQN learner needs --iqn-settings (the league's iqn-settings.json).")
                return 2
            iqn_settings = load_settings_file(Path(args.iqn_settings))
        elif args.iqn_settings:
            log("--iqn-settings is for --method iqn.")
            return 2
        if args.method == "ppo":
            return run_ppo_learner(args, config, root, log)
        method_settings = None
        if args.method in ("crossq", "redq"):
            from tmrl_speedrun.algorithms.league_methods import TITLES
            from tmrl_speedrun.algorithms.league_methods import (
                load_settings_file as load_method_settings,
            )

            title = TITLES[args.method]
            if not args.method_settings:
                log(f"A {title} learner needs --method-settings (the league's settings file).")
                return 2
            method_settings = load_method_settings(args.method, Path(args.method_settings))
        elif args.method_settings:
            log("--method-settings is for --method crossq, redq or ppo.")
            return 2
        learner = SharedLearner(
            config,
            observation_dim_for(config, args.sight),
            root,
            device=args.device,
            batch_size=args.batch,
            capacity=replay_capacity(args, config, root, log),
            average_decay=args.average,
            explore_until_champion=args.explore,
            lean_update=args.lean_update,
            fast_update=args.fast_update,
            graph_update=args.graph_update,
            network=args.network,
            replay_on_card=args.replay_on_card,
            critic_warmup_updates=args.critic_warmup,
            method=args.method,
            iqn_settings=iqn_settings,
            method_settings=method_settings,
            log=log,
            kill_blocks=kill_blocks,
            track_record=track_record,
        )
        where = torch.cuda.get_device_name(0) if args.device == "cuda" else "the CPU"
        replay_cache = replay_cache_for(root, args.replay_cache)
        capacity = learner.replay.capacity

        def warm_start(rows: int) -> int:
            """Rows to hold before learning again: these and WARM_START_ROWS more (or the
            recipe's own warm-up, if larger), but for every method never more than the ring
            holds (more could never come, and the learner would wait for ever while the cars
            drove on)."""

            return min(max(learner.warmup_rows, warm_start_rows(rows, capacity)), capacity)

        # The newest save, or the one before it when the newest will not load.
        state = read_learner_state(root, log)
        if state is not None:
            old = replay_kept_by_name(root, args.replay_cache)
            if old is not None:
                take_over_replay_kept_by_name(
                    old, replay_cache, str(state.get("state_id", "")), log
                )
            exact, kept = learner.restore(state, replay_cache)
            if kept < min(WARM_START_ROWS, capacity):
                # Too little to learn from safely yet: wait for the cars to add to it.
                learner.warmup_rows = warm_start(kept)
            start = (
                "continuing from its saved state"
                + (
                    ""
                    if exact
                    else " (recipe changed: weights and optimizer state kept, learning rates "
                    "from the new recipe)"
                    if learner.optimizers_carried
                    else " (driver and critics only)"
                )
                + f" with {kept:,} replay rows kept"
                + (
                    ""
                    if kept >= min(WARM_START_ROWS, capacity)
                    else f"; learning resumes at {learner.warmup_rows:,} rows"
                )
            )
        elif args.source:
            payload = load_state(Path(args.source))
            learner.load_weights(payload["learner"])
            seeded = 0
            if isinstance(payload.get("replay"), dict):
                seeded = learner.seed_replay(payload["replay"])
            # On top of the champion's own rows: its driving as these cars see it now.
            learner.warmup_rows = warm_start(seeded)
            critics_from = critics_trained_by(payload)
            if critics_from is not None and seeded == 0:
                # Packaged with a league learner's trained critics on purpose
                # (train_forever.package_with_learner_critics): no rows, nothing to fit.
                log(
                    f"{Path(args.source).name} has no replay rows, but its critics were "
                    f"trained by a league's learner ({critics_from}), so they are used as "
                    "they are."
                )
            elif seeded == 0 and args.method == "qrsac" and not learner.critic_warmup_left:
                # A champion packaged with no rows comes from a run that kept none of its
                # own driving: most likely a car of a league with a shared learner, whose
                # critics never learned. Updating its good driver against them would
                # unlearn its driving, so the critics are fitted to it first.
                learner.critic_warmup_left = SOURCE_CRITIC_WARMUP_UPDATES
                log(
                    f"{Path(args.source).name} has no replay rows and nothing says its critics "
                    "were trained, so they may never have learned (a car of a league with a "
                    "shared learner keeps none): a "
                    "critic warm-up of "
                    f"{SOURCE_CRITIC_WARMUP_UPDATES:,} updates is added. To carry on a GPU "
                    "league's trained critics instead, start from that league's name rather "
                    "than one of its cars."
                )
            start = (
                f"starting from {Path(args.source).name} with {seeded:,} of its rows "
                f"(learning starts at {learner.warmup_rows:,} rows)"
            )
        else:
            start = "starting from an untrained driver"
        log(
            f"Shared learner on {where}: batch {learner.batch_size}, replay up to "
            f"{learner.replay.capacity:,} rows"
            + (" (kept on the graphics card)" if learner.replay_on_card else "")
            + f", {start}."
        )
        if iqn_settings is not None:
            memory, first = iqn_settings.memory_at(learner.learner.frames)
            log(
                "Method: IQN set up the way Linesight uses it (algorithms/iqn.py): "
                f"{learner.learner.actions.count} actions, batches from the newest {memory:,} "
                f"rows (learning from {first:,}), each row learned from about "
                f"{iqn_settings.samples_per_row:g} times, epsilon now "
                f"{learner.learner.epsilon:.3g}."
                + (
                    " The lean and fast update options are QR-SAC's and do nothing here."
                    if args.lean_update or args.fast_update or args.graph_update
                    else ""
                )
                + (
                    " Rainbow's prioritized replay is on (experimental): rows of that window "
                    f"are drawn by priority (alpha {iqn_settings.per_alpha:g}), priorities kept "
                    + ("on the graphics card." if learner.replay_on_card else "in RAM.")
                    if iqn_settings.prioritized_replay
                    else ""
                )
                + (
                    " Rainbow's noisy nets are on (experimental, sigma0 "
                    f"{iqn_settings.noisy_sigma0:g}): the cars explore by the head's noise."
                    if iqn_settings.noisy_nets
                    else ""
                )
            )
        if method_settings is not None:
            critics = " x ".join(str(width) for width in method_settings.critic_hidden)
            log(
                f"Method: {method_settings.title}, experimental (one 15-minute trial so far) "
                f"(algorithms/league_methods.py): {method_settings.critic_count} critics of "
                f"{critics}, the driver learning on every {method_settings.actor_every} "
                f"update(s), at most {method_settings.updates_per_row:g} critic updates per row "
                f"(learning from {method_settings.learning_starts:,} rows), learning rates "
                f"{method_settings.actor_lr:g} (driver) and {method_settings.critic_lr:g} "
                "(critics). The driver is QR-SAC's, so the cars drive it as they always do."
                + (
                    " The lean and fast update options are QR-SAC's and do nothing here."
                    if args.lean_update or args.fast_update or args.graph_update
                    else ""
                )
            )
        if learner.critic_warmup_left:
            log(
                f"Critic warm-up: the first {learner.critic_warmup_left:,} updates teach only "
                "the critics; the driver stays as it is until they are done."
            )
        (root / LEARNER_STOP_FILE).unlink(missing_ok=True)
        stop = StopWatch(root)
        learner.run(stop, replay_cache=replay_cache)
        log(f"Shared learner stopped ({stop.reason}); {learner.describe()}")
        return 0
    except BaseException as exc:
        log(f"The shared learner ended with an error: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    sys.exit(main())
