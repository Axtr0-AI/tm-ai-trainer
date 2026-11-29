"""Compare two saved drivers on the same starts: a sharper fair test (the hand-over's copy).

This is the code copy runs/dev-distill's ``tools/compare_drivers.py``, brought into the
download as its own module for ``tools/distill_driver.py`` (the IQN-to-QR-SAC hand-over),
which drives, plans and checks IQN drivers through it (``is_iqn``, ``plan_drivers``,
``build_driver``, ``road_view``, ...) and times its students with its ``main``. The
download's own ``tools/compare_drivers.py`` (used by the panel and the other tools) is a
different, shorter tool and is left as it is. Both race the same starts the same way
(``polish_driver.drive_lap``); this one also takes a run given as a folder path, checks an
IQN driver's inputs against its own league's record, and takes ``--a/b-iqn-settings``.

A league's own test gives each driver 16 starts. With laps that differ by about a tenth of
a second from one start to the next, that cannot tell drivers apart that are a few
hundredths apart. Here both drivers drive the same starts (100 by default, none of them
used by the league's own tests), and the result is judged start by start: on the same start
most of the luck is the same for both, so the differences are far steadier than the times.

A start is "wait N ticks before the first decision" (the league's start variants). The
drivers drive as in a test: mean steering and the most likely pedals, no randomness. Only
headless (tickgym) runs can be compared. Nothing is written into the run.

Times on those starts come out about 0.02 s faster than a lap from the standard start (the
wait is over-counted and a car that has waited gets away better; see ``polish_driver.py``).
That is the same for both drivers, so the difference between them stands. With ``--nudged``
the starts are real laps instead (driven from the first tick, with the steering of the
third to fifth decisions moved a little), and the times are real lap times.

usage:
  distill_compare.py --run 2-vacanza-1 --a <driver file> --b <driver file>
                     [--starts 100] [--first 16] [--workers 10] [--no-blocks] [--nudged]
                     [--a-iqn-settings <file>] [--b-iqn-settings <file>]

``--run`` is a league of this copy's ``runs/forever`` by name, or a path to a league folder
(of this or another code copy: its recipe and track are then read from this copy, which must
hold the same files).

A driver file is a league's ``league-best.pt`` or ``champion-actor.pt``, a car's
``trainer-state.pt``, or a shared learner's ``learner-state.pt``, of a QR-SAC league or of an
IQN one (algorithms/iqn.py; plain IQN or Rainbow with noisy nets). The two may be of
different kinds.

An IQN driver is recognised by its file's ``method = "iqn"`` mark (or, for a file without
it, by its network's layers) and rebuilt from its IQN settings: the ones its file carries,
else the league's ``iqn-settings.json`` next to the file, else ``--a-iqn-settings`` /
``--b-iqn-settings`` (a league's settings file or a TOML settings file). It drives by its
greedy action, ``IQNLearner.act(deterministic=True)``: fixed quantile fractions, the mean
weights of noisy layers, never a random action.

An IQN driver's inputs are checked before anything is driven. Its network's first layer
says how many it takes (one more: the mini-race clock, which the network adds itself), and
the run record next to its file (its own league) says from what recipe, map, reward line
and sight they were built. A driver trained without sight on a run with sight is given the
run's inputs without the sight's (they come last). Anything else that does not match is
refused with the reason: a driver is never fed inputs it was not trained on.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import multiprocessing
import statistics
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

# The league's tests use starts 0 to 15; comparisons begin after them.
FIRST_HELD_OUT_START = 16
RUN_FILE = "run.json"
# An IQN network's first layer. Its first input is the mini-race clock, which the network
# adds itself; the rest are the driver's observation.
IQN_FIRST_LAYER = "torso.0.weight"
IQN_LAYERS = (IQN_FIRST_LAYER, "quantile_embedding.0.weight")
# The IQN settings that change how a saved driver drives; the rest are for learning only.
DRIVING_SETTINGS = (
    "steering_levels", "both_pedals", "torso_sizes", "embedding_dim", "head_hidden",
    "dueling", "quantiles_act", "mini_race_steps", "noisy_nets",
)  # fmt: skip
# What the inputs a driver sees are built from, besides the recipe's [observation] section
# and the reward line: the decision rate and the limits its commands pass through (the
# previous commands are inputs), and how progress along the line is followed.
ACTION_FIELDS = (
    "frequency_hz", "steering_rate_limit_per_s", "pedal_rate_limit_per_s",
    "mutually_exclusive_pedals", "pedal_mode", "pedal_activation_threshold",
)  # fmt: skip
PROGRESS_SKIPPED = ("centerline_path", "expected_map_uid_fingerprint")  # compared apart


class DriverError(ValueError):
    """A driver this tool cannot race as asked; the message says why."""


# --------------------------------------------------------------------------------------
# Reading driver files
# --------------------------------------------------------------------------------------


def _driver_place(saved: Any) -> Mapping[str, Any] | None:
    """The part of a saved file that holds the driver's weights (``actor``) and the
    numbers recorded with them."""

    if isinstance(saved, Mapping):
        if isinstance(saved.get("actor"), Mapping):
            return saved
        learner = saved.get("learner")
        if isinstance(learner, Mapping) and isinstance(learner.get("actor"), Mapping):
            return learner
    return None


def actor_in(saved: Any, path: Path) -> dict[str, Any]:
    """The driver's weights in a file already read."""

    place = _driver_place(saved)
    if place is None:
        raise SystemExit(f"{path} holds no driver this tool knows how to read")
    return dict(place["actor"])


def actor_state(path: Path) -> dict[str, Any]:
    """The driver's weights from any of the files a league keeps."""

    from tmrl_speedrun.safe_load import load_state

    return actor_in(load_state(path), path)


def driver_settings(path: Path) -> Any:
    """The IQN settings an IQN driver's file carries; ``None`` for a QR-SAC driver."""

    from tmrl_speedrun.algorithms.iqn import settings_in
    from tmrl_speedrun.safe_load import load_state

    return settings_in(load_state(path))


def is_iqn(saved: Any) -> bool:
    """Whether a saved driver is an IQN one: the ``method = "iqn"`` mark the league writes
    (at the top, in ``learner`` or in ``full``), or, in a file without the mark, an IQN
    network's layers."""

    from tmrl_speedrun.algorithms.iqn import METHOD_IQN

    if not isinstance(saved, Mapping):
        return False
    for place in (saved, saved.get("learner"), saved.get("full")):
        if isinstance(place, Mapping) and place.get("method") == METHOD_IQN:
            return True
    place = _driver_place(saved)
    return place is not None and all(name in place["actor"] for name in IQN_LAYERS)


def driving_differences(first: Any, second: Any) -> list[str]:
    """The settings, of those that change how a driver drives, in which two differ."""

    return [name for name in DRIVING_SETTINGS if getattr(first, name) != getattr(second, name)]


def iqn_settings_for(label: str, path: Path, saved: Any, flag: str | None) -> tuple[Any, str]:
    """An IQN driver's settings and where they came from: its file, else the league's
    settings file next to it, else ``flag`` (the ``--a/b-iqn-settings`` file). A flag
    given when the file or folder holds settings must agree with them on how it drives."""

    from tmrl_speedrun.algorithms.iqn import (
        SETTINGS_FILE,
        IQNError,
        load_settings_file,
        settings_in,
    )

    option = f"--{label.lower()}-iqn-settings"
    flagged = None
    if flag is not None:
        try:
            flagged = load_settings_file(Path(flag))
        except IQNError as exc:
            raise DriverError(f"{option}: {exc}") from exc
    beside = path.parent / SETTINGS_FILE
    try:
        if (found := settings_in(saved)) is not None:
            chosen, source = found, "its file"
        elif beside.is_file():
            chosen, source = load_settings_file(beside), f"{SETTINGS_FILE} next to it"
        elif flagged is not None:
            return flagged, f"{option} {flag}"
        else:
            raise DriverError(
                f"driver {label} ({path}) is an IQN driver, but neither its file nor its "
                f"folder holds its IQN settings ({SETTINGS_FILE}); give them with {option} "
                "<the league's iqn-settings.json or a settings .toml>"
            )
    except IQNError as exc:
        raise DriverError(
            f"driver {label} ({path}): its IQN settings cannot be used: {exc}"
        ) from exc
    if flagged is not None and (differ := driving_differences(chosen, flagged)):
        raise DriverError(
            f"{option} disagrees with the IQN settings in {source} on {', '.join(differ)}; "
            f"driver {label} is driven with the settings it was saved with: leave {option} out"
        )
    return chosen, source


def iqn_inputs(label: str, path: Path, saved: Any) -> int:
    """How many inputs an IQN driver takes: its first layer's, less the mini-race clock.
    A number of inputs recorded with the weights must agree."""

    place = _driver_place(saved)
    if place is None:
        raise DriverError(f"{path} holds no driver this tool knows how to read")
    weight = place["actor"].get(IQN_FIRST_LAYER)
    shape = tuple(getattr(weight, "shape", ()))
    if len(shape) != 2 or shape[1] < 2:
        raise DriverError(
            f"driver {label} ({path}) is marked as an IQN driver, but its weights have no "
            f"IQN first layer ({IQN_FIRST_LAYER})"
        )
    inputs = int(shape[1]) - 1
    recorded = place.get("observation_dim")
    if isinstance(recorded, int) and not isinstance(recorded, bool) and recorded != inputs:
        raise DriverError(
            f"driver {label} ({path}): its file records {recorded} inputs but its network's "
            f"first layer takes {inputs} (and the clock): the file does not hang together"
        )
    return inputs


# --------------------------------------------------------------------------------------
# Driving an IQN driver
# --------------------------------------------------------------------------------------


class IQNDriver:
    """An IQN driver as a race drives it: its greedy action ``act(deterministic=True)``
    (fixed quantile fractions, noisy layers on their mean weights, no random action),
    given the first ``take`` of the run's ``seen`` inputs."""

    def __init__(self, learner: Any, *, take: int, seen: int) -> None:
        if not 0 < take <= seen or take != learner.observation_dim:
            raise DriverError(
                f"an IQN driver of {learner.observation_dim} inputs cannot take {take} of {seen}"
            )
        self.learner = learner
        self.take = take
        self.seen = seen

    def act(self, observation: Any) -> Any:
        from tmrl_speedrun.types import Action

        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (self.seen,):
            raise DriverError(
                f"the run gave {values.shape[-1] if values.ndim else 0} inputs; this IQN "
                f"driver was set up for {self.seen}"
            )
        command = self.learner.act(values[: self.take], deterministic=True)
        return Action(*(float(value) for value in command))


def iqn_driver(actor: Mapping[str, Any], settings: Any, *, take: int, seen: int) -> IQNDriver:
    """Rebuild an IQN driver from its weights and settings (on the processor)."""

    from tmrl_speedrun.algorithms.iqn import IQNLearner

    saved_noisy = any(str(key).endswith(".weight_mu") for key in actor)
    if saved_noisy != settings.noisy_nets:
        made, given = ("on", "off") if saved_noisy else ("off", "on")
        raise DriverError(
            f"its weights were made with noisy nets {made}, but its IQN settings have them "
            f"{given}: these settings are not its own"
        )
    learner = IQNLearner(take, settings, device="cpu")
    try:
        learner.actor.load_state_dict(dict(actor), strict=True)
    except RuntimeError as exc:
        raise DriverError(f"its weights do not fit its IQN settings: {exc}") from exc
    learner.actor.eval()
    return IQNDriver(learner, take=take, seen=seen)


# --------------------------------------------------------------------------------------
# What a driver's inputs are built from
# --------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RoadView:
    """What a driver's inputs are built from: a recipe (with its track's values), the
    reward line (its file's digest) and the sight."""

    config: Any
    line: str
    sight: str | None


def copy_root_of(folder: Path) -> Path:
    """The code copy a league folder belongs to (``<copy>/runs/forever/<league>``); this
    copy for a folder anywhere else."""

    folder = Path(folder).resolve()
    if folder.parent.name == "forever" and folder.parent.parent.name == "runs":
        return folder.parents[2]
    return PROJECT_ROOT


def _in_copy(root: Path, relative: str | Path) -> Path:
    """A file named relative to a code copy: that copy's if it has it, else this copy's."""

    path = Path(relative)
    if path.is_absolute():
        return path
    own = root / path
    return own if own.exists() else PROJECT_ROOT / path


def recipe_of(record: Mapping[str, Any]) -> Any:
    """The recipe a run record names (a league's first member's, as the league uses)."""

    config = record.get("config")
    members = (record.get("league") or {}).get("members") or []
    if members and isinstance(members[0], dict) and members[0].get("config"):
        config = members[0]["config"]
    return config


def road_view(config_name: str, track_id: str | None, sight: str | None, root: Path) -> RoadView:
    """The inputs' sources of a run made in code copy ``root``: its recipe and track as that
    copy has them (this copy's where it has none)."""

    from train_forever import load_run_config

    from tmrl_speedrun.tracks import read_track

    track = None
    if track_id is not None:
        tracks = root / "tracks"
        if not (tracks / track_id / "track.json").is_file():
            tracks = PROJECT_ROOT / "tracks"
        track = read_track(tracks, track_id)
    config = load_run_config(_in_copy(root, config_name), track)
    line = _in_copy(root, config.progress.centerline_path).read_bytes()
    return RoadView(config, hashlib.sha256(line).hexdigest(), sight)


def own_league_view(path: Path) -> tuple[RoadView | None, str]:
    """The road the driver in ``path`` was trained on, from the run record next to it (its
    league's or its car's), or ``None`` and why not."""

    record_file = path.parent / RUN_FILE
    if not record_file.is_file():
        return None, f"no {RUN_FILE} next to it"
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
        backend = record.get("backend")
        if not isinstance(backend, dict) or backend.get("kind") != "tickgym":
            return None, "its run record names no headless gym"
        config_name = recipe_of(record)
        if not isinstance(config_name, str):
            return None, "its run record names no recipe"
        sight = backend.get("sight")
        track = record.get("track")
        view = road_view(
            config_name,
            track if isinstance(track, str) else None,
            sight if isinstance(sight, str) else None,
            copy_root_of(path.parent),
        )
    except Exception as exc:  # any unreadable piece: the check falls back to the count
        return None, f"its run record could not be followed ({type(exc).__name__}: {exc})"
    return view, ""


def road_differences(theirs: RoadView, ours: RoadView) -> list[str]:
    """Where a driver's own road differs from the run's in what its inputs mean (the sight
    is compared apart)."""

    mine, run = theirs.config, ours.config
    if mine.progress.expected_map_uid_fingerprint != run.progress.expected_map_uid_fingerprint:
        return ["it was trained on another map"]
    found = []
    if theirs.line != ours.line:
        found.append("its reward line (the track's centerline) is another one")
    if mine.observation != run.observation:
        found.append("its recipe's [observation] settings differ")
    action = [
        name for name in ACTION_FIELDS if getattr(mine.action, name) != getattr(run.action, name)
    ]
    if action:
        found.append(f"its recipe's [action] {', '.join(action)} differ")
    progress = [
        item.name
        for item in dataclasses.fields(mine.progress)
        if item.name not in PROGRESS_SKIPPED
        and getattr(mine.progress, item.name) != getattr(run.progress, item.name)
    ]
    if progress:
        found.append(f"its recipe's [progress] {', '.join(progress)} differ")
    return found


_UNKNOWN = object()


def inputs_taken(
    label: str, inputs: int, whole: int, base: int, sight: str | None, own_sight: Any = _UNKNOWN
) -> int:
    """How many of the run's ``whole`` inputs (``base`` from the recipe, then the sight's)
    a driver of ``inputs`` takes: its first ones. ``own_sight`` is the sight of the
    driver's own league, where known."""

    run = f"the run gives {whole} ({base} from its recipe" + (
        f" and {whole - base} from its sight {sight})" if sight else ", no sight)"
    )
    if own_sight is not _UNKNOWN:
        if own_sight == sight:
            wanted = whole
        elif own_sight is None:
            wanted = base  # trained without sight: the run's inputs less the sight's
        else:
            raise DriverError(
                f"driver {label} was trained with sight {own_sight} and this run has "
                f"{sight or 'none'}: race it on a run with sight {own_sight}"
            )
        if inputs != wanted:
            raise DriverError(
                f"driver {label} takes {inputs} inputs, but its own league's recipe and sight "
                f"give {wanted}; {run}"
            )
        return wanted
    if inputs == whole:
        return whole
    if sight is not None and inputs == base:
        return base
    raise DriverError(f"driver {label} takes {inputs} inputs; {run}")


def describe_iqn(label: str, path: Path, settings: Any, source: str, take: int, whole: int) -> str:
    from tmrl_speedrun.algorithms.iqn import ActionSet

    actions = ActionSet(settings.steering_levels, settings.both_pedals)
    noisy = (
        "Rainbow noisy nets on, driven on their mean weights"
        if settings.noisy_nets
        else "no noisy nets"
    )
    seen = (
        "the run's whole observation"
        if take == whole
        else f"the run's first {take}, its {whole - take} sight inputs left out (it was "
        "trained without sight)"
    )
    return (
        f"  driver {label} ({path.name}) is an IQN driver, settings from {source}: "
        f"{actions.count} actions ({len(actions.steering)} steerings x "
        f"{len(actions.pedals)} pedal choices), {noisy}; {take} inputs, {seen}"
    )


def plan_drivers(
    paths: Mapping[str, Path],
    flags: Mapping[str, str | None],
    config_name: str,
    backend: Mapping[str, Any],
    track: str | None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """How each driver is to be built in the workers, checked here first, and what to say
    about the IQN ones. A QR-SAC driver is built as before, from the run's recipe."""

    from tmrl_speedrun.safe_load import load_state

    plans: dict[str, dict[str, Any]] = {}
    lines: list[str] = []
    run: tuple[RoadView, int, int] | None = None
    for name, path in paths.items():
        label = name.upper()
        try:
            saved = load_state(path)
        except Exception as exc:
            raise DriverError(f"cannot read driver {label} ({path}): {exc}") from exc
        if not is_iqn(saved):
            if flags.get(name):
                raise DriverError(
                    f"--{name}-iqn-settings is for an IQN driver; driver {label} ({path}) "
                    "is not one"
                )
            plans[name] = {"kind": "qrsac", "path": str(path)}
            continue
        if run is None:
            from tmrl_speedrun.shared_learner import observation_dim_for
            from tmrl_speedrun.sight import sight_dimension

            sight = backend.get("sight")
            view = road_view(
                config_name, track, sight if isinstance(sight, str) else None, PROJECT_ROOT
            )
            whole = observation_dim_for(view.config, view.sight)
            run = (view, whole, whole - sight_dimension(view.sight))
        view, whole, base = run
        settings, source = iqn_settings_for(label, path, saved, flags.get(name))
        inputs = iqn_inputs(label, path, saved)
        own, why_not = own_league_view(path)
        note = None
        if own is None:
            take = inputs_taken(label, inputs, whole, base, view.sight)
            note = (
                f"  driver {label}: its own league could not be checked ({why_not}); only its "
                "number of inputs was"
            )
        else:
            problems = road_differences(own, view)
            if problems:
                raise DriverError(
                    f"driver {label} ({path}) was trained on inputs this run cannot build: "
                    f"{'; '.join(problems)}. Race it on a run of its own map, recipe inputs and "
                    f"reward line (its own league, for example: --run {path.parent})"
                )
            take = inputs_taken(label, inputs, whole, base, view.sight, own.sight)
        try:
            iqn_driver(actor_in(saved, path), settings, take=take, seen=whole)
        except DriverError as exc:
            raise DriverError(f"driver {label} ({path}): {exc}") from exc
        plans[name] = {
            "kind": "iqn", "path": str(path), "settings": settings.to_json(), "take": take,
            "seen": whole,
        }  # fmt: skip
        lines.append(describe_iqn(label, path, settings, source, take, whole))
        if note is not None:
            lines.append(note)
    return plans, lines


def build_driver(plan: Mapping[str, Any], config: Any, backend: Any) -> Any:
    """One driver in a worker, as ``plan_drivers`` planned it."""

    path = Path(plan["path"])
    if plan["kind"] == "iqn":
        from tmrl_speedrun.algorithms.iqn import IQNSettings

        return iqn_driver(
            actor_state(path),
            IQNSettings.from_json(plan["settings"]),
            take=int(plan["take"]),
            seen=int(plan["seen"]),
        )
    from tmrl_speedrun.forever_training import _ActorDriver, _new_learner
    from tmrl_speedrun.shared_learner import observation_dim_for

    learner = _new_learner(config, observation_dim_for(config, backend.sight), backend.network)
    learner.actor.load_state_dict(actor_state(path))
    return _ActorDriver(learner.actor)


# --------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------


def run_folder(run_name: str) -> Path:
    """A league's folder: by name in this copy, or by path (one with a slash in it)."""

    if "/" in run_name or "\\" in run_name:
        return Path(run_name).expanduser().resolve()
    return PROJECT_ROOT / "runs" / "forever" / run_name


def run_setup(run_name: str) -> tuple[Path, str, dict[str, Any], str | None]:
    """The run's folder, its recipe, its gym record and its track."""

    root = run_folder(run_name)
    try:
        record = json.loads((root / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read run '{run_name}': {exc}") from exc
    backend = record.get("backend")
    if not isinstance(backend, dict) or backend.get("kind") != "tickgym":
        raise SystemExit(f"run '{run_name}' does not drive a headless gym")
    config = recipe_of(record)
    if not isinstance(config, str):
        raise SystemExit(f"run '{run_name}' names no recipe")
    return root, config, backend, record.get("track")


def same_files_here(root: Path, config: str, track: str | None) -> None:
    """A run of another code copy is driven with this copy's recipe and track: refused
    unless that copy's are the same files."""

    other = copy_root_of(root)
    if other.resolve() == PROJECT_ROOT.resolve():
        return
    names = [Path(config)]
    if track is not None:
        from tmrl_speedrun.tracks import read_track

        names.append(Path("tracks") / track / "track.json")
        names.append(Path(read_track(PROJECT_ROOT / "tracks", track).centerline))
    for name in names:
        ours, theirs = PROJECT_ROOT / name, other / name
        if not ours.is_file():
            raise SystemExit(f"this copy has no {name.as_posix()}, which run '{root}' uses")
        if theirs.is_file() and theirs.read_bytes() != ours.read_bytes():
            raise SystemExit(
                f"run '{root}' was made in {other}, whose {name.as_posix()} differs from this "
                "copy's: it would not be driven as it was trained"
            )


def same_map_track(own: str | None, other: str) -> str:
    """``other`` if it is a track of the map the run's own track is of; a driver is never
    timed on another map by a slip of the hand."""

    from tmrl_speedrun.tracks import read_track

    if own is None:
        raise SystemExit("the run has no track, so it cannot be timed on another one")
    first = read_track(PROJECT_ROOT / "tracks", own)
    second = read_track(PROJECT_ROOT / "tracks", other)
    if first.map_uid != second.map_uid:
        raise SystemExit(f"track '{other}' is of another map than the run's track '{own}'")
    return other


def race_starts(
    environment: Any, drivers: Mapping[str, Any], starts: list[int], *, nudged: bool
) -> list[tuple[int, str, int | None, str]]:
    """Every driver on each start, in turn, in one environment."""

    from polish_driver import NUDGED, drive_lap

    results: list[tuple[int, str, int | None, str]] = []
    for start in starts:
        for name, driver in drivers.items():
            code = start + NUDGED if nudged else start
            lap_ms, _progress, result = drive_lap(environment, driver, code)
            results.append((start, name, lap_ms, str(result.reason)))
    return results


def drive_starts(job: dict[str, Any]) -> list[tuple[int, str, int | None, str]]:
    """In one process: both drivers on each of this job's starts."""

    import torch

    torch.set_num_threads(1)
    from train_forever import load_run_config

    from tmrl_speedrun.tickgym_environment import TickGymEnvironment, TickGymSettings
    from tmrl_speedrun.tracks import read_track

    track = None if job["track"] is None else read_track(PROJECT_ROOT / "tracks", job["track"])
    config = load_run_config(PROJECT_ROOT / job["config"], track)
    backend = TickGymSettings.from_json(job["backend"])
    drivers = {name: build_driver(job["drivers"][name], config, backend) for name in ("a", "b")}
    blocks = () if track is None or job["no_blocks"] else track.kill_blocks
    with tempfile.TemporaryDirectory() as scratch:
        environment = TickGymEnvironment(
            config,
            backend,
            best_lap_dir=Path(scratch),
            fall_below_m=None if track is None else track.fall_below_m,
            kill_blocks=blocks,
            log=lambda _text: None,
        )
        try:
            environment.start()
            return race_starts(environment, drivers, job["starts"], nudged=bool(job.get("nudged")))
        finally:
            environment.close()


def describe(label: str, times: list[int], starts: int) -> str:
    if not times:
        return f"{label}: finished 0 of {starts} starts"
    ordered = sorted(times)
    return (
        f"{label}: finished {len(times)} of {starts}; mean {statistics.fmean(times) / 1000:.3f} s, "
        f"middle {statistics.median(times) / 1000:.3f} s, fastest {ordered[0] / 1000:.3f} s, "
        f"slowest {ordered[-1] / 1000:.3f} s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--run",
        required=True,
        help="the run whose map and recipe to drive: a league of this copy by name, or a path "
        "to a league folder",
    )
    parser.add_argument("--a", required=True, help="the first driver's file")
    parser.add_argument("--b", required=True, help="the second driver's file")
    parser.add_argument("--starts", type=int, default=100, help="how many starts (default 100)")
    parser.add_argument(
        "--first",
        type=int,
        default=FIRST_HELD_OUT_START,
        help="the first start's number (default 16: the league's tests use 0 to 15)",
    )
    parser.add_argument("--workers", type=int, default=10, help="simulators to run at once")
    parser.add_argument(
        "--no-blocks",
        action="store_true",
        help="ignore the map's kill blocks (to time a driver from before a block was placed)",
    )
    parser.add_argument(
        "--nudged",
        action="store_true",
        help="time real laps (steering nudged early on) instead of the league's delayed starts",
    )
    parser.add_argument(
        "--track",
        default=None,
        help="time on this track of the same map instead of the run's own (its kill blocks "
        "and fall rule): a driver trained on a copy of a track with one more kill block is "
        "timed on the track as it was",
    )
    for name in ("a", "b"):
        parser.add_argument(
            f"--{name}-iqn-settings",
            default=None,
            help=f"IQN settings for driver {name.upper()} when neither its file nor its folder "
            "holds them (a league's iqn-settings.json or a settings .toml)",
        )
    parser.add_argument("--json", default=None, help="also write every lap to this file")
    args = parser.parse_args(argv)
    if args.starts < 2 or args.first < 0 or args.workers < 1:
        raise SystemExit("--starts must be 2 or more; --first and --workers cannot be negative")
    for name in ("a", "b"):
        if not Path(getattr(args, name)).is_file():
            raise SystemExit(f"driver file not found: {getattr(args, name)}")

    root, config, backend, track = run_setup(args.run)
    same_files_here(root, config, track)
    if args.track:
        track = same_map_track(track, args.track)
    paths = {name: Path(getattr(args, name)).resolve() for name in ("a", "b")}
    try:
        plans, notes = plan_drivers(
            paths,
            {name: getattr(args, f"{name}_iqn_settings") for name in ("a", "b")},
            config,
            backend,
            track,
        )
    except DriverError as exc:
        raise SystemExit(str(exc)) from exc
    for line in notes:
        print(line, flush=True)
    starts = list(range(args.first, args.first + args.starts))
    workers = min(args.workers, len(starts))
    jobs = [
        {
            "config": config, "backend": backend, "track": track, "no_blocks": args.no_blocks,
            "nudged": args.nudged,
            "a": str(paths["a"]), "b": str(paths["b"]), "drivers": plans,
            "starts": starts[index::workers],
        }
        for index in range(workers)
    ]  # fmt: skip
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        laps = [lap for part in pool.map(drive_starts, jobs) for lap in part]

    times: dict[str, dict[int, int | None]] = {"a": {}, "b": {}}
    reasons: dict[str, dict[str, int]] = {"a": {}, "b": {}}
    for start, name, lap_ms, reason in laps:
        times[name][start] = lap_ms
        reasons[name][reason] = reasons[name].get(reason, 0) + 1
    kind = "nudged starts, real lap times" if args.nudged else "starts"
    print(f"{args.starts} {kind} ({args.first} to {starts[-1]}) on run '{args.run}'"
          + (f", timed on track '{track}'" if args.track else "")
          + (", kill blocks ignored" if args.no_blocks else ""))  # fmt: skip
    for name, path in (("a", args.a), ("b", args.b)):
        finished = [value for value in times[name].values() if value is not None]
        print(describe(f"  {name.upper()} ({Path(path).name})", finished, args.starts))
        unfinished = {key: value for key, value in reasons[name].items() if key != "finish"}
        if unfinished:
            print(f"      did not finish: {unfinished}")
    both = [s for s in starts if times["a"].get(s) is not None and times["b"].get(s) is not None]
    if len(both) >= 2:
        differences = [(times["b"][s] - times["a"][s]) / 1000 for s in both]  # type: ignore[operator]
        mean = statistics.fmean(differences)
        spread = statistics.stdev(differences)
        error = spread / math.sqrt(len(differences))
        faster = sum(1 for value in differences if value < 0)
        slower = sum(1 for value in differences if value > 0)
        a_times = [times["a"][s] / 1000 for s in both]  # type: ignore[operator]
        b_times = [times["b"][s] / 1000 for s in both]  # type: ignore[operator]
        try:
            together = statistics.correlation(a_times, b_times)
        except statistics.StatisticsError:
            together = float("nan")
        verdict = (
            "B is faster" if mean + 2 * error < 0
            else "A is faster" if mean - 2 * error > 0
            else "no difference this test can see"
        )  # fmt: skip
        print(
            f"  same-start difference (B minus A) over {len(both)} starts: {mean:+.3f} s, give or "
            f"take {2 * error:.3f} s; B faster on {faster}, slower on {slower}"
        )
        print(
            f"  one start's difference varies by {spread:.3f} s; the two drivers' times on the "
            f"same start go together by {together:.2f} (1 = fully)"
        )
        print(f"  verdict: {verdict}")
    else:
        print("  too few starts finished by both drivers to compare them start by start")
    if args.json:
        Path(args.json).write_text(json.dumps({"starts": starts, "times": times}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
