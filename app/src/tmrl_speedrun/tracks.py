"""Tracks: one folder per map, so runs on different maps never mix.

A track is ``tracks/<id>/track.json`` plus the reward line it names. A run records the track
it was created for (``run.json``: ``"track"``), and its config is the recipe's config with
the track's map-specific values put in: the reward line, the map's identity and, when the
track sets them, the episode time limit, reward values and the progress search's checkpoint
tolerance. Recipes therefore stay free of any map.

A run without a record predates tracks and belongs to TMRL-TRAIN, whose values the recipe
configs still carry, so such a run loads exactly as before.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tmrl_speedrun.config import ProjectConfig, RewardConfig
from tmrl_speedrun.forever_files import atomic_json
from tmrl_speedrun.kill_blocks import KillBlock, KillBlockError, kill_blocks_from_json
from tmrl_speedrun.protocol import map_uid_fingerprint

TRACK_FILE = "track.json"
CENTERLINE_FILE = "centerline.csv"
TRACK_KEY = "track"
DEFAULT_TRACK_ID = "tmrl-train"
TRACK_SCHEMA_VERSION = 1
MAX_TRACK_ID_LENGTH = 32
_TRACK_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
REWARD_NAMES = frozenset(field.name for field in dataclasses.fields(RewardConfig))
# The checkpoint tolerance a NEW track gets when its reward line carries checkpoint numbers
# (a lap replayed in the simulator from a PB replay, a game replay or a TICK input file; a
# map scan; a no-lap trail). On such a line the progress search only looks at the stretch
# labelled with the checkpoints the car has taken and the next one. A car that takes a
# checkpoint more than about 25 m of line earlier than the lap the line was made from (a
# shorter route, often the faster one) is then never found again: its progress stays
# frozen for the rest of the race while it is still charged for time and for being off
# the line (code check of 2026-11-27, item 22; the rule itself is in progress.py). With a
# tolerance of one the search also looks one checkpoint back and one further on, and a
# small test followed every such case. The recipes keep 0, so tracks made before this,
# and lines with no checkpoint numbers, are measured exactly as before.
NUMBERED_LINE_CHECKPOINT_TOLERANCE = 1
MAX_CHECKPOINT_TOLERANCE = 3


class TrackError(RuntimeError):
    """A track is missing, unreadable or does not describe a usable map."""


# A Trackmania map UID, as the game writes it (27 letters, digits and underscores).
MAP_UID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def valid_track_id(text: str) -> bool:
    return len(text) <= MAX_TRACK_ID_LENGTH and _TRACK_ID.fullmatch(text) is not None


def track_id_from_name(name: str) -> str:
    """A track id for a map file or display name: ``My Map 2.Map.Gbx`` -> ``my-map-2``."""

    stem = re.sub(r"(?i)\.map\.gbx$", "", name.strip())
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:MAX_TRACK_ID_LENGTH].strip("-")
    if not slug:
        raise TrackError(f"cannot make a track id from {name!r}; give one with --id")
    return slug


def _portable(path: Path) -> str:
    """A path under the user's home is stored with ``~``, so the file holds no user name."""

    try:
        return "~/" + path.resolve().relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return str(path)


@dataclass(frozen=True, slots=True)
class Track:
    id: str
    name: str
    map_path: Path
    map_uid: str
    centerline: str  # relative to the project, with forward slashes
    length_m: float | None = None
    pb_seconds: float | None = None  # the human time shown and used by "stop at PB"
    episode_timeout_s: float | None = None  # None keeps the recipe's limit
    reference_time_s: float | None = None  # the lap the reward line was made from
    source: str = ""  # how the reward line was made
    # The map's file came from the game's download cache (a campaign, Weekly Shorts or club
    # map), not from the player's own maps: it exists online, where it has leaderboards.
    downloaded: bool = False
    # A car more than this far under the reward line has fallen off the route: its race
    # ends and the fall earns no progress. ``None``: no such rule (TMRL-TRAIN's runs began
    # without one). It matters where the line passes over a drop, as before a finish that
    # is reached in the air.
    fall_below_m: float | None = None
    # Boxes the player has placed where the AI must not drive: in headless training a car
    # that enters one has its race ended there (see ``kill_blocks.py``).
    kill_blocks: tuple[KillBlock, ...] = ()
    # Reward values this map changes from the recipe's, as (name, value) pairs of the
    # recipe's [reward] section. A map whose start is hard needs a new metre to be worth
    # more: with the recipe's values a beginner slower than 60 km/h loses reward for every
    # second it stays in the race, and learns to end the race at once (docs/MAPS.md).
    reward: tuple[tuple[str, float], ...] = ()
    # The progress search's checkpoint tolerance on this map (the recipe's
    # ``progress.checkpoint_regression_tolerance``); ``None`` keeps the recipe's. Set only
    # for tracks whose line carries checkpoint numbers (``NUMBERED_LINE_CHECKPOINT_TOLERANCE``).
    # A run's saved state is checked against its whole config, this value included, so a
    # track keeps the value it was made with.
    checkpoint_regression_tolerance: int | None = None

    def __post_init__(self) -> None:
        if not valid_track_id(self.id):
            raise TrackError(
                f"track id {self.id!r} must be lowercase letters, digits and hyphens "
                f"(up to {MAX_TRACK_ID_LENGTH})"
            )
        if not self.map_uid:
            raise TrackError("a track needs its map's UID")
        # A track folder may come from someone else. Its fields become file names and
        # paths (the game plugin's file for the map, the reward line, the map file), so
        # none of them may point out of where it belongs.
        if not MAP_UID.fullmatch(self.map_uid):
            raise TrackError(
                "a track's map UID is letters, digits, '_' and '-' (up to 64 of them)"
            )
        line = self.centerline.replace("\\", "/")
        if (
            not line
            or line.startswith("/")
            or ":" in line
            or ".." in line.split("/")
        ):
            raise TrackError("a track's reward line must be a file inside the project folder")
        if str(self.map_path).replace("\\", "/").startswith("//"):
            raise TrackError("a track's map file must be on this PC, not on a network share")
        for name in (
            "length_m", "pb_seconds", "episode_timeout_s", "reference_time_s", "fall_below_m",
        ):  # fmt: skip
            value = getattr(self, name)
            if value is not None and not (isinstance(value, (int, float)) and value > 0):
                raise TrackError(f"track {name} must be a positive number")
        tolerance = self.checkpoint_regression_tolerance
        if tolerance is not None and (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, int)
            or not 0 <= tolerance <= MAX_CHECKPOINT_TOLERANCE
        ):
            raise TrackError(
                "track checkpoint_regression_tolerance must be a whole number from 0 to "
                f"{MAX_CHECKPOINT_TOLERANCE}"
            )
        names = [name for name, _value in self.reward]
        unknown = sorted(set(names) - REWARD_NAMES)
        if unknown:
            raise TrackError(
                f"track reward names {unknown} are not reward settings; "
                f"the settings are {sorted(REWARD_NAMES)}"
            )
        if len(set(names)) != len(names) or names != sorted(names):
            raise TrackError("track reward values must be given once each, sorted by name")

    @property
    def map_uid_fingerprint(self) -> int:
        return map_uid_fingerprint(self.map_uid)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": TRACK_SCHEMA_VERSION,
            "id": self.id,
            "name": self.name,
            "map_path": _portable(self.map_path),
            "map_uid": self.map_uid,
            "map_uid_fingerprint": self.map_uid_fingerprint,
            "centerline": self.centerline,
            "length_m": self.length_m,
            "pb_seconds": self.pb_seconds,
            "episode_timeout_s": self.episode_timeout_s,
            "reference_time_s": self.reference_time_s,
            "source": self.source,
            **({"downloaded": True} if self.downloaded else {}),
            **({} if self.fall_below_m is None else {"fall_below_m": self.fall_below_m}),
            **(
                {"kill_blocks": [block.to_json() for block in self.kill_blocks]}
                if self.kill_blocks
                else {}
            ),
            **({"reward": dict(self.reward)} if self.reward else {}),
            **(
                {}
                if self.checkpoint_regression_tolerance is None
                else {"checkpoint_regression_tolerance": self.checkpoint_regression_tolerance}
            ),
        }

    @classmethod
    def from_json(cls, raw: Any) -> Track:
        if not isinstance(raw, dict):
            raise TrackError("a track record must be an object")
        try:
            track = cls(
                id=str(raw["id"]),
                name=str(raw.get("name") or raw["id"]),
                map_path=Path(str(raw["map_path"])).expanduser(),
                map_uid=str(raw["map_uid"]),
                centerline=str(raw["centerline"]),
                length_m=_optional_number(raw.get("length_m")),
                pb_seconds=_optional_number(raw.get("pb_seconds")),
                episode_timeout_s=_optional_number(raw.get("episode_timeout_s")),
                reference_time_s=_optional_number(raw.get("reference_time_s")),
                source=str(raw.get("source") or ""),
                downloaded=raw.get("downloaded") is True,
                fall_below_m=_optional_number(raw.get("fall_below_m")),
                kill_blocks=kill_blocks_from_json(raw.get("kill_blocks")),
                reward=_reward_values(raw.get("reward")),
                checkpoint_regression_tolerance=_optional_whole(
                    raw.get("checkpoint_regression_tolerance")
                ),
            )
        except KeyError as exc:
            raise TrackError(f"track record has no {exc.args[0]!r}") from exc
        except KillBlockError as exc:
            raise TrackError(f"track record's kill blocks: {exc}") from exc
        recorded = raw.get("map_uid_fingerprint")
        if recorded is not None and recorded != track.map_uid_fingerprint:
            raise TrackError("track record's map_uid_fingerprint does not match its map_uid")
        return track


def _reward_values(raw: Any) -> tuple[tuple[str, float], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise TrackError("track record's reward must be an object of setting: number")
    values = []
    for name in sorted(raw):
        value = _optional_number(raw[name])
        if value is None:
            raise TrackError(f"track record's reward {name!r} has no number")
        values.append((str(name), value))
    return tuple(values)


def _optional_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrackError(f"{value!r} is not a number")
    return float(value)


def _optional_whole(value: Any) -> int | None:
    """A whole number from a track record (``2`` or ``2.0``); ``None`` stays ``None``."""

    number = _optional_number(value)
    if number is None:
        return None
    if not number.is_integer():
        raise TrackError(f"{value!r} is not a whole number")
    return int(number)


def read_track(tracks_root: Path, track_id: str) -> Track:
    if not valid_track_id(track_id):
        raise TrackError(f"{track_id!r} is not a track id")
    path = tracks_root / track_id / TRACK_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TrackError(
            f"there is no track '{track_id}' (expected {path}); add it with track-add"
        ) from exc
    except ValueError as exc:
        raise TrackError(f"{path} is not valid JSON: {exc}") from exc
    track = Track.from_json(raw)
    if track.id != track_id:
        raise TrackError(f"{path} describes track '{track.id}', not '{track_id}'")
    return track


# Left by ``tools/auto_detour.py`` in a track copy it makes for a block trial. Such a copy
# is the tool's own and is gone when the trial ends; it is never listed, so it cannot be
# chosen in the panel (whose kill-block sync would carry its one block more to the game's
# file for the map, and from there to the player's own track).
TRIAL_TRACK_MARKER = "made-by-auto-detour.txt"


def list_tracks(tracks_root: Path) -> list[Track]:
    """Every readable track, by id. A broken record is skipped; ``read_track`` explains it.
    A block trial's own copy of a track is left out (``TRIAL_TRACK_MARKER``)."""

    tracks = []
    if tracks_root.is_dir():
        for folder in sorted(tracks_root.iterdir()):
            if (folder / TRIAL_TRACK_MARKER).is_file():
                continue
            if (folder / TRACK_FILE).is_file():
                try:
                    tracks.append(read_track(tracks_root, folder.name))
                except TrackError:
                    continue
    return tracks


def write_track(tracks_root: Path, track: Track) -> Path:
    path = tracks_root / track.id / TRACK_FILE
    atomic_json(path, track.to_json())
    return path


def apply_track(config: ProjectConfig, track: Track) -> ProjectConfig:
    """The recipe's config for this track: its reward line, map identity, time limit, the
    progress search's checkpoint tolerance where the track sets one, and any reward values
    the track changes.

    The reward line is put in exactly as the track records it, so a run's config (and with
    it the fingerprint its saved state is checked against) is the same on every start.
    """

    progress = dataclasses.replace(
        config.progress,
        centerline_path=track.centerline,
        expected_map_uid_fingerprint=track.map_uid_fingerprint,
    )
    if track.checkpoint_regression_tolerance is not None:
        progress = dataclasses.replace(
            progress, checkpoint_regression_tolerance=track.checkpoint_regression_tolerance
        )
    episode = config.episode
    if track.episode_timeout_s is not None:
        episode = dataclasses.replace(episode, timeout_s=float(track.episode_timeout_s))
    reward = config.reward
    if track.reward:
        reward = dataclasses.replace(reward, **dict(track.reward))
    return dataclasses.replace(config, progress=progress, episode=episode, reward=reward)


def read_run_track(run_file: Path) -> str | None:
    """The track a run was created for; ``None`` for a run that predates tracks."""

    try:
        raw = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = raw.get(TRACK_KEY) if isinstance(raw, dict) else None
    return value if isinstance(value, str) and valid_track_id(value) else None


def run_track_id(run_file: Path) -> str:
    """The track a run belongs to: the recorded one, else TMRL-TRAIN."""

    return read_run_track(run_file) or DEFAULT_TRACK_ID


def record_run_track(run_file: Path, track_id: str) -> None:
    """Add the track to an existing run file, keeping everything else in it."""

    if not valid_track_id(track_id):
        raise TrackError(f"{track_id!r} is not a track id")
    try:
        raw = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrackError(f"cannot read {run_file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise TrackError(f"{run_file} is not a run record")
    raw[TRACK_KEY] = track_id
    atomic_json(run_file, raw)
