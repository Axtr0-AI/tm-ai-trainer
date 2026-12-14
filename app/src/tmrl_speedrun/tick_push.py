"""Send a lap into TICK (tickgym 1.2's ``push_revision``, TICK 3.5 or newer): it is saved as a
new revision of the input collection open in TICK, to be watched there. The panel's "Send to
TICK" (Maps page) and the Brute force use it.

TICK takes a revision only into the collection the owner has open, and only when that
collection is of the lap's map; every refusal comes back as words for the owner, not as an
error.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# TICK keeps a revision's name; long names are cut to this many characters.
NAME_MAX_CHARS = 120


@dataclass(frozen=True, slots=True)
class Sent:
    """How a send went: ``ok`` and words for the owner."""

    ok: bool
    words: str


def push_available() -> bool:
    """Whether the installed tickgym can send laps into TICK (1.2 or newer)."""

    try:
        import tickgym
    except ImportError:
        return False
    return callable(getattr(getattr(tickgym, "Gym", None), "push_revision", None))


def push_actions(
    gym: Any, actions: Sequence[Any], *, name: str, make_current: bool = True, map_name: str = ""
) -> Sent:
    """Add a race (tickgym actions, seed first) to the input collection open in TICK, from a
    gym on the race's map."""

    import tickgym

    where = f"{map_name}'s" if map_name else "this map's"
    try:
        pushed = gym.push_revision(
            tuple(actions), name=name[:NAME_MAX_CHARS], make_current=make_current
        )
    except tickgym.NoInputCollectionError:
        return Sent(False, f"TICK has no inputs open: open {where} inputs in TICK, then send again")
    except tickgym.BadEntryError:
        return Sent(
            False,
            f"the inputs open in TICK are of another map: open {where} inputs, then send again",
        )
    except tickgym.TickGymError as exc:  # TICK's data service away, or it refused
        return Sent(False, f"TICK did not take the lap ({exc})")
    shown = " and is the one shown" if make_current else ""
    return Sent(
        True,
        f"the lap is in TICK as revision {pushed.revision_number} of the inputs open there{shown}",
    )


def send_lap(
    map_file: Path,
    lap_file: Path,
    *,
    name: str,
    map_name: str = "",
    make_current: bool = True,
) -> Sent:
    """Open the lap's map in TICK, read the lap (TICK input text, or a game replay of the
    map) and add it to the input collection open in TICK."""

    if not push_available():
        return Sent(False, "sending laps to TICK needs tickgym 1.2 or newer (and TICK 3.5)")
    import tickgym

    from .tick_maps import open_gym_map
    from .track_builder import TrackError, read_lap_inputs

    try:
        actions = read_lap_inputs(Path(lap_file), map_path=Path(map_file), log=lambda line: None)
    except (TrackError, OSError, ValueError) as exc:
        return Sent(False, f"the lap's file could not be read ({exc})")
    session = None
    try:
        try:
            session = open_gym_map(tickgym.Client(), Path(map_file))
            gym = session.connect(tickgym.TelemetryGroup.RACE)
        except tickgym.TickError as exc:
            if getattr(exc, "code", None) == "unreachable":
                return Sent(False, "TICK is not running: start TICK, then send again")
            return Sent(False, f"TICK could not open the map ({exc})")
        except tickgym.TickGymError as exc:
            return Sent(False, f"TICK could not open the map ({exc})")
        try:
            return push_actions(
                gym, actions, name=name, make_current=make_current, map_name=map_name
            )
        finally:
            with contextlib.suppress(Exception):
                gym.close()
    finally:
        if session is not None:
            with contextlib.suppress(Exception):
                session.close()
