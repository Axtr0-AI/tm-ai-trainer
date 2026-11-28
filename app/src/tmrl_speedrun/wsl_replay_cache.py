"""Where a league's shared learner in WSL keeps its replay between sessions.

A learner on the graphics card that runs inside WSL (an AMD card, ``this_pc.py``) keeps its
replay (gigabytes) in the Linux home folder, on WSL's own disk: through the shared folder to
the league's own folder the writes take minutes. Every copy of the trainer on the PC keeps
its leagues' replays in that same place, and two copies can each have a league of the same
name. So a league's replay folder is named after its whole folder, not its name alone.

Both sides use this, so that they name the same folder: the learner
(``tools/shared_learner.py``), which is given the league's folder as WSL sees it
(``--run``), and the Windows side (``tools/train_forever.py`` and the tools that clear a
replay), which makes that same text with ``train_forever.wsl_path``. Standard library only:
the Windows side's small tools import it without loading the trainer.
"""

from __future__ import annotations

import hashlib
from pathlib import PurePosixPath

# Under the Linux home folder.
WSL_REPLAY_FOLDER = "tmrl-runs/shared-learner"
# How many hex digits of the folder's fingerprint go into the name.
FINGERPRINT_DIGITS = 10


def wsl_replay_name(league_path: str) -> str:
    """The name of a league's replay folder in ``WSL_REPLAY_FOLDER``.

    ``league_path`` is the league's folder as WSL sees it (``/mnt/c/.../runs/forever/lg``).
    The name is the league's own, then the first hex digits of the SHA-256 of that whole
    path, lowercased (Windows does not tell a path's capitals apart, so neither does this):
    ``lg-1a2b3c4d5e``.
    """

    name = PurePosixPath(league_path).name
    digest = hashlib.sha256(league_path.lower().encode("utf-8")).hexdigest()
    return f"{name}-{digest[:FINGERPRINT_DIGITS]}"


def wsl_replay_folder(league_path: str) -> str:
    """That folder relative to the Linux home folder, as the Windows side hands it to a
    command started there (``wsl.exe --cd ~ --exec ...``)."""

    return f"{WSL_REPLAY_FOLDER}/{wsl_replay_name(league_path)}"
