"""What this PC has for training, as its setup found it (``this-pc.json`` in the project folder).

The trainer was first built on one PC: Windows, with an AMD graphics card that PyTorch
reaches only from inside WSL. A learner on the graphics card therefore ran in WSL, through
``tools/wsl_rocm721_exec.sh``. Other PCs differ: with an NVIDIA card on Windows, or any
supported card on Linux, PyTorch uses the card straight from where the trainer runs, and a
PC with no such card has no learner on a card at all.

``tools/pc_setup.py`` looks at the PC and writes the file. Without the file a Windows PC is
taken to be like that first one, so a folder that never ran the setup behaves as it always
did; on Linux the learner is started right where the trainer runs.
"""

from __future__ import annotations

import json
import os
from collections.abc import MutableMapping
from dataclasses import asdict, dataclass
from pathlib import Path

FILE_NAME = "this-pc.json"
SCHEMA = "this_pc_v1"

# Where a learner on the graphics card runs.
LEARNER_WSL = "wsl"  # inside WSL (the first PC's way: Windows with an AMD card)
LEARNER_HERE = "here"  # where the trainer runs: PyTorch reaches the card from there
LEARNER_NONE = "none"  # nowhere: PyTorch has no card to use on this PC
LEARNERS = (LEARNER_WSL, LEARNER_HERE, LEARNER_NONE)
_EARLIER_NAMES = {"windows": LEARNER_HERE}
DEFAULT_LEARNER = LEARNER_WSL if os.name == "nt" else LEARNER_HERE
DEFAULT_WSL_DISTRO = "Ubuntu-24.04"
CARS_LIMITS = (2, 16)
# The start files' names on Linux (on Windows each is NAME.cmd).
LINUX_LAUNCHERS = {
    "SETUP": "setup.sh",
    "CHECK_PC": "check_pc.sh",
    "FOREVER_CONTROL_PANEL": "control_panel.sh",
    "FOREVER_STATUS": "status.sh",
    "STOP_FOREVER": "stop.sh",
    "PANEL_LINK": "panel_link.sh",
    "UPDATE": "update.sh",
}


def launcher(name: str) -> str:
    """How a person starts one of the trainer's start files on this system."""

    if os.name == "nt":
        return f"{name}.cmd"
    return "bash " + LINUX_LAUNCHERS.get(name, name.lower() + ".sh")


@dataclass(frozen=True, slots=True)
class ThisPC:
    gpu_learner: str = DEFAULT_LEARNER
    wsl_distro: str = DEFAULT_WSL_DISTRO
    cars: int | None = None  # cars a new league is proposed with (one CPU core each)
    card: str = ""  # the graphics card's name, for messages
    # On a PC with more than one NVIDIA card: the one the setup chose, tested and recorded,
    # by its nvidia-smi index (the PCI bus order, which CUDA follows with CUDA_DEVICE_ORDER
    # set to PCI_BUS_ID). None on a PC with one card, and in records made before.
    cuda_index: int | None = None
    found: bool = False  # whether a setup wrote the file

    @property
    def has_gpu_learner(self) -> bool:
        return self.gpu_learner != LEARNER_NONE

    def cuda_environment(self) -> dict[str, str]:
        """The environment that puts PyTorch's "cuda" on the card the setup chose and tested
        (empty when it recorded none, or when the learner is not on a card here)."""

        if self.cuda_index is None or self.gpu_learner != LEARNER_HERE:
            return {}
        return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(self.cuda_index)}

    def use_card(self, environ: MutableMapping[str, str] | None = None) -> None:
        """The one place the chosen card is set: in this process's environment (before
        PyTorch starts), so the learner, the cars and everything else it starts use it too.
        A CUDA_VISIBLE_DEVICES the person set themselves is left as it is."""

        environ = os.environ if environ is None else environ
        if "CUDA_VISIBLE_DEVICES" not in environ:
            environ.update(self.cuda_environment())

    def describe(self) -> str:
        where = {
            LEARNER_WSL: f"the graphics card through WSL ({self.wsl_distro})",
            LEARNER_HERE: "the graphics card",
            LEARNER_NONE: "the processor (no graphics card PyTorch can use)",
        }[self.gpu_learner]
        card = f" [{self.card}]" if self.card and self.has_gpu_learner else ""
        cars = f", {self.cars} cars proposed" if self.cars else ""
        return f"learner on {where}{card}{cars}"

    def to_json(self) -> dict[str, object]:
        record = asdict(self)
        del record["found"]
        if self.cuda_index is None:
            del record["cuda_index"]  # a PC with one card: its record is as it always was
        return {"kind": SCHEMA, **record}

    def write(self, root: Path) -> Path:
        file = Path(root) / FILE_NAME
        fresh = file.with_name(file.name + ".new")
        fresh.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")
        fresh.replace(file)
        return file

    @classmethod
    def load(cls, root: Path) -> ThisPC:
        """The PC's record; anything unreadable or out of range counts as not written."""

        try:
            raw = json.loads((Path(root) / FILE_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        learner = raw.get("gpu_learner")
        learner = _EARLIER_NAMES.get(learner, learner) if isinstance(learner, str) else None
        if learner == LEARNER_WSL and os.name != "nt":
            learner = LEARNER_HERE  # there is no WSL to start anything in
        distro = raw.get("wsl_distro")
        cars = raw.get("cars")
        card = raw.get("card")
        index = raw.get("cuda_index")
        low, high = CARS_LIMITS
        return cls(
            gpu_learner=learner if learner in LEARNERS else DEFAULT_LEARNER,
            wsl_distro=distro if isinstance(distro, str) and distro.strip() else DEFAULT_WSL_DISTRO,
            cars=(
                max(low, min(high, cars))
                if isinstance(cars, int) and not isinstance(cars, bool)
                else None
            ),
            card=card if isinstance(card, str) else "",
            cuda_index=(
                index
                if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < 64
                else None
            ),
            found=True,
        )
