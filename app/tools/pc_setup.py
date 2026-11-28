"""Set this PC up for training, or only look at it.

    Windows:  SETUP.cmd          CHECK_PC.cmd
    Linux:    bash setup.sh      bash check_pc.sh

(The start file makes .venv and then runs this file; the check runs it with --check, which
looks and installs nothing.)

What it does, in order: looks at the PC (processor, memory, graphics card), installs the
Python packages the trainer needs into this folder's own environment (.venv), checks that
they load and that a tiny training step runs on the graphics card, checks that TICK
answers, and writes ``this-pc.json``: where the learner runs on
this PC and how many cars a league is proposed with. Nothing outside this folder is changed
and nothing needs administrator rights.

Runs on plain Python (no packages), because it is what installs them.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THIS_PC_FILE = PROJECT_ROOT / "this-pc.json"
WSL_WRAPPER = PROJECT_ROOT / "tools" / "wsl_rocm721_exec.sh"
DEFAULT_WSL_DISTRO = "Ubuntu-24.04"
TICK_ADDRESS = "http://127.0.0.1:46323"
# Where TICK's author offers it (Windows and Linux). The setup only names the page.
TICK_PAGE = "https://tmtas.exchange/tas-tools"
WINDOWS = os.name == "nt"
# The PyTorch the trainer was built and measured with.
TORCH_VERSION = "2.9.1"
TORCH_INDEX = "https://download.pytorch.org/whl/"
# Builds of that version on PyTorch's own index (looked up 2026-11-25): the processor's, three
# for NVIDIA cards, and on Linux two for AMD cards.
TORCH_BUILDS = ("cpu", "cu126", "cu128", "cu130", "rocm6.4", "rocm6.3")
LINUX_ONLY_BUILDS = ("rocm6.4", "rocm6.3")
# NVIDIA cards from before the RTX 20 series (compute capability below 7.5): PyTorch's newer
# CUDA builds have no code for them, and its cu126 build has. The driver's tool tells each
# card's compute capability; the names below decide only where it does not (drivers older
# than any of these builds runs on), and include the laptop cards (GeForce MX110 to MX350,
# 940MX, Quadro M) that a first version of this file sent to cu128.
NEWER_CUDA_FROM = 7.5
# cu126 has code for cards up to compute capability 9.0, so not for the RTX 50 series (12.0)
# or the other cards from 10.0 on; cu128 and cu130 have code for all of those.
CU126_UNTIL = 10.0
OLD_NVIDIA = (
    "GTX 9", "GTX 10", "GT 10", "GTX 7", "GT 7", "GTX TITAN", "TITAN X", "TITAN V", "GV100",
    "QUADRO P", "QUADRO M", "QUADRO K", "TESLA P", "TESLA V", "TESLA M", "TESLA K",
    "MX1", "MX2", "MX3", "940MX", "930MX", "920MX",
)  # fmt: skip
# AMD graphics built into the processor, by the names Linux's lspci gives them (the chip's
# code name, or Radeon "Vega Series" and "Graphics"). PyTorch's ROCm build is for separate
# Radeon cards and fails on these at the first update, so they get the processor's build.
# Each lspci line is one device, so the code name decides even where the line also says
# "RX" ("Renoir [Radeon RX Vega 6 (Ryzen 4000/5000 Mobile Series)]" is built in). Any other
# AMD name is a separate card (Navi, Vega 20, Ellesmere and the rest), and so is one lspci
# does not know by name yet ("Device 7550" on an older Linux), as before.
AMD_BUILT_IN = re.compile(
    r"\b(RAVEN|PICASSO|RENOIR|CEZANNE|LUCIENNE|BARCELO|REMBRANDT|MENDOCINO|VANGOGH|VAN GOGH"
    r"|RAPHAEL|PHOENIX|HAWK POINT|STRIX|KRACKAN|GRANITE RIDGE|DRAGON RANGE|KAVERI|KABINI"
    r"|MULLINS|CARRIZO|STONEY|WANI|BEEMA|TRINITY|RICHLAND|GODAVARI|SPECTRE|SPOOKY|KALINDI"
    r"|RADEON VEGA SERIES|RADEON VEGA MOBILE|RADEON GRAPHICS)"
)
# A tiny training step on the graphics card: a product, a backward pass through it, and a
# wait until the card has finished, with its answer checked. PyTorch says the card is
# "available" also for cards its build has no code for (older laptop GeForce and Quadro
# cards; on Linux the Radeon RX 6600 and 6700 and AMD's built-in graphics), and those fail
# only at the league's first update. It runs in a Python of its own, so a card that makes
# PyTorch crash stops only that test. Every entry of the gradient is 64 + 64 = 128.
CARD_TRY = (
    "import torch\n"
    "try:\n"
    "    x = torch.ones(64, 64, device='cuda', requires_grad=True)\n"
    "    (x @ x).relu().sum().backward()\n"
    "    torch.cuda.synchronize()\n"
    "    ok = bool((x.grad == 128).all())\n"
    "    print('card works' if ok else 'card gave a wrong answer', flush=True)\n"
    "except Exception as error:\n"
    "    lines = str(error).strip().splitlines() or [type(error).__name__]\n"
    "    print('card failed: ' + lines[0][:200], flush=True)\n"
)
CARD_TRY_TIMEOUT_S = 240.0  # a first start can compile the card's code; a hung card ends here
# What the card test found: the step ran; it failed (the card cannot be used with this build);
# or it is unclear whether the card can be used (see card_check).
CARD_WORKS, CARD_FAILS, CARD_UNCLEAR = "works", "fails", "unclear"
# Errors that say the card is busy, not unusable: its memory is full (a league or a game is
# using it; cuBLAS says so as an allocation that failed), or another program holds it.
CARD_BUSY_MARKS = ("out of memory", "alloc_failed", "busy or unavailable")
# websockets is what PANEL_LINK uses to reach the website.
PACKAGES = (
    "numpy>=1.26,<3",
    "psutil>=6,<8",
    "pillow>=10,<13",
    "tickgym>=1.1,<2",
    "websockets>=14,<17",
)
PYTHON_RANGE = ((3, 11), (3, 13))
CARS_LIMITS = (2, 10)
NO_WINDOW = 0x08000000 if WINDOWS else 0
SETUP = "SETUP.cmd" if WINDOWS else "bash setup.sh"
PANEL = "FOREVER_CONTROL_PANEL.cmd" if WINDOWS else "bash control_panel.sh"


def say(text: str = "") -> None:
    print(text, flush=True)


def run(command: list[str], timeout: float = 30.0) -> tuple[int, str]:
    """A command's exit code and what it printed; (1, "") when it cannot be run."""

    try:
        done = subprocess.run(
            command, capture_output=True, timeout=timeout, creationflags=NO_WINDOW, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    text = done.stdout.decode("utf-8", errors="replace").replace("\x00", "")
    return done.returncode, text.strip()


def memory_gb() -> float | None:
    if not WINDOWS:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (AttributeError, OSError, ValueError):
            return None

    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
            ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
            ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
            ("extended", ctypes.c_ulonglong),
        ]  # fmt: skip

    try:
        status = Status()
        status.length = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return None
        return status.total / 2**30
    except (AttributeError, OSError):
        return None


def nvidia_cards() -> list[tuple[str, float]]:
    """NVIDIA cards as (name, memory in GB), from the driver's own tool, in the order of its
    index: the PCI bus order, which CUDA also follows when CUDA_DEVICE_ORDER is PCI_BUS_ID.
    A card's place in the list is so its CUDA index (``on_card``)."""

    tool = shutil.which("nvidia-smi")
    if tool is None:
        return []
    code, text = run([tool, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"])
    cards = []
    for place, line in enumerate(text.splitlines() if code == 0 else []):
        index, _, rest = line.partition(",")
        name, _, memory = rest.rpartition(",")
        try:
            size = float(memory) / 1024
        except ValueError:
            continue
        cards.append((int(index) if index.strip().isdigit() else place, name.strip(), size))
    return [(name, size) for _index, name, size in sorted(cards)]


def chosen_nvidia(nvidia: list[tuple[str, float]]) -> int | None:
    """The NVIDIA card the setup chooses, by its index (its place in ``nvidia_cards``): the
    one with the most memory, the first of those if two have the same. The PyTorch build is
    chosen for it, and it is the card the setup tests and the learner trains on."""

    if not nvidia:
        return None
    return max(range(len(nvidia)), key=lambda place: (nvidia[place][1], -place))


@contextlib.contextmanager
def on_card(index: int | None) -> Iterator[None]:
    """Run what is inside (the probe and the test step, each in a Python of its own) on the
    chosen card: CUDA counts the cards in PCI bus order, as nvidia-smi does, and sees only
    that one. With no index (one card), or a CUDA_VISIBLE_DEVICES set by the person, nothing
    changes."""

    if index is None or "CUDA_VISIBLE_DEVICES" in os.environ:
        yield
        return
    before = os.environ.get("CUDA_DEVICE_ORDER")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
    try:
        yield
    finally:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if before is None:
            os.environ.pop("CUDA_DEVICE_ORDER", None)
        else:
            os.environ["CUDA_DEVICE_ORDER"] = before


def nvidia_capabilities() -> dict[str, float]:
    """Each NVIDIA card's compute capability (such as 8.9) by its name, from the driver's own
    tool. Empty where the tool is missing or too old to be asked (before about 2022); then the
    card's name decides its PyTorch build."""

    tool = shutil.which("nvidia-smi")
    if tool is None:
        return {}
    code, text = run([tool, "--query-gpu=name,compute_cap", "--format=csv,noheader"])
    found: dict[str, float] = {}
    for line in text.splitlines() if code == 0 else []:
        name, _, capability = line.rpartition(",")
        try:
            found[name.strip()] = float(capability)
        except ValueError:
            continue
    return found


def card_names(lspci_text: str) -> list[str]:
    """The graphics cards in what Linux's ``lspci`` prints."""

    kinds = ("VGA compatible controller", "3D controller", "Display controller")
    names = []
    for line in lspci_text.splitlines():
        for kind in kinds:
            if kind in line:
                names.append(line.split(kind, 1)[1].lstrip(": ").strip())
                break
    return names


def all_cards() -> list[str]:
    """Every graphics card's name, as the system lists them."""

    if WINDOWS:
        code, text = run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"]
        )
        return [line.strip() for line in text.splitlines() if line.strip()] if code == 0 else []
    tool = shutil.which("lspci")
    if tool is None:
        return []
    code, text = run([tool])
    return card_names(text) if code == 0 else []


def is_amd(name: str) -> bool:
    upper = name.upper()
    return "AMD" in upper or "RADEON" in upper or "ADVANCED MICRO DEVICES" in upper


def is_separate_amd(name: str) -> bool:
    """Whether a graphics card's name is that of a separate AMD (Radeon) card, not graphics
    built into an AMD processor (``AMD_BUILT_IN`` decides)."""

    if not is_amd(name):
        return False
    upper = name.upper().replace("(TM)", "").replace("(R)", "")
    return not AMD_BUILT_IN.search(upper)


def torch_build_for(
    nvidia: list[tuple[str, float]],
    cards: list[str] | None = None,
    *,
    linux: bool = not WINDOWS,
    capabilities: dict[str, float] | None = None,
) -> str:
    """Which PyTorch build suits the PC: CUDA for an NVIDIA card (cu126 for cards with a
    compute capability below 7.5, else cu128), on Linux ROCm for a separate AMD card, else the
    processor's. (On Windows an AMD card works only through WSL, by hand.) ``capabilities``
    holds the cards' compute capabilities by name, where the driver told them."""

    chosen = chosen_nvidia(nvidia)
    if chosen is not None:
        name = nvidia[chosen][0]
        capability = (capabilities or {}).get(name)
        if capability is not None:
            return "cu126" if capability < NEWER_CUDA_FROM else "cu128"
        return "cu126" if any(mark in name.upper() for mark in OLD_NVIDIA) else "cu128"
    if linux and any(is_separate_amd(name) for name in cards or []):
        return "rocm6.4"
    return "cpu"


def torch_label(version: str | None) -> str:
    """The build label of an installed PyTorch version ("cu128" of "2.9.1+cu128"); "" when
    there is none."""

    return version.partition("+")[2] if version else ""


def installed_torch() -> str | None:
    """The PyTorch version installed in this Python (with its build label, such as
    "2.9.1+cu128"), read from pip's records without loading it; None when there is none."""

    try:
        return metadata.version("torch") or None
    except (metadata.PackageNotFoundError, OSError, ValueError):
        return None


def build_to_install(
    wanted: str, installed: str | None, *, asked: bool, capability: float | None = None
) -> str:
    """The PyTorch build setup installs. ``wanted`` is the build chosen, by ``--torch``
    (``asked``) or by the graphics card found; ``installed`` the version already here;
    ``capability`` the compute capability of the NVIDIA card that chose, where the driver
    told it.

    A build asked for with ``--torch`` is always installed, also in place of another. A
    choice by the card found replaces only a build that cannot serve that card:
    - none, the processor's, or one this file does not know (a card added, or its driver
      installed, since the last setup);
    - cu128 or cu130 for a card below compute capability 7.5, which have no code for it (an
      earlier version of this file gave those builds to the MX and GTX 10 laptop cards);
    - cu126 for a card from compute capability 10.0 on (the RTX 50 series).
    Any other graphics card build that is here is kept. It may have been chosen with
    ``--torch`` (cu126 for an older driver, cu130 for the newest cards, rocm6.3), and a
    plain setup again (after an update, or the AI Trainer window's "Set up again") must not
    undo that. A card's build also runs on the processor, so a card that is missing for a
    moment (a driver being updated) does not cost a download of several GB both ways.
    """

    label = torch_label(installed)
    if asked or label == wanted or label not in TORCH_BUILDS or label == "cpu":
        return wanted
    if wanted == "cu126" and label in ("cu128", "cu130"):
        return wanted
    if label == "cu126" and wanted in ("cu128", "cu130") and (capability or 0.0) >= CU126_UNTIL:
        return wanted
    return label


def torch_requirement(build: str, installed: str | None) -> str:
    """What pip is asked for. pip counts any build of a version as that version, so
    "torch==2.9.1" keeps whichever build is installed. When another build is here, the label
    is named too ("torch==2.9.1+cu126"): only that build satisfies it, so pip replaces the old
    one (and keeps it if the new one cannot be fetched). A first install asks as before."""

    if installed is None or torch_label(installed) == build:
        return f"torch=={TORCH_VERSION}"
    return f"torch=={TORCH_VERSION}+{build}"


def cars_for(cores: int, ram_gb: float | None) -> int:
    """Cars to propose: one core each, with cores left for the learner, TICK and the system,
    and about 0.4 GB of memory a car on top of 8 GB for everything else."""

    low, high = CARS_LIMITS
    cars = cores - 4 if cores >= 8 else cores - 2
    if ram_gb is not None:
        cars = min(cars, int((ram_gb - 8) / 0.4))
    return max(low, min(high, cars))


def tick_answers() -> bool:
    """Whether TICK's simulator service answers on this PC (any answer counts)."""

    try:
        urllib.request.urlopen(TICK_ADDRESS, timeout=3).close()
    except urllib.error.HTTPError:
        return True
    except (OSError, ValueError):
        return False
    return True


def wsl_card_answers(distro: str) -> bool:
    """Whether PyTorch inside WSL reaches the graphics card (Windows with an AMD card, set
    up by hand)."""

    if not WINDOWS or shutil.which("wsl.exe") is None or not WSL_WRAPPER.is_file():
        return False
    drive = WSL_WRAPPER.drive.rstrip(":").lower()
    wrapper = f"/mnt/{drive}/" + "/".join(WSL_WRAPPER.parts[1:])
    code, text = run(
        ["wsl.exe", "-d", distro, "--", "bash", wrapper, "python", "-c",
         "import torch; print('card', torch.cuda.is_available())"],
        timeout=90.0,
    )  # fmt: skip
    return code == 0 and "card True" in text


def install(build: str, installed: str | None = None) -> bool:
    """Installs the packages and PyTorch's ``build``; ``installed`` is the PyTorch version
    already here, if any (another build is then replaced)."""

    if importlib.util.find_spec("pip") is None:
        # A .venv whose making was cut short has no pip. The start files make such an
        # environment again; this says so if this file was started some other way.
        say(f"This Python ({sys.executable}) has no pip, so nothing can be installed with it.")
        say(f"Run {SETUP} again: it makes this folder's environment (.venv) again when it")
        say("does not work.")
        return False
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    say(f"Installing the trainer's packages into {Path(sys.prefix).name} (a few minutes) ...")
    if subprocess.call([*pip, *PACKAGES]) != 0:
        say("Installing the packages failed; the lines above say why (often: no internet).")
        return False
    size = "about 0.3 GB" if build == "cpu" else "several GB"
    requirement = torch_requirement(build, installed)
    instead = f", in place of {installed}" if requirement.endswith("+" + build) else ""
    say(f"Installing PyTorch {TORCH_VERSION} ({build}{instead}; a download of {size}) ...")
    torch = [*pip, requirement, "--index-url", TORCH_INDEX + build]
    if subprocess.call(torch) != 0:
        say("Installing PyTorch failed; the lines above say why.")
        return False
    return True


def card_check() -> tuple[str, str]:
    """A tiny training step tried on the graphics card PyTorch says is available
    (``CARD_TRY``): (``CARD_WORKS``, ""), (``CARD_FAILS``, what went wrong) or
    (``CARD_UNCLEAR``, what happened). What went wrong is worded to follow "a test step on
    it": "failed: <error>", "gave a wrong answer", "stopped without an answer (...)".

    The printed answer counts, not the exit code: some drivers crash or hang while Python
    closes, after the step has answered (the answer is sent before that). So when the time
    runs out, what had been printed by then is read too.

    Unclear means the card may well work but could not be tested now: its memory is full or
    another program holds it (setup may be run again while a league trains on the card), or
    the step neither answered nor crashed in the time. A clear failure is an error such as
    "no kernel image" or "invalid device function", a wrong answer, or a crash before any
    answer.
    """

    timed_out = False
    printed: bytes | None
    try:
        done = subprocess.run(
            [sys.executable, "-c", CARD_TRY], capture_output=True, timeout=CARD_TRY_TIMEOUT_S,
            creationflags=NO_WINDOW, check=False,
        )  # fmt: skip
        printed = done.stdout
    except subprocess.TimeoutExpired as stopped:
        printed, timed_out = stopped.stdout, True
    except (OSError, subprocess.SubprocessError):
        printed = b""
    text = (printed or b"").decode("utf-8", errors="replace")
    answers = [line.strip() for line in text.splitlines() if line.startswith("card ")]
    answer = answers[-1] if answers else ""
    if answer == "card works":
        return CARD_WORKS, ""
    if answer.startswith("card failed: "):
        error = answer.removeprefix("card failed: ")
        busy = any(mark in error.lower() for mark in CARD_BUSY_MARKS)
        return (CARD_UNCLEAR if busy else CARD_FAILS), "failed: " + error
    if answer:
        return CARD_FAILS, answer.removeprefix("card ")  # "gave a wrong answer"
    if timed_out:
        return CARD_UNCLEAR, f"did not finish in {CARD_TRY_TIMEOUT_S / 60:.0f} minutes"
    return CARD_FAILS, "stopped without an answer (PyTorch crashed)"


def learner_was_on(card_name: str) -> bool:
    """Whether the last setup (``this-pc.json``) put the learner on this same graphics card."""

    try:
        record = json.loads(THIS_PC_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or not card_name:
        return False
    # "windows" is what an early version of the file called "here".
    return record.get("gpu_learner") in ("here", "windows") and record.get("card") == card_name


def loaded() -> dict[str, object] | None:
    """What the installed packages say about themselves, asked in a fresh Python."""

    probe = (
        "import json, numpy, PIL, psutil, tickgym, torch\n"
        "card = torch.cuda.is_available()\n"
        "try:\n"
        "    import tkinter\n"
        "    window = True\n"
        "except ImportError:\n"
        "    window = False\n"
        "print(json.dumps({'torch': torch.__version__, 'card': card,\n"
        "    'card_name': torch.cuda.get_device_name(0) if card else '', 'window': window,\n"
        "    'tickgym': getattr(tickgym, '__version__', '?'), 'numpy': numpy.__version__}))\n"
    )
    code, text = run([sys.executable, "-c", probe], timeout=180.0)
    if code != 0 or not text:
        return None
    try:
        return json.loads(text.splitlines()[-1])
    except ValueError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="look only: install nothing")
    parser.add_argument(
        "--torch", choices=("auto", *TORCH_BUILDS), default="auto",
        help="which PyTorch build to install (auto: by the graphics card found)",
    )  # fmt: skip
    parser.add_argument(
        "--wsl-distro", default=DEFAULT_WSL_DISTRO,
        help="Windows: the WSL system to look in for an AMD card's PyTorch (set up by hand)",
    )  # fmt: skip
    parser.add_argument("--cars", type=int, help="cars to propose instead of the count worked out")
    args = parser.parse_args(argv)

    say("AI trainer: looking at this PC")
    say("=" * 34)
    version = sys.version_info[:2]
    cores = os.cpu_count() or 2
    ram = memory_gb()
    nvidia = nvidia_cards()
    capabilities = nvidia_capabilities() if nvidia else {}
    cards = all_cards()
    say(f"System       {'Windows' if WINDOWS else 'Linux'}")
    say(f"Python       {sys.version.split()[0]}")
    say(f"Processor    {cores} threads")
    say(f"Memory       {ram:.0f} GB" if ram is not None else "Memory       (could not be read)")
    say("Graphics     " + ("; ".join(cards) if cards else "(could not be read)"))
    for name, memory in nvidia:
        capability = capabilities.get(name)
        level = f", compute capability {capability:.1f}" if capability is not None else ""
        say(f"  NVIDIA     {name}, {memory:.0f} GB{level}")
    # With more than one NVIDIA card, one is chosen (the most memory): the PyTorch build is
    # chosen for it, it is the card tested here, and this-pc.json records it for training.
    # One set by the person (CUDA_VISIBLE_DEVICES) is theirs: nothing is chosen then.
    chosen = chosen_nvidia(nvidia)
    index = chosen if len(nvidia) > 1 and "CUDA_VISIBLE_DEVICES" not in os.environ else None
    if index is not None:
        say(f"  Chosen     {nvidia[index][0]} (card {index}, the one with the most memory)")
    if not PYTHON_RANGE[0] <= version <= PYTHON_RANGE[1]:
        say()
        say(f"This is Python {version[0]}.{version[1]}; the trainer needs 3.11, 3.12 or 3.13.")
        say(f"Install Python 3.12, delete the .venv folder here, then run {SETUP} again.")
        return 1

    asked = args.torch != "auto"
    wanted = args.torch if asked else torch_build_for(nvidia, cards, capabilities=capabilities)
    if WINDOWS and wanted in LINUX_ONLY_BUILDS:
        say(f"The PyTorch build {wanted} exists for Linux only.")
        return 1
    if not args.check:
        say()
        installed = installed_torch()
        # The card that chose the build (torch_build_for takes the one with the most memory).
        biggest = nvidia[chosen][0] if chosen is not None else ""
        build = build_to_install(
            wanted, installed, asked=asked, capability=capabilities.get(biggest)
        )
        if build != wanted and wanted == "cpu":
            say(f"Keeping the PyTorch build that is here ({build}; it runs on the processor")
            say(f"too). {SETUP} --torch cpu would replace it.")
        elif build != wanted:
            say(f"Keeping the PyTorch build that is here ({build}, chosen by hand or by an")
            say(f"earlier setup). {SETUP} --torch {wanted} would replace it with the build")
            say("this setup chose for the graphics card found.")
        if not install(build, installed):
            return 1
    say()
    with on_card(index):
        facts = loaded()
    if facts is None:
        say("The trainer's packages are not installed (or do not load) in this folder yet.")
        if args.check:
            say(f"Run {SETUP} to install them.")
        return 1
    say(f"PyTorch      {facts['torch']}   tickgym {facts['tickgym']}   numpy {facts['numpy']}")

    amd = [name for name in cards if is_amd(name)]
    # "Available" is not enough: a tiny training step must run on the card (CARD_TRY).
    card_name = str(facts["card_name"]) if facts["card"] else ""
    with on_card(index):
        verdict, problem = card_check() if facts["card"] else (CARD_FAILS, "")
    # A card that could not be tested now (busy with a league, say) stays where the last
    # setup put the learner, if that was on this card: the card worked then.
    kept = verdict == CARD_UNCLEAR and learner_was_on(card_name)
    if facts["card"] and (verdict == CARD_WORKS or kept):
        learner, card = "here", card_name
        if kept:
            say(f"Learner      on the graphics card ({card}), kept from the last setup:")
            say(f"             a test step on it {problem}")
            say("             The card may be busy (a league training on it). To test it, stop")
            say(f"             training and run {SETUP} again.")
        else:
            say(f"Learner      on the graphics card ({card})")
    elif wsl_card_answers(args.wsl_distro):
        # The card itself, not the processor's built-in graphics ("AMD Radeon(TM) Graphics").
        learner = "wsl"
        card = next((name for name in amd if " RX " in f" {name.upper()} "), amd[-1] if amd else "")
        say(f"Learner      on the graphics card, through WSL ({args.wsl_distro})")
    elif verdict == CARD_UNCLEAR:
        learner, card = "none", ""
        say("Learner      on the processor: PyTorch sees the graphics card")
        say(f"             ({card_name}), but a test step on it {problem}")
        say("             The card may be busy (a league or a game using it): stop what")
        say(f"             uses it and run {SETUP} again to test the card.")
    else:
        learner, card = "none", ""
        if problem:
            say("Learner      on the processor: PyTorch sees the graphics card")
            say(f"             ({card_name}), but a test step on it {problem}")
        else:
            say("Learner      on the processor (PyTorch found no graphics card it can use)")
        if nvidia:
            say("             An NVIDIA card is there but PyTorch cannot use it: update the")
            say(f"             card's driver, or run {SETUP} --torch cu126 (older cards) or")
            say("             --torch cu130 (the newest).")
        elif amd and WINDOWS:
            say("             An AMD card works only through WSL, set up by hand: see README,")
            say("             'AMD graphics cards'. Training on the processor works meanwhile.")
        elif amd:
            say("             An AMD card is there but PyTorch cannot use it. See README,")
            say("             'Linux', for what to check. Training on the processor works")
            say("             meanwhile.")

    low, high = CARS_LIMITS
    cars = max(low, min(high, args.cars)) if args.cars else cars_for(cores, ram)
    say(f"Cars         {cars} at once proposed (one processor thread each)")
    if not facts.get("window", True):
        say("Panel        NOT ready: Python's window toolkit (Tk) is missing.")
        say("             On Linux Mint or Ubuntu:  sudo apt install python3-tk")
    tick = tick_answers()
    say("TICK         " + ("answers" if tick else "does NOT answer: start TICK before training"))
    if not tick:
        say(f"             Not installed yet? TICK's own page: {TICK_PAGE}")

    if not args.check:
        record = {
            "kind": "this_pc_v1", "gpu_learner": learner, "wsl_distro": args.wsl_distro,
            "cars": cars, "card": card,
        }  # fmt: skip
        if index is not None and learner == "here":
            record["cuda_index"] = index  # the card tested: training uses the same one
        fresh = THIS_PC_FILE.with_name(THIS_PC_FILE.name + ".new")
        fresh.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        fresh.replace(THIS_PC_FILE)
        say()
        say(f"Saved in {THIS_PC_FILE.name}. This PC is set up.")
        say(f"Next: start TICK, then open the control panel: {PANEL} (README, step 4).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
