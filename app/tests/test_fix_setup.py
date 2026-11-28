"""The setup's fixes of 27 November 2026 (code check items 14, 15, 16 and 83).

- 14: the graphics card is used only when a tiny training step runs on it (a card that is
  busy, so could not be tested, keeps what the last setup found); NVIDIA cards get their
  PyTorch build by compute capability; on Linux ROCm only for a separate Radeon card.
- 15: setting up again switches the PyTorch build when asked with --torch, or when the
  build here cannot serve the card found; a build chosen by hand stays otherwise.
- 16: on Windows the game's folder is in the Documents folder Windows names (often OneDrive).
- 83: a half-made or moved .venv is made again instead of failing every time.

Nothing here touches a graphics card: the card test runs against a stand-in ``torch``
package, and every other test replaces the calls that would ask the PC.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import game_folders

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"


def _load(name: str, file: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup() -> Any:
    return _load("pc_setup_fix", "pc_setup.py")


# ----------------------------------------------------------- 14: try the card, pick the build

# A stand-in for PyTorch, just enough for the setup's card test (CARD_TRY). ``GRAD`` is what
# the backward pass leaves in each entry of the gradient (128 is right); ``ERROR`` makes the
# card refuse the work with that error, as PyTorch does for a card its build has no code for
# or whose memory is full; ``CRASH`` ends the program without a word; ``AT_EXIT`` makes it
# end badly ("crash") or never end ("hang") only after the answer.
NO_KERNEL = (
    "CUDA error: no kernel image is available for execution on the device\\n"
    "CUDA kernel errors might be asynchronously reported at some other API call"
)
FAKE_TORCH = """
import atexit
import os
import time

GRAD = {grad}
ERROR = {error!r}
CRASH = {crash}
AT_EXIT = {at_exit!r}
_leaves = []


class _Cuda:
    @staticmethod
    def synchronize():
        pass


cuda = _Cuda()


class Tensor:
    def __init__(self, value):
        self.value = value
        self.grad = None

    def __matmul__(self, other):
        return Tensor(64.0)

    def relu(self):
        return self

    def sum(self):
        return self

    def backward(self):
        for leaf in _leaves:
            leaf.grad = Tensor(GRAD)

    def __eq__(self, other):
        return Tensor(1.0 if self.value == other else 0.0)

    __hash__ = None

    def all(self):
        return self

    def __bool__(self):
        return bool(self.value)


def ones(*shape, device=None, requires_grad=False):
    if device != "cuda":
        raise AssertionError("the test must ask for the card")
    if CRASH:
        os._exit(3)
    if ERROR:
        raise RuntimeError(ERROR)
    if AT_EXIT == "crash":
        atexit.register(os._exit, 139)
    if AT_EXIT == "hang":
        atexit.register(time.sleep, 600)
    tensor = Tensor(1.0)
    if requires_grad:
        _leaves.append(tensor)
    return tensor
"""


def _fake_torch(
    folder: Path,
    *,
    grad: float = 128.0,
    error: str = "",
    crash: bool = False,
    at_exit: str = "",
) -> Path:
    package = folder / "torch"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        FAKE_TORCH.format(grad=grad, error=error, crash=crash, at_exit=at_exit),
        encoding="utf-8",
    )
    return folder


def test_the_card_is_trusted_only_after_a_training_step_ran_on_it(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real test program, run by the real setup code, against a stand-in torch that comes
    # first on Python's path (the folder's name has a space and a non-English letter).
    works, fails, unclear = setup.CARD_WORKS, setup.CARD_FAILS, setup.CARD_UNCLEAR
    full = "CUDA out of memory. Tried to allocate 2.00 MiB (GPU 0; 1.95 GiB total capacity)"
    cublas = "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"
    cases = {
        "works": ({}, works, ""),
        "wrong": ({"grad": 0.0}, fails, "gave a wrong answer"),
        "fails": ({"error": NO_KERNEL}, fails, "failed: CUDA error: no kernel image is available"),
        "crash": ({"crash": True}, fails, "stopped without an answer"),
        "exit crash": ({"at_exit": "crash"}, works, ""),  # the step ran and answered: it counts
        # A card whose memory a league holds: it may well work, so it is not a failure.
        "full": ({"error": full}, unclear, "failed: CUDA out of memory"),
        "cublas": ({"error": cublas}, unclear, "failed: CUDA error: CUBLAS_STATUS_ALLOC_FAILED"),
    }
    for name, (options, verdict, said) in cases.items():
        folder = _fake_torch(tmp_path / f"fake {name} é", **options)
        monkeypatch.setenv("PYTHONPATH", str(folder))
        found, problem = setup.card_check()
        assert found == verdict, (name, found, problem)
        assert problem.startswith(said) if said else problem == "", (name, problem)
    # The step answers, then Python hangs while closing: the answer printed before the time
    # ran out counts (a short time here; the setup waits four minutes).
    monkeypatch.setattr(setup, "CARD_TRY_TIMEOUT_S", 15.0)
    folder = _fake_torch(tmp_path / "fake hang é", at_exit="hang")
    monkeypatch.setenv("PYTHONPATH", str(folder))
    assert setup.card_check() == (works, "")
    # The test program itself: a product, a backward pass, a wait for the card, a checked
    # answer, and an answer printed even if Python ends badly afterwards.
    for part in ("device='cuda'", ".backward()", "torch.cuda.synchronize()", "flush=True"):
        assert part in setup.CARD_TRY, part


def test_the_card_test_is_read_from_what_it_printed(
    setup: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: list[tuple[list[str], float]] = []

    def answer(text: str, code: int = 0, timed_out: bool = False) -> None:
        def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
            said.append((command, options["timeout"]))
            assert options["capture_output"] and options["creationflags"] == setup.NO_WINDOW
            printed = text.encode("utf-8") if text else None
            if timed_out:
                raise subprocess.TimeoutExpired(command, options["timeout"], output=printed)
            return subprocess.CompletedProcess(command, code, printed or b"", b"")

        monkeypatch.setattr(setup.subprocess, "run", run)

    works, fails, unclear = setup.CARD_WORKS, setup.CARD_FAILS, setup.CARD_UNCLEAR
    answer("some warning\ncard works\n")
    assert setup.card_check() == (works, "")
    command, timeout = said[-1]
    assert command == [sys.executable, "-c", setup.CARD_TRY]
    assert timeout == setup.CARD_TRY_TIMEOUT_S
    answer("card failed: HIP error: invalid device function\n")
    assert setup.card_check() == (fails, "failed: HIP error: invalid device function")
    answer("card gave a wrong answer\r\n")
    assert setup.card_check() == (fails, "gave a wrong answer")
    answer("", code=-11)  # a crash before any answer
    assert setup.card_check() == (fails, "stopped without an answer (PyTorch crashed)")
    answer("card works\n", code=-11)  # crashed while Python closed, after the answer
    assert setup.card_check() == (works, "")
    # The time ran out: what had been printed by then counts; with nothing, it is unclear.
    answer("card works\r\n", timed_out=True)
    assert setup.card_check() == (works, "")
    answer("card failed: CUDA error: no kernel image is available\n", timed_out=True)
    assert setup.card_check()[0] == fails
    answer("", timed_out=True)
    assert setup.card_check() == (unclear, "did not finish in 4 minutes")
    answer("card failed: HIP out of memory. Tried to allocate 20.00 MiB\n")
    assert setup.card_check() == (unclear, "failed: HIP out of memory. Tried to allocate 20.00 MiB")
    answer("card failed: CUDA error: all CUDA-capable devices are busy or unavailable\n")
    assert setup.card_check()[0] == unclear


def test_the_setup_says_when_the_card_failed_its_test_and_learns_on_the_processor(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    card = "NVIDIA GeForce MX250"
    installs: list[tuple[str, str | None]] = []
    monkeypatch.setattr(setup, "THIS_PC_FILE", tmp_path / "this-pc.json")
    monkeypatch.setattr(setup, "memory_gb", lambda: 16.0)
    monkeypatch.setattr(setup, "nvidia_cards", lambda: [(card, 2.0)])
    monkeypatch.setattr(setup, "nvidia_capabilities", lambda: {card: 6.1})
    monkeypatch.setattr(setup, "all_cards", lambda: [card, "Intel UHD Graphics 620"])
    monkeypatch.setattr(setup, "installed_torch", lambda: "2.9.1+cu128")
    monkeypatch.setattr(setup, "install", lambda b, i=None: installs.append((b, i)) or True)
    monkeypatch.setattr(setup, "wsl_card_answers", lambda _distro: False)
    monkeypatch.setattr(setup, "tick_answers", lambda: True)
    facts = {
        "torch": "2.9.1+cu126", "card": True, "card_name": card, "window": True,
        "tickgym": "1.1.0", "numpy": "2.3.4",
    }  # fmt: skip
    monkeypatch.setattr(setup, "loaded", lambda: dict(facts))
    no_kernel = "failed: CUDA error: no kernel image is available for execution on the device"
    monkeypatch.setattr(setup, "card_check", lambda: (setup.CARD_FAILS, no_kernel))

    assert setup.main([]) == 0
    # A Pascal laptop card (compute capability 6.1) gets the cu126 build, in place of the
    # cu128 one a first version of the setup gave it.
    assert installs == [("cu126", "2.9.1+cu128")]
    record = json.loads((tmp_path / "this-pc.json").read_text(encoding="utf-8"))
    assert record["gpu_learner"] == "none" and record["card"] == ""
    out = capsys.readouterr().out
    assert "compute capability 6.1" in out
    assert "PyTorch sees the graphics card" in out and no_kernel in out
    assert "An NVIDIA card is there but PyTorch cannot use it" in out

    # The same card once the step runs on it: the learner goes on the card.
    monkeypatch.setattr(setup, "card_check", lambda: (setup.CARD_WORKS, ""))
    assert setup.main([]) == 0
    record = json.loads((tmp_path / "this-pc.json").read_text(encoding="utf-8"))
    assert record["gpu_learner"] == "here" and record["card"] == card
    assert f"Learner      on the graphics card ({card})" in capsys.readouterr().out

    # No card PyTorch knows of: nothing is tried on any card.
    def never() -> tuple[str, str]:
        raise AssertionError("the card was tried without one")

    monkeypatch.setattr(setup, "card_check", never)
    monkeypatch.setattr(setup, "loaded", lambda: dict(facts, card=False, card_name=""))
    assert setup.main(["--check"]) == 0
    assert "found no graphics card it can use" in capsys.readouterr().out


def test_a_card_that_could_not_be_tested_keeps_what_the_last_setup_found(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Setup is run again while a league trains on a small card: the test step finds the
    # card's memory full. That card worked at the last setup, so the GPU leagues stay allowed.
    card = "NVIDIA GeForce GTX 1650"
    pc_file = tmp_path / "this-pc.json"
    monkeypatch.setattr(setup, "THIS_PC_FILE", pc_file)
    monkeypatch.setattr(setup, "memory_gb", lambda: 16.0)
    monkeypatch.setattr(setup, "nvidia_cards", lambda: [(card, 4.0)])
    monkeypatch.setattr(setup, "nvidia_capabilities", lambda: {card: 7.5})
    monkeypatch.setattr(setup, "all_cards", lambda: [card])
    monkeypatch.setattr(setup, "installed_torch", lambda: "2.9.1+cu128")
    monkeypatch.setattr(setup, "install", lambda build, installed=None: True)
    monkeypatch.setattr(setup, "wsl_card_answers", lambda _distro: False)
    monkeypatch.setattr(setup, "tick_answers", lambda: True)
    facts = {
        "torch": "2.9.1+cu128", "card": True, "card_name": card, "window": True,
        "tickgym": "1.1.0", "numpy": "2.3.4",
    }  # fmt: skip
    monkeypatch.setattr(setup, "loaded", lambda: dict(facts))
    full = "failed: CUDA out of memory. Tried to allocate 2.00 MiB (GPU 0; 3.81 GiB total)"
    monkeypatch.setattr(setup, "card_check", lambda: (setup.CARD_UNCLEAR, full))

    def last_setup(learner: str, on: str) -> None:
        record = {"kind": "this_pc_v1", "gpu_learner": learner, "cars": 4, "card": on}
        pc_file.write_text(json.dumps(record), encoding="utf-8")

    def setup_again() -> tuple[dict[str, Any], str]:
        assert setup.main([]) == 0
        return json.loads(pc_file.read_text(encoding="utf-8")), capsys.readouterr().out

    last_setup("here", card)
    record, out = setup_again()
    assert record["gpu_learner"] == "here" and record["card"] == card
    assert f"on the graphics card ({card}), kept from the last setup:" in out
    assert full in out and "may be busy" in out and f"run {setup.SETUP} again" in out
    # The same with a step that neither answered nor crashed in four minutes, and with the
    # name an early version of this-pc.json gave the learner on the card.
    monkeypatch.setattr(
        setup, "card_check", lambda: (setup.CARD_UNCLEAR, "did not finish in 4 minutes")
    )
    last_setup("windows", card)
    record, out = setup_again()
    assert record["gpu_learner"] == "here" and "did not finish in 4 minutes" in out

    # No earlier record of this card (another card, none, or the processor): the learner goes
    # on the processor, with words that say the card may be busy, not to change the driver.
    monkeypatch.setattr(setup, "card_check", lambda: (setup.CARD_UNCLEAR, full))
    for learner, on in (("here", "NVIDIA GeForce RTX 3060"), ("none", ""), ("", "")):
        if learner:
            last_setup(learner, on)
        else:
            pc_file.unlink()
        record, out = setup_again()
        assert record["gpu_learner"] == "none" and record["card"] == "", (learner, on)
        assert "but a test step on it " + full in out and "may be busy" in out
        assert "update the" not in out and "kept from the last setup" not in out
    pc_file.write_text("not json", encoding="utf-8")
    assert setup_again()[0]["gpu_learner"] == "none"

    # A clear failure is believed, whatever the last setup found.
    no_kernel = "failed: CUDA error: no kernel image is available for execution on the device"
    monkeypatch.setattr(setup, "card_check", lambda: (setup.CARD_FAILS, no_kernel))
    last_setup("here", card)
    record, out = setup_again()
    assert record["gpu_learner"] == "none" and no_kernel in out
    assert "An NVIDIA card is there but PyTorch cannot use it" in out and "busy" not in out


def test_nvidia_cards_get_their_build_by_compute_capability(
    setup: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    by_level = {
        "NVIDIA GeForce MX250": 6.1, "NVIDIA GeForce 940MX": 5.0, "Quadro M1200": 5.0,
        "Tesla V100-SXM2-16GB": 7.0, "NVIDIA GeForce GTX 1650": 7.5,
        "NVIDIA GeForce RTX 4070": 8.9, "NVIDIA GeForce RTX 5090": 12.0,
    }  # fmt: skip
    for name, level in by_level.items():
        wanted = "cu126" if level < 7.5 else "cu128"
        for linux in (False, True):
            build = setup.torch_build_for([(name, 4.0)], [name], linux=linux, capabilities=by_level)
            assert build == wanted, name
    # Where the driver does not tell the level, the name decides, and the laptop cards a
    # first version sent to cu128 now get cu126.
    for name in ("NVIDIA GeForce MX350", "NVIDIA GeForce MX130", "NVIDIA GeForce 940MX",
                 "Quadro M1000M", "NVIDIA GeForce GTX 1060 6GB", "NVIDIA TITAN Xp"):  # fmt: skip
        assert setup.torch_build_for([(name, 2.0)]) == "cu126", name
    for name in ("NVIDIA GeForce MX450", "NVIDIA GeForce GTX 1660 SUPER", "NVIDIA RTX A2000",
                 "NVIDIA GeForce RTX 3060 Laptop GPU", "NVIDIA TITAN RTX"):  # fmt: skip
        assert setup.torch_build_for([(name, 6.0)]) == "cu128", name
    # The card with the most memory decides, by its own level.
    both = [("NVIDIA GeForce GTX 1050", 2.0), ("NVIDIA GeForce RTX 3060", 12.0)]
    levels = {"NVIDIA GeForce GTX 1050": 6.1, "NVIDIA GeForce RTX 3060": 8.6}
    assert setup.torch_build_for(both, capabilities=levels) == "cu128"

    # The levels come from the driver's own tool; a tool too old to be asked gives none.
    monkeypatch.setattr(setup.shutil, "which", lambda _name: "nvidia-smi")
    asked: list[list[str]] = []

    def run(command: list[str], timeout: float = 30.0) -> tuple[int, str]:
        asked.append(command)
        return 0, "NVIDIA GeForce RTX 4070, 8.9\nNVIDIA GeForce MX250, 6.1\nOdd card, [N/A]"

    monkeypatch.setattr(setup, "run", run)
    levels = {"NVIDIA GeForce RTX 4070": 8.9, "NVIDIA GeForce MX250": 6.1}
    assert setup.nvidia_capabilities() == levels
    assert "--query-gpu=name,compute_cap" in asked[0]
    monkeypatch.setattr(setup, "run", lambda command, timeout=30.0: (6, "Field not valid"))
    assert setup.nvidia_capabilities() == {}
    monkeypatch.setattr(setup.shutil, "which", lambda _name: None)
    assert setup.nvidia_capabilities() == {}


def test_of_two_nvidia_cards_the_one_chosen_is_tested_recorded_and_trained_on(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_HERE, LEARNER_WSL, ThisPC

    small, card = "NVIDIA GeForce GT 1030", "NVIDIA GeForce RTX 4070"
    # The driver's tool gives each card's index (the PCI bus order, as CUDA counts with
    # CUDA_DEVICE_ORDER=PCI_BUS_ID); the list is in that order, whatever order it printed.
    monkeypatch.setattr(setup.shutil, "which", lambda _name: "nvidia-smi")
    asked: list[list[str]] = []

    def run(command: list[str], timeout: float = 30.0) -> tuple[int, str]:
        asked.append(command)
        return 0, f"1, {card}, 12282\n0, {small}, 2048"

    monkeypatch.setattr(setup, "run", run)
    two = setup.nvidia_cards()
    assert "--query-gpu=index,name,memory.total" in asked[0]
    assert [name for name, _memory in two] == [small, card] and setup.chosen_nvidia(two) == 1
    assert setup.chosen_nvidia([]) is None and setup.chosen_nvidia([(card, 8.0)]) == 0
    assert setup.chosen_nvidia([(small, 8.0), (card, 8.0)]) == 0  # the first of equal ones

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    pc_file = tmp_path / "this-pc.json"
    monkeypatch.setattr(setup, "THIS_PC_FILE", pc_file)
    monkeypatch.setattr(setup, "memory_gb", lambda: 16.0)
    monkeypatch.setattr(setup, "nvidia_capabilities", lambda: {small: 6.1, card: 8.9})
    monkeypatch.setattr(setup, "all_cards", lambda: [small, card])
    monkeypatch.setattr(setup, "installed_torch", lambda: "2.9.1+cu128")
    monkeypatch.setattr(setup, "install", lambda build, installed=None: True)
    monkeypatch.setattr(setup, "wsl_card_answers", lambda _distro: False)
    monkeypatch.setattr(setup, "tick_answers", lambda: True)
    seen: list[tuple[str, str | None, str | None]] = []

    def where(what: str) -> None:
        environ = os.environ
        seen.append((what, environ.get("CUDA_VISIBLE_DEVICES"), environ.get("CUDA_DEVICE_ORDER")))

    facts = {
        "torch": "2.9.1+cu128", "card": True, "card_name": card, "window": True,
        "tickgym": "1.1.0", "numpy": "2.3.4",
    }  # fmt: skip
    monkeypatch.setattr(setup, "loaded", lambda: where("probe") or dict(facts))
    monkeypatch.setattr(setup, "card_check", lambda: where("step") or (setup.CARD_WORKS, ""))

    # The build is chosen for the RTX 4070 (cu128, not the GT 1030's cu126); the probe and
    # the test step run on it alone; this-pc.json records it.
    assert setup.main([]) == 0
    assert seen == [("probe", "1", "PCI_BUS_ID"), ("step", "1", "PCI_BUS_ID")]
    assert "CUDA_VISIBLE_DEVICES" not in os.environ and "CUDA_DEVICE_ORDER" not in os.environ
    record = json.loads(pc_file.read_text(encoding="utf-8"))
    assert record["gpu_learner"] == "here" and record["card"] == card
    assert record["cuda_index"] == 1
    assert f"Chosen     {card} (card 1" in capsys.readouterr().out
    # Training uses the same card: train_forever puts it in its own environment, which the
    # learner and the cars it starts inherit (a learner started by hand does the same).
    pc = ThisPC.load(tmp_path)
    assert pc.cuda_index == 1 and pc.to_json()["cuda_index"] == 1
    wanted = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}
    assert pc.cuda_environment() == wanted
    environ: dict[str, str] = {"PATH": "x"}
    pc.use_card(environ)
    assert environ == {"PATH": "x", **wanted}
    mine = {"CUDA_VISIBLE_DEVICES": "0"}  # the person's own choice is left as it is
    pc.use_card(mine)
    assert mine == {"CUDA_VISIBLE_DEVICES": "0"}
    for tool in ("train_forever.py", "shared_learner.py"):
        assert ".use_card()" in (ROOT / "tools" / tool).read_text(encoding="utf-8"), tool

    # One card, a learner not on a card here, or a record made before: as before.
    monkeypatch.setattr(setup, "run", lambda command, timeout=30.0: (0, f"0, {card}, 12282"))
    seen.clear()
    assert setup.main([]) == 0
    assert seen == [("probe", None, None), ("step", None, None)]
    assert "cuda_index" not in json.loads(pc_file.read_text(encoding="utf-8"))
    one = ThisPC.load(tmp_path)
    assert one.cuda_index is None and one.cuda_environment() == {}
    assert ThisPC(gpu_learner=LEARNER_WSL, cuda_index=1).cuda_environment() == {}
    assert ThisPC(gpu_learner=LEARNER_HERE).cuda_environment() == {}
    assert "cuda_index" not in ThisPC(gpu_learner=LEARNER_HERE).to_json()
    for odd in (True, -1, "1", 1.0):
        pc_file.write_text(json.dumps({"gpu_learner": "here", "cuda_index": odd}), "utf-8")
        assert ThisPC.load(tmp_path).cuda_index is None, odd
    # A CUDA_VISIBLE_DEVICES the person set: theirs, so nothing is chosen or recorded.
    monkeypatch.setattr(setup, "run", run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    seen.clear()
    assert setup.main([]) == 0
    assert seen == [("probe", "0", None), ("step", "0", None)]
    assert "cuda_index" not in json.loads(pc_file.read_text(encoding="utf-8"))


def test_linux_gets_rocm_only_for_a_separate_radeon_card(setup: Any) -> None:
    separate = (
        "Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX] (rev c8)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Navi 23 [Radeon RX 6600/6600 XT/6600M] (rev c7)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Vega 20 [Radeon VII] (rev c1)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070/9070 XT]",
        "Advanced Micro Devices, Inc. [AMD/ATI] Ellesmere [Radeon RX 470/480/570/570X/580/580X/"
        "590] (rev e7)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Vega 10 XL/XT [Radeon RX Vega 56/64] (rev c1)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Aldebaran/MI200 [Instinct MI250X/MI250] (rev 01)",
        "AMD Radeon RX 7800 XT",
        # A card this Linux does not know by name yet is taken as a card, as before.
        "Advanced Micro Devices, Inc. [AMD/ATI] Device 7550 (rev c0)",
    )
    built_in = (
        "Advanced Micro Devices, Inc. [AMD/ATI] Rembrandt [Radeon 680M] (rev c8)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Cezanne [Radeon Vega Series / Radeon Vega "
        "Mobile Series] (rev c5)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Phoenix1 (rev c4)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Raphael (rev c3)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Granite Ridge [Radeon Graphics] (rev c1)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Renoir (rev d1)",
        # Built in although lspci's name says "RX" (Ryzen 4000U and 5000U laptops).
        "Advanced Micro Devices, Inc. [AMD/ATI] Renoir [Radeon RX Vega 6 (Ryzen 4000/5000 "
        "Mobile Series)] (rev c2)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Raven Ridge [Radeon Vega Series / Radeon Vega "
        "Mobile Series] (rev c4)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Strix [Radeon 880M / 890M] (rev c1)",
        "AMD Radeon(TM) Graphics",
    )
    for name in separate:
        assert setup.is_separate_amd(name), name
        assert setup.torch_build_for([], [name], linux=True) == "rocm6.4", name
        assert setup.torch_build_for([], [name], linux=False) == "cpu", name
    for name in built_in:
        assert setup.is_amd(name) and not setup.is_separate_amd(name), name
        assert setup.torch_build_for([], [name], linux=True) == "cpu", name
    # A laptop with built-in AMD graphics and a separate Radeon card: ROCm for the card.
    assert setup.torch_build_for([], [built_in[0], separate[1]], linux=True) == "rocm6.4"
    assert not setup.is_separate_amd("Intel Corporation UHD Graphics 770")
    assert not setup.is_separate_amd("NVIDIA Corporation GA106M [GeForce RTX 3060 Mobile]")


# --------------------------------------------------------- 15: switching the PyTorch build


def test_another_installed_build_is_replaced_by_naming_the_label(setup: Any) -> None:
    version = setup.TORCH_VERSION
    assert setup.torch_label("2.9.1+cu128") == "cu128"
    assert setup.torch_label("2.9.1") == "" and setup.torch_label(None) == ""
    # A first install asks as before, and so does one where the same build is here.
    assert setup.torch_requirement("cu128", None) == f"torch=={version}"
    assert setup.torch_requirement("cu128", f"{version}+cu128") == f"torch=={version}"
    assert setup.torch_requirement("cu128", "2.8.0+cu128") == f"torch=={version}"  # an upgrade
    # Another build is here: only the build named with its label satisfies pip.
    assert setup.torch_requirement("cu126", f"{version}+cu128") == f"torch=={version}+cu126"
    assert setup.torch_requirement("cu128", f"{version}+cpu") == f"torch=={version}+cu128"
    assert setup.torch_requirement("cpu", version) == f"torch=={version}+cpu"


def test_the_build_chosen_replaces_the_one_here_only_when_that_cannot_serve_the_card(
    setup: Any,
) -> None:
    pick = setup.build_to_install
    # Asked for with --torch: always that build.
    assert pick("cu126", "2.9.1+cu128", asked=True) == "cu126"
    assert pick("cu130", "2.9.1+cu128", asked=True, capability=8.9) == "cu130"
    assert pick("cpu", "2.9.1+cu128", asked=True) == "cpu"
    # Chosen by the card found: a card added (or its driver installed) since the last setup.
    assert pick("cu128", "2.9.1+cpu", asked=False) == "cu128"
    assert pick("rocm6.4", "2.9.1+cpu", asked=False) == "rocm6.4"
    assert pick("cu128", None, asked=False) == "cu128"
    assert pick("cu128", "2.9.1", asked=False) == "cu128"  # a build of no known label
    # ... or a card the build here has no code for: a card below compute capability 7.5 on
    # cu128 or cu130 (what an earlier version gave the MX and GTX 10 laptop cards), and an
    # RTX 50 series card (12.0) on cu126.
    assert pick("cu126", "2.9.1+cu128", asked=False) == "cu126"
    assert pick("cu126", "2.9.1+cu130", asked=False, capability=6.1) == "cu126"
    assert pick("cu128", "2.9.1+cu126", asked=False, capability=12.0) == "cu128"
    # Any other card build here is kept: it may have been chosen with --torch, and a plain
    # setup again (after an update, or "Set up again") must not undo that.
    assert pick("cu128", "2.9.1+cu130", asked=False, capability=8.9) == "cu130"
    assert pick("cu128", "2.9.1+cu130", asked=False) == "cu130"
    assert pick("cu128", "2.9.1+cu126", asked=False, capability=8.6) == "cu126"
    assert pick("cu128", "2.9.1+cu126", asked=False) == "cu126"  # the driver did not tell
    assert pick("rocm6.4", "2.9.1+rocm6.3", asked=False) == "rocm6.3"
    assert pick("cu128", "2.9.1+rocm6.4", asked=False) == "rocm6.4"
    assert pick("rocm6.4", "2.9.1+cu128", asked=False) == "cu128"
    # ... also when no card is found (a driver being updated).
    assert pick("cpu", "2.9.1+cu128", asked=False) == "cu128"
    assert pick("cpu", "2.9.1+rocm6.4", asked=False) == "rocm6.4"
    # The build that is here, or none.
    assert pick("cu128", "2.9.1+cu128", asked=False, capability=8.9) == "cu128"
    assert pick("cpu", "2.9.1+cpu", asked=False) == "cpu"
    assert pick("cpu", "2.9.1", asked=False) == "cpu"
    assert pick("cpu", None, asked=False) == "cpu"


def test_install_asks_pip_for_the_label_when_switching(
    setup: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    starter = _starter()
    calls: list[list[str]] = []
    monkeypatch.setattr(setup.subprocess, "call", lambda command: calls.append(command) or 0)
    assert setup.install("cu126", "2.9.1+cu128")
    torch = calls[-1]
    assert torch[:4] == [sys.executable, "-m", "pip", "install"]
    assert "torch==2.9.1+cu126" in torch
    assert torch[torch.index("--index-url") + 1] == setup.TORCH_INDEX + "cu126"
    said = capsys.readouterr().out.splitlines()
    line = next(text for text in said if text.startswith("Installing PyTorch"))
    assert "cu126, in place of 2.9.1+cu128" in line
    # The starter's bar still knows the line.
    assert starter.step_for_line(line, "packages") == "pytorch"
    # A first install asks as it always did.
    calls.clear()
    assert setup.install("cu128", None)
    assert "torch==2.9.1" in calls[-1] and not any("+" in part for part in calls[-1])
    first = next(t for t in capsys.readouterr().out.splitlines() if t.startswith("Installing Py"))
    assert first == "Installing PyTorch 2.9.1 (cu128; a download of several GB) ..."
    # A failed download says so and stops.
    monkeypatch.setattr(setup.subprocess, "call", lambda command: 1)
    assert not setup.install("cu128", None)


def test_the_setup_switches_when_asked_and_keeps_a_card_build_when_no_card_is_found(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    installs: list[tuple[str, str | None]] = []
    read_installed = setup.installed_torch
    monkeypatch.setattr(setup, "THIS_PC_FILE", tmp_path / "this-pc.json")
    monkeypatch.setattr(setup, "memory_gb", lambda: 16.0)
    monkeypatch.setattr(setup, "nvidia_cards", lambda: [])
    monkeypatch.setattr(setup, "nvidia_capabilities", lambda: {})
    monkeypatch.setattr(setup, "all_cards", lambda: [])
    monkeypatch.setattr(setup, "installed_torch", lambda: "2.9.1+cu128")
    monkeypatch.setattr(setup, "install", lambda b, i=None: installs.append((b, i)) or True)
    monkeypatch.setattr(setup, "loaded", lambda: None)  # stop after the install
    assert setup.main(["--torch", "cu126"]) == 1
    assert installs[-1] == ("cu126", "2.9.1+cu128")
    assert "Keeping" not in capsys.readouterr().out
    # The card's driver is being updated, so no card is found: the cu128 build stays.
    assert setup.main([]) == 1
    assert installs[-1] == ("cu128", "2.9.1+cu128")
    out = capsys.readouterr().out
    assert "Keeping the PyTorch build that is here (cu128" in out
    assert f"{setup.SETUP} --torch cpu would replace it" in out

    # A build chosen by hand (cu130 for a new card, cu126 for an older driver) stays when
    # setup is run again without --torch, as after an update.
    # (Of two cards, the one with the most memory chooses, by its own compute capability.)
    card, small = "NVIDIA GeForce RTX 4070", "NVIDIA GeForce GT 1030"
    monkeypatch.setattr(setup, "nvidia_cards", lambda: [(small, 2.0), (card, 12.0)])
    monkeypatch.setattr(setup, "nvidia_capabilities", lambda: {small: 6.1, card: 8.9})
    for chosen in ("cu130", "cu126"):
        monkeypatch.setattr(setup, "installed_torch", lambda chosen=chosen: f"2.9.1+{chosen}")
        assert setup.main([]) == 1
        assert installs[-1] == (chosen, f"2.9.1+{chosen}")
        out = capsys.readouterr().out
        assert f"Keeping the PyTorch build that is here ({chosen}, chosen by hand" in out
        assert f"{setup.SETUP} --torch cu128 would replace it" in out
    # An RTX 50 series card (compute capability 12.0): cu126 has no code for it.
    monkeypatch.setattr(setup, "nvidia_capabilities", lambda: {small: 6.1, card: 12.0})
    assert setup.main([]) == 1
    assert installs[-1] == ("cu128", "2.9.1+cu126")
    assert "Keeping" not in capsys.readouterr().out
    # The version installed is read from pip's records, without loading PyTorch.
    asked: list[str] = []
    monkeypatch.setattr(setup.metadata, "version", lambda name: asked.append(name) or "2.9.1+cu130")
    assert read_installed() == "2.9.1+cu130" and asked == ["torch"]

    def missing(name: str) -> str:
        raise setup.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(setup.metadata, "version", missing)
    assert read_installed() is None


# ----------------------------------------------------------- 16: the real Documents folder


def test_windows_documents_is_where_windows_says_else_in_the_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    moved = tmp_path / "OneDrive - Ünïversity" / "Documents"
    (home / "Documents").mkdir(parents=True)
    moved.mkdir(parents=True)
    # Nothing has a Trackmania folder yet: where Windows says, else the home's.
    assert game_folders.windows_documents(home, moved) == moved
    assert game_folders.windows_documents(home, None) == home / "Documents"
    # Only the home's has one (Documents moved after the game made its folder): that one.
    (home / "Documents" / "Trackmania").mkdir()
    assert game_folders.windows_documents(home, moved) == home / "Documents"
    # Both have one: the game uses the folder Windows names.
    (moved / "Trackmania").mkdir()
    assert game_folders.windows_documents(home, moved) == moved


def test_the_game_folders_ask_windows_for_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = tmp_path / "OneDrive" / "Documents"
    (moved / "Trackmania").mkdir(parents=True)
    monkeypatch.setattr(game_folders, "known_documents", lambda: moved)
    found = game_folders.game_folders(windows=True, environ={"PROGRAMDATA": str(tmp_path)})
    assert found.documents == moved / "Trackmania"
    assert found.maps == moved / "Trackmania" / "Maps"
    assert found.autosaves == moved / "Trackmania" / "Replays" / "Autosaves"
    assert found.cache == tmp_path / "Trackmania" / "Cache"
    # Windows does not say: the home's Documents, as before.
    monkeypatch.setattr(game_folders, "known_documents", lambda: None)
    found = game_folders.game_folders(windows=True, environ={})
    assert found.documents == Path.home() / "Documents" / "Trackmania"
    # A home given by the caller is looked in as it is (Windows answers for the player's own).
    monkeypatch.setattr(game_folders, "known_documents", lambda: moved)
    found = game_folders.game_folders(windows=True, home=tmp_path / "other", environ={})
    assert found.documents == tmp_path / "other" / "Documents" / "Trackmania"


def test_a_documents_folder_that_cannot_be_looked_in_still_gives_the_game_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Documents on a network share that cannot be reached or refuses the sign-in: Python
    # 3.11 to 3.13 raise there instead of saying "no", so the look is guarded.
    share = Path(r"\\school-server\home\student\Documents") if WINDOWS else tmp_path / "share"
    home = tmp_path / "home"
    real_is_dir = Path.is_dir
    looked: list[Path] = []

    def is_dir(path: Path) -> bool:
        looked.append(path)
        if share in path.parents:
            raise PermissionError(13, "Access is denied", str(path))
        return real_is_dir(path)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    monkeypatch.setattr(Path, "home", lambda: home)  # the player's home, for game_folders()
    monkeypatch.setattr(game_folders, "known_documents", lambda: share)
    # Neither can be looked in or has the game's folder: the one Windows names, as a path.
    found = game_folders.game_folders(windows=True, environ={})
    assert found.documents == share / "Trackmania" and found.openplanet == home / "OpenplanetNext"
    assert share / "Trackmania" in looked
    assert game_folders.windows_documents(home, share) == share
    # The home's has it: that one.
    (home / "Documents" / "Trackmania").mkdir(parents=True)
    assert game_folders.windows_documents(home, share) == home / "Documents"
    assert game_folders.game_folders(windows=True, environ={}).maps == (
        home / "Documents" / "Trackmania" / "Maps"
    )
    # Only one place it can be: the disk is not looked at at all.
    looked.clear()
    assert game_folders.windows_documents(home, None) == home / "Documents"
    assert game_folders.windows_documents(home, home / "Documents") == home / "Documents"
    assert looked == []


def test_windows_is_really_asked_for_the_documents_folder() -> None:
    found = game_folders.known_documents()
    if not WINDOWS:
        assert found is None
        return
    # This PC's own answer: a folder that exists (it only reads where Documents is).
    assert found is not None and found.is_absolute() and found.is_dir()


# -------------------------------------------------------------- 83: a .venv that does not work


def test_setup_cmd_remakes_an_environment_whose_python_has_no_pip() -> None:
    raw = (ROOT / "SETUP.cmd").read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") and all(byte < 128 for byte in raw)
    text = raw.decode("ascii")
    assert 'if exist ".venv\\Scripts\\python.exe" goto have_venv' not in text
    only = text.index("if defined ONLY_PYTHON goto want_python")
    check = text.index('".venv\\Scripts\\python.exe" -I -c "import pip" >nul 2>nul')
    reuse = text.index('if "%ERRORLEVEL%"=="0" goto have_venv')
    remove = text.index('rmdir /s /q ".venv"')
    left = text.index('if exist ".venv" (')
    make = text.index(":want_python")
    # --python-only skips it all; the environment is reused only after pip answered; a
    # broken one is deleted (or the setup stops in words if it cannot be) before the new one.
    assert only < check < reuse < remove < left < make
    assert text.count("goto have_venv") == 1  # the only way to the old environment
    assert "exit /b 1" in text[left:make]
    assert text.index(":have_venv") > text.index(":check_venv") > make


def _venv_home() -> str | None:
    """The folder of the Python this test's own environment was made from (its pyvenv.cfg's
    "home"); None when the tests do not run in such an environment."""

    if sys.prefix == sys.base_prefix:
        return None
    try:
        text = (Path(sys.prefix) / "pyvenv.cfg").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "home" and value.strip():
            return value.strip()
    return None


@pytest.mark.skipif(not WINDOWS, reason="SETUP.cmd runs on Windows")
def test_setup_cmd_really_remakes_a_moved_or_half_made_environment(tmp_path: Path) -> None:
    # A copy of SETUP.cmd in a folder of its own (a space and a non-English letter in its
    # name), run by cmd. Each .venv is a copy of this test's own environment's start file
    # (Scripts\python.exe, which starts the Python its pyvenv.cfg names) with a pyvenv.cfg:
    # one whose Python is in a folder that is gone (the trainer's folder was moved), one with
    # no pip (its making was cut short), and one with a stand-in pip. The setup it starts is
    # a stand-in, and no Python is found to make a new environment with, so nothing is
    # fetched, made or installed.
    launcher = Path(sys.executable)
    home = _venv_home()
    if home is None or launcher.parent.name.lower() != "scripts":
        pytest.skip("the tests do not run in a Python environment (.venv) to copy from")
    folder = tmp_path / "trainer folder é"
    (folder / "tools").mkdir(parents=True)
    shutil.copyfile(ROOT / "SETUP.cmd", folder / "SETUP.cmd")
    (folder / "tools" / "pc_setup.py").write_text('print("stand-in setup ran")\n', "ascii")
    system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    env = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("PYTHON", "__PYVENV"))
    }  # fmt: skip
    # Two guards against fetching Python: the folder's own Python is not wanted
    # (TMRL_SYSTEM_PYTHON), and this is not a processor it exists for. A PATH of Windows' own
    # programs has no Python to make a new environment with.
    env.update(TMRL_SYSTEM_PYTHON="1", PROCESSOR_ARCHITECTURE="x86", PATH=str(system))

    def make_venv(python_home: str, *, pip: bool) -> None:
        venv = folder / ".venv"
        if venv.exists():
            shutil.rmtree(venv)
        (venv / "Scripts").mkdir(parents=True)
        shutil.copyfile(launcher, venv / "Scripts" / "python.exe")
        (venv / "pyvenv.cfg").write_text(
            f"home = {python_home}\ninclude-system-site-packages = false\n"
            f"version = {sys.version.split()[0]}\n",
            encoding="utf-8",
        )
        if pip:
            (venv / "Lib" / "site-packages" / "pip").mkdir(parents=True)
            (venv / "Lib" / "site-packages" / "pip" / "__init__.py").write_text("", "ascii")

    def setup_cmd(*options: str) -> tuple[int, str]:
        done = subprocess.run(
            [str(system / "cmd.exe"), "/d", "/c", ".\\SETUP.cmd", *options], cwd=folder,
            env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,  # type: ignore[attr-defined]
        )  # fmt: skip
        return done.returncode, (done.stdout + done.stderr).decode("ascii", errors="replace")

    remade = "This folder's Python environment (.venv) does not work"
    no_python = "No Python was found on this PC either."
    # The trainer's folder was moved: the environment's Python is no longer there. It is
    # deleted, and the setup goes on to make a new one (here it finds no Python to make it).
    make_venv(str(tmp_path / "a Python that is gone"), pip=True)
    # (--python-only, which the AI Trainer window uses, does not look at the environment.)
    code, out = setup_cmd("--python-only")
    assert code == 1 and remade not in out and (folder / ".venv").exists(), out
    code, out = setup_cmd()
    assert code == 1 and remade in out and no_python in out, out
    assert not (folder / ".venv").exists() and "stand-in setup ran" not in out
    # Its making was cut short: no pip. The same.
    make_venv(home, pip=False)
    code, out = setup_cmd()
    assert code == 1 and remade in out and no_python in out, out
    assert not (folder / ".venv").exists()
    # One that works is used as it is, and the setup runs in it.
    make_venv(home, pip=True)
    code, out = setup_cmd()
    assert code == 0 and remade not in out and "stand-in setup ran" in out, out
    assert (folder / ".venv" / "Scripts" / "python.exe").is_file()


def _posix_bash() -> str | None:
    """A bash that runs here (Git's on Windows, never WSL's: that would run inside Linux).
    On Windows Git's folder is found from git on the PATH (Git\\cmd\\git.exe or
    Git\\mingw64\\bin\\git.exe), else in the folders Git for Windows installs to."""

    if not WINDOWS:
        return shutil.which("bash")
    roots: list[Path] = []
    git = shutil.which("git")
    if git is not None:
        roots += list(Path(git).parents)[1:3]
    for variable in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(variable):
            roots.append(Path(os.environ[variable]) / "Git")
    if os.environ.get("LOCALAPPDATA"):
        roots.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Git")
    for root in roots:
        for bash in (root / "bin" / "bash.exe", root / "usr" / "bin" / "bash.exe"):
            if bash.is_file():
                return str(bash)
    return None


HEALTHY = """#!/usr/bin/env bash
# A stand-in for the environment's Python: pip answers; the setup itself only says it ran.
if [ "$1" = "tools/pc_setup.py" ]; then
  echo "stand-in setup ran"
fi
exit 0
"""
BROKEN = "#!/usr/bin/env bash\nexit 1\n"  # no pip, or a Python that is no longer there
MAKER = """#!/usr/bin/env bash
# A stand-in for the system's Python: "-m venv DIR" makes a working environment.
if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
  mkdir -p "$3/bin" && cp "$(dirname "$0")/healthy" "$3/bin/python" && chmod +x "$3/bin/python"
  exit $?
fi
exit 1
"""


def _script(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("ascii"))
    path.chmod(0o755)


def test_setup_sh_remakes_an_environment_whose_python_has_no_pip(tmp_path: Path) -> None:
    text = (ROOT / "setup.sh").read_text(encoding="ascii")
    check = text.index('.venv/bin/python -I -c "import pip"')
    assert text.index('if [ "${1:-}" = "--python-only" ]; then') < check
    assert check < text.index("rm -rf .venv") < text.index('"$py" -m venv .venv')
    bash = _posix_bash()
    if bash is None:
        pytest.skip("no bash to run setup.sh with on this PC")
    # A copy of setup.sh in a folder of its own, with stand-ins for every Python it could
    # start: the system's own Python is used (TMRL_SYSTEM_PYTHON), so nothing is fetched.
    folder = tmp_path / "trainer folder é"
    folder.mkdir()
    shutil.copyfile(ROOT / "setup.sh", folder / "setup.sh")
    tools = tmp_path / "stand-ins"
    _script(tools / "healthy", HEALTHY)
    _script(tools / "python3.12", MAKER)
    env = dict(os.environ, TMRL_SYSTEM_PYTHON="1")
    env["PATH"] = str(tools) + os.pathsep + env.get("PATH", "")

    def setup_sh() -> str:
        done = subprocess.run(
            [bash, "setup.sh"], cwd=folder, env=env, capture_output=True, timeout=120, check=False
        )
        out = done.stdout.decode("utf-8", errors="replace")
        assert done.returncode == 0, out + done.stderr.decode("utf-8", errors="replace")
        return out

    remade = "does not work"
    making = "Making this folder's own Python environment (.venv) ..."
    # A half-made environment (its Python has no pip) is deleted and made again.
    _script(folder / ".venv" / "bin" / "python", BROKEN)
    (folder / ".venv" / "leftover").write_text("x", encoding="ascii")
    out = setup_sh()
    assert remade in out and making in out and "stand-in setup ran" in out
    assert not (folder / ".venv" / "leftover").exists()
    # One that works is used as it is.
    out = setup_sh()
    assert remade not in out and making not in out and "stand-in setup ran" in out
    # A .venv folder with no Python in it at all is made again too.
    shutil.rmtree(folder / ".venv")
    (folder / ".venv").mkdir()
    out = setup_sh()
    assert remade in out and making in out and "stand-in setup ran" in out


def test_setup_says_so_when_its_python_has_no_pip(
    setup: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(
        setup.importlib.util, "find_spec", lambda name, *a: None if name == "pip" else real(name)
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(setup.subprocess, "call", lambda command: calls.append(command) or 0)
    assert setup.install("cu128", None) is False
    assert calls == []  # nothing was tried with a pip that is not there
    out = capsys.readouterr().out
    assert "has no pip" in out and "internet" not in out
    assert f"Run {setup.SETUP} again" in out


def test_the_new_setup_lines_do_not_move_the_starters_bar() -> None:
    starter = _starter()
    for line in (
        "This folder's Python environment (.venv) does not work (its making was cut short, or",
        "the folder was moved), so it is made again ...",
        "Keeping the PyTorch build that is here (cu128; it runs on the processor",
        "too). SETUP.cmd --torch cpu would replace it.",
        "Keeping the PyTorch build that is here (cu130, chosen by hand or by an",
        "earlier setup). SETUP.cmd --torch cu128 would replace it with the build",
        "this setup chose for the graphics card found.",
        "Learner      on the processor: PyTorch sees the graphics card",
        "Learner      on the graphics card (NVIDIA GeForce GTX 1650), kept from the last setup:",
        "             a test step on it failed: CUDA out of memory. Tried to allocate 2.00 MiB",
        "             The card may be busy (a league training on it). To test it, stop",
        "             training and run SETUP.cmd again.",
        "             The card may be busy (a league or a game using it): stop what",
        "             uses it and run SETUP.cmd again to test the card.",
        "  NVIDIA     NVIDIA GeForce MX250, 2 GB, compute capability 6.1",
    ):
        for step in ("look", "packages", "pytorch", "try"):
            assert starter.step_for_line(line, step) == "", (line, step)


def _starter() -> Any:
    pytest.importorskip("tkinter")
    return _load("starter_fix_setup", "starter.py")
