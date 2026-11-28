"""A PC's own record (this-pc.json): where the learner runs and what a first league is."""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import this_pc
from tmrl_speedrun.forever_league import SharedLearnerSpec
from tmrl_speedrun.this_pc import ThisPC

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"


def _load(name: str, file: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_without_a_record_the_pc_is_taken_as_the_system_suggests(tmp_path: Path) -> None:
    pc = ThisPC.load(tmp_path)
    assert pc == ThisPC() and pc.found is False
    # Windows: the PC the trainer was built on (its card is reached through WSL).
    # Linux: the learner starts right where the trainer runs.
    assert pc.gpu_learner == (this_pc.LEARNER_WSL if WINDOWS else this_pc.LEARNER_HERE)
    assert pc.wsl_distro == "Ubuntu-24.04" and pc.has_gpu_learner and pc.cars is None
    # Anything unreadable is the same as no record.
    (tmp_path / this_pc.FILE_NAME).write_text("not json", encoding="utf-8")
    assert ThisPC.load(tmp_path) == ThisPC()
    (tmp_path / this_pc.FILE_NAME).write_text("[1, 2]", encoding="utf-8")
    assert ThisPC.load(tmp_path) == ThisPC()
    assert this_pc.launcher("SETUP") == ("SETUP.cmd" if WINDOWS else "bash setup.sh")
    assert this_pc.launcher("STOP_FOREVER") == ("STOP_FOREVER.cmd" if WINDOWS else "bash stop.sh")


def test_a_record_is_written_and_read_back_and_bad_values_are_put_right(tmp_path: Path) -> None:
    pc = ThisPC(gpu_learner=this_pc.LEARNER_HERE, cars=6, card="NVIDIA GeForce RTX 4070")
    file = pc.write(tmp_path)
    assert file.name == this_pc.FILE_NAME and "found" not in json.loads(file.read_text("utf-8"))
    read = ThisPC.load(tmp_path)
    assert read == dataclasses.replace(pc, found=True)
    assert "the graphics card [NVIDIA GeForce RTX 4070], 6 cars" in read.describe()
    file.write_text(
        json.dumps({"gpu_learner": "moon", "wsl_distro": " ", "cars": 99, "card": 5}), "utf-8"
    )
    odd = ThisPC.load(tmp_path)
    assert odd.gpu_learner == this_pc.DEFAULT_LEARNER and odd.wsl_distro == "Ubuntu-24.04"
    assert odd.cars == 16 and odd.card == "" and odd.found
    file.write_text(json.dumps({"gpu_learner": "none", "cars": True}), "utf-8")
    none = ThisPC.load(tmp_path)
    assert not none.has_gpu_learner and none.cars is None
    assert "the processor" in none.describe()
    # The name a first version of the setup wrote still means "where the trainer runs".
    file.write_text(json.dumps({"gpu_learner": "windows"}), "utf-8")
    assert ThisPC.load(tmp_path).gpu_learner == this_pc.LEARNER_HERE
    # A record that says WSL is only believed on Windows.
    file.write_text(json.dumps({"gpu_learner": "wsl"}), "utf-8")
    assert ThisPC.load(tmp_path).gpu_learner == (
        this_pc.LEARNER_WSL if WINDOWS else this_pc.LEARNER_HERE
    )


def test_the_gpu_learner_starts_where_this_pc_has_its_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    tool = _load("train_forever_this_pc", "train_forever.py")
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    args = tool.build_parser().parse_args(
        [
            "train", "--run-name", "gpu", "--league-members", "4", "--backend", "tickgym",
            "--map", str(map_file), "--fresh", "--shared-learner", "cuda",
        ]
    )  # fmt: skip
    league = tool.create_league(runs / "gpu", args)
    shared = league.shared_learner
    assert isinstance(shared, SharedLearnerSpec) and shared.device == "cuda"

    if WINDOWS:
        # As on the first PC: through WSL, with the folders as WSL sees them.
        monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=this_pc.LEARNER_WSL))
        command = tool.shared_learner_command(runs / "gpu", league, None, None)
        assert command[:2] == ["wsl.exe", "-d"]
        assert command[command.index("--run") + 1][:5] == "/mnt/"
        tool.check_gpu_learner(shared)

    # A card PyTorch uses from where the trainer runs: the learner is a process next to the
    # cars (an NVIDIA card on Windows; any supported card on Linux).
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=this_pc.LEARNER_HERE))
    command = tool.shared_learner_command(runs / "gpu", league, None, map_file)
    assert command[0] == sys.executable and command[2].endswith("shared_learner.py")
    assert command[command.index("--run") + 1] == str(runs / "gpu")
    assert command[command.index("--device") + 1] == "cuda"
    assert command[-2:] == ["--source", str(map_file)]
    tool.check_gpu_learner(shared)

    # No card: a GPU league is refused in words, before any car starts; others are not.
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=this_pc.LEARNER_NONE))
    with pytest.raises(SystemExit, match="no graphics card"):
        tool.check_gpu_learner(shared)
    tool.check_gpu_learner(dataclasses.replace(shared, device="cpu"))
    tool.check_gpu_learner(None)
    on_cpu = dataclasses.replace(league, shared_learner=dataclasses.replace(shared, device="cpu"))
    assert tool.shared_learner_command(runs / "gpu", on_cpu, None, None)[0] == sys.executable


def test_a_run_is_locked_against_a_second_trainer_on_every_system(tmp_path: Path) -> None:
    from tmrl_speedrun.file_lock import try_lock, unlock

    path = tmp_path / "run.lock"
    with path.open("a+b") as first, path.open("a+b") as second:
        assert try_lock(first) is True
        assert try_lock(second) is False  # held by the other handle
        unlock(first)
        assert try_lock(second) is True
        unlock(second)
    # The league's board uses the same lock, and gives up in words when it cannot get it.
    from tmrl_speedrun import forever_league as league

    board = tmp_path / "board.lock"
    with league._locked(board), pytest.raises(league.LeagueError, match="could not lock"):  # noqa: SIM117
        with league._locked(board, timeout_s=0.2):
            pass
    with league._locked(board, timeout_s=0.2):
        pass
    # The trainer refuses a run that is already in use, and takes it once it is free.
    pytest.importorskip("torch")
    tool = _load("train_forever_locks", "train_forever.py")
    held = tool.acquire_run_lock(tmp_path / "run")
    with pytest.raises(SystemExit, match="already training or playing"):
        tool.acquire_run_lock(tmp_path / "run")
    held.close()
    tool.acquire_run_lock(tmp_path / "run").close()


def test_a_map_is_sent_to_tick_itself_where_tick_cannot_read_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tickgym = pytest.importorskip("tickgym")
    from tmrl_speedrun import tick_maps

    map_file = tmp_path / "some.Map.Gbx"
    map_file.write_bytes(b"map bytes")

    class Client:
        def __init__(self, code: str | None) -> None:
            self.code, self.calls = code, []

        def open_map(self, path: Any) -> str:
            self.calls.append(("path", Path(path)))
            if self.code is not None:
                status = 0 if self.code == "unreachable" else 400
                raise tickgym.TickError(status, self.code, "refused")
            return "by path"

        def open_map_bytes(self, data: bytes) -> str:
            self.calls.append(("bytes", data))
            return "by bytes"

    # TICK reads the path: nothing else is tried, on any system.
    for windows in (True, False):
        monkeypatch.setattr(tick_maps, "WINDOWS", windows)
        client = Client(None)
        assert tick_maps.open_gym_map(client, map_file) == "by path"
        assert client.calls == [("path", map_file)]
    # Off Windows a refused path is followed by the file itself.
    monkeypatch.setattr(tick_maps, "WINDOWS", False)
    client = Client("not_found")
    assert tick_maps.open_gym_map(client, map_file) == "by bytes"
    assert client.calls == [("path", map_file), ("bytes", b"map bytes")]
    # TICK not running is said as it is, without a second try.
    client = Client("unreachable")
    with pytest.raises(tickgym.TickError):
        tick_maps.open_gym_map(client, map_file)
    assert len(client.calls) == 1
    # On Windows a refusal stays a refusal, as it always was.
    monkeypatch.setattr(tick_maps, "WINDOWS", True)
    client = Client("not_found")
    with pytest.raises(tickgym.TickError):
        tick_maps.open_gym_map(client, map_file)
    assert len(client.calls) == 1


def test_the_panel_proposes_a_first_run_that_fits_the_pc(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("tkinter")
    panel = _load("forever_control_panel_this_pc", "forever_control_panel.py")
    # No setup has run: everything as it was.
    monkeypatch.setattr(panel, "THIS_PC", ThisPC())
    plain = panel.PanelSettings.from_json(None)
    assert plain.new_run_backend == panel.BACKEND_LIVE and plain.league_cars == 10
    assert panel.first_league_backend() == panel.BACKEND_GPU_LEAGUE
    # A PC with a card: a league with a GPU learner, from scratch, with the cars found.
    found = ThisPC(gpu_learner=this_pc.LEARNER_HERE, cars=6, found=True)
    monkeypatch.setattr(panel, "THIS_PC", found)
    first = panel.PanelSettings.from_json(None)
    assert first.new_run_backend == panel.BACKEND_GPU_LEAGUE
    assert first.new_run_fresh is True and first.league_cars == 6
    # A PC without one learns on the processor.
    monkeypatch.setattr(panel, "THIS_PC", dataclasses.replace(found, gpu_learner="none", cars=4))
    assert panel.first_league_backend() == panel.BACKEND_LEAGUE
    cpu = panel.PanelSettings.from_json({})
    assert cpu.new_run_backend == panel.BACKEND_LEAGUE and cpu.league_cars == 4
    # What the person saved in the panel comes after the proposal.
    saved = panel.PanelSettings.from_json(
        {"new_run_backend": panel.BACKEND_TICKGYM, "league_cars": 3, "new_run_fresh": False}
    )
    assert saved.new_run_backend == panel.BACKEND_TICKGYM
    assert saved.league_cars == 3 and saved.new_run_fresh is False


def test_the_setup_picks_a_pytorch_build_and_a_car_count_and_needs_no_packages() -> None:
    setup = _load("pc_setup_check", "pc_setup.py")
    for linux in (False, True):
        assert setup.torch_build_for([], [], linux=linux) == "cpu"
        assert setup.torch_build_for([("NVIDIA GeForce RTX 4070", 12.0)], linux=linux) == "cu128"
        old = [("NVIDIA GeForce GTX 1080 Ti", 11.0)]
        assert setup.torch_build_for(old, ["AMD Radeon"], linux=linux) == "cu126"
    # The card with the most memory decides.
    both = [("NVIDIA GeForce GTX 1050", 2.0), ("NVIDIA GeForce RTX 3060", 12.0)]
    assert setup.torch_build_for(both) == "cu128"
    # An AMD card: PyTorch's own build for it on Linux; on Windows only through WSL, by hand.
    amd = ["Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX]"]
    assert setup.torch_build_for([], amd, linux=True) == "rocm6.4"
    assert setup.torch_build_for([], amd, linux=False) == "cpu"
    assert setup.torch_build_for([], ["Intel Corporation UHD Graphics 770"], linux=True) == "cpu"
    listed = (
        "00:02.0 VGA compatible controller: Intel Corporation UHD Graphics 770 (rev 0c)\n"
        "01:00.0 Audio device: Something else\n"
        "03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31\n"
        "04:00.0 3D controller: NVIDIA Corporation GA106M [GeForce RTX 3060]\n"
    )
    assert setup.card_names(listed) == [
        "Intel Corporation UHD Graphics 770 (rev 0c)",
        "Advanced Micro Devices, Inc. [AMD/ATI] Navi 31",
        "NVIDIA Corporation GA106M [GeForce RTX 3060]",
    ]
    assert setup.is_amd("AMD Radeon RX 7900 XTX") and not setup.is_amd("NVIDIA GeForce RTX 3060")
    assert setup.cars_for(16, 31.1) == 10  # the PC the trainer was built on runs 10
    assert setup.cars_for(12, 32.0) == 8 and setup.cars_for(8, 16.0) == 4
    assert setup.cars_for(4, 16.0) == 2 and setup.cars_for(2, None) == 2
    assert setup.cars_for(32, 9.0) == 2  # little memory limits the cars too
    assert isinstance(setup.memory_gb(), float)
    # It installs the packages, so it may import none of them.
    tree = ast.parse((ROOT / "tools" / "pc_setup.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)
    assert setup.TORCH_VERSION == "2.9.1" and set(setup.TORCH_BUILDS) >= {"cpu", "cu126", "cu128"}
    # The Linux start files exist, are written the Linux way, and start the same tools.
    for name in ("setup.sh", "check_pc.sh", "control_panel.sh", "status.sh", "stop.sh"):
        text = (ROOT / name).read_bytes()
        assert text.startswith(b"#!/usr/bin/env bash\n") and b"\r" not in text, name
    assert b"tools/pc_setup.py" in (ROOT / "setup.sh").read_bytes()
    assert b"tools/forever_control_panel.py" in (ROOT / "control_panel.sh").read_bytes()
