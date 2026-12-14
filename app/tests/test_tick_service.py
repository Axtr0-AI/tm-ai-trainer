from __future__ import annotations

from pathlib import Path

import pytest

from tmrl_speedrun import tick_service


def test_a_car_that_lost_tick_is_told_apart_from_one_that_failed_for_another_reason() -> None:
    lost = (
        "Traceback (most recent call last):\n"
        "tickgym.errors.TransportError: [WinError 10054] An existing connection was "
        "forcibly closed by the remote host\n"
    )
    refused = "ConnectionRefusedError: [WinError 10061] No connection could be made"
    other = "ValueError: track 'x' has no finish\n"

    assert tick_service.outage_in(lost)
    assert tick_service.outage_in(refused)
    assert not tick_service.outage_in(other)
    assert not tick_service.outage_in("")


def test_the_end_of_a_console_log_is_read_and_a_missing_one_is_empty(tmp_path: Path) -> None:
    log = tmp_path / "console.log"
    log.write_bytes(b"start\n" + b"x" * 10_000 + b"\nTickError: unreachable\n")

    tail = tick_service.console_tail(log, size=100)

    assert len(tail) <= 100
    assert tail.endswith("TickError: unreachable\n")
    assert tick_service.console_tail(tmp_path / "missing.log") == ""


def test_tick_answers_is_false_when_nothing_listens() -> None:
    # Port 9 (discard) on 127.0.0.1 has nothing listening on a normal PC.
    assert tick_service.tick_answers("http://127.0.0.1:9", timeout=0.5) is False


def test_tick_is_found_on_the_desktop_first_then_in_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile"
    local = tmp_path / "local"
    (local / "TICK").mkdir(parents=True)
    (local / "TICK" / "TICK.exe").write_bytes(b"")
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("LOCALAPPDATA", str(local))

    assert tick_service.find_tick_program() == local / "TICK" / "TICK.exe"

    (profile / "Desktop").mkdir(parents=True)
    shortcut = profile / "Desktop" / "TICK TAS Tool.lnk"
    shortcut.write_bytes(b"")
    assert tick_service.find_tick_program() == shortcut


def test_starting_tick_says_so_when_it_is_not_on_this_pc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "nobody"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "nothing"))

    with pytest.raises(FileNotFoundError):
        tick_service.start_tick()
