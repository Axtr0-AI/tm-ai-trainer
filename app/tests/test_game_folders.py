"""Finding the game's folders: on Windows in the player's home, on Linux inside the Wine
folder (Steam's Proton, Lutris, Bottles) the game runs in."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import game_folders
from tmrl_speedrun.game_folders import GameFolders, find_in_prefixes, wine_prefixes

ROOT = Path(__file__).resolve().parents[1]
STEAM_APP = "2225070"  # Trackmania on Steam


def _user(
    prefix: Path, name: str = "steamuser", *, game: bool = True, openplanet: bool = True
) -> Path:
    user = prefix / "drive_c" / "users" / name
    user.mkdir(parents=True)
    if game:
        (user / "Documents" / "Trackmania" / "Replays" / "Autosaves").mkdir(parents=True)
        (user / "Documents" / "Trackmania" / "Maps").mkdir(parents=True)
    if openplanet:
        (user / "OpenplanetNext").mkdir()
    return user


def test_windows_folders_are_in_the_home_and_programdata(tmp_path: Path) -> None:
    found = game_folders.game_folders(
        windows=True, home=tmp_path, environ={"PROGRAMDATA": str(tmp_path / "pd")}
    )
    assert found.documents == tmp_path / "Documents" / "Trackmania"
    assert found.maps == tmp_path / "Documents" / "Trackmania" / "Maps"
    assert found.autosaves == tmp_path / "Documents" / "Trackmania" / "Replays" / "Autosaves"
    assert found.cache == tmp_path / "pd" / "Trackmania" / "Cache"
    assert found.openplanet_log == tmp_path / "OpenplanetNext" / "Openplanet.log"


def test_steams_proton_folder_is_found_also_in_another_library(tmp_path: Path) -> None:
    home = tmp_path / "home"
    steam = home / ".local" / "share" / "Steam"
    (steam / "steamapps" / "compatdata" / "12345" / "pfx" / "drive_c").mkdir(parents=True)
    other = tmp_path / "games-disk" / "SteamLibrary"
    (steam / "steamapps" / "libraryfolders.vdf").write_text(
        f'"libraryfolders"\n{{\n "0"\n {{\n  "path" "{steam}"\n }}\n "1"\n {{\n'
        f'  "path" "{other}"\n }}\n}}\n',
        encoding="utf-8",
    )
    prefix = other / "steamapps" / "compatdata" / STEAM_APP / "pfx"
    user = _user(prefix)
    found = game_folders.game_folders(windows=False, home=home, environ={})
    assert found.prefix == prefix
    assert found.documents == user / "Documents" / "Trackmania"
    assert found.cache == prefix / "drive_c" / "ProgramData" / "Trackmania" / "Cache"
    assert found.openplanet == user / "OpenplanetNext"
    assert found.openplanet_log == user / "OpenplanetNext" / "Openplanet.log"


def test_lutris_bottles_wine_and_a_named_folder_are_looked_in(tmp_path: Path) -> None:
    home = tmp_path / "home"
    lutris = home / "Games" / "trackmania"
    bottle = home / ".local" / "share" / "bottles" / "bottles" / "Trackmania"
    named = tmp_path / "my-prefix"
    for prefix in (lutris, bottle, named, home / ".wine"):
        (prefix / "drive_c").mkdir(parents=True)
    prefixes = wine_prefixes(home, {game_folders.PREFIX_VARIABLE: str(named)})
    assert prefixes[0] == named and {lutris, bottle, home / ".wine"} <= set(prefixes)
    # The one whose Trackmania folder changed last is taken.
    older = _user(lutris, "me")
    newer = _user(bottle)
    stamp = (newer / "Documents" / "Trackmania").stat().st_mtime
    for place in (older / "Documents" / "Trackmania", older / "Documents" / "Trackmania" / "Maps",
                  older / "Documents" / "Trackmania" / "Replays" / "Autosaves"):  # fmt: skip
        os.utime(place, (stamp - 3600, stamp - 3600))
    found = find_in_prefixes(prefixes)
    assert found is not None and found.prefix == bottle
    # Openplanet's folder alone (no game folder yet) still tells where the game is.
    assert find_in_prefixes([_prefix_with_openplanet_only(tmp_path)]) is not None
    assert find_in_prefixes([]) is None
    nothing = game_folders.game_folders(windows=False, home=tmp_path / "empty", environ={})
    assert nothing == GameFolders(None, None, None)
    assert (nothing.maps, nothing.autosaves, nothing.openplanet_log) == (None, None, None)


def _prefix_with_openplanet_only(tmp_path: Path) -> Path:
    prefix = tmp_path / "op-only"
    _user(prefix, game=False)
    return prefix


def test_map_and_replay_lookups_use_the_found_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun import game_map, kill_blocks, replay_file

    prefix = tmp_path / "pfx"
    user = _user(prefix)
    found = GameFolders(
        documents=user / "Documents" / "Trackmania",
        cache=prefix / "drive_c" / "ProgramData" / "Trackmania" / "Cache",
        openplanet=user / "OpenplanetNext",
        prefix=prefix,
    )
    monkeypatch.setattr(game_map, "game_folders", lambda: found)
    monkeypatch.setattr(game_folders, "game_folders", lambda **_: found)
    map_file = found.maps / "Mine.Map.Gbx"  # type: ignore[operator]
    map_file.write_bytes(b'GBX....<ident uid="MapUid123" name="Mine" author="x"/>')
    assert game_map.find_map_file("MapUid123") == map_file
    assert game_map.find_cached_map("MapUid123") is None  # the cache does not exist yet
    assert replay_file.autosaves_folder() == found.autosaves
    assert kill_blocks.openplanet_home() == user / "OpenplanetNext"
    log = user / "OpenplanetNext" / "Openplanet.log"
    log.write_bytes(b"[TMRLSpeedrunBridge] Map session changed: uid='MapUid123'\n")
    assert game_map.GameMapWatcher().poll() == "MapUid123"
    nowhere = GameFolders(None, None, None)
    monkeypatch.setattr(game_map, "game_folders", lambda: nowhere)
    assert game_map.find_map_file("MapUid123") is None
    assert game_map.GameMapWatcher().poll() is None


def _starter() -> Any:
    pytest.importorskip("tkinter")  # the starter is a Tk window (a test Python may lack Tk)
    spec = importlib.util.spec_from_file_location("starter_linux", ROOT / "tools" / "starter.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_starter_installs_the_plugins_into_the_games_wine_folder(tmp_path: Path) -> None:
    starter = _starter()
    trainer = starter.Folder(str(tmp_path / "trainer"), windows=False)
    for name in starter.GAME_PLUGINS:
        for file in starter.PLUGIN_FILES:
            path = Path(trainer.path("openplanet", name, file))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{name} {file}", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    # No Wine folder with the game: the plugins cannot be placed, said in words.
    assert starter.plugin_state(trainer, home) == starter.PLUGINS_ELSEWHERE
    with pytest.raises(OSError, match="TM_AI_WINE_PREFIX"):
        starter.install_plugins(trainer, home)
    prefix = home / ".steam" / "steam" / "steamapps" / "compatdata" / STEAM_APP / "pfx"
    (home / ".steam" / "steam" / "steamapps").mkdir(parents=True)
    user = _user(prefix, openplanet=False)
    assert starter.plugin_state(trainer, home) == starter.PLUGINS_NO_OPENPLANET
    (user / "OpenplanetNext").mkdir()
    assert starter.plugin_state(trainer, home) == starter.PLUGINS_MISSING
    assert str(user / "OpenplanetNext" / "Plugins") in starter.plugin_question(home, windows=False)
    starter.install_plugins(trainer, home)
    assert starter.plugin_state(trainer, home) == starter.PLUGINS_INSTALLED
    copied = user / "OpenplanetNext" / "Plugins" / "TMRLKillBlocks" / "Main.as"
    assert copied.read_text(encoding="utf-8") == "TMRLKillBlocks Main.as"
    assert starter.OPENPLANET_LINUX_PAGE.startswith("https://openplanet.dev/")
