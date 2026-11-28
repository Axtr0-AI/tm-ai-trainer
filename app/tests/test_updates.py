"""Updating the trainer from its website: what is accepted, what is refused, what is kept.

No test here touches a network: the website is a stand-in that answers from memory, and the
"installed" trainer is a small folder made for the test.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import urllib.error
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import updates
from tmrl_speedrun.file_lock import try_lock
from tmrl_speedrun.updates import Update, UpdateError

ROOT = Path(__file__).resolve().parents[1]
TOP = updates.TOP_FOLDER

# A key made for these tests only (openssl genrsa 2048); it signs nothing real.
TEST_N = int(
    "9691087f744d48a73eae70b1b4e573c87fa6163abd9a7a2629a4a182c3bd60a16bcfdb3fedf13eb7875e97"
    "4f8bf0cbbaeb0c3359660f5f8fb123e29cc3388b19cc35021997e87163ef0cbb4e340fe672a402dbf77687"
    "20e95ed62f11e6aa074f78b66aeaa25d12fe9ec31a04532adf19711bfac27e93fe15c4dfb435034bba6644"
    "175964b4509b0bc19ea313a15ed73b1c93b6667b02cafd35e940f97b6d3cb3f84d0f84b5e1a41484485b1e"
    "14fcb638db3b760e5aab90673c952f2d32b53b12d8dae0f053a70238a8ddf76993b2386d9a083db9cc1af8"
    "5c8e9f65a45438c7849c560e26e27411e5723e8db0ebff30083153704a5fe1d63ccc8b56bfc73c4bb1",
    16,
)
TEST_D = int(
    "16ac0230373a42a5e41cf4ebbcdde8ec2f33b22536ba45ec70ed7a5c3ea9981d2a0609bb9ee7200ea3b6bb"
    "a6b25b459c84f17aa8eaffa7ae66c4429d58547de7f0f0af9a1235386a2eb5d4d954dc8bef9e80aeaf3184"
    "b3db576c7567f253c90815b193c2b8c0a5f245e53bfd6aba1a6a67beced207038c2e812c578afedb474ea9"
    "f261ab446439f47d44f9a828152d56feca1de6afac195e2edba202b5b303ea74e63d4a59a65d50efab9899"
    "b185bf0260bc3378a044e3c56f77c21b84719100dacb80a4e8a6889cceea035590471f036eb506ea316e72"
    "db3d4a844ee2dd166a604b39842225f9ea5544b463b187e8ae4e5a3cd3a5bb6309667c9e4e684b31",
    16,
)
TEST_KEY = (TEST_N, 65537)
# What OpenSSL itself made with that key: openssl dgst -sha256 -sign key.pem  over the bytes
# "hello update". The updater has to agree with it.
OPENSSL_MESSAGE = b"hello update"
OPENSSL_SIGNATURE = (
    "8424567988ebfb01b4e0522e32336fd7e0c0423df41fb15c1d798ae25feba41cc9ef6f1259cff3e2e0e61b"
    "f0a7d02d95e8f75eaee47a9c9e909f8755621547acd759ddbdb1a82c708cf2876c352e030aee602e259682"
    "6243cd084d6689a8015b08d23d0ae1416139c52bca1998dcd42f50199066f3dc0b16f571ed2e5c717927bf"
    "fa95ba1179653b317a8733d02e0c45668709133333b64a0738d89ebd0e2ff3bbc2f498853b453aa82333d0"
    "6c5bcd51860a75dc0c753f89d4a3fda482dbfd76462dd9bfa95df84d901dcd16429d432d3f7c0ba87b4134"
    "94042923c34fbeedd5cb82ec539e822e73eaffca8174b3e53800262cd9a60350252921f581858e78a6"
)
# A key that is too short to be trusted (openssl genrsa 1024).
SMALL_N = int(
    "e2f24ce3884671fe6292b40c2d0cbfc10a966959758896937d3ae88fe51aa3c2d8cbada39f476223d8545e"
    "2cb1bbc42609c3c201a873f27a90719ee451a433620f07b4e62940d4bc72cb860035470d3efde34009d483"
    "c74d7f854c8fc198a95827b38e5ae86996985d51073b859339be7e57e0e04a4fc888206ba2d33dffc707",
    16,
)
SMALL_D = int(
    "01ad106c4dc1576e2d842fd8372cf4ed940a7054bccd796f35698df622170446981b48f900602295692f96"
    "52762d90d147192f019c20df1590a3862ce17d78f3a8e10e2e6dae7b45bad3796c590318252d3094523fc5"
    "44685d8c497ce4d1b43a39d7e50afb205e444b639be28f24475cfaf8948c5df802520b8dd75606b6f5c1",
    16,
)
DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


PINNED_KEY = updates.UPDATE_KEY  # as the code has it, before any test changes it


@pytest.fixture(autouse=True)
def _no_pinned_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests run without the real pinned key unless they set a test key themselves."""

    monkeypatch.setattr(updates, "UPDATE_KEY", None)


def padded(digest: bytes, size: int, *, fill: int | None = None, after: bytes = b"") -> int:
    """The block a signature turns into: 00 01 FF..FF 00, the SHA-256 marker, the digest.
    ``fill`` and ``after`` build wrong blocks (too little padding, bytes behind the digest)."""

    tail = b"\x00" + DIGEST_INFO + digest + after
    count = size - 2 - len(tail) if fill is None else fill
    return int.from_bytes(b"\x00\x01" + b"\xff" * count + tail, "big")


def sign(digest: bytes, n: int = TEST_N, d: int = TEST_D) -> str:
    size = (n.bit_length() + 7) // 8
    return format(pow(padded(digest, size), d, n), f"0{2 * size}x")


# --------------------------------------------------------------------------------------
# A stand-in for the website
# --------------------------------------------------------------------------------------


class Answer:
    """One HTTP answer, as far as the updater looks at it."""

    def __init__(
        self,
        body: bytes = b"",
        *,
        status: int = 200,
        url: str | None = None,
        breaks_at: int | None = None,
    ) -> None:
        self.body, self.status, self.url, self.breaks_at = body, status, url, breaks_at
        self.sent = 0
        self.closed = False

    def read(self, amount: int = -1) -> bytes:
        if self.breaks_at is not None and self.sent >= self.breaks_at:
            raise ConnectionResetError("connection reset by peer")
        end = len(self.body) if amount < 0 else self.sent + amount
        piece = self.body[self.sent : end]
        self.sent += len(piece)
        return piece

    def geturl(self) -> str:
        return str(self.url)

    def close(self) -> None:
        self.closed = True


class Site:
    """Answers the website's two addresses from memory. Asking any other address fails the
    test, and so does a real network (there is none here to ask)."""

    def __init__(self, info: Any = None, download: Any = b"") -> None:
        self.info, self.download = info, download
        self.asked: list[tuple[str, float]] = []
        self.answers: list[Answer] = []

    def __call__(self, url: str, timeout: float) -> Answer:
        self.asked.append((url, timeout))
        assert url in (updates.INFO_URL, updates.DOWNLOAD_URL), f"asked {url}"
        source = self.info if url == updates.INFO_URL else self.download
        if isinstance(source, BaseException):
            raise source
        if isinstance(source, Answer):
            answer = source
        else:
            answer = Answer(source if isinstance(source, bytes) else json.dumps(source).encode())
        if answer.url is None:
            answer.url = url
        self.answers.append(answer)
        return answer

    def urls(self) -> list[str]:
        return [url for url, _timeout in self.asked]


def offer(packed: bytes, version: str = "0.3", **changes: Any) -> dict[str, Any]:
    """The website's record for a zip, as its /api/trainer answers."""

    record = {
        "available": True,
        "version": version,
        "made": "2026-12-01",
        "bytes": len(packed),
        "sha256": hashlib.sha256(packed).hexdigest(),
    }
    return {**record, **changes}


def update_for(packed: bytes, version: str = "0.3", **changes: Any) -> Update:
    values = {
        "version": version,
        "size_bytes": len(packed),
        "sha256": hashlib.sha256(packed).hexdigest(),
    }
    return Update(**{**values, **changes})


# --------------------------------------------------------------------------------------
# A small installed trainer, and zips of a newer one
# --------------------------------------------------------------------------------------

MINE = {
    # Everything an update must leave exactly as it is.
    "this-pc.json": '{"kind": "this_pc_v1", "cars": 6}',
    "runs/forever/control-panel.json": '{"settings": {"run_name": "main"}}',
    "runs/forever/main/run.json": '{"config": "configs/mine.toml"}',
    "runs/forever/main/state.pt": b"\x80\x04 a driver that took a week",
    "runs/maps/my-map.Map.Gbx": b"GBX a map",
    "tracks/my-map/track.json": '{"id": "my-map", "pb_seconds": 21.5}',
    "tracks/my-map/centerline.csv": "x,y,z\n1,2,3\n",
    ".venv/pyvenv.cfg": "home = somewhere",
    ".venv/Scripts/python.exe": b"MZ python",
    ".python/python/python.exe": b"MZ own python",
}
OLD_TRACK = {
    "id": "tmrl-train",
    "name": "TMRL-TRAIN",
    "length_m": 3000.0,
    "pb_seconds": 49.314,
    "kill_blocks": [{"name": "block 1", "center": [1, 2, 3]}],
}
OLD = {
    "version.json": '{"version": "0.2", "made": "2026-11-25"}',
    "README.md": "old readme",
    "SETUP.cmd": "@echo old setup\r\n",
    "LICENSE": "the license",
    "OLD-NOTES.txt": "a root file only the old version has",
    "src/tmrl_speedrun/__init__.py": "old init",
    "src/tmrl_speedrun/updates.py": "old updater",
    "src/tmrl_speedrun/gone.py": "only the old version has this",
    "src/tmrl_speedrun/__pycache__/gone.cpython-312.pyc": b"\x00old bytecode",
    "tools/update.py": "old tool",
    "tools/train_forever.py": "old trainer",
    "configs/shared.toml": "old recipe",
    "configs/mine.toml": "a recipe the person made",
    "docs/MAPS.md": "old docs",
    "tracks/tmrl-train/track.json": json.dumps(OLD_TRACK),
    "tracks/tmrl-train/centerline.csv": "old line",
    "tracks/simple/centerline.csv": "old simple line",
}
NEW_TRACK = {"id": "tmrl-train", "name": "TMRL-TRAIN", "length_m": 3000.141, "pb_seconds": None}
LEFT_OUT = ("tracks/somebody-elses/track.json", "extras/thing.txt", "settings.json")


def new_files(version: str = "0.3") -> dict[str, str | bytes]:
    """A newer version, as its zip holds it (below the top folder)."""

    return {
        "version.json": json.dumps({"version": version, "made": "2026-12-01"}),
        "README.md": f"readme of {version}",
        "SETUP.cmd": "@echo new setup\r\n",
        "setup.sh": "#!/usr/bin/env bash\necho new setup\n",
        "UPDATE.cmd": "@echo a start file the old version did not have\r\n",
        "LICENSE": "the license",
        "src/tmrl_speedrun/__init__.py": f"init of {version}",
        "src/tmrl_speedrun/updates.py": "new updater",
        "src/tmrl_speedrun/fresh.py": "a module the old version did not have",
        "tools/update.py": "new tool",
        "tools/train_forever.py": "new trainer",
        "tools/helper.sh": "#!/usr/bin/env bash\n",
        "configs/shared.toml": "new recipe",
        "configs/added.toml": "a recipe the new version brings",
        "docs/MAPS.md": "new docs",
        "openplanet/Plugin/info.toml": "a folder the old version did not have",
        "tracks/tmrl-train/track.json": json.dumps(NEW_TRACK),
        "tracks/tmrl-train/centerline.csv": "new line",
        "tracks/simple/centerline.csv": "new simple line",
        # Three things an update may not put in place: they are left out, not installed.
        "tracks/somebody-elses/track.json": "another track id",
        "extras/thing.txt": "a folder that is not the trainer's",
        "settings.json": "a root file that is neither a start file nor a document",
    }


def put(base: Path, files: dict[str, Any]) -> None:
    for name, content in files.items():
        path = base.joinpath(*name.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())


def install_old(root: Path) -> Path:
    put(root, {**OLD, **MINE})
    return root


def tree(base: Path, *, skip: tuple[str, ...] = ()) -> dict[str, bytes]:
    """Every file below ``base`` with its bytes, by its path."""

    found = {}
    for folder, names, files in os.walk(base):
        names[:] = [name for name in names if name not in skip]
        for name in files:
            path = Path(folder) / name
            found[path.relative_to(base).as_posix()] = path.read_bytes()
    return found


def trainer(root: Path) -> dict[str, bytes]:
    """The whole folder but the updater's own workplace."""

    return tree(root, skip=(updates.UPDATE_FOLDER,))


def mine(root: Path) -> dict[str, bytes]:
    return {name: data for name, data in trainer(root).items() if name in MINE}


def entry(name: str, *, mode: int | None = None) -> zipfile.ZipInfo:
    """A zip entry under exactly this name (Python's own writer would tidy some names)."""

    info = zipfile.ZipInfo("placeholder")
    info.filename = name
    info.compress_type = zipfile.ZIP_DEFLATED
    if mode is not None:
        info.create_system = 3
        info.external_attr = mode << 16
    return info


def make_zip(
    files: dict[str, Any] | None = None,
    *,
    extra: tuple[tuple[zipfile.ZipInfo | str, bytes], ...] = (),
    folders: tuple[str, ...] = (f"{TOP}/", f"{TOP}/src/", f"{TOP}/src/tmrl_speedrun/"),
) -> bytes:
    """A zip of ``files`` under the top folder, then ``extra`` entries under their own names."""

    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Python warns about a name written twice
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in folders:
                archive.writestr(name, b"")
            for name, content in (new_files() if files is None else files).items():
                data = content if isinstance(content, bytes) else content.encode()
                archive.writestr(f"{TOP}/{name}", data)
            for info, data in extra:
                archive.writestr(info, data)
    return buffer.getvalue()


def patch_directory(packed: bytes, name: str, offset: int, value: bytes) -> bytes:
    """Change bytes in the zip's directory record of one entry (its flags, its sizes)."""

    wanted = name.encode()
    at = packed.find(b"PK\x01\x02")
    while at >= 0:
        length = int.from_bytes(packed[at + 28 : at + 30], "little")
        if packed[at + 46 : at + 46 + length] == wanted:
            return packed[: at + offset] + value + packed[at + offset + len(value) :]
        at = packed.find(b"PK\x01\x02", at + 4)
    raise AssertionError(f"{name} is not in the zip")


def saved(root: Path, packed: bytes, name: str = "download.zip") -> Path:
    path = root / updates.UPDATE_FOLDER / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(packed)
    return path


def workplace(root: Path) -> list[str]:
    folder = root / updates.UPDATE_FOLDER
    return sorted(path.name for path in folder.iterdir()) if folder.is_dir() else []


# --------------------------------------------------------------------------------------
# Versions
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "installed", "newer"),
    [
        ("0.3", "0.2", True),
        ("0.10", "0.9", True),  # numbers, not text: 10 is more than 9
        ("0.9", "0.10", False),
        ("1.0", "0.99.99", True),
        ("0.2.1", "0.2", True),
        ("0.2", "0.2", False),  # the same version is not an update
        ("0.2.0", "0.2", False),
        ("0.2", "0.2.0", False),
        ("0.1", "0.2", False),  # never back
        ("0.3", "", True),  # a folder with no usable version is older than any version
        ("0.3", "0.2-dev", True),
        ("0.3", "banana", True),
        ("0.3-dev", "0.2", False),  # not dotted numbers: never something to update to
        ("0.3-dev", "", False),
        ("v0.3", "0.2", False),
        ("0.3.", "0.2", False),
        (".3", "0.2", False),
        ("0..3", "0.2", False),
        ("0.3\n", "0.2", False),
        ("\u0660.\u0663", "0.2", False),  # digits of another script are not version digits
        ("", "0.2", False),
        (3, "0.2", False),
        (None, "0.2", False),
    ],
)
def test_versions_compare_as_dotted_numbers(candidate: Any, installed: Any, newer: bool) -> None:
    assert updates.is_newer(candidate, installed) is newer


def test_the_folders_version_is_read_from_its_version_file(tmp_path: Path) -> None:
    assert updates.installed_version(tmp_path) == ""
    (tmp_path / "version.json").write_text('{"version": "0.2", "made": "2026-11-25"}')
    assert updates.installed_version(tmp_path) == "0.2"
    for odd in ('{"version": 2}', "[1, 2]", "not json", "{" * 100_000, ""):
        (tmp_path / "version.json").write_text(odd)
        assert updates.installed_version(tmp_path) == ""
    # The copy this test runs in says which version it is, as a dotted number.
    assert updates.version_key(updates.installed_version(ROOT)) is not None


# --------------------------------------------------------------------------------------
# Asking the website
# --------------------------------------------------------------------------------------


def test_a_newer_version_on_the_website_is_an_update(tmp_path: Path) -> None:
    install_old(tmp_path)
    before = trainer(tmp_path)
    site = Site(
        {
            "available": True,
            "version": "0.3",
            "made": "2026-12-01",
            "bytes": 2_101_878,
            "sha256": "AB" * 32,
            "notes": "Faster  learner.\n\x1b[31mAnd a fix\x07 for maps with no lap.",
            "signature": "0A0B",
            "something new": {"that": "an older trainer does not know"},
        }
    )
    result = updates.check(tmp_path, opener=site)
    assert result.problem == "" and result.installed == "0.2"
    assert result.update == Update(
        version="0.3",
        size_bytes=2_101_878,
        sha256="ab" * 32,
        # One line of printable characters: nothing in it can steer a terminal.
        notes="Faster learner. [31mAnd a fix for maps with no lap.",
        signature="0a0b",
        made="2026-12-01",
    )
    # Only the version record was asked for, with a short wait, and nothing was changed.
    assert site.urls() == [updates.INFO_URL] and site.asked[0][1] <= 10
    assert site.answers[0].closed
    assert trainer(tmp_path) == before and workplace(tmp_path) == []
    long_notes = updates.check(tmp_path, opener=Site(offer(b"zip", notes="word " * 500)))
    assert long_notes.update is not None
    assert len(long_notes.update.notes) == updates.MAX_NOTES_CHARS


@pytest.mark.parametrize(
    "record",
    [
        {"available": True, "version": "0.2", "bytes": 5, "sha256": "ab" * 32},  # the same
        {"available": True, "version": "0.1", "bytes": 5, "sha256": "ab" * 32},  # older
        {"available": True, "version": "0.1.9", "bytes": 5, "sha256": "ab" * 32},
        {"available": True, "version": "0.3-beta", "bytes": 5, "sha256": "ab" * 32},
        {"available": True, "version": "0.1", "made": "2026-11-25", "bytes": 2101878},
        {"available": False},  # the website offers no download at the moment
        {"available": False, "version": "9.0", "bytes": 5, "sha256": "ab" * 32},
    ],
)
def test_the_same_an_older_or_an_odd_version_is_no_update(
    tmp_path: Path, record: dict[str, Any]
) -> None:
    install_old(tmp_path)
    result = updates.check(tmp_path, opener=Site(record))
    assert result == updates.CheckResult(installed="0.2")


GOOD = {"available": True, "version": "0.3", "bytes": 5, "sha256": "ab" * 32}


def bad_answers() -> dict[str, Any]:
    """What the website, or the network, might answer a look with that is no usable record."""

    good = json.dumps(GOOD).encode()
    return {
        # Not the address that was asked.
        "HTTP 302": Answer(good, status=302),
        "HTTP 301": Answer(good, status=301),
        "HTTP 206": Answer(good, status=206),
        "answered from another host": Answer(good, url="https://elsewhere.example/api/trainer"),
        "answered over plain http": Answer(good, url=updates.INFO_URL.replace("https", "http")),
        "a redirect the opener refused": UpdateError("The website sent the request on."),
        # More than a version record ever is.
        "larger than 64 KB": Answer(b" " * updates.MAX_INFO_BYTES + good),
        # Not the record that is expected.
        "nothing": b"",
        "a web page": b"<html>Sign in to the hotel's wifi</html>",
        "not text": b"\xff\xfe not text",
        "nested too deep": b"[" * 60_000,
        "a list": [GOOD],
        "a bare text": "0.3",
        "null": None,
        "an empty record": {},
        "available as a word": {**GOOD, "available": "yes"},
        "available as a number": {**GOOD, "available": 1},
        "no available": {"version": "0.3", "bytes": 5, "sha256": "ab" * 32},
        "version as a number": {**GOOD, "version": 0.3},
        "version null": {**GOOD, "version": None},
        "version with a command": {**GOOD, "version": "0.3; rm -rf ~"},
        "version with a path": {**GOOD, "version": "../../0.3"},
        "version too long": {**GOOD, "version": "1" * 30},
        "bytes as text": {**GOOD, "bytes": "5"},
        "bytes with a fraction": {**GOOD, "bytes": 5.0},
        "bytes as true": {**GOOD, "bytes": True},
        "bytes zero": {**GOOD, "bytes": 0},
        "bytes negative": {**GOOD, "bytes": -5},
        "bytes over the limit": {**GOOD, "bytes": updates.MAX_ZIP_BYTES + 1},
        "bytes beyond any number": {**GOOD, "bytes": 10**400},
        "no sha256": {"available": True, "version": "0.3", "bytes": 5},
        "sha256 null": {**GOOD, "sha256": None},
        "sha256 too short": {**GOOD, "sha256": "ab" * 31},
        "sha256 not hex": {**GOOD, "sha256": "zz" * 32},
        "sha256 as a list": {**GOOD, "sha256": ["ab" * 32]},
        "notes as a list": {**GOOD, "notes": ["a", "list"]},
        "notes as a number": {**GOOD, "notes": 5},
        "signature not hex": {**GOOD, "signature": "not hex"},
        "signature of half a byte": {**GOOD, "signature": "abc"},
        "signature too long": {**GOOD, "signature": "ab" * 2000},
        "signature as a number": {**GOOD, "signature": 5},
        # The network.
        "unreachable": OSError("Network is unreachable"),
        "timed out": TimeoutError("timed out"),
        "reset": ConnectionResetError("connection reset"),
        "no route": urllib.error.URLError("no route to host"),
        "a certificate that is not accepted": urllib.error.URLError(
            ssl.SSLCertVerificationError("certificate verify failed")
        ),
        "HTTP 500": urllib.error.HTTPError(updates.INFO_URL, 500, "Server Error", None, None),  # type: ignore[arg-type]
        "HTTP 302 with nowhere to go": urllib.error.HTTPError(
            updates.INFO_URL,
            302,
            "Found",
            None,
            None,  # type: ignore[arg-type]
        ),
        "an address that cannot be opened": ValueError("unknown url type"),
        "broken off while answering": Answer(good, breaks_at=0),
    }


@pytest.mark.parametrize("case", sorted(bad_answers()))
def test_a_look_that_fails_says_why_and_never_raises(tmp_path: Path, case: str) -> None:
    install_old(tmp_path)
    before = trainer(tmp_path)
    site = Site(bad_answers()[case])
    result = updates.check(tmp_path, opener=site)
    assert result.update is None and result.installed == "0.2"
    assert result.problem and "\n" not in result.problem
    assert trainer(tmp_path) == before and workplace(tmp_path) == []
    for given in site.answers:
        assert given.closed
        # A flood is cut off, not read to its end.
        assert given.sent <= updates.MAX_INFO_BYTES + updates.PIECE_BYTES


def test_a_folder_without_a_version_file_is_never_offered_an_update(tmp_path: Path) -> None:
    # The builder's own working folder has no version.json: it must not update over itself.
    site = Site(GOOD)
    result = updates.check(tmp_path, opener=site)
    assert result.update is None and "version.json" in result.problem
    assert site.asked == []


def test_only_the_trainers_own_website_is_asked_over_https_with_no_redirect() -> None:
    assert updates.SITE_ORIGIN.startswith("https://")
    assert updates.INFO_URL == updates.SITE_ORIGIN + "/api/trainer"
    assert updates.DOWNLOAD_URL == updates.SITE_ORIGIN + "/api/trainer/download"
    # Any other address is refused before a connection is made.
    for url in (
        "http://tm-ai-panel.trainingdesk-dcb272.workers.dev/api/trainer",
        "https://elsewhere.example/api/trainer",
        updates.SITE_ORIGIN + ".elsewhere.example/api/trainer",
        updates.SITE_ORIGIN + "@elsewhere.example/api/trainer",
        "file:///C:/Windows/win.ini",
    ):
        with pytest.raises(UpdateError):
            updates.open_site(url, 1.0)
    # What speaks to the website: https with the certificate and its host name checked, a
    # redirect handler that refuses, and no handler for a proxy, plain http, ftp or files.
    handlers = updates._site_opener().handlers
    kinds = {type(handler) for handler in handlers}
    assert not kinds & {
        urllib.request.ProxyHandler,
        urllib.request.HTTPHandler,
        urllib.request.FileHandler,
        urllib.request.FTPHandler,
        urllib.request.DataHandler,
    }
    assert [
        type(handler) for handler in handlers if "redirect" in type(handler).__name__.lower()
    ] == [updates._NoRedirects]
    https = next(
        handler for handler in handlers if isinstance(handler, urllib.request.HTTPSHandler)
    )
    context = https._context  # type: ignore[attr-defined]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname is True
    request = urllib.request.Request(updates.INFO_URL)
    for code in (301, 302, 303, 307, 308):
        with pytest.raises(UpdateError, match="another address"):
            updates._NoRedirects().redirect_request(
                request, None, code, "Moved", {}, "https://elsewhere.example/"
            )
    # Nothing outside the code chooses the host: no environment variable is read.
    source = (ROOT / "src" / "tmrl_speedrun" / "updates.py").read_text(encoding="utf-8")
    assert not re.search(r"os\.environ|getenv|argparse|sys\.argv", source)
    # A key is pinned: 3072 bits, e 65537 (the tests below take it away or set their own).
    assert PINNED_KEY is not None and PINNED_KEY[1] == 65537
    assert PINNED_KEY[0].bit_length() == 3072


# --------------------------------------------------------------------------------------
# The download
# --------------------------------------------------------------------------------------


def test_a_download_of_the_announced_size_and_fingerprint_is_kept(tmp_path: Path) -> None:
    packed = make_zip()
    site = Site(download=packed)
    path = updates.fetch(update_for(packed), tmp_path, opener=site)
    assert path == tmp_path / ".update" / f"{TOP}-0.3.zip" and path.read_bytes() == packed
    assert workplace(tmp_path) == [f"{TOP}-0.3.zip"]  # no .part file is left
    assert site.urls() == [updates.DOWNLOAD_URL] and site.answers[0].closed


def test_a_download_that_is_not_what_was_announced_is_deleted(tmp_path: Path) -> None:
    packed = make_zip()
    good = update_for(packed)
    cases = {
        # Fewer bytes than announced (a connection that ended early).
        "bytes": (good, Site(download=packed[:-10])),
        # The right size, other bytes.
        "fingerprint": (good, Site(download=packed[:-1] + bytes([packed[-1] ^ 1]))),
        "fingerprint ": (update_for(packed, sha256="0" * 64), Site(download=packed)),
        # Not the address that was asked.
        "HTTP 302": (good, Site(download=Answer(packed, status=302))),
        "another address": (good, Site(download=Answer(packed, url="https://elsewhere.example/x"))),
        # The network.
        "broke off": (good, Site(download=Answer(packed, breaks_at=1))),
        "could not be reached": (good, Site(download=OSError("unreachable"))),
        "HTTP 404": (
            good,
            Site(download=urllib.error.HTTPError(updates.DOWNLOAD_URL, 404, "x", None, None)),  # type: ignore[arg-type]
        ),
    }
    for words, (update, site) in cases.items():
        with pytest.raises(UpdateError, match=words.strip()) as refused:
            updates.fetch(update, tmp_path, opener=site)
        assert refused.value.intact
        assert workplace(tmp_path) == [], words
        assert all(answer.closed for answer in site.answers)


def test_a_download_stops_as_soon_as_more_arrives_than_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = make_zip()
    flood = Answer(packed + b"\x00" * 50_000_000)
    with pytest.raises(UpdateError, match="bytes arrived than the website announced"):
        updates.fetch(update_for(packed), tmp_path, opener=Site(download=flood))
    assert flood.sent <= len(packed) + updates.PIECE_BYTES  # not read to its end
    assert flood.closed and workplace(tmp_path) == []
    # An update announced as larger than the hard limit is not downloaded at all.
    monkeypatch.setattr(updates, "MAX_ZIP_BYTES", len(packed) - 1)
    site = Site(download=packed)
    with pytest.raises(UpdateError):
        updates.fetch(update_for(packed), tmp_path, opener=site)
    assert site.asked == [] and workplace(tmp_path) == []
    assert "more than" in updates.check(install_old(tmp_path), opener=Site(offer(packed))).problem


def test_an_update_with_odd_values_is_not_downloaded(tmp_path: Path) -> None:
    packed = make_zip()
    site = Site(download=packed)
    for odd in (
        update_for(packed, version="../../evil"),
        update_for(packed, version="0.3-dev"),
        update_for(packed, size_bytes=0),
        update_for(packed, sha256="xyz"),
    ):
        with pytest.raises(UpdateError):
            updates.fetch(odd, tmp_path, opener=site)
    assert site.asked == [] and workplace(tmp_path) == []


def test_a_signature_is_checked_the_strict_way() -> None:
    digest = hashlib.sha256(b"the zip file's bytes").digest()
    good = sign(digest)
    assert updates.signature_ok(digest, good, TEST_KEY)
    assert updates.signature_ok(digest, good.upper(), TEST_KEY)
    # The updater agrees with OpenSSL about what a signature is.
    openssl_digest = hashlib.sha256(OPENSSL_MESSAGE).digest()
    assert updates.signature_ok(openssl_digest, OPENSSL_SIGNATURE, TEST_KEY)
    assert sign(openssl_digest) == OPENSSL_SIGNATURE

    other = hashlib.sha256(b"another zip").digest()
    size = 256
    number = int(good, 16)
    refused = {
        "another file's signature": sign(other),
        "one bit changed": format(number ^ 1, "0512x"),
        "empty": "",
        "not hex": "zz" * size,
        "too short": good[2:],
        "too long": "00" + good,
        "the same number plus the modulus": format(number + TEST_N, "0514x"),
        "zero": "00" * size,
        "one": "00" * (size - 1) + "01",
        "signed by another key": sign(digest, SMALL_N, SMALL_D).rjust(2 * size, "0"),
        # Blocks a lenient checker would accept: these are signed with the real key, so
        # only the strict comparison of the whole block tells them apart.
        "bytes behind the digest": format(
            pow(padded(digest, size, fill=size - 2 - 52 - 8, after=b"\x00" * 8), TEST_D, TEST_N),
            "0512x",
        ),
        "too little padding": format(pow(padded(digest, size - 1), TEST_D, TEST_N), "0512x"),
        "the bare digest": format(pow(int.from_bytes(digest, "big"), TEST_D, TEST_N), "0512x"),
    }
    for why, signature in refused.items():
        assert not updates.signature_ok(digest, signature, TEST_KEY), why
    # A signature plus the key's modulus works out to the same block, so it is a second
    # "signature" of the same file unless numbers at or over the modulus are refused. (It
    # only fits the signature's length for some files: the first such one is taken.)
    digests = (hashlib.sha256(b"zip %d" % number).digest() for number in range(200))
    fitting = next(d for d in digests if int(sign(d), 16) + TEST_N < 2 ** (8 * size))
    assert updates.signature_ok(fitting, sign(fitting), TEST_KEY)
    twin = format(int(sign(fitting), 16) + TEST_N, "0512x")
    assert len(twin) == 2 * size and not updates.signature_ok(fitting, twin, TEST_KEY)
    # A key has to be long enough and have the usual exponent.
    assert not updates.signature_ok(digest, sign(digest, SMALL_N, SMALL_D), (SMALL_N, 65537))
    assert not updates.signature_ok(digest, good, (TEST_N, 3))
    assert not updates.signature_ok(digest[:20], good, TEST_KEY)


def test_with_a_pinned_key_a_download_needs_a_valid_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = make_zip()
    digest = hashlib.sha256(packed).digest()
    other = sign(hashlib.sha256(b"another zip").digest())
    # With no key pinned the size and the fingerprint decide, signature or not.
    assert updates.fetch(
        update_for(packed, signature=other), tmp_path, opener=Site(download=packed)
    )
    (tmp_path / ".update" / f"{TOP}-0.3.zip").unlink()

    monkeypatch.setattr(updates, "UPDATE_KEY", TEST_KEY)
    for words, signature in (("no signature", ""), ("not valid", other), ("not valid", "ab" * 256)):
        with pytest.raises(UpdateError, match=words):
            updates.fetch(
                update_for(packed, signature=signature), tmp_path, opener=Site(download=packed)
            )
        assert workplace(tmp_path) == []
    path = updates.fetch(
        update_for(packed, signature=sign(digest)), tmp_path, opener=Site(download=packed)
    )
    assert path.read_bytes() == packed
    # The look already says when a signed website offers a version without a signature.
    install_old(tmp_path)
    assert "signature" in updates.check(tmp_path, opener=Site(offer(packed))).problem
    signed = updates.check(tmp_path, opener=Site(offer(packed, signature=sign(digest))))
    assert signed.update is not None and signed.update.signature == sign(digest)


# --------------------------------------------------------------------------------------
# What a zip may change
# --------------------------------------------------------------------------------------


def test_a_plan_names_what_is_replaced_and_what_is_left_out(tmp_path: Path) -> None:
    install_old(tmp_path)
    before = trainer(tmp_path)
    steps = updates.plan(saved(tmp_path, make_zip()), tmp_path, "0.3")
    assert steps.version == "0.3"
    assert steps.replaced == (
        "version.json", "README.md", "SETUP.cmd", "setup.sh", "UPDATE.cmd", "LICENSE", "src",
        "tools", "configs", "docs", "openplanet", "tracks/tmrl-train", "tracks/simple",
    )  # fmt: skip
    assert steps.left_out == LEFT_OUT
    files = dict(steps.files)
    assert set(files) == set(new_files()) - set(LEFT_OUT)
    assert files["README.md"] == len("readme of 0.3")
    assert trainer(tmp_path) == before  # a plan changes nothing


def test_only_the_trainers_own_folders_and_root_files_are_ever_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unit(path: str) -> str | None:
        return updates._unit_of(path.split("/"))

    for folder in ("src", "tools", "configs", "docs", "openplanet", "tests"):
        assert unit(f"{folder}/a/b.py") == folder
    assert unit("tracks/tmrl-train/track.json") == "tracks/tmrl-train"
    assert unit("tracks/simple/centerline.csv") == "tracks/simple"
    for name in ("SETUP.cmd", "setup.sh", "README.md", "LICENSE", "pyproject.toml",
                 "MADE-FROM.txt", "version.json", "CHANGES.md", "NOTES.txt"):  # fmt: skip
        assert unit(name) == name
    for path in (
        "tracks/my-map/track.json",  # a person's own track, or any other track id
        "tracks/tmrl-train-2/track.json",
        "tracks/README.md",
        "tracks/tmrl-train",  # a file with a bundled track's name
        "this-pc.json",
        "THIS-PC.JSON",
        "settings.json",
        "sitecustomize.py",
        "python.exe",
        "extras/x.py",
        "Src/x.py",  # not the folder's own spelling
        "runs",
    ):
        assert unit(path) is None, path
    # Should json files in the root ever be allowed, this PC's settings file still is not.
    monkeypatch.setattr(updates, "ROOT_FILE_SUFFIXES", (*updates.ROOT_FILE_SUFFIXES, ".json"))
    assert unit("settings.json") == "settings.json"
    assert unit("this-pc.json") is None and unit("This-PC.json") is None
    assert not updates._is_unit("this-pc.json")


@functools.cache
def unsafe_zips() -> dict[str, tuple[str, bytes]]:
    """Zips that must be refused whole: (words of the reason, the zip)."""

    good = new_files()
    link = stat.S_IFLNK | 0o777

    def with_entry(name: str, data: bytes = b"x", **options: Any) -> bytes:
        return make_zip(extra=((entry(name, **options), data),))

    cases = {
        "outside the folder: a sibling": ("outside its one folder", with_entry("other/x.py")),
        "outside the folder: a bare file": ("outside its one folder", with_entry("x.py")),
        "outside the folder: its name as a file": ("outside its one folder", with_entry(TOP)),
        "outside the folder: a look-alike": (
            "outside its one folder",
            with_entry(f"{TOP}-2/src/x.py"),
        ),
        "absolute": ("starts at the disk's root", with_entry(f"/{TOP}/src/x.py")),
        "absolute: a system file": ("starts at the disk's root", with_entry("/etc/cron.d/x")),
        "dot dot at the top": (r"'\.\.'", with_entry(f"{TOP}/../x.py")),
        "dot dot deeper": (r"'\.\.'", with_entry(f"{TOP}/src/../../x.py")),
        "dot dot first": (r"'\.\.'", with_entry(f"../{TOP}/src/x.py")),
        "a dot part": (r"'\.\.'", with_entry(f"{TOP}/./src/x.py")),
        "backslash": ("backslash", with_entry(f"{TOP}\\src\\x.py")),
        "backslash dot dot": ("backslash", with_entry(f"{TOP}/src\\..\\..\\x.py")),
        "drive letter": ("colon", with_entry("C:/Windows/x.py")),
        "drive letter inside": ("colon", with_entry(f"{TOP}/C:/x.py")),
        "colon: a hidden stream": ("colon", with_entry(f"{TOP}/src/x.py:hidden")),
        "empty part": ("empty part", with_entry(f"{TOP}//src/x.py")),
        "empty part deeper": ("empty part", with_entry(f"{TOP}/src//x.py")),
        "symbolic link": ("symbolic link", with_entry(f"{TOP}/src/link.py", mode=link)),
        "symbolic link at the root": ("symbolic link", with_entry(f"{TOP}/README.md", mode=link)),
        "symbolic link to a folder": ("symbolic link", with_entry(f"{TOP}/docs/", mode=link)),
        "a device file": ("not a plain file", with_entry(f"{TOP}/src/dev", mode=stat.S_IFCHR)),
        "a file marked as a folder": (
            "not a plain file",
            with_entry(f"{TOP}/src/x.py", mode=stat.S_IFDIR | 0o755),
        ),
        "the same name twice": ("twice", with_entry(f"{TOP}/src/tmrl_speedrun/fresh.py")),
        "the same name in other letters": (
            "twice",
            with_entry(f"{TOP}/src/tmrl_speedrun/FRESH.py"),
        ),
        "a folder twice": ("twice", with_entry(f"{TOP}/src/", b"")),
        "a file and a folder": ("a file and a folder", with_entry(f"{TOP}/tools/update.py/x")),
        "under runs": ("belongs to this PC", with_entry(f"{TOP}/runs/forever/main/state.pt")),
        "under RUNS": ("belongs to this PC", with_entry(f"{TOP}/RUNS/forever/x")),
        "a file named runs": ("belongs to this PC", with_entry(f"{TOP}/runs")),
        "under .venv": ("belongs to this PC", with_entry(f"{TOP}/.venv/Scripts/python.exe")),
        "under .python": ("belongs to this PC", with_entry(f"{TOP}/.python/python/python.exe")),
        "under .update": ("belongs to this PC", with_entry(f"{TOP}/.update/backup-1/x")),
        "this PC's settings": ("settings file", with_entry(f"{TOP}/this-pc.json")),
        "this PC's settings in capitals": ("settings file", with_entry(f"{TOP}/This-PC.json")),
        "a hidden file": ("not allowed", with_entry(f"{TOP}/src/.hidden")),
        "a dot at the end": ("not allowed", with_entry(f"{TOP}/tools/update.py.")),
        "a space at the end": ("not allowed", with_entry(f"{TOP}/tools/update.py ")),
        "a device name": ("not allowed", with_entry(f"{TOP}/src/NUL.py")),
        "a control character": ("not allowed", with_entry(f"{TOP}/src/a\nb.py")),
        "a wildcard": ("not allowed", with_entry(f"{TOP}/src/a*.py")),
        "other letters": ("not allowed", with_entry(f"{TOP}/src/caf\u00e9.py")),
        "a name that is too long": ("too long", with_entry(f"{TOP}/src/" + "a/" * 150 + "x.py")),
        "a zero byte": ("reads differently", with_entry(f"{TOP}/src/x.py\x00.txt")),
        "an encrypted entry": (
            "encrypted",
            patch_directory(make_zip(), f"{TOP}/README.md", 8, b"\x01\x00"),
        ),
        "packed in an unusual way": (
            "unusual way",
            patch_directory(make_zip(), f"{TOP}/README.md", 10, (14).to_bytes(2, "little")),
        ),
        "a folder with content": ("with content", with_entry(f"{TOP}/extra/")),
        "no version file": (
            "no version.json",
            make_zip({name: data for name, data in good.items() if name != "version.json"}),
        ),
        "another version than announced": (
            "says it is version 0.4",
            make_zip({**good, "version.json": '{"version": "0.4"}'}),
        ),
        "a version file that is not a record": (
            "says it is version",
            make_zip({**good, "version.json": "0.3"}),
        ),
        "a version file that is too large": (
            "too large",
            make_zip({**good, "version.json": '{"version": "0.3", "x": "' + "a" * 5000 + '"}'}),
        ),
        "without the updater's module": (
            "no src/tmrl_speedrun/updates.py",
            make_zip({k: v for k, v in good.items() if k != "src/tmrl_speedrun/updates.py"}),
        ),
        "without the update tool": (
            "no tools/update.py",
            make_zip({k: v for k, v in good.items() if k != "tools/update.py"}),
        ),
        "not a zip": ("not a readable zip", b"MZ this is a program, not a zip" * 100),
        "empty": ("not a readable zip", b""),
        "a zip cut short": ("not a readable zip", make_zip()[:-40]),
    }
    return cases


@pytest.mark.parametrize("case", sorted(unsafe_zips()))
def test_one_unsafe_name_and_the_whole_zip_is_refused(tmp_path: Path, case: str) -> None:
    words, packed = unsafe_zips()[case]
    root = install_old(tmp_path / "trainer")
    before = trainer(root)
    path = saved(root, packed)
    with pytest.raises(UpdateError, match=words) as refused:
        updates.plan(path, root, "0.3")
    assert refused.value.intact
    # The whole way (download, check, put in place) refuses it too, and nothing is written:
    # not in the trainer's folder and not next to it. Only the update's lock file stays in
    # its workplace (taken before the download, as after any update).
    path.unlink()
    with pytest.raises(UpdateError):
        updates.install(update_for(packed), root, opener=Site(download=packed))
    assert trainer(root) == before
    assert workplace(root) == ["update.lock"]
    assert sorted(item.name for item in tmp_path.iterdir()) == ["trainer"]


def test_a_zip_that_is_too_big_or_holds_too_much_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_old(tmp_path)
    path = saved(tmp_path, make_zip())
    assert updates.MAX_ENTRIES == 5_000 and updates.MAX_UNPACKED_BYTES == 300 * 1024 * 1024
    assert updates.MAX_ZIP_BYTES == 80 * 1024 * 1024
    with monkeypatch.context() as patch:
        patch.setattr(updates, "MAX_ENTRIES", 10)
        with pytest.raises(UpdateError, match="more than 10"):
            updates.plan(path, tmp_path, "0.3")
    with monkeypatch.context() as patch:
        patch.setattr(updates, "MAX_UNPACKED_BYTES", 100)
        with pytest.raises(UpdateError, match="unpacked it is larger"):
            updates.plan(path, tmp_path, "0.3")
    with monkeypatch.context() as patch:
        patch.setattr(updates, "MAX_ZIP_BYTES", 100)
        with pytest.raises(UpdateError, match="is over"):
            updates.plan(path, tmp_path, "0.3")
    # A small zip that unpacks to a lot (a megabyte of zeros packs into a kilobyte).
    bomb = saved(tmp_path, make_zip({**new_files(), "docs/big.md": b"\x00" * 1_000_000}), "b.zip")
    assert bomb.stat().st_size < 20_000
    monkeypatch.setattr(updates, "MAX_UNPACKED_BYTES", 500_000)
    with pytest.raises(UpdateError, match="unpacked it is larger"):
        updates.plan(bomb, tmp_path, "0.3")


def test_an_older_or_equal_version_is_never_put_in_place(tmp_path: Path) -> None:
    install_old(tmp_path)
    before = trainer(tmp_path)
    for version in ("0.2", "0.1", "0.1.5", "0.2.0"):
        packed = make_zip(new_files(version))
        with pytest.raises(UpdateError, match="not newer"):
            updates.plan(saved(tmp_path, packed), tmp_path, version)
        with pytest.raises(UpdateError, match="not newer"):
            updates.install(update_for(packed, version), tmp_path, opener=Site(download=packed))
    with pytest.raises(UpdateError, match="dotted number"):
        updates.plan(saved(tmp_path, make_zip()), tmp_path, "0.3-dev")
    assert trainer(tmp_path) == before


# --------------------------------------------------------------------------------------
# Putting a version in place
# --------------------------------------------------------------------------------------


def apply_new(root: Path, version: str = "0.3", files: dict[str, Any] | None = None) -> Any:
    packed = make_zip(new_files(version) if files is None else files)
    return updates.apply(updates.plan(saved(root, packed), root, version), root)


def test_an_update_replaces_the_trainer_and_touches_nothing_of_the_persons(
    tmp_path: Path,
) -> None:
    root = install_old(tmp_path)
    kept = mine(root)
    assert set(kept) == set(MINE)
    done = apply_new(root)
    now = trainer(root)
    new = new_files()

    assert (done.old_version, done.version) == ("0.2", "0.3")
    assert updates.installed_version(root) == "0.3"
    # The person's own things are there, byte for byte.
    assert mine(root) == kept
    # Every file of the new version that may be put in place is in place ...
    for name, content in new.items():
        if name in LEFT_OUT:
            assert name not in now, name
        elif name != "tracks/tmrl-train/track.json":
            assert now[name] == (content if isinstance(content, bytes) else content.encode()), name
    assert not (root / "extras").exists() and not (root / "tracks" / "somebody-elses").exists()
    # ... and a root file the new version does not have is left alone.
    assert now["OLD-NOTES.txt"] == b"a root file only the old version has"

    # A folder is replaced as a unit: what only the old version had is gone from it,
    # and is in the backup.
    assert sorted(name for name in now if name.startswith("src/")) == [
        "src/tmrl_speedrun/__init__.py",
        "src/tmrl_speedrun/fresh.py",
        "src/tmrl_speedrun/updates.py",
    ]
    backup = tree(done.backup / "files")
    assert done.backup.parent == root / ".update" and done.backup.name.startswith("backup-0.2-")
    assert backup == {
        name: (content if isinstance(content, bytes) else content.encode())
        for name, content in OLD.items()
        if name != "OLD-NOTES.txt"
    }
    record = json.loads((done.backup / "record.json").read_text(encoding="utf-8"))
    assert (record["from_version"], record["to_version"]) == ("0.2", "0.3")
    assert record["added"] == ["setup.sh", "UPDATE.cmd", "openplanet"]
    assert set(record["replaced"]) | set(record["added"]) == set(done.replaced)
    assert done.left_out == LEFT_OUT
    # Nothing else is left in the updater's workplace: no download, no staging folder.
    assert workplace(root) == [done.backup.name, "update.lock"]

    # The person's own recipe is carried into the new configs folder (a run names its
    # recipe), next to the new version's recipes.
    assert sorted(name for name in now if name.startswith("configs/")) == [
        "configs/added.toml",
        "configs/mine.toml",
        "configs/shared.toml",
    ]
    assert now["configs/mine.toml"] == b"a recipe the person made"
    assert now["configs/shared.toml"] == b"new recipe"
    # On a bundled track the new line is in place, with the person's best time and blocks.
    assert now["tracks/tmrl-train/centerline.csv"] == b"new line"
    assert json.loads(now["tracks/tmrl-train/track.json"]) == {
        **NEW_TRACK,
        "pb_seconds": 49.314,
        "kill_blocks": OLD_TRACK["kill_blocks"],
    }


def test_nothing_from_the_zip_is_run_or_imported(tmp_path: Path) -> None:
    root = install_old(tmp_path / "trainer")
    marker = tmp_path / "the-zips-code-ran"
    code = f"open({str(marker)!r}, 'w').write('ran')\n"
    files = {
        **new_files(),
        "src/tmrl_speedrun/__init__.py": code,
        "src/tmrl_speedrun/updates.py": code,
        "src/tmrl_speedrun/file_lock.py": code,
        "src/sitecustomize.py": code,
        "tools/update.py": code,
        "tools/zipfile.py": code,
        "tools/json.py": code,
    }
    packed = make_zip(files)
    modules = set(sys.modules)
    done = updates.install(update_for(packed), root, opener=Site(download=packed))
    assert done.version == "0.3" and (root / "tools" / "zipfile.py").is_file()
    assert not marker.exists()
    assert not {name for name in set(sys.modules) - modules if "tmrl" in name or "update" in name}
    # Proof that the marker works: running the new file does make it.
    exec(compile(code, "the zip's code", "exec"), {})
    assert marker.is_file()


def test_start_files_for_linux_can_be_run_after_an_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    marked: list[tuple[str, int]] = []
    real = os.chmod

    def chmod(path: Any, mode: int, **options: Any) -> None:
        marked.append((Path(path).name, mode))
        real(path, mode, **options)

    monkeypatch.setattr(updates, "_POSIX", True)
    monkeypatch.setattr(updates.os, "chmod", chmod)
    apply_new(root)
    start_files = sorted(item for item in marked if item[0].endswith(".sh"))
    assert start_files == [("helper.sh", 0o755), ("setup.sh", 0o755)]
    if os.name != "nt":
        assert (root / "setup.sh").stat().st_mode & 0o111 == 0o111
        assert (root / "SETUP.cmd").stat().st_mode & 0o111 == 0


def test_a_zip_that_changed_after_it_was_checked_is_not_unpacked(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    path = saved(root, make_zip())
    steps = updates.plan(path, root, "0.3")
    path.write_bytes(make_zip({**new_files(), "tools/extra.py": "slipped in afterwards"}))
    with pytest.raises(UpdateError, match="changed after it was checked"):
        updates.apply(steps, root)
    assert trainer(root) == before
    assert not [name for name in workplace(root) if name.startswith(("staging", "backup"))]


def test_the_download_is_read_once_and_must_be_the_bytes_that_were_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path / "trainer")
    before = trainer(root)
    packed = make_zip()
    other = make_zip({**new_files(), "tools/extra.py": "slipped in afterwards"})
    real_fetch = updates.fetch

    def fetch_then_swap(update: Update, folder: Any, **how: Any) -> Path:
        path = real_fetch(update, folder, **how)
        path.write_bytes(other)  # another program changes the file after its checks
        return path

    monkeypatch.setattr(updates, "fetch", fetch_then_swap)
    with pytest.raises(UpdateError, match="changed after it was checked") as refused:
        updates.install(update_for(packed), root, opener=Site(download=packed))
    assert refused.value.intact and trainer(root) == before
    assert workplace(root) == ["update.lock"]
    monkeypatch.setattr(updates, "fetch", real_fetch)
    # The whole way reads the file once: checked, planned and unpacked from those bytes.
    reads: list[Path] = []
    real_read = updates._read_zip

    def read(path: Path) -> bytes:
        reads.append(path)
        return real_read(path)

    monkeypatch.setattr(updates, "_read_zip", read)
    assert updates.install(update_for(packed), root, opener=Site(download=packed)).version == "0.3"
    assert len(reads) == 1
    # A plan names the fingerprint of what it checked; other bytes, or none, are refused.
    second = install_old(tmp_path / "second")
    steps = updates.plan(saved(second, packed), second, "0.3")
    assert steps.sha256 == hashlib.sha256(packed).hexdigest()
    for odd, given in ((steps, other), (dataclasses.replace(steps, sha256=""), None)):
        with pytest.raises(UpdateError, match="changed after it was checked"):
            updates.apply(odd, second, data=given)
    assert updates.installed_version(second) == "0.2"


def _folder_link(link: Path, target: Path) -> bool:
    """A link from ``link`` to the folder ``target``: a symbolic link, or on Windows a
    junction (which needs no special rights). False when neither can be made here."""

    try:
        link.symlink_to(target, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return True
        except (ImportError, AttributeError, OSError):
            pass
    return False


def test_nothing_is_moved_through_a_tracks_folder_that_is_a_link(tmp_path: Path) -> None:
    root = install_old(tmp_path / "trainer")
    collection = tmp_path / "my-track-collection"
    shutil.move(str(root / "tracks"), str(collection))
    if not _folder_link(root / "tracks", collection):
        pytest.skip("no folder link can be made here")
    theirs = tree(collection)
    steps = updates.plan(saved(root, make_zip()), root, "0.3")
    with pytest.raises(UpdateError, match="tracks/ in this folder is a link") as refused:
        updates.apply(steps, root)
    # Nothing was moved, here or in the linked folder, and nothing is left half done.
    assert refused.value.intact and tree(collection) == theirs
    assert updates.installed_version(root) == "0.2"
    assert (root / "src" / "tmrl_speedrun" / "updates.py").read_text() == "old updater"
    assert not [name for name in workplace(root) if name.startswith(("staging", "backup"))]

    # Going back is refused the same way: a folder updated with tracks/ as it was, whose
    # tracks/ is made a link afterwards.
    second = install_old(tmp_path / "second")
    apply_new(second)
    later = tmp_path / "later-collection"
    shutil.move(str(second / "tracks"), str(later))
    assert _folder_link(second / "tracks", later)
    theirs = tree(later)
    with pytest.raises(UpdateError, match="tracks/ in this folder is a link") as refused:
        updates.rollback(second)
    assert refused.value.intact and tree(later) == theirs
    assert updates.installed_version(second) == "0.3" and len(updates.backups(second)) == 1


def test_a_zip_that_lies_about_a_files_size_is_refused_when_unpacked(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    honest = make_zip({**new_files(), "docs/big.md": b"0123456789" * 5000})
    # Its directory says the file is 10 bytes; the packed data is 50,000.
    lying = patch_directory(honest, f"{TOP}/docs/big.md", 24, (10).to_bytes(4, "little"))
    path = saved(root, lying)
    steps = updates.plan(path, root, "0.3")
    assert dict(steps.files)["docs/big.md"] == 10
    with pytest.raises(UpdateError, match="could not be unpacked") as refused:
        updates.apply(steps, root)
    assert refused.value.intact
    assert trainer(root) == before
    assert not [name for name in workplace(root) if name.startswith(("staging", "backup"))]


def fail_at(
    monkeypatch: pytest.MonkeyPatch, count: int, error: BaseException, *, once: bool
) -> list[int]:
    """Make the ``count``-th move of a folder fail (and every later one, unless ``once``)."""

    real = updates._move
    calls = [0]

    def move(source: Path, target: Path) -> None:
        calls[0] += 1
        if calls[0] == count or (calls[0] > count and not once):
            raise error
        real(source, target)

    monkeypatch.setattr(updates, "_move", move)
    return calls


@pytest.mark.parametrize("failing_move", [1, 2, 5, 12, 20, 23])
def test_a_failure_in_the_middle_of_the_swap_puts_everything_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_move: int
) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    path = saved(root, make_zip())
    steps = updates.plan(path, root, "0.3")
    calls = fail_at(monkeypatch, failing_move, OSError(28, "No space left on device"), once=True)
    with pytest.raises(UpdateError, match="could not be replaced") as refused:
        updates.apply(steps, root)
    assert refused.value.intact
    assert calls[0] == failing_move + (failing_move - 1)  # every move made was undone
    # The folder is as it was, to the byte, and no staging folder or backup is left.
    assert trainer(root) == before
    assert workplace(root) == ["download.zip", "update.lock"]
    assert updates.installed_version(root) == "0.2"
    # With the cause gone the same update goes through.
    monkeypatch.undo()
    assert updates.apply(updates.plan(path, root, "0.3"), root).version == "0.3"


def test_a_folder_another_program_holds_open_is_reported_as_such(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    steps = updates.plan(saved(root, make_zip()), root, "0.3")
    fail_at(monkeypatch, 9, PermissionError(13, "Access is denied"), once=True)
    with pytest.raises(UpdateError, match="another program has a file in it open") as refused:
        updates.apply(steps, root)
    assert refused.value.intact and trainer(root) == before


def test_when_not_everything_can_be_put_back_the_error_says_what_to_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    kept = mine(root)
    steps = updates.plan(saved(root, make_zip()), root, "0.3")
    fail_at(monkeypatch, 3, OSError("the disk went away"), once=False)
    with pytest.raises(UpdateError, match="Move these back by hand") as refused:
        updates.apply(steps, root)
    assert not refused.value.intact
    assert "version.json" in str(refused.value) and "belongs at" in str(refused.value)
    # What could not be moved back is still in the backup: nothing was deleted.
    backup = next(path for path in (root / ".update").iterdir() if path.name.startswith("backup"))
    assert (backup / "files" / "version.json").read_text() == OLD["version.json"]
    assert (root / "version.json").read_text() == new_files()["version.json"]
    assert mine(root) == kept


def test_ctrl_c_in_the_middle_of_the_swap_also_puts_everything_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    steps = updates.plan(saved(root, make_zip()), root, "0.3")
    fail_at(monkeypatch, 7, KeyboardInterrupt(), once=True)
    with pytest.raises(KeyboardInterrupt):
        updates.apply(steps, root)
    assert trainer(root) == before


def test_the_two_newest_backups_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = install_old(tmp_path)
    stamps = iter(f"202612{day:02d}-090000" for day in range(1, 30))
    monkeypatch.setattr(updates, "_stamp", lambda: next(stamps))
    for version in ("0.3", "0.4", "0.5", "0.10"):
        apply_new(root, version)
    assert updates.installed_version(root) == "0.10"
    kept = updates.backups(root)
    assert [path.name for path in kept] == [  # the newest first
        "backup-0.5-20261204-090000",
        "backup-0.4-20261203-090000",
    ]
    assert workplace(root) == sorted([*(path.name for path in kept), "update.lock"])
    assert (kept[0] / "files" / "README.md").read_text() == "readme of 0.5"
    # Only the updater's own backup folders are ever deleted from its workplace.
    put(root / ".update", {"my-notes/keep.txt": "mine", "backup-of-mine/keep.txt": "mine"})
    apply_new(root, "0.11")
    assert (root / ".update" / "my-notes" / "keep.txt").is_file()
    assert (root / ".update" / "backup-of-mine" / "keep.txt").is_file()
    assert len(updates.backups(root)) == 2


# --------------------------------------------------------------------------------------
# Never while training runs
# --------------------------------------------------------------------------------------


def hold(path: Path) -> Any:
    """Take a lock the way tools/train_forever.py does."""

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    assert try_lock(handle)
    return handle


def test_the_lock_names_are_the_trainers_own() -> None:
    source = (ROOT / "tools" / "train_forever.py").read_text(encoding="utf-8")
    assert 'RUNS_ROOT = PROJECT_ROOT / "runs" / "forever"' in source
    assert f'LOCK_FILE = RUNS_ROOT / "{updates.DRIVER_LOCK}"' in source
    assert f'RUN_LOCK_FILE = "{updates.RUN_LOCK}"' in source
    assert updates.RUNS_FOLDER == ("runs", "forever")


def test_nothing_is_replaced_while_training_runs(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    forever = root / "runs" / "forever"
    packed = make_zip()
    put(
        root,
        {
            f"runs/forever/{name}": b""
            for name in ("main/run.lock", "league-1/run.lock", "driver.lock")
        },
    )
    # Lock files that nobody holds (left by a run that ended or crashed) do not count.
    assert updates.busy(root) == []
    assert updates.busy(tmp_path / "no-such-folder") == []
    before = trainer(root)

    for lock, name in (
        (forever / "main" / "run.lock", "run 'main'"),
        (forever / "league-1" / "run.lock", "run 'league-1'"),
        (forever / "driver.lock", "a session that drives the game"),
    ):
        held = hold(lock)
        try:
            assert updates.busy(root) == [name]
            site = Site(offer(packed), packed)
            with pytest.raises(UpdateError, match="Training is running") as refused:
                updates.install(update_for(packed), root, opener=site)
            assert name in str(refused.value) and refused.value.intact
            assert site.asked == []  # not even downloaded
            steps = updates.plan(saved(root, packed), root, "0.3")
            with pytest.raises(UpdateError, match="Training is running"):
                updates.apply(steps, root)
            with pytest.raises(UpdateError, match="Training is running"):
                updates.rollback(root)
        finally:
            held.close()
        (root / ".update" / "download.zip").unlink()
        assert trainer(root) == before
    # When the run has ended, the same update goes through.
    assert updates.busy(root) == []
    assert updates.install(update_for(packed), root, opener=Site(download=packed)).version == "0.3"


def test_a_run_that_starts_while_the_update_unpacks_stops_it_before_the_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    put(root, {"runs/forever/main/run.lock": b""})
    before = trainer(root)
    steps = updates.plan(saved(root, make_zip()), root, "0.3")
    held: list[Any] = []
    real = updates._carry_over

    def start_training_meanwhile(*args: Any) -> None:
        real(*args)
        held.append(hold(root / "runs" / "forever" / "main" / "run.lock"))

    monkeypatch.setattr(updates, "_carry_over", start_training_meanwhile)
    try:
        with pytest.raises(UpdateError, match="Training is running"):
            updates.apply(steps, root)
    finally:
        held[0].close()
    assert trainer(root) == before


def test_two_updates_never_work_in_one_folder_at_once(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    steps = updates.plan(saved(root, make_zip()), root, "0.3")
    held = hold(root / ".update" / "update.lock")
    try:
        with pytest.raises(UpdateError, match="Another update"):
            updates.apply(steps, root)
        with pytest.raises(UpdateError, match="Another update"):
            updates.rollback(root)
    finally:
        held.close()
    assert trainer(root) == before


def test_a_second_update_never_downloads_while_one_is_at_work(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    packed = make_zip()
    # Another update (the starter's while UPDATE runs, say) holds the folder's lock: this one
    # says so before it downloads anything, and touches nothing.
    held = hold(root / ".update" / "update.lock")
    site = Site(download=packed)
    try:
        with pytest.raises(UpdateError, match="Another update is already at work"):
            updates.install(update_for(packed), root, opener=site)
    finally:
        held.close()
    assert site.asked == [] and trainer(root) == before
    assert workplace(root) == ["update.lock"]

    # The lock is held from before the download to the end: while this update downloads,
    # another cannot take it. Its partial file has a name of its own.
    seen: dict[str, Any] = {}

    class Watching(Site):
        def __call__(self, url: str, timeout: float) -> Answer:
            probe = (root / ".update" / "update.lock").open("a+b")
            try:
                seen["free"] = try_lock(probe)
            finally:
                probe.close()
            return super().__call__(url, timeout)

    done = updates.install(update_for(packed), root, opener=Watching(download=packed))
    assert done.version == "0.3" and seen["free"] is False


def test_each_download_writes_a_partial_file_of_its_own(tmp_path: Path) -> None:
    packed = make_zip()
    names: list[str] = []

    class Looking(Answer):
        def read(self, size: int = -1) -> bytes:
            names.extend(path.name for path in (tmp_path / ".update").glob("*.part"))
            return super().read(size)

    for _ in range(2):
        path = updates.fetch(update_for(packed), tmp_path, opener=Site(download=Looking(packed)))
        assert path.read_bytes() == packed
    parts = sorted(set(names))
    assert len(parts) == 2 and all(name.startswith(f"{TOP}-0.3.zip.") for name in parts)
    assert workplace(tmp_path) == [f"{TOP}-0.3.zip"]  # neither is left


def test_a_source_checkout_is_never_updated_over(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    (root / ".git").mkdir()
    before = trainer(root)
    packed = make_zip()
    site = Site(download=packed)
    with pytest.raises(UpdateError, match="source checkout"):
        updates.install(update_for(packed), root, opener=site)
    with pytest.raises(UpdateError, match="source checkout"):
        updates.apply(updates.plan(saved(root, packed), root, "0.3"), root)
    assert site.asked == [] and trainer(root) == before


# --------------------------------------------------------------------------------------
# Going back
# --------------------------------------------------------------------------------------


def test_going_back_puts_the_old_version_in_place_again(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    with pytest.raises(UpdateError, match="no backup"):
        updates.rollback(root)
    done = apply_new(root)
    # After the update the person made a recipe and changed their best time on the map.
    put(root, {"configs/made-later.toml": "a recipe made after the update"})
    record = json.loads((root / "tracks" / "tmrl-train" / "track.json").read_text())
    put(root, {"tracks/tmrl-train/track.json": json.dumps({**record, "pb_seconds": 48.9})})
    put(root, {"runs/forever/main/state.pt": b"trained on with the new version"})
    kept = mine(root)

    back = updates.rollback(root)
    assert (back.version, back.undone_version) == ("0.2", "0.3")
    assert updates.installed_version(root) == "0.2"
    now = trainer(root)
    # The old code is back, byte for byte; what the update had added is gone again.
    expected = {
        **before,
        "runs/forever/main/state.pt": b"trained on with the new version",
        # Recipes are never taken away: the person's later one, and the one 0.3 brought.
        "configs/made-later.toml": b"a recipe made after the update",
        "configs/added.toml": b"a recipe the new version brings",
    }
    old_track = {**OLD_TRACK, "pb_seconds": 48.9}
    assert json.loads(now.pop("tracks/tmrl-train/track.json")) == old_track
    del expected["tracks/tmrl-train/track.json"]
    assert now == expected
    for added in ("UPDATE.cmd", "setup.sh", "openplanet"):
        assert not (root / added).exists()
    assert mine(root) == kept
    # The backup is used up; what was taken out is kept once, in its own folder.
    assert not done.backup.exists() and updates.backups(root) == []
    assert back.undone.name.startswith("undone-0.3-")
    assert (back.undone / "files" / "src" / "tmrl_speedrun" / "fresh.py").is_file()
    assert workplace(root) == [back.undone.name, "update.lock"]
    with pytest.raises(UpdateError, match="no backup"):
        updates.rollback(root)
    # The newer version can be put in place again afterwards.
    assert apply_new(root).version == "0.3"
    assert not [name for name in workplace(root) if name.startswith("undone")]


def test_going_back_twice_goes_back_two_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    stamps = iter(f"202612{day:02d}-090000" for day in range(1, 30))
    monkeypatch.setattr(updates, "_stamp", lambda: next(stamps))
    apply_new(root, "0.3")
    apply_new(root, "0.4")
    assert updates.rollback(root).version == "0.3"
    assert (root / "README.md").read_text() == "readme of 0.3"
    assert updates.rollback(root).version == "0.2"
    assert (root / "README.md").read_text() == "old readme"
    assert (root / "src" / "tmrl_speedrun" / "gone.py").is_file()


def test_a_failure_while_going_back_leaves_the_new_version_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    done = apply_new(root)
    after_update = trainer(root)
    fail_at(monkeypatch, 6, OSError("the disk is full"), once=True)
    with pytest.raises(UpdateError, match="could not be replaced") as refused:
        updates.rollback(root)
    assert refused.value.intact
    assert trainer(root) == after_update and updates.installed_version(root) == "0.3"
    assert done.backup.is_dir() and workplace(root) == [done.backup.name, "update.lock"]
    monkeypatch.undo()
    assert updates.rollback(root).version == "0.2"


def test_a_backup_with_an_odd_record_is_not_put_back(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    done = apply_new(root)
    after_update = trainer(root)
    record_file = done.backup / "record.json"
    good = json.loads(record_file.read_text(encoding="utf-8"))
    for odd in (
        "not json",
        json.dumps([good]),
        json.dumps({**good, "kind": "something else"}),
        json.dumps({**good, "replaced": "src"}),
        # Names a backup must never be allowed to move: the person's own things.
        json.dumps({**good, "replaced": [*good["replaced"], "runs"]}),
        json.dumps({**good, "added": ["this-pc.json"]}),
        json.dumps({**good, "added": ["tracks/my-map"]}),
        json.dumps({**good, "added": [".venv"]}),
        json.dumps({**good, "replaced": [*good["replaced"], "../outside"]}),
        json.dumps({**good, "replaced": [*good["replaced"], "src/../runs"]}),
        json.dumps({**good, "added": [["src"]]}),
        json.dumps({**good, "added": ["src"]}),  # named twice
    ):
        record_file.write_text(odd, encoding="utf-8")
        with pytest.raises(UpdateError, match="record"):
            updates.rollback(root)
        assert trainer(root) == after_update
    # A backup that lost a folder is not put back in part.
    record_file.write_text(json.dumps(good), encoding="utf-8")
    (done.backup / "files" / "README.md").unlink()
    with pytest.raises(UpdateError, match="not complete"):
        updates.rollback(root)
    assert trainer(root) == after_update


# --------------------------------------------------------------------------------------
# The whole way, and the command
# --------------------------------------------------------------------------------------


def test_the_whole_way_from_the_look_to_the_new_version(tmp_path: Path) -> None:
    root = install_old(tmp_path)
    kept = mine(root)
    packed = make_zip()
    site = Site(offer(packed, notes="A faster learner."), packed)
    result = updates.check(root, opener=site)
    assert result.update is not None and result.update.notes == "A faster learner."
    said: list[str] = []
    done = updates.install(result.update, root, opener=site, say=said.append)
    assert done.version == "0.3" and updates.installed_version(root) == "0.3"
    assert site.urls() == [updates.INFO_URL, updates.DOWNLOAD_URL]
    assert [line.split()[0] for line in said] == ["Downloading", "Checking", "Putting"]
    assert mine(root) == kept
    # The website now offers nothing newer.
    assert updates.check(root, opener=site) == updates.CheckResult(installed="0.3")


def test_an_unexpected_failure_is_reported_in_plain_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    packed = make_zip()

    def broken(*_args: Any, **_options: Any) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(updates, "_carry_over", broken)
    with pytest.raises(UpdateError, match="Something unexpected went wrong") as refused:
        updates.install(update_for(packed), root, opener=Site(download=packed))
    assert refused.value.intact and trainer(root) == before
    assert workplace(root) == ["update.lock"]  # the download is deleted


RUNS_ITS_OWN_UPDATE = """
import json, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from tmrl_speedrun import updates

assert Path(updates.__file__).resolve().parent == root / "src" / "tmrl_speedrun"
done = updates.apply(updates.plan(Path(sys.argv[1]), root, sys.argv[2]), root)
print(json.dumps({"version": updates.installed_version(root), "replaced": list(done.replaced)}))
"""


def test_an_update_can_replace_the_very_code_that_runs_it(tmp_path: Path) -> None:
    """The updater lives in the folders it replaces. Here a program of its own runs a
    script in tools/ that loads the updater from src/ of the same folder (as UPDATE.cmd
    and the panel do) and updates that folder: on Windows a folder in use cannot always
    be moved, so this is tried for real."""

    root = install_old(tmp_path / "trainer")
    for name in ("__init__.py", "updates.py", "file_lock.py", "forever_files.py"):
        shutil.copyfile(
            ROOT / "src" / "tmrl_speedrun" / name, root / "src" / "tmrl_speedrun" / name
        )
    (root / "tools" / "run_update.py").write_text(RUNS_ITS_OWN_UPDATE, encoding="utf-8")
    kept = mine(root)
    packed = saved(tmp_path, make_zip(), "new.zip")
    result = subprocess.run(
        [sys.executable, str(root / "tools" / "run_update.py"), str(packed), "0.3"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    done = json.loads(result.stdout.strip().splitlines()[-1])
    assert done["version"] == "0.3" and {"src", "tools"} <= set(done["replaced"])
    assert (root / "src" / "tmrl_speedrun" / "updates.py").read_text() == "new updater"
    assert not (root / "tools" / "run_update.py").exists()  # tools was replaced whole
    backup = updates.backups(root)[0] / "files"
    assert (backup / "tools" / "run_update.py").is_file()
    assert (backup / "src" / "tmrl_speedrun" / "updates.py").read_bytes() == (
        ROOT / "src" / "tmrl_speedrun" / "updates.py"
    ).read_bytes()
    assert mine(root) == kept


def _load_tool() -> Any:
    spec = importlib.util.spec_from_file_location("update_tool", ROOT / "tools" / "update.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_update_command_looks_asks_updates_and_goes_back(tmp_path: Path) -> None:
    tool = _load_tool()
    root = install_old(tmp_path)
    put(root, {"runs/forever/main/run.lock": b""})
    before = trainer(root)
    packed = make_zip()
    site = Site(offer(packed, notes="A faster learner."), packed)
    said: list[str] = []

    def run(*words: str, answer: str = "") -> int:
        said.clear()
        return tool.main(
            list(words), root=root, opener=site, say=said.append, ask=lambda _question: answer
        )

    # A look changes nothing.
    assert run("check") == 0
    assert "Version 0.3 is available" in said[0] and "version 0.2" in said[0]
    assert said[1] == "What is new: A faster learner."
    assert trainer(root) == before and site.urls() == [updates.INFO_URL]
    # Without a yes nothing is downloaded or changed.
    assert run(answer="no") == 1 and said[-1] == "Not updated. Nothing was changed."
    assert run("apply", answer="") == 1
    assert trainer(root) == before and updates.DOWNLOAD_URL not in site.urls()
    # While training runs the command refuses, and says how to stop it.
    held = hold(root / "runs" / "forever" / "main" / "run.lock")
    try:
        assert run("apply", "--yes") == 1
        assert "Training is running" in said[-1] and "run 'main'" in said[-1]
    finally:
        held.close()
    assert trainer(root) == before
    # With a yes (typed, or given beforehand) the new version is put in place.
    assert run("apply", answer="yes") == 0
    text = "\n".join(said)
    assert "Updated to version 0.3" in text and "left out" in text and "rollback" in text
    assert "your runs" in text and "backup" in text
    assert updates.installed_version(root) == "0.3"
    assert run("check") == 0 and "nothing newer" in said[0]
    # "apply" ends with 0 only when it changed the folder: a program that starts it (the
    # AI Trainer window) can tell "updated" from "nothing to update".
    assert run("apply", "--yes") == 2 and "nothing newer" in said[0]
    # And back.
    assert run("rollback", answer="n") == 1 and updates.installed_version(root) == "0.3"
    assert run("rollback", "--yes") == 0 and "Back on version 0.2" in "\n".join(said)
    assert updates.installed_version(root) == "0.2"
    assert run("rollback", "--yes") == 1 and "no backup" in said[0]
    # A failure is said in a sentence, with nothing changed.
    site.download = packed[:-5]
    assert run("apply", "--yes") == 1
    assert said[-1].startswith("Not updated:") and "as they were" in said[-1]
    site.info = OSError("no internet")
    assert run("check") == 1 and "Could not look for a new version" in said[0]
    assert run("apply", "--yes") == 1 and updates.installed_version(root) == "0.2"


def test_the_copy_has_its_version_and_its_update_start_files() -> None:
    record = json.loads((ROOT / "version.json").read_text(encoding="utf-8"))
    assert updates.version_key(record["version"]) is not None
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", record["made"])
    windows = (ROOT / "UPDATE.cmd").read_bytes()
    assert b"\r\n" in windows and b"\n" not in windows.replace(b"\r\n", b"")
    # An update may replace the start file while it runs: the line that starts Python also
    # ends the file's work, so nothing is read from a changed file afterwards.
    line = next(line for line in windows.decode().splitlines() if "update.py" in line)
    assert line.startswith('".venv\\Scripts\\python.exe" "tools\\update.py" %*')
    assert line.rstrip().endswith("exit /b")
    linux = (ROOT / "update.sh").read_bytes()
    assert b"\r" not in linux and linux.startswith(b"#!/usr/bin/env bash\n")
    assert linux.rstrip().endswith(b'exec .venv/bin/python tools/update.py "$@"')
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Updating" in readme and "UPDATE.cmd" in readme and "update.sh" in readme


# --------------------------------------------------------------------------------------
# The download's layout since 0.2: one front door, everything else in app/
# --------------------------------------------------------------------------------------


def wrapped_zip(files: dict[str, Any] | None = None, **beside: str) -> bytes:
    """A zip whose trainer folder is ``app/``, with the front door's files beside it."""

    inner = {f"app/{name}": content for name, content in (files or new_files()).items()}
    outer = {"AI Trainer.cmd": "@echo front door\r\n", "start.sh": "#!/usr/bin/env bash\n",
             "README.txt": "double-click AI Trainer"} | beside  # fmt: skip
    return make_zip(inner | outer, folders=(f"{TOP}/", f"{TOP}/app/", f"{TOP}/app/src/"))


def test_a_wrapped_download_installs_its_app_folder_and_leaves_the_front_door_alone(
    tmp_path: Path,
) -> None:
    root = install_old(tmp_path)
    kept = mine(root)
    done = updates.apply(updates.plan(saved(root, wrapped_zip()), root, "0.3"), root)
    assert updates.installed_version(root) == "0.3"
    assert "src" in done.replaced and "tools" in done.replaced
    # Nothing of the wrapper reached the folder: no app/ inside it, no front-door files.
    assert not (root / "app").exists() and not (root / "AI Trainer.cmd").exists()
    assert not (root / "README.txt").exists()
    assert (root / "src" / "tmrl_speedrun" / "fresh.py").is_file()
    assert mine(root) == kept


@pytest.mark.parametrize(
    ("files", "beside", "words"),
    [
        # A wrapped zip may not reach this PC's own folders through app/ either.
        ({**new_files(), "runs/forever/main/state.pt": "x"}, {}, "belongs to this PC"),
        ({**new_files(), "this-pc.json": "{}"}, {}, "settings file"),
        # Beside app/ only the three start files may lie.
        (None, {"evil.cmd": "x"}, "no start file"),
        (None, {"src/tmrl_speedrun/updates.py": "x"}, "no start file"),
    ],
)
def test_a_wrapped_download_is_checked_like_any_other(
    tmp_path: Path, files: Any, beside: dict[str, str], words: str
) -> None:
    root = install_old(tmp_path)
    before = trainer(root)
    with pytest.raises(UpdateError, match=words):
        updates.plan(saved(root, wrapped_zip(files, **beside)), root, "0.3")
    assert trainer(root) == before


def test_the_common_roots_that_come_with_pip_are_trusted_as_well(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A PC whose own store refuses the site still reaches it: pip's roots are added.
    plain = ssl.create_default_context().cert_store_stats()["x509_ca"]
    assert updates.trusted_roots().cert_store_stats()["x509_ca"] > plain
    context = updates.trusted_roots()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname

    # Without pip's roots it still works, on the system's own.
    def gone(name: str) -> Any:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(updates.importlib, "import_module", gone)
    assert updates.trusted_roots().cert_store_stats()["x509_ca"] == plain
