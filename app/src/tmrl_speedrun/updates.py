"""Bring this folder's trainer up to a newer version from its website, carefully.

The website says which version it offers (``/api/trainer``) and hands out that version as one
zip file (``/api/trainer/download``). An update is four steps, each its own function:

    check     ask the website for its version; say whether it is newer than this folder's
    fetch     download the zip into ``.update/`` and compare its size, its SHA-256 and (when
              a key is pinned below) its signature with what ``check`` was told
    plan      read the zip's list of names and decide what would be replaced; one unsafe
              name and the whole zip is refused
    apply     unpack into ``.update/staging-<version>/``, then move the old folders into
              ``.update/backup-.../`` and the new ones in; a failure puts everything back

``rollback`` puts the newest backup back. ``install`` runs fetch, plan and apply in a row,
reading the downloaded zip into memory once: the bytes whose SHA-256 (and signature) were
checked are the very bytes that are planned and unpacked.

Everything that arrives over the network is treated as hostile: the sizes, the shape of the
answer, the names and sizes inside the zip. Nothing from the zip is run or imported here, no
command is built from it, and only the folders and files listed under ``REPLACED_FOLDERS``
and ``_root_file_allowed`` are ever put in place. A person's own things are never touched:
``runs/``, the tracks of their own maps, ``this-pc.json``, ``.venv/`` and ``.python/``.

What the checks can and cannot promise: with no key pinned (``UPDATE_KEY = None``) the size
and the SHA-256 come from the same website as the zip, so they catch a damaged or cut-off
download, not a website that has been taken over. With a key pinned, a zip is only accepted
with a signature made by that key's secret half, which the website does not hold.

Standard library only. The website's address is a constant here: no setting, environment
variable, file or argument changes which host is asked.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
import importlib
import io
import json
import os
import re
import shutil
import ssl
import stat
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from tmrl_speedrun.file_lock import try_lock, unlock
from tmrl_speedrun.forever_files import retry_while_busy

# The one place updates come from. Always https; see ``open_site``.
SITE_ORIGIN = "https://tm-ai-panel.trainingdesk-dcb272.workers.dev"
INFO_URL = SITE_ORIGIN + "/api/trainer"
DOWNLOAD_URL = SITE_ORIGIN + "/api/trainer/download"

# The public half (n, e) of the key that signs a version's zip, or None while no key is
# pinned. With a key here, ``fetch`` accepts a zip only with a valid signature; with None
# it relies on the size and the SHA-256 alone. What is signed is the SHA-256 digest of the
# zip file's bytes (RSA, PKCS#1 v1.5 padding, SHA-256; the key's e must be 65537 and its n
# at least 2048 bits). The website gives the signature as hex of exactly as many bytes as
# the key is long: ``format(signature_number, "0512x")`` for a 2048-bit key.
# Pinned 2026-11-25: an RSA key of 3072 bits whose private half is on the owner's PC only
# (never on the website, never in a download). SHA-256 of the public key (DER):
# dfb09035d6f0203c62f53475c807716ade55d24543dd8bdc77314cee895463ee
_UPDATE_KEY_N = int(
    "adc0588ba1731520530b07df84f3ab79a0d84dadc5a63a5b29534ac93cc2c200"
    "0299623a88f2f8eb3cd682936795bc0746318d8a30a00b4073f2c0cf1d81ce2b"
    "e319faa6fdefbc86a80fed8918aa7dadf2a203790472d2af135ddc9773238154"
    "ad87950f4d5252d726a841cf69476138b94eb7174d05e526d5d357b9616f8106"
    "f6f3ce7982f0b69c6d04d642b83292968556a04eef821665cde44c0d2d52b284"
    "f77e2ce9bfcce87c04bdd5cd994b7068540b924adc83f949538d0847165e8451"
    "e832b2d509d7b042d42b88ec5ce26a58ad35237beff202069caf749045b881ad"
    "ba964bbbd63eb748fdb1148d460990ca0d88fbd660fc80ec7765ca4812f8961d"
    "7792f0411054a8c509c06ca78eba561d6aa41639d00186698d2e89ebf9451492"
    "696a09517d7f4e29289c94c4885c0bd6dabba89c1163bbeadfeb691cdfb8759a"
    "a579091a14ed9a79cad05fec2efc2fbf5fc54b7863b5ec99af430f74078f7c36"
    "9d3123f6603ed17f3d9bc02b9f69c8604a1e1ff02f64a6a1e08a8f95f23834d5",
    16,
)
UPDATE_KEY: tuple[int, int] | None = (_UPDATE_KEY_N, 65537)

VERSION_FILE = "version.json"
TOP_FOLDER = "tm-ai-trainer"  # the single folder every name in the zip must be under
# Since version 0.2 the download shows a person one front door: the trainer's folder is
# app/ inside the top folder, and beside it lie only the few start files named here.
# Those are the unzipped folder's own and are never installed by an update.
APP_FOLDER = "app"
OUTER_FILES = ("AI Trainer.cmd", "start.sh", "README.txt")
UPDATE_FOLDER = ".update"  # downloads, the staging folder and the backups live here
LOCK_NAME = "update.lock"
BACKUP_RECORD = "record.json"
BACKUP_KIND = "tm_ai_trainer_backup_v1"
BACKUPS_KEPT = 2

# Limits on what the network may send.
CHECK_TIMEOUT_S = 8.0
FETCH_TIMEOUT_S = 30.0  # for each wait on the connection
FETCH_DEADLINE_S = 900.0  # for the whole download
MAX_INFO_BYTES = 64 * 1024
MAX_ZIP_BYTES = 80 * 1024 * 1024
MAX_ENTRIES = 5_000
MAX_UNPACKED_BYTES = 300 * 1024 * 1024
MAX_NOTES_CHARS = 400
MAX_SIGNATURE_HEX = 2048  # a key of up to 8192 bits
MAX_VERSION_FILE_BYTES = 4096
MAX_NAME_CHARS = 200
PIECE_BYTES = 64 * 1024
MOVE_TIMEOUT_S = 3.0  # how long a move waits for a virus scanner to let go of a new file

# What an update may put in place. A folder is replaced whole.
REPLACED_FOLDERS = ("src", "tools", "configs", "docs", "openplanet", "tests")
BUNDLED_TRACKS = ("tmrl-train", "simple")  # under tracks/; every other track is the person's
ROOT_FILE_NAMES = ("README.md", "LICENSE", "pyproject.toml", "MADE-FROM.txt", VERSION_FILE)
ROOT_FILE_SUFFIXES = (".cmd", ".sh", ".md", ".txt")  # start files and plain documents
# This PC's own: a zip that holds any of these is refused outright.
PROTECTED_TOP = ("runs", ".venv", ".python", UPDATE_FOLDER)
PROTECTED_ROOT_FILES = ("this-pc.json",)
# Every version has to bring the updater itself, so the next update and the way back work.
REQUIRED_FILES = (VERSION_FILE, "tools/update.py", "src/tmrl_speedrun/updates.py")
# A person's own things that live inside a replaced folder are carried into the new one:
# recipes they made in configs/ (a run names its recipe file, so a recipe an update dropped
# is kept too), and what they set on a bundled track (their best time, their kill blocks).
KEPT_OLD_FILES_IN = ("configs",)
KEPT_TRACK_VALUES = ("pb_seconds", "kill_blocks")
TRACK_RECORD = "track.json"

# The trainer's own lock files (tools/train_forever.py): the operating system holds each
# one for as long as its session lives, and lets go when the session ends or crashes.
RUNS_FOLDER = ("runs", "forever")
DRIVER_LOCK = "driver.lock"  # a session that drives the game
RUN_LOCK = "run.lock"  # one in every run folder: a headless run, a league, a fine-tuning

_POSIX = os.name != "nt"
_VERSION = re.compile(r"[0-9]{1,9}(?:\.[0-9]{1,9}){0,5}")
_ANY_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.-]{0,23}")  # what the site may call one
_SHA256 = re.compile(r"[0-9a-f]{64}")
_HEX = re.compile(r"(?:[0-9a-f]{2})+")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# One part of a path inside the zip: plain letters, digits and a few signs, not hidden,
# and nothing Windows would quietly read as another name (a dot or a space at the end).
_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+() -]{0,99}")
_DEVICE_NAMES = frozenset(
    ["con", "prn", "aux", "nul"]
    + [f"{kind}{digit}" for kind in ("com", "lpt") for digit in "123456789"]
)
_BACKUP_NAME = re.compile(r"backup-[0-9A-Za-z.-]{1,24}-([0-9]{8}-[0-9]{6})(?:-([0-9]{1,3}))?")
# The fixed bytes that stand before a SHA-256 digest in a PKCS#1 v1.5 signature (RFC 8017).
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")
_NETWORK_TROUBLE = (OSError, http.client.HTTPException)
# Everything Python's zip reader is known to raise on a damaged or hostile file.
_ZIP_TROUBLE = (
    zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, struct.error, OSError, ValueError,
    NotImplementedError, RuntimeError, EOFError, OverflowError, KeyError, IndexError,
)  # fmt: skip


class UpdateError(Exception):
    """An update step was refused or failed. The text is a plain sentence for the person.

    ``intact`` says whether the folder's trainer is as it was before the step. It is False
    only when moving the folders failed half way and they could not all be moved back; the
    text then names what to move back by hand.
    """

    def __init__(self, text: str, *, intact: bool = True) -> None:
        super().__init__(text)
        self.intact = intact


@dataclass(frozen=True, slots=True)
class Update:
    """A version the website offers, as ``check`` read it."""

    version: str
    size_bytes: int  # the zip's size; the answer's "bytes"
    sha256: str  # 64 hex characters, lower case
    notes: str = ""
    signature: str = ""  # hex, lower case; "" when the website gave none
    made: str = ""  # the day the version was made, when given


@dataclass(frozen=True, slots=True)
class CheckResult:
    """What a look for a new version found: an update, none, or why the look failed."""

    installed: str  # this folder's version; "" when it has none
    update: Update | None = None
    problem: str = ""  # a plain reason when the website could not be asked or understood


@dataclass(frozen=True, slots=True)
class Plan:
    """What a checked zip would change, decided from its names alone."""

    zip_path: Path
    version: str  # the version the zip holds
    files: tuple[tuple[str, int], ...]  # (path inside the folder, bytes) of what is unpacked
    replaced: tuple[str, ...]  # the folders and root files that are swapped, each whole
    left_out: tuple[str, ...]  # paths in the zip that an update may not put in place
    # The SHA-256 of the zip's bytes that were checked (through ``install``: the signed
    # one). ``apply`` unpacks only bytes with this fingerprint.
    sha256: str = ""


@dataclass(frozen=True, slots=True)
class Applied:
    """An update that is in place."""

    old_version: str
    version: str
    backup: Path  # where the replaced folders and files are kept
    replaced: tuple[str, ...]
    left_out: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RolledBack:
    """A backup that was put back."""

    version: str  # the version that is in place again ("" when it was not recorded)
    undone_version: str  # the version that was taken out
    undone: Path  # where the taken-out folders and files are kept


class Answer(Protocol):
    """The part of an HTTP answer that is used (``http.client.HTTPResponse`` has it)."""

    status: int

    def read(self, amount: int = -1) -> bytes: ...

    def geturl(self) -> str: ...

    def close(self) -> None: ...


# Opens a URL with a timeout in seconds. Tests pass their own; the trainer uses open_site.
Opener = Callable[[str, float], Answer]


# --------------------------------------------------------------------------------------
# Versions
# --------------------------------------------------------------------------------------


def version_key(text: object) -> tuple[int, ...] | None:
    """The numbers of a dotted version ("0.10" -> (0, 10)); None for anything else."""

    if not isinstance(text, str) or _VERSION.fullmatch(text) is None:
        return None
    return tuple(int(part) for part in text.split("."))


def is_newer(candidate: object, installed: object) -> bool:
    """Whether ``candidate`` is a strictly newer version than ``installed``.

    Only dotted numbers count as versions: anything else is older than every dotted number,
    and is never something to update to. "0.2" and "0.2.0" are the same version.
    """

    new = version_key(candidate)
    if new is None:
        return False
    old = version_key(installed)
    if old is None:
        return True
    width = max(len(new), len(old))
    return new + (0,) * (width - len(new)) > old + (0,) * (width - len(old))


def installed_version(root: str | Path) -> str:
    """The version written in this folder's ``version.json``; "" when there is none."""

    record = _read_json_file(Path(root) / VERSION_FILE, MAX_VERSION_FILE_BYTES)
    version = record.get("version") if isinstance(record, dict) else None
    return version if isinstance(version, str) else ""


# --------------------------------------------------------------------------------------
# Asking the website
# --------------------------------------------------------------------------------------


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """The website's own address answers, or nobody does: a redirect is never followed."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise UpdateError(
            f"The website sent the request on to another address (HTTP {code}); that is refused."
        )


def trusted_roots() -> ssl.SSLContext:
    """The certificates a connection is checked against: the system's own, and the common
    public roots that come with pip (certifi) when they can be found.

    The system's alone are not enough on every PC. Windows gives Python only what is in
    its certificate store, and a store with an old, expired certificate for the site's
    chain makes Python refuse a perfectly good site ("certificate has expired"; seen on
    the PC this was built on, 2026-11-25). Certificate and host name are still checked
    in full; this only adds roots to check against."""

    context = ssl.create_default_context()
    for name in ("certifi", "pip._vendor.certifi"):
        try:
            context.load_verify_locations(cafile=importlib.import_module(name).where())
            break
        except Exception:  # not installed, or its file is unreadable: the system's do
            continue
    return context


def _site_opener() -> urllib.request.OpenerDirector:
    """What speaks to the website: HTTPS only, certificate checked, no redirect, no proxy.

    Only the handlers listed here exist, so nothing but https can be spoken at all (no
    http, ftp or file addresses), and no proxy setting of the PC or its environment is
    used: the connection goes to the website itself or fails.
    """

    context = trusted_roots()  # checks the certificate and the host name
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.HTTPSHandler(context=context),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        urllib.request.UnknownHandler(),
        _NoRedirects(),
    ):
        opener.add_handler(handler)
    return opener


def open_site(url: str, timeout: float) -> Answer:
    """Open one of the website's two addresses (see ``_site_opener`` for how)."""

    if not url.startswith(SITE_ORIGIN + "/"):
        raise UpdateError("Only the trainer's own website is ever asked.")
    request = urllib.request.Request(
        url, headers={"User-Agent": "tm-ai-trainer-updater", "Accept": "*/*"}, method="GET"
    )
    answer: Answer = _site_opener().open(request, timeout=timeout)
    return answer


def _why(error: BaseException) -> str:
    """A network failure in a few plain words."""

    reason = getattr(error, "reason", error)
    if isinstance(reason, ssl.SSLCertVerificationError):
        return "its certificate was not accepted"
    if isinstance(reason, TimeoutError):
        return "no answer in time"
    return _shown(str(reason) or type(reason).__name__, 120)


def _get(
    url: str,
    opener: Opener,
    timeout: float,
    limit: int,
    take: Callable[[bytes], None],
    *,
    too_many: str,
    deadline_s: float,
) -> int:
    """Read one answer of the website piece by piece into ``take``; returns its size.

    Stops with ``UpdateError`` at anything but a plain "200" from the very address asked,
    as soon as more than ``limit`` bytes have arrived, and when the whole takes too long.
    Network trouble of every kind comes out as ``UpdateError`` too.
    """

    started = time.monotonic()
    try:
        answer = opener(url, timeout)
    except UpdateError:
        raise
    except urllib.error.HTTPError as exc:
        raise UpdateError(f"The website answered with an error (HTTP {exc.code}).") from None
    except (*_NETWORK_TROUBLE, ValueError) as exc:
        raise UpdateError(f"The website could not be reached ({_why(exc)}).") from None
    try:
        status = getattr(answer, "status", None)
        if status != 200:
            raise UpdateError(f"The website answered HTTP {_shown(str(status), 12)}, not the file.")
        if answer.geturl() != url:
            raise UpdateError("The answer came from another address than the one asked.")
        total = 0
        while True:
            try:
                piece = answer.read(PIECE_BYTES)
            except _NETWORK_TROUBLE as exc:
                raise UpdateError(f"The connection broke off ({_why(exc)}).") from None
            if not piece:
                return total
            total += len(piece)
            if total > limit:
                raise UpdateError(too_many)
            if time.monotonic() - started > deadline_s:
                raise UpdateError("The website took too long to send its answer.")
            take(piece)
    finally:
        with contextlib.suppress(Exception):
            answer.close()


def _clean_notes(text: str) -> str:
    """Notes as one short line of printable characters (they are shown to the person)."""

    printable = "".join(character if character.isprintable() else " " for character in text)
    return " ".join(printable.split())[:MAX_NOTES_CHARS]


def _read_offer(raw: bytes, installed: str) -> Update | None:
    """The update in the website's answer, None when it offers nothing newer.

    Raises ``UpdateError`` when the answer is not the record that is expected.
    """

    odd = UpdateError("The website's answer was not the record that is expected.")
    try:
        record = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise odd from None
    if not isinstance(record, dict) or not isinstance(record.get("available"), bool):
        raise odd
    if not record["available"]:
        return None
    version = record.get("version")
    if not isinstance(version, str) or _ANY_VERSION.fullmatch(version) is None:
        raise odd
    if not is_newer(version, installed):
        return None
    size = record.get("bytes")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise odd
    if size > MAX_ZIP_BYTES:
        raise UpdateError(
            f"The website announces a download of more than {megabytes(MAX_ZIP_BYTES)}, "
            "which is refused."
        )
    sha256 = record.get("sha256")
    if sha256 is None:
        raise UpdateError(
            f"The website offers version {version} without a fingerprint (sha256) to check "
            "the download with."
        )
    if not isinstance(sha256, str) or _SHA256.fullmatch(sha256.lower()) is None:
        raise odd
    notes = record.get("notes")
    signature = record.get("signature")
    if not isinstance(notes, (str, type(None))) or not isinstance(signature, (str, type(None))):
        raise odd
    signature = (signature or "").lower()
    if signature and (len(signature) > MAX_SIGNATURE_HEX or _HEX.fullmatch(signature) is None):
        raise odd
    made = record.get("made")
    return Update(
        version=version,
        size_bytes=size,
        sha256=sha256.lower(),
        notes=_clean_notes(notes or ""),
        signature=signature,
        made=made if isinstance(made, str) and _DATE.fullmatch(made) else "",
    )


def check(
    root: str | Path, *, opener: Opener = open_site, timeout: float = CHECK_TIMEOUT_S
) -> CheckResult:
    """Ask the website whether it offers a newer version than this folder's.

    Never raises for network trouble or a strange answer: the result then carries the
    reason in ``problem``. Nothing is downloaded and nothing in the folder is changed.
    """

    root = Path(root)
    installed = installed_version(root)
    if not (root / VERSION_FILE).is_file():
        # A folder that was not unpacked from a download (the builder's own working folder,
        # say) has no version of its own, and must never be "updated" over.
        return CheckResult(
            installed, problem=f"This folder has no {VERSION_FILE}, so it is not updated."
        )
    body = bytearray()
    try:
        _get(
            INFO_URL, opener, timeout, MAX_INFO_BYTES, body.extend,
            too_many="The website's answer was larger than expected.",
            deadline_s=4 * timeout,
        )  # fmt: skip
        update = _read_offer(bytes(body), installed)
        if update is not None and UPDATE_KEY is not None and not update.signature:
            raise UpdateError(f"The website offers version {update.version} without a signature.")
    except UpdateError as exc:
        return CheckResult(installed, problem=str(exc))
    return CheckResult(installed, update=update)


# --------------------------------------------------------------------------------------
# The download and its checks
# --------------------------------------------------------------------------------------


def signature_ok(digest: bytes, signature_hex: str, key: tuple[int, int]) -> bool:
    """Whether ``signature_hex`` is the key's RSA signature (PKCS#1 v1.5) of a SHA-256 digest.

    Checked the strict way: the one block of bytes a correct signature must turn into is
    built in full (00 01 FF..FF 00, the fixed SHA-256 marker, the digest) and compared for
    equality. Nothing of the signature's own content is parsed, so there is no leniency
    for a forger to use. The key must have e = 65537 and at least 2048 bits.
    """

    modulus, exponent = key
    if exponent != 65537 or modulus.bit_length() < 2048 or len(digest) != 32:
        return False
    size = (modulus.bit_length() + 7) // 8
    if len(signature_hex) != 2 * size or _HEX.fullmatch(signature_hex.lower()) is None:
        return False
    number = int(signature_hex, 16)
    if number >= modulus:
        return False
    tail = b"\x00" + _SHA256_DIGEST_INFO + digest
    expected = b"\x00\x01" + b"\xff" * (size - 2 - len(tail)) + tail
    return hmac.compare_digest(pow(number, exponent, modulus).to_bytes(size, "big"), expected)


def _is_link(path: Path) -> bool:
    """Whether a path is a symbolic link or, on Windows, a junction to somewhere else."""

    is_junction = getattr(os.path, "isjunction", None)  # Python 3.12 and newer
    return path.is_symlink() or (is_junction is not None and is_junction(path))


def _update_folder(root: Path) -> Path:
    folder = root / UPDATE_FOLDER
    if _is_link(folder) or (folder.exists() and not folder.is_dir()):
        raise UpdateError(f"{UPDATE_FOLDER} in this folder is not an ordinary folder.")
    folder.mkdir(exist_ok=True)
    return folder


def _checked_offer(update: Update) -> None:
    """Refuse an ``Update`` whose values are not what ``check`` would have let through."""

    if (
        version_key(update.version) is None
        or not 1 <= update.size_bytes <= MAX_ZIP_BYTES
        or _SHA256.fullmatch(update.sha256) is None
    ):
        raise UpdateError("The update's description is not usable.")


def fetch(
    update: Update,
    root: str | Path,
    *,
    opener: Opener = open_site,
    timeout: float = FETCH_TIMEOUT_S,
) -> Path:
    """Download the offered zip into ``.update/`` and check it; returns the checked file.

    The download stops the moment more bytes arrive than were announced. The file is kept
    only if its size and its SHA-256 are exactly what ``check`` was told, and, when a key
    is pinned in ``UPDATE_KEY``, if its signature is valid; otherwise it is deleted.
    """

    _checked_offer(update)
    folder = _update_folder(Path(root))
    target = folder / f"{TOP_FOLDER}-{update.version}.zip"
    # A name of this attempt's own: no other attempt writes or deletes it (``_tidy`` clears
    # what one that ended badly left).
    part = target.with_name(f"{target.name}.{os.getpid()}-{os.urandom(4).hex()}.part")
    digest = hashlib.sha256()
    kept = False
    try:
        with part.open("wb") as handle:

            def take(piece: bytes) -> None:
                digest.update(piece)
                handle.write(piece)

            size = _get(
                DOWNLOAD_URL, opener, timeout, update.size_bytes, take,
                too_many="More bytes arrived than the website announced; the download was stopped.",
                deadline_s=FETCH_DEADLINE_S,
            )  # fmt: skip
        if size != update.size_bytes:
            raise UpdateError(
                f"The download is {size:,} bytes, not the {update.size_bytes:,} announced."
            )
        if not hmac.compare_digest(digest.hexdigest(), update.sha256):
            raise UpdateError("The download's fingerprint (SHA-256) is not the announced one.")
        key = UPDATE_KEY
        if key is not None:
            if not update.signature:
                raise UpdateError("The download has no signature, and one is required.")
            if not signature_ok(digest.digest(), update.signature, key):
                raise UpdateError("The download's signature is not valid.")
        os.replace(part, target)
        kept = True
    except OSError as exc:
        raise UpdateError(f"The download could not be saved ({exc}).") from exc
    finally:
        if not kept:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------------------
# What a zip may change
# --------------------------------------------------------------------------------------


def megabytes(count: int) -> str:
    return f"{count / 1e6:.1f} MB"


def _shown(text: str, limit: int = 80) -> str:
    """A name from outside, made safe to show: printable ASCII only, and not too long."""

    plain = "".join(character if " " <= character <= "~" else "?" for character in text)
    return plain if len(plain) <= limit else plain[: limit - 3] + "..."


def _root_file_allowed(name: str) -> bool:
    """Whether an update may replace this file in the folder's root."""

    if name.casefold() in PROTECTED_ROOT_FILES:
        return False
    return name in ROOT_FILE_NAMES or Path(name).suffix.lower() in ROOT_FILE_SUFFIXES


def _unit_of(parts: Sequence[str]) -> str | None:
    """The folder or root file an entry belongs to and is swapped with; None when an
    update may not put the entry in place."""

    if len(parts) == 1:
        return parts[0] if _root_file_allowed(parts[0]) else None
    if parts[0] in REPLACED_FOLDERS:
        return parts[0]
    if parts[0] == "tracks" and len(parts) >= 3 and parts[1] in BUNDLED_TRACKS:
        return f"tracks/{parts[1]}"
    return None


def _is_unit(name: object) -> bool:
    """Whether ``name`` is something an update swaps (used on a backup's own record)."""

    if not isinstance(name, str):
        return False
    parts = name.split("/")
    if len(parts) == 1:
        return parts[0] in REPLACED_FOLDERS or (
            _PART.fullmatch(parts[0]) is not None and _root_file_allowed(parts[0])
        )
    return len(parts) == 2 and parts[0] == "tracks" and parts[1] in BUNDLED_TRACKS


def _entry_parts(info: zipfile.ZipInfo, wrapped: bool = False) -> tuple[tuple[str, ...], bool]:
    """The checked path of one zip entry below the trainer's folder, and whether it is a
    folder. In a ``wrapped`` zip the trainer's folder is ``app/`` inside the top folder;
    one of the front door's own files beside it comes back as an empty path (skipped).

    Raises ``UpdateError`` for any name that could land outside the trainer's folder, on
    something of this PC's own, or under another name than the one written.
    """

    name = info.orig_filename  # as stored: Python's own reading already rewrites some names
    shown = _shown(name)

    def refuse(why: str) -> UpdateError:
        return UpdateError(f"The download was refused: it holds {why} ('{shown}').")

    if "\\" in name:
        raise refuse("a name with a backslash")
    if ":" in name:
        raise refuse("a name with a colon or a drive letter")
    if name.startswith("/"):
        raise refuse("a name that starts at the disk's root")
    if "\x00" in name or info.filename != name:
        raise refuse("a name that reads differently on this system")
    if len(name) > MAX_NAME_CHARS:
        raise refuse("a name that is too long")
    is_folder = name.endswith("/")
    parts = (name[:-1] if is_folder else name).split("/")
    if "" in parts:
        raise refuse("a name with an empty part")
    if ".." in parts or "." in parts:
        raise refuse("a name with '..' or '.' in it")
    if parts[0] != TOP_FOLDER or (len(parts) == 1 and not is_folder):
        raise refuse(f"something outside its one folder {TOP_FOLDER}/")
    inner = tuple(parts[1:])
    if wrapped and inner[:1] == (APP_FOLDER,):
        inner = inner[1:]
    elif wrapped and inner:
        if is_folder or len(inner) != 1 or inner[0] not in OUTER_FILES:
            raise refuse(f"something beside its {APP_FOLDER}/ folder that is no start file")
        return (), False
    if inner and inner[0].casefold() in PROTECTED_TOP:
        raise refuse(f"something under {_shown(inner[0])}/, which belongs to this PC")
    if len(inner) == 1 and inner[0].casefold() in PROTECTED_ROOT_FILES:
        raise refuse("this PC's own settings file")
    for part in inner:
        if (
            _PART.fullmatch(part) is None
            or part.endswith((".", " "))
            or part.split(".")[0].casefold() in _DEVICE_NAMES
        ):
            raise refuse("a name that is not allowed")
    kind = stat.S_IFMT(info.external_attr >> 16)
    if kind == stat.S_IFLNK:
        raise refuse("a symbolic link")
    if kind not in (0, stat.S_IFDIR if is_folder else stat.S_IFREG):
        raise refuse("something that is not a plain file or folder")
    if info.flag_bits & 0x1:
        raise refuse("an encrypted entry")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise refuse("an entry packed in an unusual way")
    if is_folder and info.file_size:
        raise refuse("a folder entry with content")
    return inner, is_folder


def _scan(
    archive: zipfile.ZipFile, zip_path: Path, version: str, sha256: str
) -> tuple[Plan, dict[str, zipfile.ZipInfo]]:
    """Check every name in an open zip (of the bytes whose SHA-256 is ``sha256``); the
    plan, and each planned file's entry."""

    entries = archive.infolist()
    if len(entries) > MAX_ENTRIES:
        raise UpdateError(
            f"The download was refused: it holds {len(entries):,} entries, more than "
            f"{MAX_ENTRIES:,}."
        )
    # Wrapped (the layout since 0.2) if the trainer's own version file lies under app/.
    marker = f"{TOP_FOLDER}/{APP_FOLDER}/{VERSION_FILE}"
    wrapped = any(info.orig_filename == marker for info in entries)
    seen: set[str] = set()
    folders: set[str] = set()
    planned: dict[str, zipfile.ZipInfo] = {}
    left_out: list[str] = []
    replaced: list[str] = []
    unpacked = 0
    for info in entries:
        parts, is_folder = _entry_parts(info, wrapped)
        if not parts:
            continue  # the top folder's own entry
        path = "/".join(parts)
        key = path.casefold()  # Windows reads "A.py" and "a.py" as one file
        if key in seen:
            raise UpdateError(f"The download was refused: it holds '{_shown(path)}' twice.")
        seen.add(key)
        folders.update("/".join(parts[:depth]).casefold() for depth in range(1, len(parts)))
        if is_folder:
            continue
        unpacked += info.file_size
        if unpacked > MAX_UNPACKED_BYTES:
            raise UpdateError(
                "The download was refused: unpacked it is larger than "
                f"{megabytes(MAX_UNPACKED_BYTES)}."
            )
        unit = _unit_of(parts)
        if unit is None:
            left_out.append(path)
            continue
        planned[path] = info
        if unit not in replaced:
            replaced.append(unit)
    clash = next((path for path in planned if path.casefold() in folders), None)
    if clash is not None:
        raise UpdateError(
            f"The download was refused: '{_shown(clash)}' is a file and a folder in it."
        )
    for needed in REQUIRED_FILES:
        if needed not in planned:
            raise UpdateError(f"The download was refused: it has no {needed}.")
    record = planned[VERSION_FILE]
    if record.file_size > MAX_VERSION_FILE_BYTES:
        raise UpdateError(f"The download was refused: its {VERSION_FILE} is too large.")
    try:
        said = json.loads(archive.read(record).decode("utf-8"))
    except (*_ZIP_TROUBLE, RecursionError):
        said = None
    inside = said.get("version") if isinstance(said, dict) else None
    if inside != version:
        raise UpdateError(
            f"The download was refused: it says it is version {_shown(str(inside), 24)}, "
            f"not the announced {version}."
        )
    files = tuple((path, info.file_size) for path, info in planned.items())
    checked = Plan(zip_path, version, files, tuple(replaced), tuple(left_out), sha256)
    return checked, planned


def _read_zip(zip_path: Path) -> bytes:
    """The whole zip, read once into memory. It is checked, planned and unpacked from these
    bytes, so nothing done to the file on the disk afterwards can change what goes in."""

    with zip_path.open("rb") as handle:
        data = handle.read(MAX_ZIP_BYTES + 1)
    if len(data) > MAX_ZIP_BYTES:
        raise UpdateError(f"The download was refused: it is over {megabytes(MAX_ZIP_BYTES)}.")
    return data


def _newer_or_refused(root: str | Path, version: str) -> None:
    if version_key(version) is None:
        raise UpdateError("The download was refused: its version is not a dotted number.")
    installed = installed_version(root)
    if not is_newer(version, installed):
        raise UpdateError(
            f"Version {version} is not newer than this folder's ({installed or 'unknown'}); "
            "an older version is never put in place."
        )


def _plan_of(data: bytes, zip_path: Path, root: str | Path, version: str) -> Plan:
    """``plan`` of a zip's bytes, already read into memory."""

    _newer_or_refused(root, version)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return _scan(archive, zip_path, version, hashlib.sha256(data).hexdigest())[0]
    except _ZIP_TROUBLE as exc:
        raise UpdateError(
            f"The download was refused: it is not a readable zip file ({type(exc).__name__})."
        ) from exc


def plan(zip_path: str | Path, root: str | Path, version: str) -> Plan:
    """Decide from a zip's names what an update would replace. Nothing is unpacked.

    ``version`` is the version ``check`` announced: the zip's own ``version.json`` must say
    the same, and it must be newer than this folder's. Raises ``UpdateError``, naming the
    reason, if any name in the zip is unsafe or the zip is not what was announced. The
    plan carries the SHA-256 of the bytes that were checked.
    """

    zip_path = Path(zip_path)
    _newer_or_refused(root, version)
    try:
        data = _read_zip(zip_path)
    except _ZIP_TROUBLE as exc:
        raise UpdateError(
            f"The download was refused: it is not a readable zip file ({type(exc).__name__})."
        ) from exc
    return _plan_of(data, zip_path, root, version)


# --------------------------------------------------------------------------------------
# Whether training is running
# --------------------------------------------------------------------------------------


def _held(path: Path) -> bool:
    """Whether another process holds the trainer's lock on this file."""

    try:
        handle = path.open("r+b")
    except FileNotFoundError:
        return False
    except OSError:
        return True  # it cannot even be opened: the careful answer is "in use"
    try:
        if try_lock(handle):
            unlock(handle)
            return False
        return True
    finally:
        handle.close()


def busy(root: str | Path) -> list[str]:
    """What is training or playing from this folder right now; empty when nothing is.

    It asks the operating system for the trainer's own locks: the one a session that
    drives the game holds, and the one in every run folder (a headless run, a league and
    its fine-tuning). A lock ends with its process, so a crashed run never counts.
    """

    forever = Path(root).joinpath(*RUNS_FOLDER)
    found = []
    if _held(forever / DRIVER_LOCK):
        found.append("a session that drives the game")
    try:
        folders = sorted(path for path in forever.iterdir() if path.is_dir())
    except OSError:
        folders = []
    found.extend(f"run '{folder.name}'" for folder in folders if _held(folder / RUN_LOCK))
    return found


def _refuse_if_busy(root: Path) -> None:
    running = busy(root)
    if running:
        raise UpdateError(
            "Training is running from this folder (" + ", ".join(running[:4]) + "). Stop it "
            "first; the trainer's files are not replaced while it runs."
        )


def _refuse_a_source_folder(root: Path) -> None:
    if (root / ".git").exists():
        raise UpdateError(
            "This folder is a source checkout (it has .git), not a downloaded copy; it is "
            "not updated this way."
        )


# The update locks this process holds, by folder and thread (``_only_one``).
_HELD_HERE: set[tuple[Path, int]] = set()


@contextlib.contextmanager
def _only_one(root: Path) -> Iterator[None]:
    """Hold the folder's update lock, so two updates never download, check or move files at
    once (the starter's and UPDATE's, say). Asked again inside an update that already holds
    it (``install`` holds it, then ``apply`` asks), it is simply still held."""

    folder = _update_folder(root)
    key = (folder.resolve(), threading.get_ident())
    if key in _HELD_HERE:
        yield
        return
    handle = (folder / LOCK_NAME).open("a+b")
    try:
        if not try_lock(handle):
            raise UpdateError("Another update is already at work in this folder.")
        _HELD_HERE.add(key)
        try:
            yield
        finally:
            _HELD_HERE.discard(key)
            unlock(handle)
    finally:
        handle.close()


# --------------------------------------------------------------------------------------
# Putting a version in place, and going back
# --------------------------------------------------------------------------------------


def _inside(base: Path, unit: str) -> Path:
    return base.joinpath(*unit.split("/"))


def _move(source: Path, target: Path) -> None:
    """Move a folder or file to a place where nothing is yet (same disk, so one step)."""

    if os.path.lexists(target):
        raise FileExistsError(f"{target} is already there")
    retry_while_busy(lambda: os.rename(source, target), timeout_s=MOVE_TIMEOUT_S)


def _linked_parent(root: Path, unit: str) -> Path | None:
    """The first folder between ``root`` and ``unit`` (``tracks`` for ``tracks/simple``)
    that is a link or a junction to another place; None when there is none."""

    place = root
    for part in unit.split("/")[:-1]:
        place = place / part
        if os.path.lexists(place) and _is_link(place):
            return place
    return None


def _exchange(root: Path, units: Sequence[str], incoming: Path, outgoing: Path) -> None:
    """For every unit: move what the folder has to ``outgoing`` and what ``incoming`` has
    into the folder. If any move fails, every move already made is undone, in reverse, and
    ``UpdateError`` says so.

    Nothing is moved at all when a folder on the way to a unit is a link to another place
    (``tracks/`` made a link to a collection of tracks, say): the unit would be taken from
    that other place, put in a backup, and later deleted with it."""

    for unit in units:
        linked = _linked_parent(root, unit)
        if linked is not None:
            shown = linked.relative_to(root).as_posix()
            raise UpdateError(
                f"'{unit}' was not replaced: {shown}/ in this folder is a link to another "
                f"place, and the updater moves nothing through a link. Make {shown}/ an "
                "ordinary folder and try again. Nothing was changed."
            )
    done: list[tuple[Path, Path]] = []
    unit = ""
    try:
        for unit in units:
            live, new, old = (_inside(base, unit) for base in (root, incoming, outgoing))
            if os.path.lexists(live):
                old.parent.mkdir(parents=True, exist_ok=True)
                _move(live, old)
                done.append((live, old))
            if os.path.lexists(new):
                live.parent.mkdir(parents=True, exist_ok=True)
                _move(new, live)
                done.append((new, live))
    except BaseException as exc:
        stuck = []
        for source, target in reversed(done):
            try:
                _move(target, source)
            except OSError:
                stuck.append(f"{target} (belongs at {source})")
        if stuck:
            raise UpdateError(
                f"'{unit}' could not be replaced ({exc}), and not everything could be put "
                "back. Move these back by hand: " + "; ".join(stuck),
                intact=False,
            ) from exc
        if isinstance(exc, PermissionError):
            raise UpdateError(
                f"'{unit}' could not be replaced: another program has a file in it open. "
                "Close programs that use this folder (an editor, a command window inside "
                "it) and try again."
            ) from exc
        if isinstance(exc, OSError):
            raise UpdateError(f"'{unit}' could not be replaced ({exc}).") from exc
        raise


def _read_json_file(path: Path, limit: int) -> Any:
    """A small JSON file's content; None when it is missing, too large or not JSON."""

    try:
        with path.open("rb") as handle:
            raw = handle.read(limit + 1)
        return json.loads(raw.decode("utf-8")) if len(raw) <= limit else None
    except (OSError, ValueError, RecursionError):
        return None


def _carry_over(root: Path, incoming: Path, units: Sequence[str]) -> None:
    """Copy the person's own things from folders about to be replaced into their
    replacements (see ``KEPT_OLD_FILES_IN`` and ``KEPT_TRACK_VALUES``). Only ``incoming``
    is written to."""

    for unit in units:
        live, new = _inside(root, unit), _inside(incoming, unit)
        if not (live.is_dir() and new.is_dir()) or live.is_symlink():
            continue
        if unit in KEPT_OLD_FILES_IN:
            for folder, names, files in os.walk(live):
                names[:] = [name for name in names if name != "__pycache__"]
                for name in files:
                    old = Path(folder) / name
                    kept = new / old.relative_to(live)
                    if old.is_symlink() or not old.is_file() or os.path.lexists(kept):
                        continue
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(old, kept)
        if unit.startswith("tracks/"):
            old_record = _read_json_file(live / TRACK_RECORD, 1_000_000)
            new_record = _read_json_file(new / TRACK_RECORD, 1_000_000)
            if not isinstance(old_record, dict) or not isinstance(new_record, dict):
                continue
            theirs = {
                key: old_record[key]
                for key in KEPT_TRACK_VALUES
                if old_record.get(key) is not None and old_record[key] != new_record.get(key)
            }
            if theirs:
                text = json.dumps({**new_record, **theirs}, indent=2, sort_keys=True) + "\n"
                (new / TRACK_RECORD).write_text(text, encoding="utf-8")


def _unpack(archive: zipfile.ZipFile, planned: dict[str, zipfile.ZipInfo], staging: Path) -> None:
    """Write the planned files below ``staging``, each under its checked name."""

    base = staging.resolve()
    written = 0
    for path, info in planned.items():
        target = _inside(staging, path)
        if base not in target.resolve().parents:
            raise UpdateError(f"The download was refused: '{_shown(path)}' leaves its folder.")
        target.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with archive.open(info) as source, target.open("xb") as handle:
            while True:
                piece = source.read(PIECE_BYTES)
                if not piece:
                    break
                size += len(piece)
                written += len(piece)
                if size > info.file_size or written > MAX_UNPACKED_BYTES:
                    raise UpdateError("The download was refused: it unpacks to more than it says.")
                handle.write(piece)
        if size != info.file_size:
            raise UpdateError("The download was refused: it unpacks to less than it says.")
        if _POSIX and path.endswith(".sh"):
            os.chmod(target, 0o755)  # a start file a person runs


def _safe_label(text: str) -> str:
    """A version as part of a folder's name."""

    return re.sub(r"[^0-9A-Za-z.]", "-", text)[:24].strip(".") or "unknown"


def _new_folder(parent: Path, name: str) -> Path:
    """Make ``parent/name``; with a number added when that is taken."""

    for number in range(1, 1000):
        folder = parent / (name if number == 1 else f"{name}-{number}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise UpdateError(f"no free folder name like {name} in {parent}")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def backups(root: str | Path) -> list[Path]:
    """The backup folders in ``.update/``, the newest first."""

    folder = Path(root) / UPDATE_FOLDER
    found = []
    try:
        candidates = list(folder.iterdir())
    except OSError:
        return []
    for path in candidates:
        match = _BACKUP_NAME.fullmatch(path.name)
        if match is None or not path.is_dir() or _is_link(path):
            continue
        try:  # two made within one second: the one whose record was written later
            written = (path / BACKUP_RECORD).stat().st_mtime_ns
        except OSError:
            written = 0
        found.append(((match.group(1), int(match.group(2) or 1), written), path))
    return [path for _order, path in sorted(found, reverse=True)]


def _tidy(root: Path, *, keep: Sequence[Path] = ()) -> None:
    """Delete what an update leaves behind in ``.update/``: staging folders, downloads,
    backups beyond the newest two, and taken-out versions other than those in ``keep``."""

    folder = root / UPDATE_FOLDER
    doomed = backups(root)[BACKUPS_KEPT:]
    try:
        others = sorted(folder.iterdir())
    except OSError:
        others = []
    for path in others:
        if _is_link(path) or path in keep:
            continue
        if path.is_dir() and path.name.startswith(("staging-", "undone-")):
            doomed.append(path)
        elif path.is_file() and path.suffix in {".zip", ".part"}:
            with contextlib.suppress(OSError):
                path.unlink()
    for path in doomed:
        shutil.rmtree(path, ignore_errors=True)


def apply(steps: Plan, root: str | Path, *, data: bytes | None = None) -> Applied:
    """Put a planned update in place; on any failure the folder is left as it was.

    The zip is read once into memory (``data``, when the caller has read it already) and
    must be the very bytes that were planned (``steps.sha256``). It is unpacked from there
    into ``.update/staging-<version>/`` first, by this code and under the checked names
    only. Then each folder and file being replaced is moved into
    ``.update/backup-<old version>-<time>/files/`` and its replacement moved in. A folder
    is replaced whole: a file only the old version had is gone from the folder afterwards
    (it is in the backup), except the person's own recipes in configs/, which are carried
    into the new folder. The two newest backups are kept.
    """

    root = Path(root)
    _refuse_a_source_folder(root)
    _refuse_if_busy(root)
    old_version = installed_version(root)
    with _only_one(root):
        folder = root / UPDATE_FOLDER
        staging = folder / f"staging-{_safe_label(steps.version)}"
        backup: Path | None = None
        swapped = holds_files = False
        try:
            try:
                # The bytes in memory are the ones whose fingerprint was checked, and their
                # names are checked again: what is written is what was checked, whatever
                # happens to the file on the disk meanwhile.
                if data is None:
                    data = _read_zip(steps.zip_path)
                if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), steps.sha256):
                    raise UpdateError("The download changed after it was checked.")
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    again, planned = _scan(archive, steps.zip_path, steps.version, steps.sha256)
                    if again != steps or not is_newer(steps.version, old_version):
                        raise UpdateError("The download changed after it was checked.")
                    needed = 2 * sum(size for _path, size in steps.files) + 50_000_000
                    if shutil.disk_usage(root).free < needed:
                        raise UpdateError(
                            f"There is too little free disk space ({megabytes(needed)} is needed)."
                        )
                    if os.path.lexists(staging):
                        shutil.rmtree(staging)
                    staging.mkdir()
                    _unpack(archive, planned, staging)
            except _ZIP_TROUBLE as exc:
                raise UpdateError(
                    f"The download could not be unpacked ({type(exc).__name__}: {exc})."
                ) from exc
            try:
                _carry_over(root, staging, steps.replaced)
                backup = _new_folder(folder, f"backup-{_safe_label(old_version)}-{_stamp()}")
                added = [
                    unit for unit in steps.replaced if not os.path.lexists(_inside(root, unit))
                ]
                record = {
                    "kind": BACKUP_KIND,
                    "from_version": old_version,
                    "to_version": steps.version,
                    "made": datetime.now(UTC).isoformat(timespec="seconds"),
                    "replaced": [unit for unit in steps.replaced if unit not in added],
                    "added": added,
                }
                text = json.dumps(record, indent=2) + "\n"
                (backup / BACKUP_RECORD).write_text(text, encoding="utf-8")
            except OSError as exc:
                raise UpdateError(f"The update could not be prepared ({exc}).") from exc
            _refuse_if_busy(root)  # a last look, right before anything is moved
            _exchange(root, steps.replaced, staging, backup / "files")
            swapped = True
        except UpdateError as exc:
            # Folders that could not be moved back are still in the backup and the staging
            # folder: those are then left exactly where the error says they are.
            holds_files = not exc.intact
            raise
        finally:
            if not swapped and not holds_files:
                shutil.rmtree(staging, ignore_errors=True)
                if backup is not None:
                    shutil.rmtree(backup, ignore_errors=True)
        with contextlib.suppress(OSError):
            _tidy(root)
    assert backup is not None
    return Applied(old_version, steps.version, backup, steps.replaced, steps.left_out)


def install(
    update: Update,
    root: str | Path,
    *,
    opener: Opener = open_site,
    say: Callable[[str], None] = lambda _text: None,
) -> Applied:
    """Download, check and put in place the version ``check`` offered.

    ``say`` is told each step in a plain sentence. Any failure raises ``UpdateError`` with
    its reason, and leaves the folder's trainer as it was. The folder's update lock is held
    from before the download to the end of the clean-up: a second update at the same time
    says another one is at work, and touches nothing.
    """

    root = Path(root)
    try:
        _refuse_a_source_folder(root)
        _refuse_if_busy(root)
        with _only_one(root):
            say(f"Downloading version {update.version} ({megabytes(update.size_bytes)}) ...")
            zip_path = fetch(update, root, opener=opener)
            try:
                say("Checking the download ...")
                # Read once into memory; from here on the file on the disk is not read
                # again. These bytes must still be the ones whose size, SHA-256 and
                # signature ``fetch`` checked, and they are planned and unpacked as they are.
                try:
                    data = _read_zip(zip_path)
                except OSError as exc:
                    raise UpdateError(f"The download could not be read ({exc}).") from exc
                if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), update.sha256):
                    raise UpdateError("The download changed after it was checked.")
                steps = _plan_of(data, zip_path, root, update.version)
                say("Putting the new version in place ...")
                return apply(steps, root, data=data)
            finally:
                with contextlib.suppress(OSError):
                    zip_path.unlink(missing_ok=True)
    except UpdateError:
        raise
    except Exception as exc:
        # Nothing but the moving of the folders changes the trainer, and a failure there
        # is undone and reported by ``_exchange`` itself.
        raise UpdateError(
            f"Something unexpected went wrong ({type(exc).__name__}: {exc})."
        ) from exc


def rollback(root: str | Path) -> RolledBack:
    """Put the newest backup back: the folders and files as they were before the last
    update. What is taken out goes to ``.update/undone-<version>-<time>/``."""

    root = Path(root)
    _refuse_a_source_folder(root)
    _refuse_if_busy(root)
    with _only_one(root):
        newest = next(iter(backups(root)), None)
        if newest is None:
            raise UpdateError("There is no backup to go back to.")
        record = _read_json_file(newest / BACKUP_RECORD, 100_000)
        if not isinstance(record, dict) or record.get("kind") != BACKUP_KIND:
            raise UpdateError(f"The backup {newest.name} has no readable record.")
        replaced, added = record.get("replaced"), record.get("added")
        if (
            not isinstance(replaced, list)
            or not isinstance(added, list)
            or not all(_is_unit(unit) for unit in [*replaced, *added])
            or len(set(replaced) | set(added)) != len(replaced) + len(added)
        ):
            raise UpdateError(f"The backup {newest.name} has an odd record.")
        files = newest / "files"
        missing = [unit for unit in replaced if not os.path.lexists(_inside(files, unit))]
        if missing:
            raise UpdateError(
                f"The backup {newest.name} is not complete ({', '.join(missing[:4])} missing)."
            )
        undone_version = installed_version(root)
        folder = root / UPDATE_FOLDER
        undone = _new_folder(folder, f"undone-{_safe_label(undone_version)}-{_stamp()}")
        try:
            _carry_over(root, files, replaced)
            _refuse_if_busy(root)
            _exchange(root, [*replaced, *added], files, undone / "files")
        except BaseException as exc:
            if getattr(exc, "intact", True):  # otherwise it still holds what the error names
                shutil.rmtree(undone, ignore_errors=True)
            raise
        shutil.rmtree(newest, ignore_errors=True)
        with contextlib.suppress(OSError):
            _tidy(root, keep=[undone])
    return RolledBack(installed_version(root), undone_version, undone)
