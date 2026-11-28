"""One bounded FULL6885 continuation admission, never a successful-v8 relabel.

Preparation hashes cached *actual* CPU/WAL/replay/RNG diagnostics and their
consumed source artifacts. It does not reparse historical custody groups, load
Torch, connect to the game, or update a model. Admission additionally requires a
new external physical identity/race gate AFTER those reads. The eventual runtime
must repeat its live gate after learner readiness and an owned-neutral fresh
reset; an immutable admission file is never a cached foreground permission.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import stat
import time
from dataclasses import dataclass, field, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from tmrl_speedrun.async_ipc import ActorSnapshotMetadata
from tmrl_speedrun.performance_gate import (
    checkpoint_capability_reasons,
    compare_performance,
    load_deterministic_performance,
    promotion_ineligibility_reasons,
    promotion_policy_manifest,
)
from tmrl_speedrun.qrsac_grouped_collector_continuation import (
    GroupedCollectorContinuationBoundary,
)

KIND = "tmrl_qrsac_grouped_incident_bounded_continuation_admission_v1"
FRESH_GATE_KIND = "tmrl_qrsac_grouped_continuation_fresh_race_gate_v1"
SHUTDOWN_VALIDATION_KIND = "tmrl_qrsac_prospective_shutdown_validation_v1"
DATA_SHA = "27c2fba207b3b39ac57916e18bd4454de12b9836c52f36e8369fb1da4814618b"
PROTECTED_SHA = "01b49226627bd20b49ef7ce259b1263fcdadcf609a92f40788f03329236c0d53"
CHECKPOINT_SHA = "6885b1b6f4c6e943487974c9683cead515e7928d1d83f72e70248e2c4093f742"
CORE_SHA = "f4bd34a5488fd73a5f958eb4f9d43e7f323304826af06ad13004830cb6b20a39"
ACTOR_SHA = "eaeb8a8cecdc82acf4c18dd1d504a695d0671373045964a183ffb324e7bf7d14"
STABLE_ACTOR_SHA = "88d4301952f65cdafefea3b28167ef42c1de86e4770bc7ff5bd4b3a7d2e4ed90"
STATE_SHA = "ef6c04c3b8e650d1caaade1dd2f3db552aac4038b503b14a0f4a5adbe8714319"
CONFIG_SHA = "460a7e34743f5a03a2f7795274298b1034f48f3ec131c97184aea20b4e43f28e"
BUNDLE_SHA = "57c3de27283e5ec82e7781e33efbd20c5e68c4a356a1a64ceb71f940e6195394"
PARENT_SHA = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
IDENTITY_SHA = "f91d9e36c40e32e40cefb98f6d26bf9f74952edbbca1b53ceaeb37b5d5f9f74a"
CHAIN_SHA = "543573a2a763a4df06d77738e76c976165c2eceaf4dc12328f2304a0100a907c"
RUN_ID = "tmrl-qrsac-grouped-persistence-learning-validation-v1-pb-grouped25k-20261014"
LINEAGE_ID = "tmrl-qrsac-target-truncation-v1-lineage-v1"
_ROOT = (
    Path(r"C:\Projects\Trackmania-RL") if os.name == "nt" else Path("/mnt/c/Projects/Trackmania-RL")
)
_RUNS = (
    Path(r"\\wsl.localhost\Ubuntu-24.04\home\user\tmrl-runs")
    if os.name == "nt"
    else Path("/home/user/tmrl-runs")
)
_INCIDENT_RELATIVE = "dist/operator/pb-goal-20261009/pb-grouped25k-incident-20261014"
_COLLECTOR_RELATIVE = (
    "dist/gpu/qrsac-target-truncation-v1/"
    "windows-collector-grouped-persistence-learning-validation-v1-pb-grouped25k-20261014"
)
_LEARNER_NAME = "qrsac-grouped-persistence-learning-validation-v1-pb-grouped25k-20261014"
_MAX_JSON = 4 * 1024 * 1024
_MAX_FILE = 512 * 1024 * 1024
_PROCESS_KEY = secrets.token_bytes(32)  # Does not consume Python/NumPy/Torch learning RNG.
_RUNTIME_REQUIRED = frozenset(
    {
        "src/tmrl_speedrun/qrsac_grouped_incident_continuation_admission.py",
        "src/tmrl_speedrun/qrsac_grouped_collector_continuation.py",
        "src/tmrl_speedrun/qrsac_grouped_continuation_transition_audit.py",
        "src/tmrl_speedrun/grouped_continuation_fresh_gate.py",
        "src/tmrl_speedrun/distributed_collector.py",
        "src/tmrl_speedrun/distributed_learner.py",
        "src/tmrl_speedrun/distributed_training.py",
        "src/tmrl_speedrun/async_transport.py",
        "src/tmrl_speedrun/async_durability.py",
        "src/tmrl_speedrun/async_ipc.py",
        "src/tmrl_speedrun/environment.py",
        "src/tmrl_speedrun/control/windows.py",
        "src/tmrl_speedrun/windows_session_safety.py",
        "src/tmrl_speedrun/performance_gate.py",
        "tools/run_windows_distributed_collector.py",
        "tools/run_wsl_distributed_learner.py",
        "tools/launch_grouped_incident_continuation.py",
        "tools/audit_qrsac_grouped_incident_continuation.py",
        "tools/publish_grouped_incident_continuation.py",
        "tools/run_scoped_tcp_relay.py",
        "tools/tcp_relay.py",
        "tools/benchmark_grouped_persistence.py",
        "tools/grouped_persistence_benchmark_child.py",
        "tools/verify_grouped_persistence_benchmark.py",
        "tools/wsl_rocm721_exec.sh",
        "openplanet/TMRLSpeedrunBridge/Main.as",
        "openplanet/TMRLSpeedrunBridge/info.toml",
        "configs/tmrl-train-qrsac-target-truncation-v1.toml",
    }
)


class IncidentContinuationAdmissionError(ValueError):
    """Admission is unproven; leave the diagnostic checkpoint and controls stopped."""


def required_runtime_paths() -> tuple[str, ...]:
    """Complete actual package plus explicit launch/protocol/tool closure."""
    names = set(_RUNTIME_REQUIRED)
    pending = [_ROOT / "src/tmrl_speedrun"]
    while pending:
        folder = pending.pop()
        info = folder.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 0x400
        ):
            raise IncidentContinuationAdmissionError("runtime package directory is aliased")
        with os.scandir(folder) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if entry.name != "__pycache__":
                        pending.append(path)
                elif path.suffix == ".py":
                    _regular(path)
                    names.add(path.relative_to(_ROOT).as_posix())
        if len(names) > 256:
            raise IncidentContinuationAdmissionError("runtime package inventory exceeds bound")
    for name in names:
        _regular(_ROOT / name)
    return tuple(sorted(names))


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _same(actual: Any, expected: Any, label: str) -> None:
    if _canonical(actual) != _canonical(expected):
        raise IncidentContinuationAdmissionError(label + " is inconsistent")


def _digest(value: Any) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise IncidentContinuationAdmissionError("explicit lowercase SHA-256 required")
    return value


def _path(value: Path) -> Path:
    if not isinstance(value, Path) or not value.is_absolute() or ".." in value.parts:
        raise IncidentContinuationAdmissionError("explicit absolute canonical path required")
    return value


def _regular(path: Path, maximum: int = _MAX_FILE) -> Any:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & 0x400
        or not 0 < info.st_size <= maximum
    ):
        raise IncidentContinuationAdmissionError("regular bounded non-reparse input required")
    return info


def _stamp(info: Any) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _opened_identity(path_info: Any, opened_info: Any) -> None:
    # NT path ctime can denote birth time while descriptor ctime denotes change
    # time. Compare ctime within each API, not across these two representations.
    _same(_stamp(path_info)[:4], _stamp(opened_info)[:4], "opened source identity")


def _hash(path: Path, maximum: int = _MAX_FILE) -> str:
    before = _regular(path, maximum)
    size, digest = 0, hashlib.sha256()
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        _opened_identity(before, opened)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            if size > maximum:
                raise IncidentContinuationAdmissionError("source exceeded streamed read bound")
            digest.update(block)
        _same(_stamp(opened), _stamp(os.fstat(stream.fileno())), "open file stable during hash")
    if _stamp(before) != _stamp(_regular(path, maximum)) or size != before.st_size:
        raise IncidentContinuationAdmissionError("source changed during hash")
    return digest.hexdigest()


def _decode(raw: bytes) -> dict[str, Any]:
    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in items:
            if key in value:
                raise IncidentContinuationAdmissionError("duplicate JSON evidence field")
            value[key] = item
        return value

    def nonfinite(value: str) -> None:
        raise IncidentContinuationAdmissionError("nonfinite JSON evidence: " + value)

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    if type(value) is not dict:
        raise IncidentContinuationAdmissionError("evidence must be a JSON object")
    return value


def _json(path: Path, digest: str) -> dict[str, Any]:
    before = _regular(path, _MAX_JSON)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        _opened_identity(before, opened)
        raw = stream.read(_MAX_JSON + 1)
        _same(_stamp(opened), _stamp(os.fstat(stream.fileno())), "open JSON stable during read")
    if len(raw) != before.st_size or _stamp(before) != _stamp(_regular(path, _MAX_JSON)):
        raise IncidentContinuationAdmissionError("source JSON changed or exceeded bound")
    _same(hashlib.sha256(raw).hexdigest(), _digest(digest), "exact parsed evidence bytes")
    return _decode(raw)


def _raw(path: Path) -> bytes:
    before = _regular(path, _MAX_JSON)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        _opened_identity(before, opened)
        value = stream.read(_MAX_JSON + 1)
        _same(_stamp(opened), _stamp(os.fstat(stream.fileno())), "open custody stable during read")
    if len(value) != before.st_size or _stamp(before) != _stamp(_regular(path, _MAX_JSON)):
        raise IncidentContinuationAdmissionError("bounded custody anchor changed while reading")
    return value


def _locator(path: Path) -> str:
    if path.is_relative_to(_ROOT):
        return str(
            PureWindowsPath("C:/Projects/Trackmania-RL").joinpath(*path.relative_to(_ROOT).parts)
        )
    if path.is_relative_to(_RUNS):
        return str(PurePosixPath("/home/user/tmrl-runs").joinpath(*path.relative_to(_RUNS).parts))
    raise IncidentContinuationAdmissionError("source has no canonical cross-host locator")


def _record_path(raw: str) -> Path:
    if type(raw) is not str or "\0" in raw or ".." in re.split(r"[\\/]", raw):
        raise IncidentContinuationAdmissionError("unsafe source evidence path")
    windows = PureWindowsPath(raw)
    if windows.is_absolute() and windows.parts[:3] == ("C:\\", "Projects", "Trackmania-RL"):
        return _ROOT.joinpath(*windows.parts[3:])
    if windows.parts[:4] == ("\\\\wsl.localhost\\Ubuntu-24.04\\", "home", "user", "tmrl-runs"):
        return _RUNS.joinpath(*windows.parts[4:])
    posix = PurePosixPath(raw)
    if posix.parts[:5] == ("/", "home", "user", "tmrl-runs", _LEARNER_NAME) or posix.parts[:4] == (
        "/",
        "home",
        "user",
        "tmrl-runs",
    ):
        return _RUNS.joinpath(*posix.parts[4:])
    native = Path(raw)
    if native.is_absolute() and (native.is_relative_to(_ROOT) or native.is_relative_to(_RUNS)):
        return native
    raise IncidentContinuationAdmissionError("unknown physical source path namespace")


@dataclass(frozen=True, slots=True)
class IncidentContinuationArtifacts:
    data_integrity_report: Path
    protected_integrity_report: Path
    stable_evaluation: Path
    candidate_evaluation: Path
    shutdown_validation: Path

    def __post_init__(self) -> None:
        for item in fields(self):
            _path(getattr(self, item.name))
        incident = _ROOT / _INCIDENT_RELATIVE
        _same(
            str(self.data_integrity_report),
            str(incident / "incident-data-integrity-checks-20261014.json"),
            "exact actual data proof",
        )
        _same(
            str(self.protected_integrity_report),
            str(incident / "protected-replay-integrity-checks-20261014.json"),
            "exact actual protected proof",
        )
        if any(not getattr(self, item.name).is_relative_to(_ROOT) for item in fields(self)):
            raise IncidentContinuationAdmissionError("grant evidence must remain project-owned")


@dataclass(frozen=True, slots=True)
class IncidentContinuationExpectations:
    stable_evaluation_sha256: str
    candidate_evaluation_sha256: str
    comparison_identity_sha256: str
    shutdown_validation_sha256: str
    runtime_source_sha256: tuple[tuple[str, str], ...]
    target_session_tag: str
    target_collector_root: Path
    target_learner_root: Path

    def __post_init__(self) -> None:
        for item in fields(self):
            if item.name.endswith("sha256") and item.name != "runtime_source_sha256":
                _digest(getattr(self, item.name))
        if (
            type(self.runtime_source_sha256) is not tuple
            or not 1 <= len(self.runtime_source_sha256) <= 256
        ):
            raise IncidentContinuationAdmissionError(
                "immutable bounded runtime source inventory required"
            )
        names: set[str] = set()
        for entry in self.runtime_source_sha256:
            if type(entry) is not tuple or len(entry) != 2:
                raise IncidentContinuationAdmissionError("immutable runtime pin pairs required")
            name, digest = entry
            if (
                type(name) is not str
                or re.fullmatch(r"[A-Za-z0-9_./-]+", name) is None
                or "\\" in name
                or name.startswith("/")
                or ".." in name.split("/")
                or any(part in {"", "."} for part in name.split("/"))
            ):
                raise IncidentContinuationAdmissionError(
                    "canonical runtime relative paths required"
                )
            if name.casefold() in names:
                raise IncidentContinuationAdmissionError("duplicate runtime source path")
            names.add(name.casefold())
            _digest(digest)
        if names != {name.casefold() for name in required_runtime_paths()}:
            raise IncidentContinuationAdmissionError(
                "prospective startup/source closure is not the complete actual package inventory"
            )
        if (
            type(self.target_session_tag) is not str
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}", self.target_session_tag) is None
        ):
            raise IncidentContinuationAdmissionError("exact safe future session tag required")
        expected_collector = (
            _ROOT
            / "dist/gpu/qrsac-target-truncation-v1"
            / ("windows-collector-grouped-incident-continuation-v1-" + self.target_session_tag)
        )
        expected_learner = _RUNS / (
            "qrsac-grouped-incident-continuation-v1-" + self.target_session_tag
        )
        _same(
            str(_path(self.target_collector_root)),
            str(expected_collector),
            "exact new collector namespace",
        )
        _same(
            str(_path(self.target_learner_root)),
            str(expected_learner),
            "exact new learner namespace",
        )


@dataclass(frozen=True, slots=True)
class FreshRaceIdentityGate:
    """An external current observer's result, NOT a saved focus permission.

    The caller must gather these fields after prepare() and obtain them from its
    real process/window/telemetry/neutral/starting-region verifiers, never menus,
    guessed coordinates or the previous failed shutdown. Runtime repeats this.
    """

    observed_monotonic_ns: int
    process_id: int
    process_creation_filetime_100ns: int
    foreground_hwnd: int
    trackmania_hwnd: int
    windows_session_id: int
    telemetry_session_id: int
    receive_generation: int
    first_sequence: int
    last_sequence: int
    start_time_ms: int
    race_time_ms: int
    frames: int
    controls: tuple[float, float, float]
    starting_region_verified: bool
    process_identity_verified: bool
    visible: bool
    minimized: bool
    cloaked: bool
    workstation_locked: bool
    valid: bool
    finished: bool
    race_phase: str = "active"
    input_desktop: str = "Default"
    window_station: str = "WinSta0"
    bridge_version: str = "0.1.4"
    map_fingerprint: int = 8943129
    kind: str = FRESH_GATE_KIND

    def validate(self, *, prepared_at_ns: int, require_current: bool = True) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if (
                item.name
                in {
                    "starting_region_verified",
                    "process_identity_verified",
                    "visible",
                    "minimized",
                    "cloaked",
                    "workstation_locked",
                    "valid",
                    "finished",
                }
                and type(value) is not bool
            ):
                raise IncidentContinuationAdmissionError(
                    "fresh physical gate booleans must be exact"
                )
        for name in (
            "observed_monotonic_ns",
            "process_id",
            "process_creation_filetime_100ns",
            "foreground_hwnd",
            "trackmania_hwnd",
            "windows_session_id",
            "telemetry_session_id",
            "receive_generation",
            "first_sequence",
            "last_sequence",
            "start_time_ms",
            "frames",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise IncidentContinuationAdmissionError("fresh physical identity is absent")
        if type(self.race_time_ms) is not int or not 0 <= self.race_time_ms <= 2500:
            raise IncidentContinuationAdmissionError("fresh race timer is not near start")
        if (
            type(self.controls) is not tuple
            or len(self.controls) != 3
            or any(
                type(value) not in {int, float} or not math.isfinite(value) or value != 0
                for value in self.controls
            )
        ):
            raise IncidentContinuationAdmissionError("fresh race controls are not exactly neutral")
        for actual, expected, label in (
            (self.kind, FRESH_GATE_KIND, "typed physical gate"),
            (self.foreground_hwnd, self.trackmania_hwnd, "exact foreground HWND"),
            (self.starting_region_verified, True, "starting region"),
            (self.process_identity_verified, True, "native process identity"),
            (self.visible, True, "visible game"),
            (self.minimized, False, "non-minimized game"),
            (self.cloaked, False, "non-cloaked game"),
            (self.workstation_locked, False, "unlocked session"),
            (self.valid, True, "valid telemetry"),
            (self.finished, False, "no results state"),
            (self.race_phase, "active", "active race"),
            (self.input_desktop, "Default", "input desktop"),
            (self.window_station, "WinSta0", "interactive station"),
            (self.bridge_version, "0.1.4", "bridge version"),
            (self.map_fingerprint, 8943129, "training map"),
        ):
            _same(actual, expected, label)
        now = time.monotonic_ns()
        if require_current and (
            not prepared_at_ns <= self.observed_monotonic_ns <= now
            or now - self.observed_monotonic_ns > 5_000_000_000
        ):
            raise IncidentContinuationAdmissionError(
                "fresh identity must follow heavy checks and be at most5s old"
            )
        if (
            self.frames < 8
            or self.first_sequence > 2**32 - 1
            or self.last_sequence > 2**32 - 1
            or self.last_sequence - self.first_sequence != self.frames - 1
        ):
            raise IncidentContinuationAdmissionError("eight fresh ordered neutral frames required")


def _quality(
    paths: IncidentContinuationArtifacts, expected: IncidentContinuationExpectations
) -> dict[str, Any]:
    stable_raw = _json(paths.stable_evaluation, expected.stable_evaluation_sha256)
    candidate_raw = _json(paths.candidate_evaluation, expected.candidate_evaluation_sha256)
    stable = load_deterministic_performance(stable_raw, expected_checkpoint_sha256=PARENT_SHA)
    candidate = load_deterministic_performance(
        candidate_raw, expected_checkpoint_sha256=CHECKPOINT_SHA
    )
    for result in (stable, candidate):
        if (
            result.evaluation_schema_version != 3
            or result.attempts != 5
            or result.finishes != 5
            or not result.control_health_verified
            or result.control_interruptions != 0
            or result.best_progress_m <= 0
        ):
            raise IncidentContinuationAdmissionError(
                "exact completed uninterrupted matched5+5 comparison required"
            )
        _same(
            result.comparison_identity_sha256,
            expected.comparison_identity_sha256,
            "explicit matched current comparison identity",
        )
    for raw in (stable_raw, candidate_raw):
        _same(raw["map_identity"]["map_uid_fingerprint"], 8943129, "same actual training map")
    for name in ("policy_source_before", "policy_source_after"):
        _same(
            candidate_raw[name]["parameter_digest"], ACTOR_SHA, "evaluated FULL6885 actor tensors"
        )
        _same(
            stable_raw[name]["parameter_digest"],
            STABLE_ACTOR_SHA,
            "evaluated exact stable397b actor tensors",
        )
    material = compare_performance(stable, candidate)
    capability = checkpoint_capability_reasons(stable, candidate)
    if material or capability:
        raise IncidentContinuationAdmissionError(
            "material/capability regression: " + str([*material, *capability])
        )
    promotion = promotion_ineligibility_reasons(stable, candidate)
    return {
        "comparison_identity_sha256": expected.comparison_identity_sha256,
        "material_regression_reasons": [],
        "eligible_for_bounded_continuation": True,
        "strict_speed_promotion_eligible": not promotion,
        "promotion_ineligibility_reasons": promotion,
        "stable_best_ms": stable.best_finish_time_ms,
        "stable_median_ms": stable.median_finish_time_ms,
        "candidate_best_ms": candidate.best_finish_time_ms,
        "candidate_median_ms": candidate.median_finish_time_ms,
        "matched_attempts_per_checkpoint": 5,
        "promotion_policy": promotion_policy_manifest(),
        "stable_evaluation_sha256": expected.stable_evaluation_sha256,
        "candidate_evaluation_sha256": expected.candidate_evaluation_sha256,
    }


def _fresh_roots(expected: IncidentContinuationExpectations) -> None:
    for path in (expected.target_collector_root, expected.target_learner_root):
        if path.exists():
            raise IncidentContinuationAdmissionError(
                "new collector/learner generation must not already exist"
            )
        for parent in path.parents:
            if parent.exists() and (
                parent.is_symlink() or getattr(parent.lstat(), "st_file_attributes", 0) & 0x400
            ):
                raise IncidentContinuationAdmissionError("new generation parent is an unsafe alias")


def prepare_incident_continuation(
    paths: IncidentContinuationArtifacts, expected: IncidentContinuationExpectations
) -> PreparedIncidentContinuation:
    return _prepare(paths, expected, check_fresh_roots=True)


def _prepare(
    paths: IncidentContinuationArtifacts,
    expected: IncidentContinuationExpectations,
    *,
    check_fresh_roots: bool,
) -> PreparedIncidentContinuation:
    """Potentially I/O-heavy cached-source checks; never sample or grant focus."""
    if (
        type(paths) is not IncidentContinuationArtifacts
        or type(expected) is not IncidentContinuationExpectations
    ):
        raise IncidentContinuationAdmissionError("exact typed artifacts and expectations required")
    if check_fresh_roots:
        _fresh_roots(expected)
    pins: dict[Path, str] = {}
    verified_stamps: dict[Path, tuple[int, int, int, int, int]] = {}

    def pin(path: Path, digest: str) -> None:
        if path in pins:
            _same(pins[path], digest, "consistent repeated artifact pin")
        else:
            before = _stamp(_regular(path))
            _same(_hash(path), _digest(digest), "unchanged consumed source artifact " + str(path))
            _same(_stamp(_regular(path)), before, "same verified artifact at hash boundary")
            pins[path] = digest
            verified_stamps[path] = before

    data = _json(paths.data_integrity_report, DATA_SHA)
    protected = _json(paths.protected_integrity_report, PROTECTED_SHA)
    for payload, key, kind in (
        (data, "data_integrity_checks_passed", "tmrl_stopped_incident_data_integrity_checks_v1"),
        (
            protected,
            "protected_replay_integrity_checks_passed",
            "tmrl_stopped_incident_protected_fifo_integrity_checks_v1",
        ),
    ):
        for name, wanted in {
            "schema_version": 1,
            "kind": kind,
            key: True,
            "production_run_success": False,
            "original_stop_reason": "post_close_observation_error",
            "run_id": RUN_ID,
            "resume_authorized": False,
            "continuation_authorized": False,
            "promotion_authorized": False,
            "runtime_integrated": False,
            "immediate_neutral_verified": False,
        }.items():
            _same(payload[name], wanted, "actual cached incident " + name)
    for key, wanted in {
        "sha256": CHECKPOINT_SHA,
        "actor_sha256": ACTOR_SHA,
        "full_core_state_sha256": CORE_SHA,
        "environment_steps": 1305477,
        "training_updates": 1305445,
        "actor_revision": 1250,
        "transition_sha256": CHAIN_SHA,
        "n_step_pending_count": 0,
        "replay_total_inserted": 1305477,
        "structural_resume_load_passed": True,
    }.items():
        _same(data["checkpoint"][key], wanted, "actual full learning boundary " + key)
    _same(protected["final_checkpoint_sha256"], CHECKPOINT_SHA, "protected exact full final")
    _same(protected["source_checkpoint_sha256"], PARENT_SHA, "protected original source397b")
    _same(
        protected["prior_incident_integrity_report_sha256"],
        DATA_SHA,
        "protected/data proof linkage",
    )
    _same(
        protected["all_final_new_protected_rows_match_raw_authenticated_wal"],
        True,
        "protected raw source integrity",
    )
    _same(
        data["original_launch_status"],
        "failed_after_collection_recovery_required",
        "failed production status preserved",
    )
    for inventory in (data["original_evidence_pins"], protected["source_pins"]):
        if type(inventory) is not dict or not 1 <= len(inventory) <= 256:
            raise IncidentContinuationAdmissionError(
                "bounded actual consumed source inventory required"
            )
        for raw, digest in inventory.items():
            pin(_record_path(raw), digest)
    required_inputs = {
        _ROOT / "configs/tmrl-train-qrsac-target-truncation-v1.toml": CONFIG_SHA,
        (
            _ROOT
            / "dist/gpu/qrsac-target-truncation-v1"
            / "branch-migration-qrsac-target-truncation-v1.pt"
        ): BUNDLE_SHA,
        _record_path(data["checkpoint"]["path"]): CHECKPOINT_SHA,
    }
    for path, digest in required_inputs.items():
        _same(pins.get(path), digest, "actual full source/config/bundle explicitly consumed")
    archived = _ROOT / _INCIDENT_RELATIVE / "code-custody"
    _same(data["source_runtime_custody_count"], 68, "actual archived producer source count")
    _same(
        sum(path.is_relative_to(archived) for path in pins),
        68,
        "all archived producer artifacts consumed",
    )
    collector, learner = _ROOT / _COLLECTOR_RELATIVE, _RUNS / _LEARNER_NAME
    for role, root in (("collector", collector / "spool"), ("learner", learner / "journal")):
        wal = data[role + "_wal"]
        _same(
            (wal["ok"], wal["complete"], wal["unique_transitions"], wal["final_transition_sha256"]),
            (True, True, 25000, CHAIN_SHA),
            "cached exact authenticated WAL boundary",
        )
        for entry in [wal["manifest"], *wal["generations"]]:
            filename = entry["filename"]
            if (
                filename != "transition-log-manifest.json"
                and re.fullmatch(r"transition-log-[0-9]{12}\.bin", filename) is None
            ):
                raise IncidentContinuationAdmissionError("unsafe cached WAL generation filename")
            pin(root / filename, entry["sha256"])
    rng_root = collector / "collector-rng-grouped-v2"
    cached = data["raw_grouped_rng"]
    from tmrl_speedrun import grouped_rng_audit as grouped
    from tmrl_speedrun import rng_reservation_store as logical

    final_raw = _raw(rng_root / "clean-final.json")
    pin(rng_root / "clean-final.json", cached["final_sha256"])
    final = logical._decode_record(
        final_raw, logical.RESERVED_RNG_FINAL_KIND, logical._FINAL_FIELDS
    )
    pin(rng_root / "grouped-clean-final-v2.json", cached["physical_final_sha256"])
    physical = grouped._physical(
        _raw(rng_root / "grouped-clean-final-v2.json"),
        grouped.PHYSICAL_FINAL_KIND,
        grouped._PHYSICAL_FINAL_FIELDS,
    )
    header_raw = _raw(rng_root / "session.json")
    header = logical._decode_record(
        header_raw, logical.RESERVED_RNG_SESSION_KIND, logical._HEADER_FIELDS
    )
    storage_raw = _raw(rng_root / "storage-v2.json")
    storage = grouped._physical(storage_raw, grouped.STORAGE_KIND, grouped._STORAGE_FIELDS)
    pin(rng_root / "session.json", hashlib.sha256(header_raw).hexdigest())
    pin(rng_root / "storage-v2.json", hashlib.sha256(storage_raw).hexdigest())
    _same(storage["record_sha256"], cached["storage_sha256"], "cached physical storage record")
    _same(header["record_sha256"], cached["session_sha256"], "cached actual source header")
    _same(physical["logical_final_sha256"], cached["final_sha256"], "paired final linkage")
    for name in (
        "sample_counter",
        "sample_count",
        "link_count",
        "transition_id",
        "transition_sha256",
        "applied_actor",
        "unused_reserved_count",
        "reserved_through_index",
    ):
        _same(final[name], cached[name], "actual cached last-draw boundary " + name)
    _same(
        (final["sample_counter"], final["transition_id"], final["transition_sha256"]),
        (55022, 1305477, CHAIN_SHA),
        "actual state not unused reservation tail",
    )
    state = logical._decode_state(final["generator_state_b64"])
    _same(hashlib.sha256(state).hexdigest(), STATE_SHA, "actual consumed generator state")
    for path, digest in (
        (paths.data_integrity_report, DATA_SHA),
        (paths.protected_integrity_report, PROTECTED_SHA),
        (paths.stable_evaluation, expected.stable_evaluation_sha256),
        (paths.candidate_evaluation, expected.candidate_evaluation_sha256),
        (paths.shutdown_validation, expected.shutdown_validation_sha256),
    ):
        pin(path, digest)
    quality = _quality(paths, expected)
    for name, digest in expected.runtime_source_sha256:
        pin(_ROOT / name, digest)
    shutdown = _json(paths.shutdown_validation, expected.shutdown_validation_sha256)
    for name, wanted in {
        "schema_version": 1,
        "kind": SHUTDOWN_VALIDATION_KIND,
        "focused_tests_failed": 0,
        "before_device_close_observation": True,
        "after_device_close_diagnostics": True,
        "no_ambiguous_neutral_claim": True,
        "runtime_integrated": False,
    }.items():
        _same(shutdown[name], wanted, "prospective shutdown validation " + name)
    if type(shutdown["focused_tests_passed"]) is not int or shutdown["focused_tests_passed"] <= 0:
        raise IncidentContinuationAdmissionError("actual focused shutdown checks required")
    for name, digest in shutdown["code_sha256"].items():
        _same(
            dict(expected.runtime_source_sha256).get(name),
            digest,
            "shutdown-tested current source closure",
        )
    required_shutdown = {
        "src/tmrl_speedrun/environment.py",
        "tools/run_windows_distributed_collector.py",
    }
    if not required_shutdown <= set(shutdown["code_sha256"]):
        raise IncidentContinuationAdmissionError(
            "both owned-device and observer shutdown paths must be tested/pinned"
        )
    if check_fresh_roots:
        _fresh_roots(expected)
    stamps = tuple((path, verified_stamps[path]) for path in sorted(pins, key=str))
    for path, stamp in stamps:
        _same(_stamp(_regular(path)), stamp, "same verified artifact through preparation")
    content = {
        "schema_version": 1,
        "kind": KIND,
        "source_production_run_success": False,
        "source_stop_reason": "post_close_observation_error",
        "historical_shutdown_origin": "unknown",
        "historical_immediate_neutral_verified": False,
        "promotion_authorized": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
        "runtime_integrated": False,
        (
            "runtime_live_gate_must_be_rechecked_after_learner_ready_and_owned_neutral_fresh_reset"
        ): True,
        "historical_group_records_reparsed_this_admission": False,
        "cached_actual_raw_verification_data_sha256": DATA_SHA,
        "cached_actual_protected_verification_sha256": PROTECTED_SHA,
        "source": {
            "identity_sha256": IDENTITY_SHA,
            "config_sha256": CONFIG_SHA,
            "bundle_sha256": BUNDLE_SHA,
            "original_parent_checkpoint_sha256": PARENT_SHA,
            "checkpoint_sha256": CHECKPOINT_SHA,
            "core_sha256": CORE_SHA,
            "actor_sha256": ACTOR_SHA,
            "transition_sha256": CHAIN_SHA,
            "transition_id": 1305477,
            "training_updates": 1305445,
            "actor_revision": 1250,
            "service_generation": 0,
            "actual_sample_counter": 55022,
            "generator_state_b64": base64.b64encode(state).decode(),
            "generator_state_sha256": STATE_SHA,
            "last_sampled_actor": final["applied_actor"],
            "run_id": RUN_ID,
            "lineage_id": LINEAGE_ID,
            "custody_final_sha256": cached["final_sha256"],
            "custody_physical_final_sha256": cached["physical_final_sha256"],
            "custody_storage_sha256": cached["storage_sha256"],
        },
        "target": {
            "session_tag": expected.target_session_tag,
            "run_id": RUN_ID,
            "lineage_id": LINEAGE_ID,
            "collector_root": _locator(expected.target_collector_root),
            "learner_root": _locator(expected.target_learner_root),
            "collector_rng_root": _locator(expected.target_collector_root / "collector-rng"),
            "grouped_custody_root": _locator(
                expected.target_collector_root / "collector-rng-grouped-v2"
            ),
            "spool_root": _locator(expected.target_collector_root / "spool"),
            "journal_root": _locator(expected.target_learner_root / "journal"),
            "service_generation": 1,
            "first_actor_revision": 1251,
            "new_transitions": 25000,
            "next_transition_id": 1305478,
            "ending_transition_id": 1330477,
            "ending_training_updates": 1330445,
            "evaluation_gate_relative_steps": [5000, 10000, 25000],
            "unbounded": False,
            "actor_freeze_restart": False,
            "initial_core_state_sha256": CORE_SHA,
        },
        "quality": quality,
        "runtime_source_sha256": dict(expected.runtime_source_sha256),
        "shutdown_validation_sha256": expected.shutdown_validation_sha256,
        "consumed_source_artifact_sha256": {
            _locator(path): digest for path, digest in pins.items()
        },
        "input_evidence": {
            item.name: _locator(getattr(paths, item.name)) for item in fields(paths)
        },
    }
    encoded = _canonical(content)
    now = time.monotonic_ns()
    return PreparedIncidentContinuation(
        encoded, stamps, now, _preparation_mac(encoded, stamps, now)
    )


def _preparation_mac(
    encoded: bytes, stamps: tuple[tuple[Path, tuple[int, int, int, int, int]], ...], now: int
) -> bytes:
    identity = _canonical({"stamps": [(str(path), stamp) for path, stamp in stamps], "time": now})
    return hmac.digest(_PROCESS_KEY, encoded + identity, "sha256")


@dataclass(frozen=True, slots=True)
class PreparedIncidentContinuation:
    encoded_content: bytes
    source_stamps: tuple[tuple[Path, tuple[int, int, int, int, int]], ...]
    prepared_at_ns: int
    _validation_mac: bytes = field(default=b"", repr=False, compare=False)

    def __post_init__(self) -> None:
        _validated_content(self.encoded_content, admitted=False)
        if type(self.source_stamps) is not tuple or type(self.prepared_at_ns) is not int:
            raise IncidentContinuationAdmissionError("immutable preparation identity required")
        if type(self._validation_mac) is not bytes or not hmac.compare_digest(
            self._validation_mac,
            _preparation_mac(self.encoded_content, self.source_stamps, self.prepared_at_ns),
        ):
            raise IncidentContinuationAdmissionError(
                "preparation was not issued by real source/quality checks"
            )


def _validated_content(encoded: bytes, *, admitted: bool) -> dict[str, Any]:
    if type(encoded) is not bytes or not 0 < len(encoded) <= _MAX_JSON:
        raise IncidentContinuationAdmissionError("bounded immutable admission content required")
    content = _decode(encoded)
    if _canonical(content) != encoded:
        raise IncidentContinuationAdmissionError("canonical admission content required")
    for key, wanted in {
        "schema_version": 1,
        "kind": KIND,
        "source_production_run_success": False,
        "source_stop_reason": "post_close_observation_error",
        "historical_shutdown_origin": "unknown",
        "historical_immediate_neutral_verified": False,
        "promotion_authorized": False,
        "runtime_integrated": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
    }.items():
        _same(content[key], wanted, "immutable admission authority " + key)
    _same(content["source"]["checkpoint_sha256"], CHECKPOINT_SHA, "immutable full source")
    _same(content["source"]["actual_sample_counter"], 55022, "immutable actual draw boundary")
    _same(content["target"]["new_transitions"], 25000, "bounded authorized dose")
    if admitted:
        _same(content["bounded_continuation_authorized"], True, "distinct bounded admission")
        if type(content["external_fresh_identity_gate"]) is not dict:
            raise IncidentContinuationAdmissionError("fresh identity gate is absent")
        raw = dict(content["external_fresh_identity_gate"])
        if set(raw) != {item.name for item in fields(FreshRaceIdentityGate)}:
            raise IncidentContinuationAdmissionError("external gate fields do not match schema")
        if type(raw["controls"]) is not list:
            raise IncidentContinuationAdmissionError("external gate controls require JSON vector")
        raw["controls"] = tuple(raw["controls"])
        FreshRaceIdentityGate(**raw).validate(prepared_at_ns=0, require_current=False)
    elif "bounded_continuation_authorized" in content:
        raise IncidentContinuationAdmissionError("preparation alone cannot authorize continuation")
    return content


@dataclass(frozen=True, slots=True)
class AdmittedIncidentContinuation:
    """A scoped source/quality/identity admission; runtime live checks are still mandatory."""

    encoded_content: bytes
    _validated_at_ns: int = field(default=0, repr=False, compare=False)
    _validation_mac: bytes = field(default=b"", repr=False, compare=False)

    def __post_init__(self) -> None:
        _validated_content(self.encoded_content, admitted=True)
        if (
            type(self._validated_at_ns) is not int
            or self._validated_at_ns <= 0
            or type(self._validation_mac) is not bytes
            or not hmac.compare_digest(
                self._validation_mac, _admission_mac(self.encoded_content, self._validated_at_ns)
            )
        ):
            raise IncidentContinuationAdmissionError("token was not issued by verified admission")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.encoded_content).hexdigest()

    def to_payload(self) -> dict[str, Any]:
        return _decode(self.encoded_content)

    @property
    def collector_boundary(self) -> GroupedCollectorContinuationBoundary:
        content = self.to_payload()
        source, target = content["source"], content["target"]
        return GroupedCollectorContinuationBoundary(
            identity_sha256=source["identity_sha256"],
            config_sha256=source["config_sha256"],
            bundle_sha256=source["bundle_sha256"],
            original_parent_checkpoint_sha256=source["original_parent_checkpoint_sha256"],
            source_checkpoint_sha256=source["checkpoint_sha256"],
            source_core_state_sha256=source["core_sha256"],
            source_actor_sha256=source["actor_sha256"],
            source_transition_sha256=source["transition_sha256"],
            source_transition_id=source["transition_id"],
            source_training_updates=source["training_updates"],
            source_actor_revision=source["actor_revision"],
            actual_sample_counter=source["actual_sample_counter"],
            generator_state=base64.b64decode(source["generator_state_b64"], validate=True),
            generator_state_sha256=source["generator_state_sha256"],
            last_sampled_actor=ActorSnapshotMetadata.from_payload(source["last_sampled_actor"]),
            custody_final_sha256=source["custody_final_sha256"],
            custody_physical_final_sha256=source["custody_physical_final_sha256"],
            custody_storage_sha256=source["custody_storage_sha256"],
            source_proof_sha256=self.sha256,
            source_proof_kind=KIND,
            source_production_run_success=False,
            source_run_id=source["run_id"],
            target_run_id=target["run_id"],
            source_lineage_id=source["lineage_id"],
            target_collector_root=_record_path(target["collector_root"]),
            target_collector_rng_root=_record_path(target["collector_rng_root"]),
            target_grouped_custody_root=_record_path(target["grouped_custody_root"]),
        )


def admit_prepared_incident_continuation(
    prepared: PreparedIncidentContinuation, *, fresh_identity_gate: FreshRaceIdentityGate
) -> AdmittedIncidentContinuation:
    """Fresh physical gate follows all I/O-heavy checks; no training is started here."""
    if (
        type(prepared) is not PreparedIncidentContinuation
        or type(fresh_identity_gate) is not FreshRaceIdentityGate
    ):
        raise IncidentContinuationAdmissionError(
            "exact preparation and external physical gate types required"
        )
    prepared.__post_init__()
    fresh_identity_gate.validate(prepared_at_ns=prepared.prepared_at_ns)
    for path, stamp in prepared.source_stamps:
        _same(_stamp(_regular(path)), stamp, "source identity unchanged since hashing")
    content = _validated_content(prepared.encoded_content, admitted=False)
    if (
        _record_path(content["target"]["collector_root"]).exists()
        or _record_path(content["target"]["learner_root"]).exists()
    ):
        raise IncidentContinuationAdmissionError("admitted generation root was reused")
    content.update(
        bounded_continuation_authorized=True,
        external_fresh_identity_gate={
            item.name: getattr(fresh_identity_gate, item.name)
            for item in fields(fresh_identity_gate)
        },
    )
    fresh_identity_gate.validate(prepared_at_ns=prepared.prepared_at_ns)
    encoded = _canonical(content)
    result = AdmittedIncidentContinuation(
        encoded, prepared.prepared_at_ns, _admission_mac(encoded, prepared.prepared_at_ns)
    )
    # Validate the exact runtime installation recipe, without installing it.
    _ = result.collector_boundary
    return result


def validate_admitted_token(token: AdmittedIncidentContinuation) -> dict[str, Any]:
    if type(token) is not AdmittedIncidentContinuation:
        raise IncidentContinuationAdmissionError("exact independently admitted token required")
    token.__post_init__()
    return token.to_payload()


def runtime_declaration(token: AdmittedIncidentContinuation) -> dict[str, Any]:
    """One shared ready/summary declaration, never a historical-success claim."""
    content = validate_admitted_token(token)
    source, target = content["source"], content["target"]
    return {
        "schema_version": 1,
        "kind": KIND,
        "admission_sha256": token.sha256,
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "initial_core_state_sha256": source["core_sha256"],
        "initial_actor_tensor_sha256": source["actor_sha256"],
        "initial_transition_sha256": source["transition_sha256"],
        "initial_transition_id": source["transition_id"],
        "initial_training_updates": source["training_updates"],
        "actual_collector_sample_counter": source["actual_sample_counter"],
        "collector_generator_state_sha256": source["generator_state_sha256"],
        "source_production_run_success": False,
        "source_stop_reason": "post_close_observation_error",
        "historical_shutdown_origin": "unknown",
        "historical_immediate_neutral_verified": False,
        "promotion_authorized": False,
        "runtime_integrated": True,
        "target": target,
        "live_gate_required_before_first_sample": True,
        "continuation_state": "full_learner_replay_optimizers_rng_preserved",
    }


def _admission_mac(encoded: bytes, validated_at_ns: int) -> bytes:
    return hmac.digest(_PROCESS_KEY, encoded + str(validated_at_ns).encode(), "sha256")


def validate_runtime_fresh_gate(
    token: AdmittedIncidentContinuation, gate: FreshRaceIdentityGate
) -> None:
    """Windows callback after owned initial reset and before ANY policy sample."""
    content = validate_admitted_token(token)
    if type(gate) is not FreshRaceIdentityGate:
        raise IncidentContinuationAdmissionError("current external physical gate required")
    gate.validate(prepared_at_ns=token._validated_at_ns)
    original = content["external_fresh_identity_gate"]
    for name in (
        "process_id",
        "process_creation_filetime_100ns",
        "foreground_hwnd",
        "trackmania_hwnd",
        "windows_session_id",
        "telemetry_session_id",
    ):
        _same(getattr(gate, name), original[name], "same positively identified game owner " + name)


def load_incident_continuation_admission(
    path: Path, expected_sha256: str, *, expected_target_session_tag: str, consumer: str
) -> AdmittedIncidentContinuation:
    """Portable revalidation; Linux may load static scope, never Windows focus.

    Runtime's separate foreground/owned-neutral/known-active fresh-reset gate is
    mandatory before the first policy action, even after Windows revalidation.
    Existing CLI roots still reject reuse/nonempty prior service generations.
    """
    content = _json(_path(path), _digest(expected_sha256))
    _validated_content(_canonical(content), admitted=True)
    if consumer not in {"collector", "learner"}:
        raise IncidentContinuationAdmissionError("explicit bounded runtime consumer required")
    _same(content["target"]["session_tag"], expected_target_session_tag, "exact granted session")
    evidence = content["input_evidence"]
    paths = IncidentContinuationArtifacts(
        **{
            item.name: _record_path(evidence[item.name])
            for item in fields(IncidentContinuationArtifacts)
        }
    )
    quality, target = content["quality"], content["target"]
    expected = IncidentContinuationExpectations(
        stable_evaluation_sha256=quality["stable_evaluation_sha256"],
        candidate_evaluation_sha256=quality["candidate_evaluation_sha256"],
        comparison_identity_sha256=quality["comparison_identity_sha256"],
        shutdown_validation_sha256=content["shutdown_validation_sha256"],
        runtime_source_sha256=tuple(sorted(content["runtime_source_sha256"].items())),
        target_session_tag=target["session_tag"],
        target_collector_root=_record_path(target["collector_root"]),
        target_learner_root=_record_path(target["learner_root"]),
    )
    prepared = _prepare(paths, expected, check_fresh_roots=False)
    original_static = {
        key: value
        for key, value in content.items()
        if key not in {"bounded_continuation_authorized", "external_fresh_identity_gate"}
    }
    if _canonical(original_static) != prepared.encoded_content:
        raise IncidentContinuationAdmissionError(
            "saved grant differs from independently recomputed source/quality/scope"
        )
    # This authorizes only the named source/quality/dose. The actual Windows
    # runner must call validate_runtime_fresh_gate after its owned initial reset.
    _same(_hash(path, _MAX_JSON), expected_sha256, "grant unchanged through portable revalidation")
    encoded = _canonical(content)
    result = AdmittedIncidentContinuation(
        encoded, prepared.prepared_at_ns, _admission_mac(encoded, prepared.prepared_at_ns)
    )
    _ = result.collector_boundary
    return result


def publish_incident_continuation_admission(
    admission: AdmittedIncidentContinuation, output: Path
) -> str:
    """Exclusive project-owned output only; never write historical success/role artifacts."""
    if type(admission) is not AdmittedIncidentContinuation or not _path(output).is_relative_to(
        _ROOT / _INCIDENT_RELATIVE
    ):
        raise IncidentContinuationAdmissionError(
            "scoped immutable incident admission output required"
        )
    content = validate_admitted_token(admission)
    raw_gate = dict(content["external_fresh_identity_gate"])
    raw_gate["controls"] = tuple(raw_gate["controls"])
    FreshRaceIdentityGate(**raw_gate).validate(prepared_at_ns=admission._validated_at_ns)
    if output.name in {
        "collector-summary.json",
        "immediate-neutral-proof.json",
        "launch-manifest.json",
    }:
        raise IncidentContinuationAdmissionError(
            "cannot relabel a failed historical runtime artifact"
        )
    with output.open("xb") as stream:
        stream.write(admission.encoded_content)
        stream.flush()
        os.fsync(stream.fileno())
    return admission.sha256
