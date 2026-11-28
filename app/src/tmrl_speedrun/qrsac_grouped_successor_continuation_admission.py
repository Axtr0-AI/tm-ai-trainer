"""Bounded FULL-state successor admission, separate from historical incident grants.

The first predecessor is the independently audited g window. Its failed original
supervisor remains failed. A successful data/neutral audit plus a non-regressing
matched comparison permits diagnostic learning, never actor promotion. Runtime
must repeat the existing current fresh-race gate before its first sample.

This module installs no state, opens no game connection, and starts no process.
It consumes the strict full-resume loader and independent paired RNG verifier.
Historical source code is checked in its immutable archive; prospective runtime
code is separately pinned. Neither old evidence hashes nor old recipes change.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import os
import re
import secrets
import stat
import statistics
import time
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, canonical_json_bytes
from tmrl_speedrun.performance_gate import (
    checkpoint_capability_reasons,
    compare_performance,
    load_deterministic_performance,
    promotion_ineligibility_reasons,
    promotion_policy_manifest,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    BUNDLE_SHA as BUNDLE_SHA,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    CONFIG_SHA as CONFIG_SHA,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    IDENTITY_SHA as IDENTITY_SHA,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    LINEAGE_ID as LINEAGE_ID,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    PARENT_SHA as PARENT_SHA,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    RUN_ID as RUN_ID,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    STABLE_ACTOR_SHA as STABLE_ACTOR_SHA,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    FreshRaceIdentityGate as FreshRaceIdentityGate,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import _decode as _decode
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    _hash as _hash,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    _json,
    _path,
    _regular,
    _stamp,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    _locator as _locator,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    _record_path as _historical_record_path,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    required_runtime_paths as _historical_runtime_paths,
)

KIND = "tmrl_qrsac_grouped_successor_bounded_continuation_admission_v1"
AUDIT_KIND = "qrsac_grouped_successor_continuation_audit_v1"
SAFETY_STOP_PREFIX_AUDIT_KIND = (
    "qrsac_grouped_successor_safety_stop_prefix_source_audit_v1"
)
SAFETY_STOP_PREFIX_QUALITY_KIND = (
    "tmrl_qrsac_safety_stop_prefix_counterbalanced_quality_v1"
)
RECOVERED_AUDIT_KIND = "qrsac_grouped_incident_continuation_recovered_supervisor_consumer_audit_v2"
FIRST_SOURCE_AUDIT_SHA = "a54e3f21881b74128cdd22176ac08693a0e660e4395c742824963a779bc158f6"
FIRST_SOURCE_CHECKPOINT_SHA = "ed888c24aa97d7ff0ce932cf6c1880aabb37d1f8c1ab5b389c65324adeab2552"
FIRST_SOURCE_CORE_SHA = "8426f19c2a5a72279c524b61fd99524a9eec80a5c53d0615aa3a71472a83522b"
FIRST_SOURCE_ACTOR_SHA = "c3f8654c07756dbf4d9ea1b81af852b21bb55aa28a53e3940e1f1f3014a4be7d"
FIRST_SOURCE_RNG_SHA = "92f1f6427730f63fe03a8c6e0e8aaf33414bdc3e2b159f2643e29b10b9c12422"
FIRST_SOURCE_CHAIN_SHA = "227a98d902db627375889fdd34e5cf619286f31e727050b9d81a89003b85bf21"
MAX_NEW_TRANSITIONS = 25000
EVALUATION_GATES = (5000, 10000, 25000)
LONG_NEW_TRANSITIONS = 250000
LONG_EVALUATION_GATES = (25000, 50000, 100000, 150000, 200000, 250000)
LONG_RETENTION_BYTES = 2 * 1024 * 1024 * 1024
LONG_RETENTION_GENERATIONS = 256
LONG_GROUPED_CUSTODY_BYTES = 8 * 1024 * 1024 * 1024
_ROOT = Path(__file__).resolve().parents[2]
SUCCESSOR_OUTPUT_RELATIVE = Path(
    "dist/operator/pb-goal-20261009/pb-grouped25k-incident-20261014"
)
_RUNS = (
    Path(r"\\wsl.localhost\Ubuntu-24.04\home\user\tmrl-runs")
    if os.name == "nt"
    else Path("/home/user/tmrl-runs")
)
_MAX_JSON = 4 * 1024 * 1024
_HISTORICAL_ADMISSION_SCOPE: ContextVar[str | None] = ContextVar(
    "historical_successor_admission_sha256", default=None,
)
_PROCESS_KEY = secrets.token_bytes(32)
TARGET_SOURCE_PROFILE = "target_truncation_grouped_full_v1"
INDEPENDENT_SOURCE_PROFILE = "independent_pedals_full397b_v1"
INDEPENDENT_SOURCE_AUDIT_KIND = "qrsac_independent_pedals_long_learning_validation_audit_v1"
INDEPENDENT_SOURCE_CHECKPOINT_SHA = (
    "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
)
REFERENCE_PREPARATION_SHA = "44b609f78e9bb45dfaaf6cc03985f54e9384ae260d964f920c9074a3be4b1aff"
REFERENCE_COMPARISON_SHA = "48693b23201f5d2168562e9f112305fa3fc8e302600a827c03b1905436a2d1ff"
INDEPENDENT_SOURCE_AUDIT_SHA = "6a8fe9f0fef69ae560cc20a3f7d7e737df39c862419f4e6ad5e134a2daa2d7f3"
INDEPENDENT_GENERATOR_SHA = "db58545377692d97fe82a6d53982d12bfeb0bf376c789425151461a46e798c4d"
REFERENCE_INITIAL_CORE_SHA = "9be515bd4fd29664099aae7fc50258ab4a7361655d21bcc305686af97ddf158b"
_INDEPENDENT_PRODUCER_CODE = {
    "required_recovery_input_1": (
        "/mnt/c/Projects/Trackmania-RL/src/tmrl_speedrun/qrsac_independent_pedals_smoke_audit.py",
        "cdafdf70722870177004e700c90f320506773a380e2fe6aeac65dc0e5b56ae6c",
    ),
    "required_recovery_input_2": (
        "/mnt/c/Projects/Trackmania-RL/src/tmrl_speedrun/environment.py",
        "22e44d6b01747ba8acc2f59b0387896aaee553b871726b4b17885a843c8a9d25",
    ),
}


def successor_output_root() -> Path:
    """Exact project-owned publication scope shared by CLI and sealed publisher."""
    return _ROOT / SUCCESSOR_OUTPUT_RELATIVE


@dataclass(frozen=True, slots=True)
class SourceProfile:
    """One registered source identity, not a caller-defined migration or launch scope."""

    case_id: str
    config_relative: str
    bundle_relative: str
    service_namespace: str
    config_sha256: str
    bundle_sha256: str
    parent_sha256: str
    identity_sha256: str
    run_id: str
    lineage_id: str
    migration_kind: str
    drop_top_quantiles: int
    source_production_run_success: bool


def resolve_source_profile(case: str | None = None) -> SourceProfile:
    """None preserves schema1; explicit cases cover typed schema2/3 receipts."""
    if case is None or case == TARGET_SOURCE_PROFILE:
        return SourceProfile(
            TARGET_SOURCE_PROFILE, "configs/tmrl-train-qrsac-target-truncation-v1.toml",
            "dist/gpu/qrsac-target-truncation-v1/branch-migration-qrsac-target-truncation-v1.pt",
            "qrsac-target-truncation-v1", CONFIG_SHA, BUNDLE_SHA, PARENT_SHA, IDENTITY_SHA,
            RUN_ID, LINEAGE_ID, "pure_rl_qrsac_target_truncation_v1", 4, False,
        )
    if type(case) is str and case == INDEPENDENT_SOURCE_PROFILE:
        return SourceProfile(
            INDEPENDENT_SOURCE_PROFILE,
            "configs/tmrl-train-qrsac-speed-vnext-independent-pedals-v1.toml",
            "dist/gpu/qrsac-speed-vnext-independent-pedals-v1/"
            "branch-migration-qrsac-speed-vnext-independent-pedals-v1.pt",
            "qrsac-speed-vnext-independent-pedals-v1",
            "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890",
            "58a0d82b08f251b083323d947d9c726d19f2162b6667c719ffc24b45f89e61b9",
            "3444c3318a86c0d9e876e34e0d2bfbf11c9b8839295b8d5d50a94c577ea27a69",
            "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0",
            "tmrl-qrsac-speed-vnext-independent-pedals-v1-pb-goal-pedals01-20261009",
            "tmrl-qrsac-speed-vnext-independent-pedals-v1-lineage-v1",
            "pure_rl_qrsac_speed_vnext_independent_pedals_v1", 0, True,
        )
    raise SuccessorContinuationAdmissionError("unknown registered successor source profile")


def source_evidence_schema_version(content: Mapping[str, Any]) -> int:
    """Separate historical source truth from a prospective bounded-dose schema."""
    version = content.get("schema_version")
    if type(version) is not int or version not in {1, 2, 3, 4}:
        raise SuccessorContinuationAdmissionError("unsupported successor admission schema")
    if version != 4:
        return version
    basis = content.get("source_evidence_schema_version")
    if type(basis) is not int or basis not in {2, 3}:
        raise SuccessorContinuationAdmissionError("long-dose source evidence basis must be2or3")
    return basis


def _long_dose_payload() -> dict[str, Any]:
    return {
        "new_transitions": LONG_NEW_TRANSITIONS,
        "evaluation_gate_relative_steps": list(LONG_EVALUATION_GATES),
        "max_total_bytes": LONG_RETENTION_BYTES,
        "max_generations": LONG_RETENTION_GENERATIONS,
        "grouped_custody_max_total_bytes": LONG_GROUPED_CUSTODY_BYTES,
    }


def _validated_long_dose(content: Mapping[str, Any]) -> dict[str, Any] | None:
    source_evidence_schema_version(content)
    if content["schema_version"] != 4:
        if "long_dose" in content or "source_evidence_schema_version" in content:
            raise SuccessorContinuationAdmissionError("legacy scope cannot carry long-dose fields")
        return None
    value = content.get("long_dose")
    if type(value) is not dict or set(value) != set(_long_dose_payload()):
        raise SuccessorContinuationAdmissionError("exact explicit long-dose fields required")
    _same(value, _long_dose_payload(), "explicit bounded long dose")
    return value


def transition_budget_for_content(content: Mapping[str, Any]) -> int:
    dose = _validated_long_dose(content)
    return MAX_NEW_TRANSITIONS if dose is None else LONG_NEW_TRANSITIONS


def evaluation_gates_for_content(content: Mapping[str, Any]) -> tuple[int, ...]:
    dose = _validated_long_dose(content)
    return EVALUATION_GATES if dose is None else LONG_EVALUATION_GATES


def retention_limits_for_content(content: Mapping[str, Any]) -> tuple[int, int]:
    """Return byte/generation caps; historical retention declarations stay exact."""
    dose = _validated_long_dose(content)
    return ((512 * 1024 * 1024, 64) if dose is None else
            (LONG_RETENTION_BYTES, LONG_RETENTION_GENERATIONS))


def grouped_custody_limit_for_content(content: Mapping[str, Any]) -> int:
    dose = _validated_long_dose(content)
    return 512 * 1024 * 1024 if dose is None else LONG_GROUPED_CUSTODY_BYTES


def profile_for_content(content: Mapping[str, Any]) -> SourceProfile:
    """Resolve a validated receipt without guessing its profile from filenames or hashes."""
    version = content.get("schema_version")
    if type(version) is int and version == 1 and "source_profile" not in content:
        return resolve_source_profile()
    if (
        type(version) is int
        and version in {2, 3, 4}
        and type(content.get("source_profile")) is str
    ):
        source_evidence_schema_version(content)
        return resolve_source_profile(content["source_profile"])
    raise SuccessorContinuationAdmissionError("explicit versioned source profile required")


class SuccessorContinuationAdmissionError(ValueError):
    """FULL successor scope cannot be independently proven."""


def _same(actual: Any, expected: Any, label: str) -> None:
    if isinstance(actual, Path) and isinstance(expected, Path):
        equal = actual == expected
    elif type(actual) is bytes or type(expected) is bytes:
        equal = type(actual) is type(expected) and actual == expected
    else:
        equal = canonical_json_bytes(actual) == canonical_json_bytes(expected)
    if not equal:
        raise SuccessorContinuationAdmissionError(label + " differs")


def _digest(value: Any) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise SuccessorContinuationAdmissionError("exact lowercase SHA-256 required")
    return value


def _int(value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value < 10**20 - 50001:
        raise SuccessorContinuationAdmissionError("bounded exact integer required")
    return value


def _relative(value: Any) -> str:
    if (
        type(value) is not str
        or re.fullmatch(r"[A-Za-z0-9_./-]+", value) is None
        or value.startswith("/")
        or any(p in {"", ".", ".."} for p in value.split("/"))
    ):
        raise SuccessorContinuationAdmissionError("canonical project-relative source path required")
    return value


def _keys(value: Any, names: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != names:
        raise SuccessorContinuationAdmissionError("exact " + label + " fields required")
    return value


def _record_path(raw: str) -> Path:
    """Map the audited WSL repository locator without accepting arbitrary paths."""
    if type(raw) is not str or "\0" in raw or ".." in re.split(r"[\\/]", raw):
        raise SuccessorContinuationAdmissionError("unsafe source evidence path")
    native = Path(raw)
    if native.is_absolute() and (native.is_relative_to(_ROOT) or native.is_relative_to(_RUNS)):
        return native
    prefix = "/mnt/c/Projects/Trackmania-RL/"
    if type(raw) is str and raw.startswith(prefix):
        return _ROOT / _relative(raw[len(prefix) :])
    return _historical_record_path(raw)


def required_runtime_paths() -> tuple[str, ...]:
    """Current complete package inventory, independent of archived producer pins."""
    return tuple(
        sorted(
            set(_historical_runtime_paths())
            | {
                "src/tmrl_speedrun/qrsac_grouped_successor_continuation_admission.py",
                "tools/publish_grouped_successor_continuation.py",
                "tools/audit_qrsac_grouped_successor_continuation.py",
            }
        )
    )


def _historical_runtime_closure(value: Any) -> dict[str, str]:
    """Validate an authenticated producer's own inventory, not today's package.

    Completeness is bound to the SHA-pinned raw historical admission and exact
    archive inventory. This structural decoder neither grants current authority
    nor permits a historical producer hash to replace a current consumer pin.
    """
    if type(value) is not dict or not 1 <= len(value) <= 256:
        raise SuccessorContinuationAdmissionError("bounded historical runtime closure required")
    result: dict[str, str] = {}
    folded: set[str] = set()
    for raw_name, digest in value.items():
        name = _relative(raw_name)
        parts = name.split("/")
        suffix = Path(name).suffix
        typed_source = (
            (parts[0] == "src" and len(parts) >= 2 and suffix == ".py")
            or (parts[0] == "tools" and len(parts) == 2
                and suffix in {".py", ".ps1", ".sh"})
            or (parts[0] == "configs" and len(parts) >= 2 and suffix == ".toml")
            or (parts[0] == "openplanet" and len(parts) >= 3
                and suffix in {".as", ".toml"})
        )
        if not typed_source or name.casefold() in folded:
            raise SuccessorContinuationAdmissionError(
                "historical runtime inventory contains untyped or duplicate paths"
            )
        folded.add(name.casefold())
        result[name] = _digest(digest)
    return result


def _validated_archived_admission(encoded: bytes, expected_sha256: str) -> dict[str, Any]:
    """Read-only scope confined to one already SHA-authenticated historical receipt.

    No caller-supplied inventory is accepted. The raw receipt supplies its own
    closure, and this private context always ends before any live-token creation.
    """
    expected = _digest(expected_sha256)
    _same(hashlib.sha256(encoded).hexdigest(), expected, "raw historical admission pin")
    scope = _HISTORICAL_ADMISSION_SCOPE.set(expected)
    try:
        return _validated_content(encoded, admitted=True)
    finally:
        _HISTORICAL_ADMISSION_SCOPE.reset(scope)


def _verify_historical_archive_inventory(archive: Path, closure: Mapping[str, str]) -> None:
    expected = set(closure) | {"historical-admission.json", "historical-launch-manifest.json"}
    observed: set[str] = set()
    pending = [archive]
    while pending:
        folder = pending.pop()
        info = folder.lstat()
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise SuccessorContinuationAdmissionError("historical archive directory is aliased")
        with os.scandir(folder) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    relative = path.relative_to(archive).as_posix() + "/"
                    if not any(name.startswith(relative) for name in expected):
                        raise SuccessorContinuationAdmissionError(
                            "historical archive contains an unlisted directory"
                        )
                    pending.append(path)
                else:
                    _regular(path)
                    observed.add(path.relative_to(archive).as_posix())
                if len(observed) + len(pending) > 1024:
                    raise SuccessorContinuationAdmissionError("historical archive exceeds bound")
    _same(sorted(observed), sorted(expected), "exact authenticated historical archive inventory")


@dataclass(frozen=True, slots=True)
class SuccessorContinuationArtifacts:
    source_audit: Path
    source_checkpoint: Path
    source_collector_root: Path
    source_learner_root: Path
    historical_runtime_archive_root: Path | None
    stable_evaluation: Path
    candidate_evaluation: Path
    performance_gate: Path | None
    reference_control_preparation: Path | None = None
    diagnostic_comparison: Path | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if value is not None:
                _path(value)


@dataclass(frozen=True, slots=True)
class SuccessorContinuationExpectations:
    source_audit_sha256: str
    source_checkpoint_sha256: str
    stable_evaluation_sha256: str
    candidate_evaluation_sha256: str
    performance_gate_sha256: str | None
    comparison_identity_sha256: str
    current_runtime_source_sha256: tuple[tuple[str, str], ...]
    target_session_tag: str
    target_collector_root: Path
    target_learner_root: Path
    new_transitions: int = MAX_NEW_TRANSITIONS
    source_profile: str | None = None
    reference_control_preparation_sha256: str | None = None
    diagnostic_comparison_sha256: str | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            if item.name.endswith("sha256") and item.name != "current_runtime_source_sha256":
                value = getattr(self, item.name)
                if value is not None:
                    _digest(value)
        profile = resolve_source_profile(self.source_profile)
        if profile.case_id != INDEPENDENT_SOURCE_PROFILE and self.performance_gate_sha256 is None:
            raise SuccessorContinuationAdmissionError(
                "historical target performance gate is required"
            )
        if (
            profile.case_id == INDEPENDENT_SOURCE_PROFILE
            and self.performance_gate_sha256 is not None
            and self.reference_control_preparation_sha256 is not None
        ):
            raise SuccessorContinuationAdmissionError(
                "a later grouped FULL cannot reapply the original preparation"
            )
        if self.reference_control_preparation_sha256 is not None:
            _same(profile.case_id, INDEPENDENT_SOURCE_PROFILE, "preparation source profile")
            _same(self.reference_control_preparation_sha256, REFERENCE_PREPARATION_SHA,
                  "exact reproduced preparation")
            _same(self.diagnostic_comparison_sha256, REFERENCE_COMPARISON_SHA,
                  "separate repeated diagnostic comparison")
        elif self.diagnostic_comparison_sha256 is not None:
            raise SuccessorContinuationAdmissionError(
                "comparison without preparation is not a scope"
            )
        if type(self.new_transitions) is not int or self.new_transitions not in {
            MAX_NEW_TRANSITIONS, LONG_NEW_TRANSITIONS,
        }:
            raise SuccessorContinuationAdmissionError("explicit bounded25000or250000 dose required")
        if self.new_transitions == LONG_NEW_TRANSITIONS and self.source_profile is None:
            raise SuccessorContinuationAdmissionError(
                "long dose requires an explicit source profile"
            )
        pins = self.current_runtime_source_sha256
        if type(pins) is not tuple or not 1 <= len(pins) <= 256:
            raise SuccessorContinuationAdmissionError(
                "immutable current runtime inventory required"
            )
        names: set[str] = set()
        for entry in pins:
            if type(entry) is not tuple or len(entry) != 2:
                raise SuccessorContinuationAdmissionError("immutable runtime pin pairs required")
            name, digest = entry
            _relative(name)
            _digest(digest)
            if name.casefold() in names:
                raise SuccessorContinuationAdmissionError("duplicate current runtime path")
            names.add(name.casefold())
        if names != {name.casefold() for name in required_runtime_paths()}:
            raise SuccessorContinuationAdmissionError(
                "complete prospective source closure required"
            )
        if (
            type(self.target_session_tag) is not str
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}", self.target_session_tag) is None
        ):
            raise SuccessorContinuationAdmissionError(
                "safe explicit successor session tag required"
            )
        _same(
            str(_path(self.target_collector_root)),
            str(
                _ROOT
                / "dist/gpu" / profile.service_namespace
                / ("windows-collector-grouped-successor-continuation-v1-" + self.target_session_tag)
            ),
            "fresh successor collector namespace",
        )
        _same(
            str(_path(self.target_learner_root)),
            str(_RUNS / ("qrsac-grouped-successor-continuation-v1-" + self.target_session_tag)),
            "fresh successor learner namespace",
        )


class _Pins(dict[Path, str]):
    def __init__(self) -> None:
        super().__init__()
        self.stamps: dict[Path, tuple[int, ...]] = {}


def _pin(path: Path, digest: str, pins: _Pins) -> None:
    _path(path)
    _digest(digest)
    if path in pins and pins[path] != digest:
        raise SuccessorContinuationAdmissionError("contradictory artifact pin")
    before = _stamp(_regular(path))
    if path in pins.stamps:
        _same(before, pins.stamps[path], "same original verified artifact identity")
    _same(_hash(path), digest, "actual immutable artifact " + str(path))
    _same(_stamp(_regular(path)), before, "artifact identity through verification")
    pins[path] = digest
    pins.stamps[path] = before


def validate_historical_successor_admission_archive(
    *,
    admission_path: Path,
    expected_admission_sha256: str,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    archive_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate a pre-change grant and its producer closure without retargeting it.

    This is evidence validation only.  It deliberately does not mint a process-sealed
    token and therefore cannot be used as current launch authority.
    """
    admission_digest = _digest(expected_admission_sha256)
    launch_digest = _digest(expected_launch_manifest_sha256)
    admission_path = _path(admission_path)
    launch_manifest_path = _path(launch_manifest_path)
    _regular(admission_path)
    _regular(launch_manifest_path)
    archive_root = _path(archive_root)
    expected_archive_parent = _ROOT / "dist/operator/runtime-source-archives"
    if (
        not archive_root.is_dir()
        or archive_root.is_symlink()
        or archive_root.parent != expected_archive_parent
        or archive_root.name != "admission-" + admission_digest
    ):
        raise SuccessorContinuationAdmissionError(
            "historical successor archive is outside its exact immutable scope"
        )
    _same(_hash(admission_path), admission_digest, "historical admission bytes")
    _same(_hash(launch_manifest_path), launch_digest, "historical launch bytes")
    archived_admission = archive_root / "historical-admission.json"
    archived_launch = archive_root / "historical-launch-manifest.json"
    _regular(archived_admission)
    _regular(archived_launch)
    for current, archived, digest, label in (
        (admission_path, archived_admission, admission_digest, "admission"),
        (launch_manifest_path, archived_launch, launch_digest, "launch manifest"),
    ):
        _same(_hash(archived), digest, "archived historical " + label)
        _same(archived.read_bytes(), current.read_bytes(), "archived/current " + label)
    encoded = admission_path.read_bytes()
    content = _validated_archived_admission(encoded, admission_digest)
    closure = _historical_runtime_closure(content["runtime_source_sha256"])
    _verify_historical_archive_inventory(archive_root, closure)
    verified: dict[str, str] = {}
    for name, digest in closure.items():
        relative = _relative(name)
        archived = archive_root / relative
        _regular(archived)
        _same(_hash(archived), _digest(digest), "archived historical producer " + relative)
        verified[relative] = digest
    launch = _json(launch_manifest_path, launch_digest)
    _same(launch.get("admission_sha256"), admission_digest, "historical launch grant")
    return content, {
        "kind": "historical_successor_admission_producer_archive_v1",
        "archive_root": _locator(archive_root),
        "admission_path": _locator(admission_path),
        "admission_sha256": admission_digest,
        "launch_manifest_path": _locator(launch_manifest_path),
        "launch_manifest_sha256": launch_digest,
        "runtime_source_sha256": verified,
        "runtime_file_count": len(verified),
        "raw_admission_copy_sha256": _hash(archived_admission),
        "raw_launch_manifest_copy_sha256": _hash(archived_launch),
        "historical_bytes_retargeted": False,
    }


def _audit_shape(audit: dict[str, Any], expected: SuccessorContinuationExpectations) -> None:
    profile = resolve_source_profile(expected.source_profile)
    if audit.get("kind") == SAFETY_STOP_PREFIX_AUDIT_KIND:
        _same(expected.source_profile, INDEPENDENT_SOURCE_PROFILE,
              "safety-stop registered independent lineage")
        for name, wanted in {
            "schema_version": 1,
            "ok": True,
            "status": "passed",
            "production_mode": "GroupedSuccessorSafetyStopPrefixSource",
            "diagnostic_only": True,
            "resume_eligible": False,
            "continuation_authorized": False,
            "promotable": False,
            "promotion_authorized": False,
            "automatic_resume_authorized": False,
            "completed_window": False,
            "historical_failed_run_relabelled": False,
            "data_integrity_verified": True,
            "historical_post_close_neutral_verified": False,
            "historical_post_close_artifact_present": False,
            "predecessor_supervisor_passed": False,
            "partial_run_supervisor_passed": False,
            "source_profile": profile.case_id,
            "original_parent_checkpoint_sha256": profile.parent_sha256,
            "initial_preparation": None,
            "full_source_learning_state_preserved": True,
            "all_other_full_source_learning_state_preserved": True,
        }.items():
            _same(audit.get(name), wanted, "safety-stop prefix audit " + name)
        _same(audit.get("final_checkpoint_sha256"), expected.source_checkpoint_sha256,
              "safety-stop exact FULL final")
        for name in ("source_parent_checkpoint_sha256", "source_parent_actor_sha256"):
            _digest(audit.get(name))
        if audit["source_parent_checkpoint_sha256"] == audit["final_checkpoint_sha256"]:
            raise SuccessorContinuationAdmissionError(
                "safety-stop candidate must differ from its actual source parent"
            )
        prefix = _keys(audit.get("prefix"), {
            "source_transition_id", "source_training_updates", "final_transition_id",
            "final_training_updates", "source_actual_sample_counter",
            "final_actual_sample_counter", "transition_count", "sample_count", "link_count",
            "sampled_unlinked_count", "last_bound_sample_index",
            "unlinked_tail_sample_index", "completed_window",
            "unlinked_samples_are_final_tail_only", "actual_cursor_not_rewound",
        }, "safety-stop prefix boundary")
        count = _int(prefix["transition_count"], minimum=1)
        if count >= MAX_NEW_TRANSITIONS:
            raise SuccessorContinuationAdmissionError(
                "safety-stop prefix cannot impersonate a completed25k window"
            )
        _same(prefix["completed_window"], False, "partial source boundary")
        _same(prefix["final_transition_id"], prefix["source_transition_id"] + count,
              "partial transition boundary")
        _same(prefix["final_training_updates"], prefix["source_training_updates"] + count,
              "partial update boundary")
        unlinked = _int(prefix["sampled_unlinked_count"])
        if unlinked not in {0, 1}:
            raise SuccessorContinuationAdmissionError(
                "safety-stop prefix permits at most one authenticated unlinked tail"
            )
        _same(prefix["link_count"], count, "one authenticated link per transition")
        _same(prefix["sample_count"], count + unlinked, "actual sampled prefix count")
        _same(prefix["final_actual_sample_counter"],
              prefix["source_actual_sample_counter"] + prefix["sample_count"],
              "actual sampled cursor includes the unlinked tail")
        _same(prefix["last_bound_sample_index"],
              prefix["source_actual_sample_counter"] + count,
              "last link cursor")
        _same(prefix["unlinked_tail_sample_index"],
              None if unlinked == 0 else prefix["final_actual_sample_counter"],
              "only optional unlinked sample is the final tail")
        _same(prefix["unlinked_samples_are_final_tail_only"], True,
              "record-level unlinked-tail proof")
        _same(prefix["actual_cursor_not_rewound"], True,
              "actual sampled cursor is retained")
        failure = _keys(audit.get("historical_failure"), {
            "launch_status", "launch_error", "collector_failure_type",
            "collector_failure_message", "drivers_stopped", "helpers_stopped",
            "post_close_artifact_present", "post_close_neutral_verified",
            "fresh_neutral_used_as_historical_evidence",
        }, "preserved safety-stop failure")
        for name, wanted in {
            "launch_status": "failed_recovery_required",
            "collector_failure_type": "UnsafeInputError",
            "drivers_stopped": True,
            "helpers_stopped": True,
            "post_close_artifact_present": False,
            "post_close_neutral_verified": False,
            "fresh_neutral_used_as_historical_evidence": False,
        }.items():
            _same(failure.get(name), wanted, "truthful safety-stop " + name)
        if type(failure["launch_error"]) is not str or not failure["launch_error"]:
            raise SuccessorContinuationAdmissionError("historical launch failure is missing")
        if type(failure["collector_failure_message"]) is not str or not failure[
            "collector_failure_message"
        ]:
            raise SuccessorContinuationAdmissionError("UnsafeInputError message is missing")
        return
    if (profile.case_id == INDEPENDENT_SOURCE_PROFILE
            and audit.get("kind") == INDEPENDENT_SOURCE_AUDIT_KIND):
        _same(expected.source_audit_sha256, INDEPENDENT_SOURCE_AUDIT_SHA,
              "existing successful independent whole-audit")
        _same(expected.source_checkpoint_sha256, INDEPENDENT_SOURCE_CHECKPOINT_SHA,
              "exact original independent FULL")
        for name, wanted in {"schema_version": 1, "ok": True, "status": "passed",
                             "pure_rl": True, "manual_or_demonstration_data": False,
                             "continuation_authorized": False}.items():
            _same(audit.get(name), wanted, "historical independent audit " + name)
        _same(audit["checkpoints"]["final_sha256"], INDEPENDENT_SOURCE_CHECKPOINT_SHA,
              "historical audited FULL")
        _same(audit["checkpoints"]["strict_production_resume_load"], True,
              "historical strict FULL load")
        for key, value in {"parent_checkpoint_sha256": profile.parent_sha256,
                           "continuation_identity_sha256": profile.identity_sha256,
                           "run_id": profile.run_id, "lineage_id": profile.lineage_id}.items():
            _same(audit["identity"].get(key), value, "historical independent " + key)
        for name in ("clean_stop", "drained", "immediate_neutral"):
            _same(audit["collector"].get(name), True, "healthy historical source " + name)
        _same(audit["learner"]["clean_stop"], True, "healthy source learner")
        _same(audit["learner"]["algorithm"]["drop_top_quantiles"], 0, "original drop0")
        return
    for name, wanted in {
        "ok": True,
        "status": "passed",
        "diagnostic_only": True,
        "resume_eligible": False,
        "continuation_authorized": False,
        "promotable": False,
        "promotion_authorized": False,
        "actor_freeze_restarted": False,
        "historical_failed_run_relabelled": False,
        "original_parent_checkpoint_sha256": profile.parent_sha256,
    }.items():
        _same(audit.get(name), wanted, "completed whole-audit " + name)
    if audit.get("kind") == RECOVERED_AUDIT_KIND:
        _same(expected.source_audit_sha256, FIRST_SOURCE_AUDIT_SHA, "exact first recovered audit")
        _same(expected.source_checkpoint_sha256, FIRST_SOURCE_CHECKPOINT_SHA, "actual g final")
        for name, wanted in {
            "schema_version": 2,
            "original_supervisor_passed": False,
            "recovered_supervisor_failure_preserved": True,
            "original_strict_receive_consumer_passed": False,
        }.items():
            _same(audit.get(name), wanted, "preserved failed original consumer/supervisor")
    elif audit.get("kind") != AUDIT_KIND:
        raise SuccessorContinuationAdmissionError("unknown successor source audit recipe")
    else:
        _same(audit.get("original_supervisor_passed"), profile.source_production_run_success,
              "truthful original source history")
        if expected.source_profile is not None:
            _same(audit.get("schema_version"), 2, "whole-audit explicit-profile schema")
            _same(audit.get("source_profile"), profile.case_id, "whole-audit registered source")
            _same(audit.get("full_source_learning_state_preserved"),
                  audit.get("initial_preparation") is None, "honest exact initial equality scope")
            _same(audit.get("all_other_full_source_learning_state_preserved"), True,
                  "all non-prepared learning components preserved")
        if type(audit.get("predecessor_supervisor_passed")) is not bool:
            raise SuccessorContinuationAdmissionError(
                "explicit immediate predecessor status required"
            )
    _same(audit.get("final_checkpoint_sha256"), expected.source_checkpoint_sha256, "source final")
    evidence = audit["evidence"]
    for name in ("clean_stop", "drained", "immediate_neutral"):
        _same(evidence["collector"].get(name), True, "audited controller/drain " + name)
    for name in (
        "keep_awake_cleared",
        "pre_device_ack_replayed",
        "postclose_first8_unfiltered",
        "proof_before_persistence_drain",
    ):
        _same(evidence["neutral_shutdown"].get(name), True, "audited neutral " + name)
    _same(evidence["collector_rng"].get("legacy_bootstrap_only"), False, "non-legacy predecessor")


def _source_pins(
    paths: SuccessorContinuationArtifacts,
    audit: dict[str, Any],
    expected: SuccessorContinuationExpectations,
    pins: _Pins,
) -> dict[str, Any] | None:
    if audit["kind"] == SAFETY_STOP_PREFIX_AUDIT_KIND:
        archive = paths.historical_runtime_archive_root
        if archive is None:
            raise SuccessorContinuationAdmissionError(
                "safety-stop prefix requires its pre-edit producer archive"
            )
        record = _keys(audit.get("historical_producer_archive"), {
            "kind", "archive_root", "admission_path", "admission_sha256",
            "launch_manifest_path", "launch_manifest_sha256", "runtime_source_sha256",
            "runtime_file_count", "raw_admission_copy_sha256",
            "raw_launch_manifest_copy_sha256", "historical_bytes_retargeted",
        }, "historical partial producer archive")
        _same(record["kind"], "historical_successor_admission_producer_archive_v1",
              "historical archive kind")
        _same(_record_path(record["archive_root"]), archive, "historical archive root")
        _same(record["historical_bytes_retargeted"], False,
              "historical producer bytes remain immutable")
        historical = _historical_runtime_closure(record["runtime_source_sha256"])
        _same(record["runtime_file_count"], len(historical), "historical closure count")
        for name, digest in historical.items():
            _pin(archive / _relative(name), _digest(digest), pins)
        archived_admission = archive / "historical-admission.json"
        _pin(archived_admission, record["admission_sha256"], pins)
        _pin(archive / "historical-launch-manifest.json", record["launch_manifest_sha256"], pins)
        _same(record["raw_admission_copy_sha256"], record["admission_sha256"],
              "raw archived admission")
        _same(record["raw_launch_manifest_copy_sha256"], record["launch_manifest_sha256"],
              "raw archived launch manifest")
        _same(audit.get("admission_sha256"), record["admission_sha256"],
              "partial audit historical admission")
        historical_content = _validated_archived_admission(
            archived_admission.read_bytes(), record["admission_sha256"],
        )
        _same(historical_content["runtime_source_sha256"], historical,
              "historical closure bound to exact raw archived admission")
        _verify_historical_archive_inventory(archive, historical)
        _same(historical_content["source"]["checkpoint_sha256"],
              audit["source_parent_checkpoint_sha256"], "actual partial source parent FULL")
        _same(historical_content["source"]["actor_sha256"],
              audit["source_parent_actor_sha256"], "actual partial source parent actor")
        current = dict(expected.current_runtime_source_sha256)
        _same(audit.get("runtime_source_sha256"), current,
              "independently current partial-auditor closure")
        for name, digest in current.items():
            _pin(_ROOT / name, digest, pins)
        immutable = audit.get("immutable_inputs")
        if type(immutable) is not dict or not 1 <= len(immutable) <= 512:
            raise SuccessorContinuationAdmissionError(
                "safety-stop prefix immutable input proof is missing"
            )
        for raw_path, proof in immutable.items():
            proof = _keys(proof, {"sha256_before", "sha256_after", "unchanged"},
                          "partial immutable input")
            digest = _digest(proof["sha256_before"])
            _same(proof["sha256_after"], digest, "partial immutable input digest")
            _same(proof["unchanged"], True, "partial immutable input identity")
            _pin(_record_path(raw_path), digest, pins)
        return {
            "kind": "archived_prechange_partial_producer_and_current_runtime_v1",
            "historical_admission_sha256": record["admission_sha256"],
            "historical_launch_manifest_sha256": record["launch_manifest_sha256"],
            "historical_runtime_source_sha256": dict(historical),
            "current_runtime_source_sha256": current,
            "historical_bytes_retargeted": False,
        }
    if audit["kind"] == INDEPENDENT_SOURCE_AUDIT_KIND:
        # Preserve the existing report's own field/schema meanings. No target
        # failed-supervisor or grouped-custody evidence is manufactured for it.
        archive = paths.historical_runtime_archive_root
        if archive is not None:
            _same(archive.name, expected.source_audit_sha256,
                  "archive belongs to exact independent source audit")
            _pin(archive / "historical-audit.json", expected.source_audit_sha256, pins)
        code_records: dict[str, Any] = {}
        for name, record in audit["immutable_inputs"].items():
            _keys(record, {"path", "sha256_before", "sha256_after", "unchanged"},
                  "historical independent input")
            digest = _digest(record["sha256_before"])
            _same(record["sha256_after"], digest, "unchanged historical source input")
            _same(record["unchanged"], True, "unchanged historical source input")
            raw_path = record["path"]
            prefix = "/home/user/projects/trackmania-rl/"
            path = (_ROOT / _relative(raw_path[len(prefix):])
                    if raw_path.startswith(prefix) else _record_path(raw_path))
            if name in _INDEPENDENT_PRODUCER_CODE:
                original_path, original_sha = _INDEPENDENT_PRODUCER_CODE[name]
                _same(record, {"path": original_path, "sha256_before": original_sha,
                               "sha256_after": original_sha, "unchanged": True},
                      "exact historical producer-code attestation")
                if archive is not None:
                    path = archive / path.relative_to(_ROOT)
                    _pin(path, digest, pins)
                    reverified = True
                else:
                    # Original audited producer code is not current executable
                    # identity. Missing/changed bytes are explicitly attested,
                    # not falsely rehashed or silently retargeted to new code.
                    reverified = path.is_file() and _hash(path) == digest
                    if reverified:
                        _pin(path, digest, pins)
                code_records[name] = {
                    "audit_record": dict(record), "source_bytes_reverified": reverified,
                    "verified_source_path": _locator(path) if reverified else None,
                }
                continue
            _pin(path, digest, pins)
        _same(sorted(code_records), sorted(_INDEPENDENT_PRODUCER_CODE),
              "both historical producer-code attestations")
        for name, digest in expected.current_runtime_source_sha256:
            _pin(_ROOT / name, digest, pins)
        return {
            "kind": "historical_producer_code_hash_attestations_v1",
            "source_audit_sha256": expected.source_audit_sha256,
            "historical_executable_closure_reproduced": False,
            "current_runtime_closure_physically_verified": True, "records": code_records,
        }
    archive = paths.historical_runtime_archive_root
    if archive is None:
        raise SuccessorContinuationAdmissionError("historical grouped source archive is required")
    _same(archive.name, expected.source_audit_sha256, "archive belongs to exact source audit")
    _pin(archive / "historical-audit.json", expected.source_audit_sha256, pins)
    historical_raw = audit.get("runtime_source_sha256")
    if type(historical_raw) is not dict or not 1 <= len(historical_raw) <= 256:
        raise SuccessorContinuationAdmissionError("historical runtime closure is missing")
    for name, digest in historical_raw.items():
        _relative(name)
        _pin(archive / name, digest, pins)
    immutable = audit.get("immutable_inputs")
    if type(immutable) is not dict or not 1 <= len(immutable) <= 512:
        raise SuccessorContinuationAdmissionError("source whole-audit artifact pins are missing")
    for raw_path, record in immutable.items():
        if type(record) is not dict or set(record) != {
            "sha256_before",
            "sha256_after",
            "unchanged",
        }:
            raise SuccessorContinuationAdmissionError("exact immutable audit-input record required")
        digest = _digest(record["sha256_before"])
        _same(record["sha256_after"], digest, "unchanged audited input hash")
        _same(record["unchanged"], True, "unchanged audited input identity")
        path = _record_path(raw_path)
        if path.is_relative_to(_ROOT) and path.relative_to(_ROOT).as_posix() in historical_raw:
            _same(digest, historical_raw[path.relative_to(_ROOT).as_posix()],
                  "archived historical pin")
        else:
            _pin(path, digest, pins)
    if audit["kind"] == RECOVERED_AUDIT_KIND:
        recovery = audit["supervisor_recovery"]
        _pin(_record_path(recovery["receipt_path"]), recovery["receipt_sha256"], pins)
    for name, digest in expected.current_runtime_source_sha256:
        _pin(_ROOT / name, digest, pins)
    return None


def _validate_historical_code_evidence(value: Any, source: dict[str, Any]) -> None:
    if source["source_audit_kind"] != INDEPENDENT_SOURCE_AUDIT_KIND:
        _same(value, None, "grouped source uses its historical archive contract")
        return
    record = _keys(value, {
        "kind", "source_audit_sha256", "historical_executable_closure_reproduced",
        "current_runtime_closure_physically_verified", "records",
    }, "explicit historical producer-code evidence")
    for key, wanted in {
        "kind": "historical_producer_code_hash_attestations_v1",
        "source_audit_sha256": source["source_audit_sha256"],
        "historical_executable_closure_reproduced": False,
        "current_runtime_closure_physically_verified": True,
    }.items():
        _same(record[key], wanted, "honest producer/runtime evidence " + key)
    records = _keys(record["records"], set(_INDEPENDENT_PRODUCER_CODE),
                    "exact original producer-code inputs")
    for name, (path, digest) in _INDEPENDENT_PRODUCER_CODE.items():
        item = _keys(records[name], {
            "audit_record", "source_bytes_reverified", "verified_source_path",
        }, "producer-code attestation and optional actual bytes")
        _same(item["audit_record"], {"path": path, "sha256_before": digest,
                                    "sha256_after": digest, "unchanged": True},
              "unchanged original producer-code audit record")
        if type(item["source_bytes_reverified"]) is not bool:
            raise SuccessorContinuationAdmissionError("exact source-byte evidence flag required")
        if item["source_bytes_reverified"]:
            _record_path(item["verified_source_path"])
        else:
            _same(item["verified_source_path"], None, "no invented historical source locator")


def _strict_full_source(
    paths: SuccessorContinuationArtifacts, audit: dict[str, Any],
    profile: SourceProfile | None = None,
) -> Any:
    # Lazy: importing/admitting pure records never initializes Torch or a controller.
    from tmrl_speedrun.config import load_config
    from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
    from tmrl_speedrun.distributed_migration import load_migration_bundle

    registered = resolve_source_profile() if profile is None else profile
    config_path = _ROOT / registered.config_relative
    bundle_path = _ROOT / registered.bundle_relative
    config = load_config(config_path)
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=registered.parent_sha256,
        expected_distributed_identity_sha256=registered.identity_sha256,
    )
    return load_distributed_resume_checkpoint(
        paths.source_checkpoint,
        expected_checkpoint_sha256=(audit["checkpoints"]["final_sha256"]
                                   if audit["kind"] == INDEPENDENT_SOURCE_AUDIT_KIND
                                   else audit["final_checkpoint_sha256"]),
        config=config,
        bundle=bundle,
        bundle_path=bundle_path,
        expected_parent_sha256=registered.parent_sha256,
        expected_distributed_identity_sha256=registered.identity_sha256,
        run_id=registered.run_id,
        lineage_id=registered.lineage_id,
    )


def _source_state(
    paths: SuccessorContinuationArtifacts,
    audit: dict[str, Any],
    pins: _Pins,
    profile: SourceProfile | None = None,
) -> dict[str, Any]:
    from tmrl_speedrun import grouped_rng_audit as grouped
    from tmrl_speedrun import rng_reservation_store as logical
    from tmrl_speedrun.distributed_migration import state_digest

    if audit["kind"] == INDEPENDENT_SOURCE_AUDIT_KIND:
        return _independent_source_state(paths, audit, pins)
    registered = resolve_source_profile() if profile is None else profile
    partial = audit["kind"] == SAFETY_STOP_PREFIX_AUDIT_KIND

    _same(
        _record_path(audit["final_checkpoint_path"]),
        paths.source_checkpoint,
        "exact FULL source path",
    )
    _pin(paths.source_checkpoint, audit["final_checkpoint_sha256"], pins)
    source = _strict_full_source(paths, audit, registered)
    _same(source.core_state_sha256, audit["final_core_state_sha256"], "strict complete source core")
    _same(source.environment_steps, audit["ending_environment_steps"], "strict source environment")
    _same(source.training_updates, audit["ending_training_updates"], "strict source updates")
    if partial:
        _same(source.clean_stop_reason, audit["evidence"]["checkpoint"]["clean_stop_reason"],
              "durable partial FULL clean-stop reason")
        if source.clean_stop_reason in {"", "max_environment_steps", "evaluation_gate_snapshot"}:
            raise SuccessorContinuationAdmissionError(
                "safety-stop prefix FULL cannot impersonate a completed/evaluation checkpoint"
            )
        prefix = audit["prefix"]
        _same(source.environment_steps, prefix["final_transition_id"], "partial final transition")
        _same(source.training_updates, prefix["final_training_updates"], "partial final updates")
    else:
        _same(source.clean_stop_reason, "max_environment_steps", "bounded fully clean final")
    _same(
        paths.source_checkpoint.parent,
        paths.source_learner_root / "checkpoints",
        "full source belongs to exact predecessor learner",
    )
    state = source.payload
    learner = state["learner"]
    guard = learner["policy_guard"]
    _same(guard["anchor_start_updates"], 1250445, "original actor-freeze anchor")
    _same(guard["unfreeze_update"], 1255445, "completed freeze not restarted")
    _same(
        state["replay"]["total_inserted"], source.environment_steps, "complete replay row counter"
    )
    root = paths.source_collector_root / "collector-rng-grouped-v2"
    # The pinned whole-run auditor already authenticated every group/block. Do
    # not repeat that entire audit on every admission consumer. Decode the
    # exact final pair/storage/header independently and bind their full bytes
    # to its actual result. _context also checks exclusive inventory/bounds.
    context = grouped._context(root, registered.identity_sha256)
    _pin(
        root / "session.json",
        hashlib.sha256(canonical_json_bytes(context.header)).hexdigest(),
        pins,
    )
    _pin(
        root / grouped.STORAGE_FILENAME,
        hashlib.sha256(canonical_json_bytes(context.storage)).hexdigest(),
        pins,
    )
    verified = {
        **context.final,
        "generator_state": logical._decode_state(context.final["generator_state_b64"]),
        "final_sha256": hashlib.sha256(context.final_encoded).hexdigest(),
        "physical_final_sha256": hashlib.sha256(context.physical_final_encoded).hexdigest(),
        "storage_sha256": context.storage["record_sha256"],
        "final_path": str(root / logical.RESERVED_RNG_FINAL_FILENAME),
        "physical_final_path": str(root / grouped.PHYSICAL_FINAL_FILENAME),
    }
    proof = audit["evidence"]["collector_rng"]
    _same(
        _record_path(proof["final_path"]),
        root / logical.RESERVED_RNG_FINAL_FILENAME,
        "actual paired final belongs to predecessor collector",
    )
    _same(
        _record_path(proof["physical_final_path"]),
        root / grouped.PHYSICAL_FINAL_FILENAME,
        "actual physical final belongs to predecessor collector",
    )
    for name in (
        "final_sha256",
        "physical_final_sha256",
        "storage_sha256",
        "sample_counter",
        "transition_id",
        "transition_sha256",
        "sample_count",
        "sampled_unlinked_count",
        "reserved_through_index",
        "unused_reserved_count",
        "applied_actor",
    ):
        _same(verified[name], proof[name], "independent paired RNG " + name)
    _same(verified["transition_id"], source.environment_steps, "actual draw final transition")
    _same(verified["transition_sha256"], source.transition_sha256, "actual draw final chain")
    actual_state = verified["generator_state"]
    _same(
        base64.b64encode(actual_state).decode(),
        proof["generator_state_b64"],
        "actual last drawn bytes",
    )
    actor = ActorSnapshotMetadata.from_payload(verified["applied_actor"])
    if (
        actor.continuation_identity_sha256 != registered.identity_sha256
        or actor.actor_revision > source.actor_revision
        or actor.source_transition_id > source.environment_steps
        or actor.source_training_updates > source.training_updates
    ):
        raise SuccessorContinuationAdmissionError("last sampled actor exceeds FULL final")
    _same(
        context.header["provenance"]["legacy_bootstrap_only"],
        False,
        "honest nonlegacy source custody",
    )
    _same(
        context.header["provenance"]["source_proof_sha256"],
        audit["admission_sha256"],
        "paired predecessor belongs to audited source grant",
    )
    _same(context.header["provenance"]["target_run_id"], registered.run_id,
          "same logical source run")
    _same(
        _record_path(context.header["provenance"]["target_collector_root"]),
        paths.source_collector_root,
        "custody belongs to exact source collector",
    )
    for name in ("final_path", "physical_final_path"):
        _pin(_record_path(verified[name]), verified[name.replace("path", "sha256")], pins)
    _same(
        sorted(p.name for p in (paths.source_collector_root / "collector-rng").iterdir()),
        ["grouped-rng-v2-active.json"],
        "marker-only nonlegacy bootstrap",
    )
    marker = paths.source_collector_root / "collector-rng/grouped-rng-v2-active.json"
    _pin(marker, _hash(marker), pins)
    actor_sha = state_digest(learner["actor"])
    if audit["kind"] == AUDIT_KIND:
        _same(actor_sha, audit["final_actor_sha256"], "strict complete source actor")
    if audit["kind"] == RECOVERED_AUDIT_KIND:
        for actual, wanted in (
            (source.environment_steps, 1330477),
            (source.training_updates, 1330445),
            (source.prior_service_generation, 1),
            (source.actor_revision, 2501),
            (verified["sample_counter"], 80022),
            (source.core_state_sha256, FIRST_SOURCE_CORE_SHA),
            (actor_sha, FIRST_SOURCE_ACTOR_SHA),
            (hashlib.sha256(actual_state).hexdigest(), FIRST_SOURCE_RNG_SHA),
            (source.transition_sha256, FIRST_SOURCE_CHAIN_SHA),
        ):
            _same(actual, wanted, "exact independently audited g source")
    components = {
        name: state_digest(state[name])
        for name in (
            "learner",
            "replay",
            "protected_success_replay",
            "n_step_accumulator",
            "counters",
            "achievements",
            "lineage",
        )
    }
    components["learner_gpu_generator_state"] = state_digest(
        state["distributed_runtime"]["learner_gpu_generator_state"]
    )
    result = {
        "checkpoint_path": _locator(paths.source_checkpoint),
        "checkpoint_sha256": source.source_sha256,
        "core_sha256": source.core_state_sha256,
        "actor_sha256": actor_sha,
        "transition_id": source.environment_steps,
        "training_updates": source.training_updates,
        "transition_sha256": source.transition_sha256,
        "actor_revision": source.actor_revision,
        "service_generation": source.prior_service_generation,
        "actual_sample_counter": verified["sample_counter"],
        "generator_state_b64": base64.b64encode(actual_state).decode(),
        "generator_state_sha256": hashlib.sha256(actual_state).hexdigest(),
        "last_sampled_actor": actor.to_payload(),
        "last_sampled_actor_is_resume_actor": False,
        "custody_final_sha256": verified["final_sha256"],
        "custody_physical_final_sha256": verified["physical_final_sha256"],
        "custody_storage_sha256": verified["storage_sha256"],
        "sampled_unlinked_count": verified["sampled_unlinked_count"],
        "unused_reserved_count": verified["unused_reserved_count"],
        "unused_reservations_counted_as_actual_draws": False,
        "full_component_sha256": components,
        "replay_rows": state["replay"]["size"],
        "run_id": registered.run_id,
        "lineage_id": registered.lineage_id,
        "identity_sha256": registered.identity_sha256,
        "original_parent_checkpoint_sha256": registered.parent_sha256,
        "config_sha256": registered.config_sha256,
        "bundle_sha256": registered.bundle_sha256,
        "source_audit_sha256": hashlib.sha256(paths.source_audit.read_bytes()).hexdigest(),
        "source_audit_kind": audit["kind"],
        "source_stop_reason": source.clean_stop_reason,
        "source_original_supervisor_passed": registered.source_production_run_success,
        "immediate_predecessor_supervisor_passed": (
            False
            if audit["kind"] in {RECOVERED_AUDIT_KIND, SAFETY_STOP_PREFIX_AUDIT_KIND}
            else audit["predecessor_supervisor_passed"]
        ),
        "historical_failed_run_relabelled": False,
    }
    if partial:
        result.update(
            source_parent_checkpoint_sha256=audit["source_parent_checkpoint_sha256"],
            source_parent_actor_sha256=audit["source_parent_actor_sha256"],
            data_integrity_verified=True,
            historical_neutral_verified=False,
            historical_post_close_artifact_present=False,
            historical_failure_preserved=True,
            completed_window=False,
            automatic_resume_authorized=False,
        )
    else:
        result["source_audited_data_and_neutral_passed"] = True
    if profile is not None:
        result.update(actor_optimizer_sha256=state_digest(learner["actor_optimizer"]),
                      custody={"kind": "grouped_rng_v2_final_pair"}, _strict_resume_state=source)
    return result


def _independent_source_state(
    paths: SuccessorContinuationArtifacts, audit: dict[str, Any], pins: _Pins,
) -> dict[str, Any]:
    from tmrl_speedrun import qrsac_reference_penalty_migration as donor
    from tmrl_speedrun.distributed_migration import _torch_rng_bytes, state_digest

    profile = resolve_source_profile(INDEPENDENT_SOURCE_PROFILE)
    _pin(paths.source_checkpoint, INDEPENDENT_SOURCE_CHECKPOINT_SHA, pins)
    source = _strict_full_source(paths, audit, profile)
    donor._validate_source(source.payload)
    _same(source.core_state_sha256, audit["checkpoints"]["resume_core_state_sha256"],
          "original independent source core")
    _same(_record_path(audit["checkpoints"]["final_path"]), paths.source_checkpoint,
          "actual independent FULL path")
    _same(paths.source_checkpoint.parent, paths.source_learner_root / "checkpoints",
          "original learner namespace")
    for actual, wanted in ((source.environment_steps, 1280477), (source.training_updates, 1280445),
                           (source.actor_revision, 1501), (source.prior_service_generation, 1)):
        _same(actual, wanted, "original independent complete boundary")
    journal = _ROOT / donor.SOURCE_JOURNAL_RELATIVE
    collector_summary = audit["immutable_inputs"][
        "long_learning_validation_collector_summary"
    ]["path"]
    _same(_record_path(collector_summary).parent, paths.source_collector_root,
          "actual original collector namespace")
    _pin(journal, donor.SOURCE_JOURNAL_SHA256, pins)
    # Exactly one existing verifier invocation; it authenticates real legacy-v2
    # record/actor/counter/state. No grouped final or storage receipt is invented.
    rng = _torch_rng_bytes(donor.verify_source_collector_rng(project_root=_ROOT))
    _same(hashlib.sha256(rng).hexdigest(), donor.SOURCE_COLLECTOR_STATE_SHA256,
          "actual last independent draw state")
    state = source.payload
    learner = state["learner"]
    custody = {
        "kind": "legacy_collector_rng_v2_donor",
        "journal_path": _locator(journal), "journal_sha256": donor.SOURCE_JOURNAL_SHA256,
        "record_sha256": donor.SOURCE_RECORD_SHA256,
        "generator_state_sha256": donor.SOURCE_COLLECTOR_STATE_SHA256,
        "actual_sample_counter": donor.SOURCE_COLLECTOR_SAMPLES,
        "last_sampled_actor": donor.SOURCE_APPLIED_ACTOR,
    }
    components = {name: state_digest(state[name]) for name in (
        "learner", "replay", "protected_success_replay", "n_step_accumulator", "counters",
        "achievements", "lineage",
    )}
    components["learner_gpu_generator_state"] = state_digest(
        state["distributed_runtime"]["learner_gpu_generator_state"]
    )
    return {
        "checkpoint_path": _locator(paths.source_checkpoint),
        "checkpoint_sha256": source.source_sha256, "core_sha256": source.core_state_sha256,
        "actor_sha256": state_digest(learner["actor"]),
        "actor_optimizer_sha256": state_digest(learner["actor_optimizer"]),
        "transition_id": source.environment_steps, "training_updates": source.training_updates,
        "transition_sha256": source.transition_sha256, "actor_revision": source.actor_revision,
        "service_generation": source.prior_service_generation,
        "actual_sample_counter": donor.SOURCE_COLLECTOR_SAMPLES,
        "generator_state_b64": base64.b64encode(rng).decode(),
        "generator_state_sha256": hashlib.sha256(rng).hexdigest(),
        "last_sampled_actor": dict(donor.SOURCE_APPLIED_ACTOR),
        "last_sampled_actor_is_resume_actor": False,
        "custody_final_sha256": None, "custody_physical_final_sha256": None,
        "custody_storage_sha256": None, "custody": custody,
        "sampled_unlinked_count": 0, "unused_reserved_count": 0,
        "unused_reservations_counted_as_actual_draws": False,
        "full_component_sha256": components, "replay_rows": state["replay"]["size"],
        "run_id": profile.run_id, "lineage_id": profile.lineage_id,
        "identity_sha256": profile.identity_sha256,
        "original_parent_checkpoint_sha256": profile.parent_sha256,
        "config_sha256": profile.config_sha256, "bundle_sha256": profile.bundle_sha256,
        "source_audit_sha256": _hash(paths.source_audit), "source_audit_kind": audit["kind"],
        "source_stop_reason": source.clean_stop_reason, "source_original_supervisor_passed": True,
        "immediate_predecessor_supervisor_passed": True,
        "source_audited_data_and_neutral_passed": True,
        "historical_failed_run_relabelled": False, "_strict_resume_state": source,
    }


def _quality(
    paths: SuccessorContinuationArtifacts,
    expected: SuccessorContinuationExpectations,
    source: dict[str, Any],
    pins: _Pins,
) -> dict[str, Any]:
    if source["source_audit_kind"] == INDEPENDENT_SOURCE_AUDIT_KIND:
        return _independent_quality(paths, expected, source, pins)
    if source["source_audit_kind"] == SAFETY_STOP_PREFIX_AUDIT_KIND:
        return _safety_stop_prefix_quality(paths, expected, source, pins)
    if expected.source_profile == INDEPENDENT_SOURCE_PROFILE:
        return _audited_independent_successor_quality(paths, expected, source, pins)
    if paths.performance_gate is None or expected.performance_gate_sha256 is None:
        raise SuccessorContinuationAdmissionError(
            "target quality requires its actual production gate"
        )
    for path, digest in (
        (paths.stable_evaluation, expected.stable_evaluation_sha256),
        (paths.candidate_evaluation, expected.candidate_evaluation_sha256),
        (paths.performance_gate, expected.performance_gate_sha256),
    ):
        _pin(path, digest, pins)
    stable_raw = _json(paths.stable_evaluation, expected.stable_evaluation_sha256)
    candidate_raw = _json(paths.candidate_evaluation, expected.candidate_evaluation_sha256)
    gate = _json(paths.performance_gate, expected.performance_gate_sha256)
    stable = load_deterministic_performance(stable_raw, expected_checkpoint_sha256=PARENT_SHA)
    candidate = load_deterministic_performance(
        candidate_raw, expected_checkpoint_sha256=source["checkpoint_sha256"]
    )
    for record in (stable, candidate):
        if (
            record.evaluation_schema_version != 3
            or record.attempts != 5
            or record.finishes != 5
            or not record.control_health_verified
            or record.control_interruptions != 0
        ):
            raise SuccessorContinuationAdmissionError(
                "healthy exact matched5+5 comparison required"
            )
        _same(
            record.comparison_identity_sha256,
            expected.comparison_identity_sha256,
            "same current comparison identity",
        )
    for raw, actor_sha in ((stable_raw, STABLE_ACTOR_SHA), (candidate_raw, source["actor_sha256"])):
        _same(raw["map_identity"]["map_uid_fingerprint"], 8943129, "same actual map")
        for name in ("policy_source_before", "policy_source_after"):
            _same(raw[name]["parameter_digest"], actor_sha, "evaluated frozen actor")
    material = compare_performance(stable, candidate)
    capability = checkpoint_capability_reasons(stable, candidate)
    if material or capability:
        raise SuccessorContinuationAdmissionError("material/capability regression")
    promotion = promotion_ineligibility_reasons(stable, candidate)
    for key, wanted in {
        "schema_version": 2,
        "kind": "tmrl_qrsac_periodic_performance_gate",
        "candidate_promoted": False,
        "stable_pointer_mutated": False,
        "material_regression_reasons": [],
        "checkpoint_capability_reasons": [],
        "consecutive_material_regressions": 0,
        "resume_checkpoint_sha256": PARENT_SHA,
        "promotion_ineligibility_reasons": promotion,
    }.items():
        _same(gate.get(key), wanted, "distinct non-promotion performance gate " + key)
    for role, digest, checkpoint_sha in (
        ("stable", expected.stable_evaluation_sha256, PARENT_SHA),
        ("candidate", expected.candidate_evaluation_sha256, source["checkpoint_sha256"]),
    ):
        _same(gate[role]["evaluation_sha256"], digest, "gate matched evaluation pin")
        _same(gate[role]["checkpoint_sha256"], checkpoint_sha, "gate exact checkpoint")
        _same(
            gate[role]["comparison_identity_sha256"],
            expected.comparison_identity_sha256,
            "gate same comparison identity",
        )
    return {
        "comparison_identity_sha256": expected.comparison_identity_sha256,
        "material_regression_reasons": [],
        "checkpoint_capability_reasons": [],
        "eligible_for_bounded_diagnostic_continuation": True,
        "promotion_authorized": False,
        "strict_speed_promotion_eligible": not promotion,
        "promotion_ineligibility_reasons": promotion,
        "promotion_policy": promotion_policy_manifest(),
        "stable_evaluation_sha256": expected.stable_evaluation_sha256,
        "candidate_evaluation_sha256": expected.candidate_evaluation_sha256,
        "performance_gate_sha256": expected.performance_gate_sha256,
        "stable_best_ms": stable.best_finish_time_ms,
        "stable_median_ms": stable.median_finish_time_ms,
        "candidate_best_ms": candidate.best_finish_time_ms,
        "candidate_median_ms": candidate.median_finish_time_ms,
        "matched_attempts_per_checkpoint": 5,
        "stable_resume_role_remains": PARENT_SHA,
    }


def _performance_times(raw: dict[str, Any], attempts: int, label: str) -> list[int]:
    summary = raw.get("summary")
    if type(summary) is not dict:
        raise SuccessorContinuationAdmissionError(label + " summary must be an object")
    times = summary.get("finish_times_ms")
    if (
        type(times) is not list
        or len(times) != attempts
        or any(type(value) is not int or value <= 0 for value in times)
    ):
        raise SuccessorContinuationAdmissionError(label + " requires exact finite finish times")
    return list(times)


def _pooled_performance(times: list[int]) -> dict[str, int | float]:
    if not times:
        raise SuccessorContinuationAdmissionError("pooled performance cannot be empty")
    return {
        "attempts": len(times),
        "best_ms": min(times),
        "median_ms": float(statistics.median(times)),
        "mean_ms": round(statistics.fmean(times), 6),
    }


def _protected_evaluation_files(
    raw: dict[str, Any], *, checkpoint_sha256: str, label: str
) -> list[dict[str, Any]]:
    """Validate the evaluator's ordered immutable-file stamps exactly."""
    before = raw.get("protected_files_before")
    after = raw.get("protected_files_after")
    if type(before) is not list or not 1 <= len(before) <= 128:
        raise SuccessorContinuationAdmissionError(
            label + " protected files must be a bounded nonempty list"
        )
    _same(after, before, label + " protected files changed or reordered")
    validated: list[dict[str, Any]] = []
    normalized_paths: set[str] = set()
    for item in before:
        row = _keys(
            item,
            {"path", "sha256", "size_bytes", "mtime_ns"},
            label + " protected-file stamp",
        )
        path = _record_path(row["path"])
        normalized = str(path).replace("\\", "/").casefold()
        if normalized in normalized_paths:
            raise SuccessorContinuationAdmissionError(
                label + " protected files contain a duplicate physical path"
            )
        normalized_paths.add(normalized)
        _digest(row["sha256"])
        _int(row["size_bytes"])
        _int(row["mtime_ns"])
        validated.append(dict(row))
    source = raw.get("policy_source_before")
    if type(source) is not dict:
        raise SuccessorContinuationAdmissionError(label + " policy source must be an object")
    checkpoint = _keys(
        source["checkpoint"],
        {"path", "sha256", "size_bytes", "mtime_ns"},
        label + " evaluated checkpoint stamp",
    )
    _record_path(checkpoint["path"])
    _same(checkpoint["sha256"], checkpoint_sha256, label + " evaluated checkpoint SHA")
    _digest(checkpoint["sha256"])
    _int(checkpoint["mtime_ns"])
    _int(checkpoint["size_bytes"], minimum=1)
    if sum(canonical_json_bytes(row) == canonical_json_bytes(checkpoint) for row in validated) != 1:
        raise SuccessorContinuationAdmissionError(
            label + " protected files must contain the exact evaluated checkpoint once"
        )
    return validated


def _safety_stop_prefix_quality(
    paths: SuccessorContinuationArtifacts,
    expected: SuccessorContinuationExpectations,
    source: dict[str, Any],
    pins: _Pins,
) -> dict[str, Any]:
    """Recompute a four-block diagnostic decision; never mutate a policy role."""
    _same(expected.source_profile, INDEPENDENT_SOURCE_PROFILE,
          "safety-stop registered independent lineage")
    if paths.performance_gate is None or expected.performance_gate_sha256 is None:
        raise SuccessorContinuationAdmissionError(
            "safety-stop prefix requires its distinct counterbalanced decision"
        )
    _pin(paths.performance_gate, expected.performance_gate_sha256, pins)
    decision = _json(paths.performance_gate, expected.performance_gate_sha256)
    _keys(decision, {
        "schema_version", "kind", "diagnostic_only", "promotable",
        "promotion_authorized", "continuation_authorized", "automatic_resume_authorized",
        "stable_pointer_mutated", "champion_pointer_mutated",
        "eligible_for_new_bounded_diagnostic_continuation",
        "comparison_identity_sha256", "source_parent_checkpoint_sha256",
        "partial_candidate_checkpoint_sha256", "blocks", "policy", "result",
    }, "safety-stop counterbalanced decision")
    for key, wanted in {
        "schema_version": 1,
        "kind": SAFETY_STOP_PREFIX_QUALITY_KIND,
        "diagnostic_only": True,
        "promotable": False,
        "promotion_authorized": False,
        "continuation_authorized": False,
        "automatic_resume_authorized": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
        "eligible_for_new_bounded_diagnostic_continuation": True,
        "comparison_identity_sha256": expected.comparison_identity_sha256,
        "source_parent_checkpoint_sha256": source["source_parent_checkpoint_sha256"],
        "partial_candidate_checkpoint_sha256": source["checkpoint_sha256"],
    }.items():
        _same(decision.get(key), wanted, "safety-stop decision " + key)
    policy = _keys(decision["policy"], {
        "minimum_best_or_median_improvement_ms",
        "maximum_best_or_median_regression_ms",
        "both_paired_candidate_means_must_be_faster",
        "pooled_attempts_per_policy",
    }, "safety-stop quality policy")
    _same(policy, {
        "minimum_best_or_median_improvement_ms": 100,
        "maximum_best_or_median_regression_ms": 250,
        "both_paired_candidate_means_must_be_faster": True,
        "pooled_attempts_per_policy": 8,
    }, "fixed safety-stop quality policy")
    blocks = decision["blocks"]
    roles = (
        "partial_candidate_first",
        "source_parent_first",
        "source_parent_followup",
        "partial_candidate_followup",
    )
    attempts_by_block = (5, 5, 3, 3)
    if type(blocks) is not list or len(blocks) != 4:
        raise SuccessorContinuationAdmissionError("four ordered quality blocks are required")
    times_by_block: list[list[int]] = []
    seen_paths: set[Path] = set()
    seen_digests: set[str] = set()
    for index, (raw_block, role, attempts) in enumerate(
        zip(blocks, roles, attempts_by_block, strict=True)
    ):
        block = _keys(raw_block, {"role", "summary_path", "summary_sha256", "attempts"},
                      "safety-stop quality block")
        _same(block["role"], role, "quality block order")
        _same(block["attempts"], attempts, "quality block attempt count")
        path = _record_path(block["summary_path"])
        digest = _digest(block["summary_sha256"])
        if path in seen_paths or digest in seen_digests:
            raise SuccessorContinuationAdmissionError("quality blocks must be physically distinct")
        seen_paths.add(path)
        seen_digests.add(digest)
        if index == 0:
            _same(path, paths.candidate_evaluation, "partial candidate first block path")
            _same(digest, expected.candidate_evaluation_sha256,
                  "partial candidate first block hash")
        elif index == 1:
            _same(path, paths.stable_evaluation, "source-parent first block path")
            _same(digest, expected.stable_evaluation_sha256, "source-parent first block hash")
        _pin(path, digest, pins)
        raw = _json(path, digest)
        checkpoint_sha = (
            source["checkpoint_sha256"] if role.startswith("partial_candidate")
            else source["source_parent_checkpoint_sha256"]
        )
        actor_sha = (
            source["actor_sha256"] if role.startswith("partial_candidate")
            else source["source_parent_actor_sha256"]
        )
        record = load_deterministic_performance(raw, expected_checkpoint_sha256=checkpoint_sha)
        if (
            record.evaluation_schema_version != 3
            or record.attempts != attempts
            or record.finishes != attempts
            or not record.control_health_verified
            or record.control_interruptions != 0
            or record.comparison_identity_sha256 != expected.comparison_identity_sha256
        ):
            raise SuccessorContinuationAdmissionError(
                "healthy matched frozen safety-stop performance is required"
            )
        _same(raw.get("ok"), True, "quality block completed")
        _same(raw.get("error"), None, "quality block error")
        _same(raw["map_identity"]["map_uid_fingerprint"], 8943129, "same actual map")
        _same(raw["policy_source_before"], raw["policy_source_after"],
              "quality block actor unchanged")
        _same(raw["policy_source_before"]["parameter_digest"], actor_sha,
              "quality block exact actor")
        _protected_evaluation_files(
            raw, checkpoint_sha256=checkpoint_sha, label="quality block",
        )
        summary = raw["summary"]
        for key, wanted in {
            "attempts_requested": attempts,
            "attempts_completed": attempts,
            "finish_count": attempts,
            "control_interruptions": 0,
            "initial_fresh_restart_confirmed": True,
            "between_attempt_restarts_confirmed": attempts - 1,
        }.items():
            _same(summary.get(key), wanted, "healthy quality block " + key)
        _same(summary["control_health_samples"], summary["total_environment_steps"],
              "all quality controls timed")
        neutral = raw.get("immediate_neutral_proof")
        keep_awake = raw.get("keep_awake")
        if type(neutral) is not dict or type(keep_awake) is not dict:
            raise SuccessorContinuationAdmissionError(
                "quality block requires neutral and keep-awake evidence"
            )
        _same(neutral.get("ok"), True,
              "quality block neutral shutdown")
        _same(neutral.get("frames"), 8,
              "quality block neutral frames")
        for key in ("max_abs_steer", "max_gas", "max_brake"):
            _same(neutral.get(key), 0.0,
                  "quality block neutral " + key)
        for key in ("active_during_evaluation", "cleared_on_shutdown"):
            _same(keep_awake.get(key), True, "quality block keep-awake " + key)
        times_by_block.append(_performance_times(raw, attempts, role))
    candidate_times = times_by_block[0] + times_by_block[3]
    parent_times = times_by_block[1] + times_by_block[2]
    candidate_stats = _pooled_performance(candidate_times)
    parent_stats = _pooled_performance(parent_times)
    gains = {
        name: round(float(parent_stats[name]) - float(candidate_stats[name]), 6)
        for name in ("best_ms", "median_ms", "mean_ms")
    }
    paired_gains = [
        round(statistics.fmean(times_by_block[1]) - statistics.fmean(times_by_block[0]), 6),
        round(statistics.fmean(times_by_block[2]) - statistics.fmean(times_by_block[3]), 6),
    ]
    computed = {
        "source_parent": parent_stats,
        "partial_candidate": candidate_stats,
        "gains_ms": gains,
        "paired_mean_gains_ms": paired_gains,
        "both_paired_candidate_means_faster": all(value > 0.0 for value in paired_gains),
        "best_or_median_improvement_met": (
            gains["best_ms"] >= 100.0 or gains["median_ms"] >= 100.0
        ),
        "best_and_median_regression_within_limit": (
            gains["best_ms"] >= -250.0 and gains["median_ms"] >= -250.0
        ),
    }
    _same(decision["result"], computed, "recomputed counterbalanced quality result")
    if not (
        computed["both_paired_candidate_means_faster"]
        and computed["best_or_median_improvement_met"]
        and computed["best_and_median_regression_within_limit"]
    ):
        raise SuccessorContinuationAdmissionError(
            "partial FULL does not satisfy the preregistered diagnostic continuation screen"
        )
    return {
        "schema_version": 1,
        "kind": SAFETY_STOP_PREFIX_QUALITY_KIND,
        "comparison_identity_sha256": expected.comparison_identity_sha256,
        "source_parent_checkpoint_sha256": source["source_parent_checkpoint_sha256"],
        "partial_candidate_checkpoint_sha256": source["checkpoint_sha256"],
        "source_parent_evaluation_sha256": expected.stable_evaluation_sha256,
        "partial_candidate_evaluation_sha256": expected.candidate_evaluation_sha256,
        "counterbalanced_decision_sha256": expected.performance_gate_sha256,
        "blocks": [dict(block) for block in blocks],
        "policy": dict(policy),
        "result": computed,
        "eligible_for_bounded_diagnostic_continuation": True,
        "diagnostic_only": True,
        "promotable": False,
        "promotion_authorized": False,
        "continuation_authorized": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
    }


def _validate_safety_stop_prefix_quality_output(
    value: Any, source: dict[str, Any]
) -> None:
    quality = _keys(value, {
        "schema_version", "kind", "comparison_identity_sha256",
        "source_parent_checkpoint_sha256", "partial_candidate_checkpoint_sha256",
        "source_parent_evaluation_sha256", "partial_candidate_evaluation_sha256",
        "counterbalanced_decision_sha256", "blocks", "policy", "result",
        "eligible_for_bounded_diagnostic_continuation", "diagnostic_only", "promotable",
        "promotion_authorized", "continuation_authorized", "stable_pointer_mutated",
        "champion_pointer_mutated",
    }, "sealed safety-stop quality")
    for key, wanted in {
        "schema_version": 1,
        "kind": SAFETY_STOP_PREFIX_QUALITY_KIND,
        "source_parent_checkpoint_sha256": source["source_parent_checkpoint_sha256"],
        "partial_candidate_checkpoint_sha256": source["checkpoint_sha256"],
        "eligible_for_bounded_diagnostic_continuation": True,
        "diagnostic_only": True,
        "promotable": False,
        "promotion_authorized": False,
        "continuation_authorized": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
    }.items():
        _same(quality.get(key), wanted, "sealed safety-stop quality " + key)
    for key in (
        "comparison_identity_sha256", "source_parent_evaluation_sha256",
        "partial_candidate_evaluation_sha256", "counterbalanced_decision_sha256",
    ):
        _digest(quality[key])
    policy = _keys(quality["policy"], {
        "minimum_best_or_median_improvement_ms",
        "maximum_best_or_median_regression_ms",
        "both_paired_candidate_means_must_be_faster",
        "pooled_attempts_per_policy",
    }, "sealed safety-stop policy")
    _same(policy, {
        "minimum_best_or_median_improvement_ms": 100,
        "maximum_best_or_median_regression_ms": 250,
        "both_paired_candidate_means_must_be_faster": True,
        "pooled_attempts_per_policy": 8,
    }, "sealed safety-stop policy")
    blocks = quality["blocks"]
    roles = (
        "partial_candidate_first", "source_parent_first",
        "source_parent_followup", "partial_candidate_followup",
    )
    attempts = (5, 5, 3, 3)
    if type(blocks) is not list or len(blocks) != 4:
        raise SuccessorContinuationAdmissionError("four sealed quality blocks required")
    seen_paths: set[Path] = set()
    seen_hashes: set[str] = set()
    for block, role, count in zip(blocks, roles, attempts, strict=True):
        row = _keys(block, {"role", "summary_path", "summary_sha256", "attempts"},
                    "sealed quality block")
        _same(row["role"], role, "sealed quality block order")
        _same(row["attempts"], count, "sealed quality block attempts")
        path, digest = _record_path(row["summary_path"]), _digest(row["summary_sha256"])
        if path in seen_paths or digest in seen_hashes:
            raise SuccessorContinuationAdmissionError("sealed quality blocks must be distinct")
        seen_paths.add(path)
        seen_hashes.add(digest)
    result = _keys(quality["result"], {
        "source_parent", "partial_candidate", "gains_ms", "paired_mean_gains_ms",
        "both_paired_candidate_means_faster", "best_or_median_improvement_met",
        "best_and_median_regression_within_limit",
    }, "sealed quality result")
    for name in ("source_parent", "partial_candidate"):
        stats = _keys(result[name], {"attempts", "best_ms", "median_ms", "mean_ms"},
                      "sealed pooled performance")
        _same(stats["attempts"], 8, "sealed pooled attempts")
        for key in ("best_ms", "median_ms", "mean_ms"):
            if type(stats[key]) not in {int, float} or not math.isfinite(float(stats[key])):
                raise SuccessorContinuationAdmissionError("finite pooled performance required")
    gains = _keys(result["gains_ms"], {"best_ms", "median_ms", "mean_ms"},
                  "sealed quality gains")
    if type(result["paired_mean_gains_ms"]) is not list or len(
        result["paired_mean_gains_ms"]
    ) != 2:
        raise SuccessorContinuationAdmissionError("two paired quality directions required")
    for item in list(gains.values()) + list(result["paired_mean_gains_ms"]):
        if type(item) not in {int, float} or not math.isfinite(float(item)):
            raise SuccessorContinuationAdmissionError("finite quality gain required")
    for key in (
        "both_paired_candidate_means_faster", "best_or_median_improvement_met",
        "best_and_median_regression_within_limit",
    ):
        _same(result[key], True, "sealed eligible quality " + key)


def _audited_independent_successor_quality(
    paths: SuccessorContinuationArtifacts,
    expected: SuccessorContinuationExpectations,
    source: dict[str, Any],
    pins: _Pins,
) -> dict[str, Any]:
    """Admit a later same-lineage FULL without promoting it or inventing a new profile."""
    _same(expected.source_profile, INDEPENDENT_SOURCE_PROFILE, "registered independent lineage")
    _same(source["source_audit_kind"], AUDIT_KIND, "completed grouped successor whole-audit")
    if paths.performance_gate is None or expected.performance_gate_sha256 is None:
        raise SuccessorContinuationAdmissionError(
            "later grouped FULL requires its matched standard performance gate"
        )
    if (
        paths.stable_evaluation == paths.candidate_evaluation
        or expected.stable_evaluation_sha256 == expected.candidate_evaluation_sha256
        or source["checkpoint_sha256"] == PARENT_SHA
    ):
        raise SuccessorContinuationAdmissionError(
            "distinct stable397b and later FULL quality evidence required"
        )
    for path, digest in (
        (paths.stable_evaluation, expected.stable_evaluation_sha256),
        (paths.candidate_evaluation, expected.candidate_evaluation_sha256),
        (paths.performance_gate, expected.performance_gate_sha256),
    ):
        _pin(path, digest, pins)
    stable_raw = _json(paths.stable_evaluation, expected.stable_evaluation_sha256)
    candidate_raw = _json(paths.candidate_evaluation, expected.candidate_evaluation_sha256)
    gate = _json(paths.performance_gate, expected.performance_gate_sha256)
    stable = load_deterministic_performance(
        stable_raw, expected_checkpoint_sha256=PARENT_SHA
    )
    candidate = load_deterministic_performance(
        candidate_raw, expected_checkpoint_sha256=source["checkpoint_sha256"]
    )
    for record in (stable, candidate):
        if (
            record.evaluation_schema_version != 3
            or record.attempts != 5
            or record.finishes != 5
            or not record.control_health_verified
            or record.control_interruptions != 0
        ):
            raise SuccessorContinuationAdmissionError(
                "healthy exact matched5+5 comparison required for later grouped FULL"
            )
        _same(
            record.comparison_identity_sha256,
            expected.comparison_identity_sha256,
            "same current comparison identity",
        )
    for raw, actor_sha in (
        (stable_raw, STABLE_ACTOR_SHA),
        (candidate_raw, source["actor_sha256"]),
    ):
        _same(raw["map_identity"]["map_uid_fingerprint"], 8943129, "same actual map")
        for name in ("policy_source_before", "policy_source_after"):
            _same(raw[name]["parameter_digest"], actor_sha, "evaluated frozen actor")
    material = compare_performance(stable, candidate)
    capability = checkpoint_capability_reasons(stable, candidate)
    promotion = promotion_ineligibility_reasons(stable, candidate)
    if material or capability or promotion:
        raise SuccessorContinuationAdmissionError(
            "later grouped FULL is not performance-eligible against stable397b"
        )
    for key, wanted in {
        "schema_version": 2,
        "kind": "tmrl_qrsac_periodic_performance_gate",
        "status": "candidate_eligible_for_explicit_promotion",
        "candidate_promoted": False,
        "stable_pointer_mutated": False,
        "actor_promotion_paused": False,
        "material_regression_reasons": [],
        "checkpoint_capability_reasons": [],
        "promotion_ineligibility_reasons": [],
        "performance_eligible": True,
        "consecutive_material_regressions": 0,
        "resume_checkpoint_sha256": source["checkpoint_sha256"],
        "promotion_policy": promotion_policy_manifest(),
    }.items():
        _same(gate.get(key), wanted, "non-mutating eligible performance gate " + key)
    for role, digest, checkpoint_sha, record, path in (
        ("stable", expected.stable_evaluation_sha256, PARENT_SHA, stable, paths.stable_evaluation),
        (
            "candidate",
            expected.candidate_evaluation_sha256,
            source["checkpoint_sha256"],
            candidate,
            paths.candidate_evaluation,
        ),
    ):
        gate_record = gate[role]
        for key, wanted in asdict(record).items():
            _same(gate_record.get(key), wanted, "gate matched performance " + role + " " + key)
        _same(gate_record.get("evaluation_sha256"), digest, "gate matched evaluation pin")
        _same(
            _record_path(gate_record.get("evaluation_path")),
            path,
            "gate matched evaluation path",
        )
        _same(gate_record.get("checkpoint_sha256"), checkpoint_sha, "gate exact checkpoint")
        _same(
            gate_record.get("comparison_identity_sha256"),
            expected.comparison_identity_sha256,
            "gate same comparison identity",
        )
    return {
        "comparison_identity_sha256": expected.comparison_identity_sha256,
        "material_regression_reasons": [],
        "checkpoint_capability_reasons": [],
        "eligible_for_bounded_diagnostic_continuation": True,
        "promotion_authorized": False,
        "strict_speed_promotion_eligible": True,
        "promotion_ineligibility_reasons": [],
        "promotion_policy": promotion_policy_manifest(),
        "stable_evaluation_sha256": expected.stable_evaluation_sha256,
        "candidate_evaluation_sha256": expected.candidate_evaluation_sha256,
        "performance_gate_sha256": expected.performance_gate_sha256,
        "stable_best_ms": stable.best_finish_time_ms,
        "stable_median_ms": stable.median_finish_time_ms,
        "candidate_best_ms": candidate.best_finish_time_ms,
        "candidate_median_ms": candidate.median_finish_time_ms,
        "matched_attempts_per_checkpoint": 5,
        "stable_resume_role_remains": PARENT_SHA,
    }


def _reference_preparation_metadata(
    paths: SuccessorContinuationArtifacts, expected: SuccessorContinuationExpectations,
    source: dict[str, Any], strict_source: Any, pins: _Pins,
) -> dict[str, Any] | None:
    if expected.reference_control_preparation_sha256 is None:
        if (paths.reference_control_preparation is not None
                or paths.diagnostic_comparison is not None):
            raise SuccessorContinuationAdmissionError("unpaired preparation inputs are forbidden")
        return None
    if paths.reference_control_preparation is None or paths.diagnostic_comparison is None:
        raise SuccessorContinuationAdmissionError(
            "explicit preparation and comparison paths required"
        )
    from tmrl_speedrun.qrsac_actor_control_migration import compose_reference_control_full_start

    _pin(paths.reference_control_preparation, REFERENCE_PREPARATION_SHA, pins)
    prepared = compose_reference_control_full_start(
        strict_source, preparation_path=paths.reference_control_preparation,
        expected_preparation_sha256=REFERENCE_PREPARATION_SHA,
    )
    metadata = {
        "preparation_path": _locator(paths.reference_control_preparation),
        "preparation_sha256": REFERENCE_PREPARATION_SHA,
        "source_checkpoint_sha256": prepared.source_checkpoint_sha256,
        "source_core_state_sha256": prepared.source_core_state_sha256,
        "initial_core_state_sha256": prepared.initial_core_state_sha256,
        "initial_actor_sha256": prepared.initial_actor_sha256,
        "initial_actor_optimizer_sha256": prepared.initial_actor_optimizer_sha256,
        "lineage_provenance": prepared.lineage_provenance(),
    }
    _validate_initial_preparation(metadata, source, resolve_source_profile(expected.source_profile))
    return metadata


def _validate_initial_preparation(
    value: Any, source: dict[str, Any], profile: SourceProfile,
) -> dict[str, Any] | None:
    if value is None:
        return None
    _same(profile.case_id, INDEPENDENT_SOURCE_PROFILE, "prepared independent profile")
    record = _keys(value, {
        "preparation_path", "preparation_sha256", "source_checkpoint_sha256",
        "source_core_state_sha256", "initial_core_state_sha256", "initial_actor_sha256",
        "initial_actor_optimizer_sha256", "lineage_provenance",
    }, "separate prepared initial state")
    _record_path(record["preparation_path"])
    _same(record["preparation_sha256"], REFERENCE_PREPARATION_SHA, "real preparation artifact")
    _same(record["source_checkpoint_sha256"], source["checkpoint_sha256"],
          "unchanged original FULL")
    _same(record["source_checkpoint_sha256"], INDEPENDENT_SOURCE_CHECKPOINT_SHA, "original397b")
    _same(record["source_core_state_sha256"], source["core_sha256"], "unchanged original core")
    from tmrl_speedrun.qrsac_actor_control_migration import validate_reference_control_lineage

    lineage = validate_reference_control_lineage(
        record["lineage_provenance"], identity_sha256=profile.identity_sha256,
        bundle_sha256=profile.bundle_sha256, parent_checkpoint_sha256=profile.parent_sha256,
        run_id=profile.run_id, lineage_id=profile.lineage_id,
    )
    for key in ("initial_actor_sha256", "initial_actor_optimizer_sha256"):
        _same(record[key], lineage[key], "verified prepared " + key)
    _same(record["initial_core_state_sha256"], REFERENCE_INITIAL_CORE_SHA,
          "actual cold-verified prepared complete core")
    if record["initial_core_state_sha256"] == source["core_sha256"]:
        raise SuccessorContinuationAdmissionError(
            "two changed sections cannot retain the source core"
        )
    return _decode(canonical_json_bytes(record))


def initial_preparation_for_content(content: dict[str, Any]) -> dict[str, Any] | None:
    """Pure metadata resolver; cold admission re-composes the actual two-state transform."""
    profile = profile_for_content(content)
    return _validate_initial_preparation(
        content.get("initial_preparation"), content["source"], profile,
    )


def _independent_quality(
    paths: SuccessorContinuationArtifacts, expected: SuccessorContinuationExpectations,
    source: dict[str, Any], pins: _Pins,
) -> dict[str, Any]:
    if paths.performance_gate is not None or expected.performance_gate_sha256 is not None:
        raise SuccessorContinuationAdmissionError(
            "independent health cannot impersonate a speed gate"
        )
    identities = []
    for path, digest in ((paths.stable_evaluation, expected.stable_evaluation_sha256),
                         (paths.candidate_evaluation, expected.candidate_evaluation_sha256)):
        _pin(path, digest, pins)
        raw = _json(path, digest)
        record = load_deterministic_performance(
            raw, expected_checkpoint_sha256=source["checkpoint_sha256"],
        )
        if (record.evaluation_schema_version != 3 or record.attempts != 5 or record.finishes != 5
                or not record.control_health_verified or record.control_interruptions != 0):
            raise SuccessorContinuationAdmissionError(
                "actual healthy FULL five-lap source required"
            )
        _same(raw["map_identity"]["map_uid_fingerprint"], 8943129, "same source race map")
        for label in ("policy_source_before", "policy_source_after"):
            _same(raw[label]["parameter_digest"], source["actor_sha256"], "original FULL actor")
        identities.append(record.comparison_identity_sha256)
    _same(identities[0], expected.comparison_identity_sha256, "primary FULL health scope")
    comparison_sha: str | None = None
    if expected.reference_control_preparation_sha256 is not None:
        if paths.diagnostic_comparison is None:
            raise SuccessorContinuationAdmissionError("separate diagnostic comparison is required")
        comparison_sha = REFERENCE_COMPARISON_SHA
        _pin(paths.diagnostic_comparison, comparison_sha, pins)
        diagnostic = _json(paths.diagnostic_comparison, comparison_sha)
        for key, wanted in {
            "schema_version": 1,
            "kind": "tmrl_frozen_reference_control_counterbalanced_diagnostic_v1",
            "diagnostic_only": True, "resume_eligible": False, "promotable": False,
            "promotion_authorized": False, "continuation_authorized": False,
            "launch_authorized": False, "automatic_training_authorized": False,
        }.items():
            _same(diagnostic.get(key), wanted, "separate diagnostic capability " + key)
        _same(diagnostic["source"]["checkpoint_sha256"], INDEPENDENT_SOURCE_CHECKPOINT_SHA,
              "diagnostic original FULL")
        _same(diagnostic["control"]["actor_sha256"],
              "29b3035543c57ad18bc605a95d334f7ceae03da3e60159f85e8aa1e219e7a5d5",
              "evaluated prepared actor")
        comparison = diagnostic["comparison"]
        _same(comparison["block_order"], ["C1", "A1", "A2", "C2"], "counterbalanced order")
        _same(comparison["attempts_per_block"], [5, 5, 3, 3], "honest bounded attempt counts")
        _same(comparison["comparison_identity_sha256"], identities[1], "secondary comparison scope")
        blocks = comparison["blocks"]
        if type(blocks) is not list or len(blocks) != 4:
            raise SuccessorContinuationAdmissionError("all four actual summary pins are required")
        for block, role, attempts in zip(blocks, ("C", "A", "A", "C"), (5, 5, 3, 3), strict=True):
            path = _record_path(block["summary_path"])
            digest = _digest(block["summary_sha256"])
            _pin(path, digest, pins)
            raw = _json(path, digest)
            _same(raw.get("ok"), True, "actual completed diagnostic block")
            _same(raw.get("error"), None, "actual diagnostic block error")
            _same(raw["comparison_identity"]["sha256"], identities[1], "same diagnostic scope")
            _same(raw["policy_source_before"], raw["policy_source_after"], "unchanged frozen actor")
            _same(raw["protected_files_before"], raw["protected_files_after"],
                  "unchanged source files")
            actor = source["actor_sha256"] if role == "A" else diagnostic["control"]["actor_sha256"]
            _same(raw["policy_source_before"]["parameter_digest"], actor, "actual block actor")
            summary = raw["summary"]
            for key, value in {"attempts_requested": attempts, "attempts_completed": attempts,
                               "finish_count": attempts, "control_interruptions": 0,
                               "initial_fresh_restart_confirmed": True,
                               "between_attempt_restarts_confirmed": attempts - 1}.items():
                _same(summary.get(key), value, "healthy actual diagnostic " + key)
            _same(summary["finish_times_ms"], block["finish_times_ms"], "actual distinct lap times")
            _same(summary["control_health_samples"], summary["total_environment_steps"],
                  "all controls timed")
            _same(raw["immediate_neutral_proof"]["ok"], True, "actual neutral shutdown")
            _same(raw["immediate_neutral_proof"]["frames"], 8, "all first eight samples")
            for key in ("max_abs_steer", "max_gas", "max_brake"):
                _same(raw["immediate_neutral_proof"][key], 0.0, "neutral evidence")
            for key in ("active_during_evaluation", "cleared_on_shutdown"):
                _same(raw["keep_awake"][key], True, "actual keep-awake " + key)
        _same(blocks[1]["summary_sha256"], expected.candidate_evaluation_sha256,
              "secondary health is the actual FULL A1, not the capsule")
    return {
        "schema_version": 1, "kind": "independent_full_health_and_separate_preparation_comparison",
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "source_actor_sha256": source["actor_sha256"],
        "stable_evaluation_sha256": expected.stable_evaluation_sha256,
        "candidate_evaluation_sha256": expected.candidate_evaluation_sha256,
        "comparison_identity_sha256": identities[0],
        "secondary_comparison_identity_sha256": identities[1],
        "full_health_attempts_per_record": 5, "full_health_finishes_per_record": 5,
        "control_interruptions": 0, "performance_gate_sha256": None,
        "diagnostic_comparison_sha256": comparison_sha,
        "eligible_for_bounded_diagnostic_continuation": True,
        "promotion_authorized": False, "strict_production_speed_gate_claimed": False,
        "different_health_scopes_silently_pooled": False,
        "stable_resume_role_remains": source["checkpoint_sha256"],
    }


def _validate_independent_quality(value: Any, source: dict[str, Any]) -> None:
    record = _keys(value, {
        "schema_version", "kind", "source_checkpoint_sha256", "source_actor_sha256",
        "stable_evaluation_sha256", "candidate_evaluation_sha256", "comparison_identity_sha256",
        "secondary_comparison_identity_sha256", "full_health_attempts_per_record",
        "full_health_finishes_per_record", "control_interruptions", "performance_gate_sha256",
        "diagnostic_comparison_sha256", "eligible_for_bounded_diagnostic_continuation",
        "promotion_authorized", "strict_production_speed_gate_claimed",
        "different_health_scopes_silently_pooled", "stable_resume_role_remains",
    }, "independent health and distinct diagnostic comparison")
    for key, wanted in {
        "schema_version": 1, "kind": "independent_full_health_and_separate_preparation_comparison",
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "source_actor_sha256": source["actor_sha256"], "full_health_attempts_per_record": 5,
        "full_health_finishes_per_record": 5, "control_interruptions": 0,
        "performance_gate_sha256": None, "eligible_for_bounded_diagnostic_continuation": True,
        "promotion_authorized": False, "strict_production_speed_gate_claimed": False,
        "different_health_scopes_silently_pooled": False,
        "stable_resume_role_remains": source["checkpoint_sha256"],
    }.items():
        _same(record[key], wanted, "honest independent quality " + key)
    for key in ("stable_evaluation_sha256", "candidate_evaluation_sha256",
                "comparison_identity_sha256", "secondary_comparison_identity_sha256"):
        _digest(record[key])
    if record["diagnostic_comparison_sha256"] is not None:
        _same(record["diagnostic_comparison_sha256"], REFERENCE_COMPARISON_SHA,
              "separate compiled diagnostic")


def validate_legacy_source_custody(
    value: Any, source: dict[str, Any], profile: SourceProfile,
) -> None:
    _same(profile.case_id, INDEPENDENT_SOURCE_PROFILE, "legacy donor registered profile")
    record = _keys(value, {
        "kind", "journal_path", "journal_sha256", "record_sha256", "generator_state_sha256",
        "actual_sample_counter", "last_sampled_actor",
    }, "actual legacy-v2 donor custody")
    for key, wanted in {
        "kind": "legacy_collector_rng_v2_donor",
        "journal_sha256": "05410a4b4ee76590129e61e0da0d45dd1bb9dab0ada3a60675d743209a79a35c",
        "record_sha256": "50767bc651e12be9641cf3b3dd419028543aabd0842878c2bdc60a74c027a818",
        "generator_state_sha256": source["generator_state_sha256"],
        "actual_sample_counter": 30022, "last_sampled_actor": source["last_sampled_actor"],
    }.items():
        _same(record[key], wanted, "real donor field " + key)
    _record_path(record["journal_path"])
    for key, wanted in {
        "checkpoint_sha256": INDEPENDENT_SOURCE_CHECKPOINT_SHA,
        "actor_sha256": STABLE_ACTOR_SHA,
        "transition_id": 1280477, "training_updates": 1280445,
        "actor_revision": 1501, "service_generation": 1, "actual_sample_counter": 30022,
        "transition_sha256": "6fb75a52e3c31b950398a266be18ac069962290a2a701c13f06c9cbf3eb02ce4",
        "generator_state_sha256": INDEPENDENT_GENERATOR_SHA,
    }.items():
        _same(source[key], wanted, "exact original donor " + key)


def _fresh_roots(expected: SuccessorContinuationExpectations) -> None:
    for path in (expected.target_collector_root, expected.target_learner_root):
        if path.exists() or path.is_symlink():
            raise SuccessorContinuationAdmissionError(
                "successor physical generation already exists"
            )


def _prepare(
    paths: SuccessorContinuationArtifacts,
    expected: SuccessorContinuationExpectations,
    *,
    check_fresh_roots: bool,
) -> PreparedSuccessorContinuation:
    if (
        type(paths) is not SuccessorContinuationArtifacts
        or type(expected) is not SuccessorContinuationExpectations
    ):
        raise SuccessorContinuationAdmissionError(
            "exact typed source and target contracts required"
        )
    paths.__post_init__()
    expected.__post_init__()
    profile = resolve_source_profile(expected.source_profile)
    if check_fresh_roots:
        _fresh_roots(expected)
    pins = _Pins()
    _pin(paths.source_audit, expected.source_audit_sha256, pins)
    _pin(_ROOT / profile.config_relative, profile.config_sha256, pins)
    _pin(_ROOT / profile.bundle_relative, profile.bundle_sha256, pins)
    audit = _json(paths.source_audit, expected.source_audit_sha256)
    _audit_shape(audit, expected)
    partial_source = audit["kind"] == SAFETY_STOP_PREFIX_AUDIT_KIND
    if audit["kind"] != INDEPENDENT_SOURCE_AUDIT_KIND and (
        paths.reference_control_preparation is not None
        or paths.diagnostic_comparison is not None
        or expected.reference_control_preparation_sha256 is not None
        or expected.diagnostic_comparison_sha256 is not None
    ):
        raise SuccessorContinuationAdmissionError(
            "a later grouped FULL must preserve its complete state without a new preparation"
        )
    historical_code = _source_pins(paths, audit, expected, pins)
    source = _source_state(
        paths, audit, pins, profile if expected.source_profile is not None else None,
    )
    strict_source = source.pop("_strict_resume_state", None)
    if expected.source_profile is not None:
        source["historical_code_evidence"] = historical_code
    quality = _quality(paths, expected, source, pins)
    preparation = _reference_preparation_metadata(paths, expected, source, strict_source, pins)
    for path, digest in pins.items():
        _same(_stamp(_regular(path)), pins.stamps[path], "original verified source identity")
        _same(_hash(path), digest, "immutable source through complete validation")
        _same(_stamp(_regular(path)), pins.stamps[path], "original identity after final hash")
    if check_fresh_roots:
        _fresh_roots(expected)
    tag, collector, learner = (
        expected.target_session_tag,
        expected.target_collector_root,
        expected.target_learner_root,
    )
    source_version = 3 if partial_source else (1 if expected.source_profile is None else 2)
    long_dose = expected.new_transitions == LONG_NEW_TRANSITIONS
    gates = LONG_EVALUATION_GATES if long_dose else EVALUATION_GATES
    content: dict[str, Any] = {
        "schema_version": 4 if long_dose else source_version,
        "kind": KIND,
        "diagnostic_learning_only": True,
        "promotion_authorized": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
        "historical_failed_run_relabelled": False,
        "runtime_integrated": False,
        "source": source,
        "quality": quality,
        "target": {
            "session_tag": tag,
            "collector_root": _locator(collector),
            "collector_rng_root": _locator(collector / "collector-rng"),
            "grouped_custody_root": _locator(collector / "collector-rng-grouped-v2"),
            "spool_root": _locator(collector / "spool"),
            "learner_root": _locator(learner),
            "journal_root": _locator(learner / "journal"),
            "run_id": profile.run_id,
            "lineage_id": profile.lineage_id,
            "service_generation": source["service_generation"] + 1,
            "first_actor_revision": source["actor_revision"] + 1,
            "next_transition_id": source["transition_id"] + 1,
            "ending_transition_id": source["transition_id"] + expected.new_transitions,
            "ending_training_updates": source["training_updates"] + expected.new_transitions,
            "new_transitions": expected.new_transitions,
            "evaluation_gate_relative_steps": list(gates),
            "actor_freeze_restart": False,
            "unbounded": False,
        },
        "inputs": {
            item.name: (_locator(getattr(paths, item.name))
                        if getattr(paths, item.name) is not None else None)
            for item in fields(paths)
            if expected.source_profile is not None or item.name not in {
                "reference_control_preparation", "diagnostic_comparison",
            }
        },
        "source_artifact_sha256": {
            _locator(path): digest
            for path, digest in pins.items()
            if not path.is_relative_to(_ROOT / "src") and not path.is_relative_to(_ROOT / "tools")
        },
        "runtime_source_sha256": dict(expected.current_runtime_source_sha256),
    }
    if long_dose:
        content.update(
            source_evidence_schema_version=source_version,
            long_dose=_long_dose_payload(),
        )
    if expected.source_profile is not None:
        content.update(source_profile=profile.case_id, initial_preparation=preparation)
    encoded = canonical_json_bytes(content)
    stamps = tuple(pins.stamps.items())
    now = time.monotonic_ns()
    return PreparedSuccessorContinuation(encoded, stamps, now, _mac(encoded, stamps, now))


def prepare_successor_continuation(
    paths: SuccessorContinuationArtifacts, expected: SuccessorContinuationExpectations
) -> PreparedSuccessorContinuation:
    """Recheck full source, paired actual draws and quality; not a launch authority."""
    return _prepare(paths, expected, check_fresh_roots=True)


def _mac(encoded: bytes, stamps: tuple[tuple[Path, tuple[int, ...]], ...], now: int) -> bytes:
    records = [(str(path), stamp) for path, stamp in stamps]
    return hmac.digest(_PROCESS_KEY, encoded + canonical_json_bytes([records, now]), "sha256")


def _validated_content(encoded: bytes, *, admitted: bool) -> dict[str, Any]:
    if type(encoded) is not bytes or not 0 < len(encoded) <= _MAX_JSON:
        raise SuccessorContinuationAdmissionError("bounded immutable successor content required")
    content = _decode(encoded)
    historical_pin = _HISTORICAL_ADMISSION_SCOPE.get()
    if historical_pin is None:
        runtime_names = set(required_runtime_paths())
    else:
        _same(hashlib.sha256(encoded).hexdigest(), historical_pin,
              "exact read-only historical admission scope")
        runtime_names = set(_historical_runtime_closure(content.get("runtime_source_sha256")))
    runtime_closure = _keys(content.get("runtime_source_sha256"), runtime_names,
                            "complete current runtime closure" if historical_pin is None
                            else "authenticated historical runtime closure")
    for digest in runtime_closure.values():
        _digest(digest)
    profile = profile_for_content(content)
    version = content["schema_version"]
    source_version = source_evidence_schema_version(content)
    budget = transition_budget_for_content(content)
    gates = evaluation_gates_for_content(content)
    names = {
        "schema_version",
        "kind",
        "diagnostic_learning_only",
        "promotion_authorized",
        "stable_pointer_mutated",
        "champion_pointer_mutated",
        "historical_failed_run_relabelled",
        "runtime_integrated",
        "source",
        "quality",
        "target",
        "inputs",
        "source_artifact_sha256",
        "runtime_source_sha256",
    }
    if admitted:
        names |= {"bounded_continuation_authorized", "external_fresh_identity_gate"}
    if source_version in {2, 3}:
        names |= {"source_profile", "initial_preparation"}
    if version == 4:
        names |= {"source_evidence_schema_version", "long_dose"}
    _keys(content, names, "successor admission")
    _same(canonical_json_bytes(content), encoded, "canonical successor content")
    for key, wanted in {
        "schema_version": version,
        "kind": KIND,
        "diagnostic_learning_only": True,
        "promotion_authorized": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
        "historical_failed_run_relabelled": False,
        "runtime_integrated": False,
    }.items():
        _same(content.get(key), wanted, "successor authority " + key)
    source, target = content["source"], content["target"]
    source_names = {
            "checkpoint_path",
            "checkpoint_sha256",
            "core_sha256",
            "actor_sha256",
            "transition_id",
            "training_updates",
            "transition_sha256",
            "actor_revision",
            "service_generation",
            "actual_sample_counter",
            "generator_state_b64",
            "generator_state_sha256",
            "last_sampled_actor",
            "last_sampled_actor_is_resume_actor",
            "custody_final_sha256",
            "custody_physical_final_sha256",
            "custody_storage_sha256",
            "sampled_unlinked_count",
            "unused_reserved_count",
            "unused_reservations_counted_as_actual_draws",
            "full_component_sha256",
            "replay_rows",
            "run_id",
            "lineage_id",
            "identity_sha256",
            "original_parent_checkpoint_sha256",
            "config_sha256",
            "bundle_sha256",
            "source_audit_sha256",
            "source_audit_kind",
            "source_stop_reason",
            "source_original_supervisor_passed",
            "immediate_predecessor_supervisor_passed",
            "historical_failed_run_relabelled",
        }
    if source_version == 1:
        source_names.add("source_audited_data_and_neutral_passed")
    elif source_version == 2:
        source_names |= {
            "actor_optimizer_sha256", "custody", "historical_code_evidence",
            "source_audited_data_and_neutral_passed",
        }
    elif source_version == 3:
        source_names |= {
            "actor_optimizer_sha256", "custody", "historical_code_evidence",
            "source_parent_checkpoint_sha256", "source_parent_actor_sha256",
            "data_integrity_verified", "historical_neutral_verified",
            "historical_post_close_artifact_present", "historical_failure_preserved",
            "completed_window", "automatic_resume_authorized",
        }
    else:
        raise SuccessorContinuationAdmissionError("unsupported successor admission schema")
    _keys(source, source_names, "complete source")
    _keys(
        target,
        {
            "session_tag",
            "collector_root",
            "collector_rng_root",
            "grouped_custody_root",
            "spool_root",
            "learner_root",
            "journal_root",
            "run_id",
            "lineage_id",
            "service_generation",
            "first_actor_revision",
            "next_transition_id",
            "ending_transition_id",
            "ending_training_updates",
            "new_transitions",
            "evaluation_gate_relative_steps",
            "actor_freeze_restart",
            "unbounded",
        },
        "bounded target",
    )
    _keys(
        content["inputs"],
        {item.name for item in fields(SuccessorContinuationArtifacts)
         if source_version in {2, 3} or item.name not in {
             "reference_control_preparation", "diagnostic_comparison",
         }},
        "source locations",
    )
    independent_origin = source["source_audit_kind"] == INDEPENDENT_SOURCE_AUDIT_KIND
    partial_origin = source["source_audit_kind"] == SAFETY_STOP_PREFIX_AUDIT_KIND
    if version == 4:
        _same(source_version, 3 if partial_origin else 2, "long-dose source evidence basis")
    if independent_origin:
        _validate_independent_quality(content["quality"], source)
    elif partial_origin:
        _validate_safety_stop_prefix_quality_output(content["quality"], source)
    else:
        _keys(
            content["quality"],
        {
            "comparison_identity_sha256",
            "material_regression_reasons",
            "checkpoint_capability_reasons",
            "eligible_for_bounded_diagnostic_continuation",
            "promotion_authorized",
            "strict_speed_promotion_eligible",
            "promotion_ineligibility_reasons",
            "promotion_policy",
            "stable_evaluation_sha256",
            "candidate_evaluation_sha256",
            "performance_gate_sha256",
            "stable_best_ms",
            "stable_median_ms",
            "candidate_best_ms",
            "candidate_median_ms",
            "matched_attempts_per_checkpoint",
            "stable_resume_role_remains",
        },
            "matched quality",
        )
    common_lineage = {
        "config_sha256": profile.config_sha256,
        "bundle_sha256": profile.bundle_sha256,
        "identity_sha256": profile.identity_sha256,
        "original_parent_checkpoint_sha256": profile.parent_sha256,
        "run_id": profile.run_id,
        "lineage_id": profile.lineage_id,
        "unused_reservations_counted_as_actual_draws": False,
        "historical_failed_run_relabelled": False,
        "source_original_supervisor_passed": profile.source_production_run_success,
        "last_sampled_actor_is_resume_actor": False,
    }
    if partial_origin:
        common_lineage.update(
            data_integrity_verified=True,
            historical_neutral_verified=False,
            historical_post_close_artifact_present=False,
            historical_failure_preserved=True,
            completed_window=False,
            automatic_resume_authorized=False,
            immediate_predecessor_supervisor_passed=False,
        )
        reason = source.get("source_stop_reason")
        if type(reason) is not str or not reason or reason in {
            "max_environment_steps", "evaluation_gate_snapshot",
        }:
            raise SuccessorContinuationAdmissionError(
                "truthful non-completed safety-stop reason required"
            )
    else:
        common_lineage.update(
            source_audited_data_and_neutral_passed=True,
            source_stop_reason="max_environment_steps",
        )
    for key, wanted in common_lineage.items():
        _same(source.get(key), wanted, "unchanged complete-state lineage " + key)
    if source_version in {2, 3} and type(source["custody"]) is not dict:
        raise SuccessorContinuationAdmissionError("typed source custody object required")
    legacy_donor = (source_version == 2
                    and source["custody"].get("kind") == "legacy_collector_rng_v2_donor")
    if legacy_donor:
        validate_legacy_source_custody(source["custody"], source, profile)
    elif source_version in {2, 3}:
        _same(source["custody"], {"kind": "grouped_rng_v2_final_pair"},
              "actual grouped predecessor")
    for key in (
        "checkpoint_sha256",
        "core_sha256",
        "actor_sha256",
        "transition_sha256",
        "generator_state_sha256",
        "custody_final_sha256",
        "custody_physical_final_sha256",
        "custody_storage_sha256",
        "source_audit_sha256",
    ):
        if legacy_donor and key in {
            "custody_final_sha256", "custody_physical_final_sha256", "custody_storage_sha256",
        }:
            _same(source[key], None, "no fabricated grouped predecessor " + key)
        else:
            _digest(source[key])
    if source_version in {2, 3}:
        _digest(source["actor_optimizer_sha256"])
        if partial_origin:
            for key in ("source_parent_checkpoint_sha256", "source_parent_actor_sha256"):
                _digest(source[key])
            evidence = _keys(source["historical_code_evidence"], {
                "kind", "historical_admission_sha256", "historical_launch_manifest_sha256",
                "historical_runtime_source_sha256", "current_runtime_source_sha256",
                "historical_bytes_retargeted",
            }, "partial historical/current code evidence")
            _same(evidence["kind"],
                  "archived_prechange_partial_producer_and_current_runtime_v1",
                  "partial code evidence kind")
            _digest(evidence["historical_admission_sha256"])
            _digest(evidence["historical_launch_manifest_sha256"])
            _same(evidence["historical_bytes_retargeted"], False,
                  "historical producer bytes stay immutable")
            _historical_runtime_closure(evidence["historical_runtime_source_sha256"])
            closure = _keys(evidence["current_runtime_source_sha256"], runtime_names,
                            "current_runtime_source_sha256")
            for digest in closure.values():
                _digest(digest)
            _same(evidence["current_runtime_source_sha256"], content["runtime_source_sha256"],
                  "partial current runtime closure")
        else:
            _validate_historical_code_evidence(source["historical_code_evidence"], source)
    for key in (
        "transition_id",
        "training_updates",
        "actor_revision",
        "service_generation",
        "actual_sample_counter",
    ):
        _int(source[key])
    if type(source["immediate_predecessor_supervisor_passed"]) is not bool:
        raise SuccessorContinuationAdmissionError("exact immediate predecessor status required")
    for key in ("sampled_unlinked_count", "unused_reserved_count", "replay_rows"):
        _int(source[key])
    if partial_origin and source["sampled_unlinked_count"] not in {0, 1}:
        raise SuccessorContinuationAdmissionError(
            "fatal safety-stop source allows only zero or one proven tail sample"
        )
    if source["actor_revision"] >= 10**12 - 1:
        raise SuccessorContinuationAdmissionError("actor publication revision cannot advance")
    actor = ActorSnapshotMetadata.from_payload(source["last_sampled_actor"])
    _same(actor.to_payload(), source["last_sampled_actor"], "canonical sampled actor metadata")
    if (
        actor.continuation_identity_sha256 != profile.identity_sha256
        or actor.actor_revision > source["actor_revision"]
        or actor.source_transition_id > source["transition_id"]
        or actor.source_training_updates > source["training_updates"]
    ):
        raise SuccessorContinuationAdmissionError("sampled actor exceeds whole final state")
    component_names = {
        "learner",
        "replay",
        "protected_success_replay",
        "n_step_accumulator",
        "counters",
        "achievements",
        "lineage",
        "learner_gpu_generator_state",
    }
    for digest in _keys(
        source["full_component_sha256"], component_names, "preserved full-state components"
    ).values():
        _digest(digest)
    rng = base64.b64decode(source["generator_state_b64"], validate=True)
    if not 0 < len(rng) <= 65536:
        raise SuccessorContinuationAdmissionError("actual RNG bytes are unbounded/empty")
    _same(
        hashlib.sha256(rng).hexdigest(), source["generator_state_sha256"], "actual draw-state hash"
    )
    for key, wanted in {
        "run_id": profile.run_id,
        "lineage_id": profile.lineage_id,
        "new_transitions": budget,
        "evaluation_gate_relative_steps": list(gates),
        "actor_freeze_restart": False,
        "unbounded": False,
        "service_generation": source["service_generation"] + 1,
        "first_actor_revision": source["actor_revision"] + 1,
        "next_transition_id": source["transition_id"] + 1,
        "ending_transition_id": source["transition_id"] + budget,
        "ending_training_updates": source["training_updates"] + budget,
    }.items():
        _same(target.get(key), wanted, "bounded successor boundary " + key)
    collector = _record_path(target["collector_root"])
    learner = _record_path(target["learner_root"])
    for key, path in (
        ("collector_rng_root", collector / "collector-rng"),
        ("grouped_custody_root", collector / "collector-rng-grouped-v2"),
        ("spool_root", collector / "spool"),
        ("journal_root", learner / "journal"),
    ):
        _same(_record_path(target[key]), path, "exact fresh physical child " + key)
    if (
        type(target["session_tag"]) is not str
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}", target["session_tag"]) is None
    ):
        raise SuccessorContinuationAdmissionError("safe target session required")
    quality = content["quality"]
    for key, wanted in ({} if independent_origin or partial_origin else {
        "material_regression_reasons": [],
        "checkpoint_capability_reasons": [],
        "eligible_for_bounded_diagnostic_continuation": True,
        "promotion_authorized": False,
        "matched_attempts_per_checkpoint": 5,
        "stable_resume_role_remains": PARENT_SHA,
    }).items():
        _same(quality[key], wanted, "separate no-regression/no-promotion quality")
    if not independent_origin and not partial_origin and type(
        quality["strict_speed_promotion_eligible"]
    ) is not bool:
        raise SuccessorContinuationAdmissionError(
            "explicit diagnostic promotion statistic required"
        )
    if source_version in {2, 3}:
        preparation = initial_preparation_for_content(content)
        if partial_origin:
            _same(preparation, None, "safety-stop source cannot reapply offline preparation")
        if preparation is not None:
            _same(content["inputs"]["reference_control_preparation"],
                  preparation["preparation_path"],
                  "actual preparation input")
            _same(quality["diagnostic_comparison_sha256"], REFERENCE_COMPARISON_SHA,
                  "separate actual repeated comparison")
        else:
            for key in ("reference_control_preparation", "diagnostic_comparison"):
                _same(content["inputs"][key], None, "no hidden preparation input")
    if admitted:
        _same(content.get("bounded_continuation_authorized"), True, "sealed bounded grant")
        raw = dict(content["external_fresh_identity_gate"])
        raw["controls"] = tuple(raw["controls"])
        FreshRaceIdentityGate(**raw).validate(prepared_at_ns=0, require_current=False)
    elif "bounded_continuation_authorized" in content:
        raise SuccessorContinuationAdmissionError("source preparation cannot authorize launch")
    return content


@dataclass(frozen=True, slots=True)
class PreparedSuccessorContinuation:
    encoded_content: bytes
    source_stamps: tuple[tuple[Path, tuple[int, ...]], ...]
    prepared_at_ns: int
    _validation_mac: bytes = field(default=b"", repr=False, compare=False)

    def __post_init__(self) -> None:
        if _HISTORICAL_ADMISSION_SCOPE.get() is not None:
            raise SuccessorContinuationAdmissionError(
                "historical evidence cannot create a current preparation seal"
            )
        _validated_content(self.encoded_content, admitted=False)
        if (
            type(self.source_stamps) is not tuple
            or type(self.prepared_at_ns) is not int
            or self.prepared_at_ns <= 0
            or type(self._validation_mac) is not bytes
            or not hmac.compare_digest(
                self._validation_mac,
                _mac(self.encoded_content, self.source_stamps, self.prepared_at_ns),
            )
        ):
            raise SuccessorContinuationAdmissionError("preparation lacks verified process seal")


def _token_mac(encoded: bytes, now: int) -> bytes:
    return hmac.digest(_PROCESS_KEY, encoded + str(now).encode(), "sha256")


@dataclass(frozen=True, slots=True)
class AdmittedSuccessorContinuation:
    encoded_content: bytes
    _validated_at_ns: int = field(default=0, repr=False, compare=False)
    _validation_mac: bytes = field(default=b"", repr=False, compare=False)

    def __post_init__(self) -> None:
        if _HISTORICAL_ADMISSION_SCOPE.get() is not None:
            raise SuccessorContinuationAdmissionError(
                "historical evidence cannot create current launch authority"
            )
        _validated_content(self.encoded_content, admitted=True)
        if (
            type(self._validated_at_ns) is not int
            or self._validated_at_ns <= 0
            or type(self._validation_mac) is not bytes
            or not hmac.compare_digest(
                self._validation_mac, _token_mac(self.encoded_content, self._validated_at_ns)
            )
        ):
            raise SuccessorContinuationAdmissionError("admission lacks verified process seal")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.encoded_content).hexdigest()

    def to_payload(self) -> dict[str, Any]:
        return _decode(self.encoded_content)

    @property
    def collector_boundary(self) -> Any:
        # The shared class must explicitly admit this distinct kind. No oldkind
        # fallback: an unintegrated runtime fails closed here before any sample.
        return _collector_boundary_from_content(validate_admitted_token(self), self.sha256)


def _collector_boundary_from_content(content: dict[str, Any], digest: str) -> Any:
    from tmrl_speedrun.qrsac_grouped_collector_continuation import (
        GroupedCollectorContinuationBoundary,
    )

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
        source_proof_sha256=digest,
        source_proof_kind=KIND,
        source_production_run_success=source["source_original_supervisor_passed"],
        source_run_id=source["run_id"],
        target_run_id=target["run_id"],
        source_lineage_id=source["lineage_id"],
        target_collector_root=_record_path(target["collector_root"]),
        target_collector_rng_root=_record_path(target["collector_rng_root"]),
        target_grouped_custody_root=_record_path(target["grouped_custody_root"]),
        source_profile_case=content.get("source_profile"),
        source_custody=(canonical_json_bytes(source["custody"])
                        if source_evidence_schema_version(content) in {2, 3} else None),
        initial_preparation=(canonical_json_bytes(content["initial_preparation"])
                             if content.get("initial_preparation") is not None else None),
        grouped_custody_max_total_bytes=grouped_custody_limit_for_content(content),
        bounded_dose_provenance=(canonical_json_bytes({
            "schema_version": 4,
            "source_evidence_schema_version": source_evidence_schema_version(content),
            "long_dose": content["long_dose"],
        }) if content["schema_version"] == 4 else None),
    )


def _historical_token_mac(encoded: bytes, digest: str) -> bytes:
    return hmac.digest(
        _PROCESS_KEY, b"TMRL-HISTORICAL-AUDIT-ONLY-V1\0" + encoded + digest.encode(), "sha256",
    )


@dataclass(frozen=True, slots=True)
class HistoricalSuccessorAuditToken:
    """SHA-bound read-only evidence identity, deliberately not a live admission type."""

    encoded_content: bytes
    expected_raw_sha256: str
    _validation_mac: bytes = field(default=b"", repr=False, compare=False)

    def __post_init__(self) -> None:
        digest = _digest(self.expected_raw_sha256)
        if (type(self.encoded_content) is not bytes
                or type(self._validation_mac) is not bytes
                or not hmac.compare_digest(
                    self._validation_mac, _historical_token_mac(self.encoded_content, digest),
                )):
            raise SuccessorContinuationAdmissionError(
                "historical audit lacks read-only process seal"
            )
        content = _validated_archived_admission(self.encoded_content, digest)
        if content["schema_version"] not in {1, 2, 3}:
            raise SuccessorContinuationAdmissionError(
                "historical audit supports only old25k evidence"
            )

    @property
    def sha256(self) -> str:
        return self.expected_raw_sha256

    def to_payload(self) -> dict[str, Any]:
        self.__post_init__()
        return _decode(self.encoded_content)

    @property
    def collector_boundary(self) -> Any:
        return _collector_boundary_from_content(validate_historical_audit_token(self), self.sha256)


def make_historical_successor_audit_token(
    encoded: bytes, expected_sha256: str,
) -> HistoricalSuccessorAuditToken:
    """Create evidence-only identity after exact historical SHA/schema validation.

    Production loaders and runtime dispatch do not accept this distinct type.
    No live process, fresh physical gate or controller permission is created.
    """
    digest = _digest(expected_sha256)
    _validated_archived_admission(encoded, digest)
    return HistoricalSuccessorAuditToken(encoded, digest, _historical_token_mac(encoded, digest))


def validate_historical_audit_token(token: HistoricalSuccessorAuditToken) -> dict[str, Any]:
    if type(token) is not HistoricalSuccessorAuditToken:
        raise SuccessorContinuationAdmissionError("exact historical read-only audit token required")
    token.__post_init__()
    return _decode(token.encoded_content)


def admit_prepared_successor_continuation(
    prepared: PreparedSuccessorContinuation,
    *,
    fresh_identity_gate: FreshRaceIdentityGate,
) -> AdmittedSuccessorContinuation:
    if (
        type(prepared) is not PreparedSuccessorContinuation
        or type(fresh_identity_gate) is not FreshRaceIdentityGate
    ):
        raise SuccessorContinuationAdmissionError(
            "exact source seal and current identity gate required"
        )
    prepared.__post_init__()
    fresh_identity_gate.validate(prepared_at_ns=prepared.prepared_at_ns)
    for path, stamp in prepared.source_stamps:
        _same(_stamp(_regular(path)), stamp, "source unchanged since heavy validation")
    content = _validated_content(prepared.encoded_content, admitted=False)
    for name in ("collector_root", "learner_root"):
        if _record_path(content["target"][name]).exists():
            raise SuccessorContinuationAdmissionError("successor physical generation reused")
    content.update(
        bounded_continuation_authorized=True,
        external_fresh_identity_gate={
            f.name: getattr(fresh_identity_gate, f.name) for f in fields(fresh_identity_gate)
        },
    )
    fresh_identity_gate.validate(prepared_at_ns=prepared.prepared_at_ns)
    encoded, now = canonical_json_bytes(content), prepared.prepared_at_ns
    return AdmittedSuccessorContinuation(encoded, now, _token_mac(encoded, now))


def validate_admitted_token(token: AdmittedSuccessorContinuation) -> dict[str, Any]:
    if type(token) is not AdmittedSuccessorContinuation:
        raise SuccessorContinuationAdmissionError(
            "exact independently sealed successor token required"
        )
    token.__post_init__()
    return token.to_payload()


def runtime_declaration(token: AdmittedSuccessorContinuation) -> dict[str, Any]:
    content = validate_admitted_token(token)
    return declaration_for_content(content, token.sha256)


def declaration_for_content(content: dict[str, Any], admission_sha256: str) -> dict[str, Any]:
    """Exact pure declaration shared by sealed consumers and launcher/auditor checks."""
    _digest(admission_sha256)
    profile = profile_for_content(content)
    source = content["source"]
    preparation = initial_preparation_for_content(content)
    result = {
        "schema_version": content["schema_version"],
        "kind": KIND,
        "admission_sha256": admission_sha256,
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "initial_core_state_sha256": (source["core_sha256"] if preparation is None else
                                      preparation["initial_core_state_sha256"]),
        "initial_actor_tensor_sha256": (source["actor_sha256"] if preparation is None else
                                        preparation["initial_actor_sha256"]),
        "initial_transition_sha256": source["transition_sha256"],
        "initial_transition_id": source["transition_id"],
        "initial_training_updates": source["training_updates"],
        "actual_collector_sample_counter": source["actual_sample_counter"],
        "collector_generator_state_sha256": source["generator_state_sha256"],
        "source_original_supervisor_passed": source["source_original_supervisor_passed"],
        "historical_failed_run_relabelled": False,
        "promotion_authorized": False,
        "runtime_integrated": True,
        "target": content["target"],
        "live_gate_required_before_first_sample": True,
        "continuation_state": "full_learner_replay_optimizers_rng_preserved",
    }
    source_version = source_evidence_schema_version(content)
    if content["schema_version"] == 4:
        result.update(
            source_evidence_schema_version=source_version,
            long_dose=_validated_long_dose(content),
        )
    if source_version in {2, 3}:
        result.update(
            source_profile=profile.case_id, initial_preparation=preparation,
            source_core_state_sha256=source["core_sha256"],
            source_actor_tensor_sha256=source["actor_sha256"],
            initial_actor_optimizer_sha256=(source["actor_optimizer_sha256"]
                if preparation is None else preparation["initial_actor_optimizer_sha256"]),
            historical_code_evidence=source["historical_code_evidence"],
        )
    if source_version == 3:
        result.update(
            data_integrity_verified=True,
            historical_neutral_verified=False,
            historical_post_close_artifact_present=False,
            historical_failure_preserved=True,
            completed_window=False,
            automatic_resume_authorized=False,
            source_parent_checkpoint_sha256=source["source_parent_checkpoint_sha256"],
            source_parent_actor_sha256=source["source_parent_actor_sha256"],
        )
    else:
        result["source_audited_data_and_neutral_passed"] = True
    return result


def prepared_source_profile(prepared: PreparedSuccessorContinuation) -> SourceProfile:
    """Resolve config only from an exact process-sealed preparation, before physical work."""
    if type(prepared) is not PreparedSuccessorContinuation:
        raise SuccessorContinuationAdmissionError("exact sealed successor preparation required")
    prepared.__post_init__()
    return profile_for_content(_decode(prepared.encoded_content))


def reference_control_preparation_inputs(
    token: AdmittedSuccessorContinuation,
) -> tuple[Path, str] | None:
    preparation = initial_preparation_for_content(validate_admitted_token(token))
    if preparation is None:
        return None
    return _record_path(preparation["preparation_path"]), preparation["preparation_sha256"]


def validate_runtime_fresh_gate(
    token: AdmittedSuccessorContinuation, gate: FreshRaceIdentityGate
) -> None:
    content = validate_admitted_token(token)
    if type(gate) is not FreshRaceIdentityGate:
        raise SuccessorContinuationAdmissionError("current external physical gate required")
    gate.validate(prepared_at_ns=token._validated_at_ns)
    for name in (
        "process_id",
        "process_creation_filetime_100ns",
        "foreground_hwnd",
        "trackmania_hwnd",
        "windows_session_id",
        "telemetry_session_id",
    ):
        _same(
            getattr(gate, name),
            content["external_fresh_identity_gate"][name],
            "same current game owner",
        )


def load_successor_continuation_admission(
    path: Path,
    expected_sha256: str,
    *,
    expected_target_session_tag: str,
    consumer: str,
) -> AdmittedSuccessorContinuation:
    """Revalidate full predecessor; saved physical gate is never focus permission."""
    if consumer not in {"collector", "learner"}:
        raise SuccessorContinuationAdmissionError("explicit collector/learner consumer required")
    content = _json(path, _digest(expected_sha256))
    _validated_content(canonical_json_bytes(content), admitted=True)
    _same(content["target"]["session_tag"], expected_target_session_tag, "exact target session")
    locations = content["inputs"]
    paths = SuccessorContinuationArtifacts(
        source_audit=_record_path(locations["source_audit"]),
        source_checkpoint=_record_path(locations["source_checkpoint"]),
        source_collector_root=_record_path(locations["source_collector_root"]),
        source_learner_root=_record_path(locations["source_learner_root"]),
        historical_runtime_archive_root=(_record_path(locations["historical_runtime_archive_root"])
            if locations["historical_runtime_archive_root"] is not None else None),
        stable_evaluation=_record_path(locations["stable_evaluation"]),
        candidate_evaluation=_record_path(locations["candidate_evaluation"]),
        performance_gate=(_record_path(locations["performance_gate"])
                          if locations["performance_gate"] is not None else None),
        reference_control_preparation=(_record_path(locations["reference_control_preparation"])
            if locations.get("reference_control_preparation") is not None else None),
        diagnostic_comparison=(_record_path(locations["diagnostic_comparison"])
            if locations.get("diagnostic_comparison") is not None else None),
    )
    quality, source, target = content["quality"], content["source"], content["target"]
    if source_evidence_schema_version(content) == 3:
        stable_evaluation_sha256 = quality["source_parent_evaluation_sha256"]
        candidate_evaluation_sha256 = quality["partial_candidate_evaluation_sha256"]
        performance_gate_sha256 = quality["counterbalanced_decision_sha256"]
    else:
        stable_evaluation_sha256 = quality["stable_evaluation_sha256"]
        candidate_evaluation_sha256 = quality["candidate_evaluation_sha256"]
        performance_gate_sha256 = quality["performance_gate_sha256"]
    expected = SuccessorContinuationExpectations(
        source_audit_sha256=source["source_audit_sha256"],
        source_checkpoint_sha256=source["checkpoint_sha256"],
        stable_evaluation_sha256=stable_evaluation_sha256,
        candidate_evaluation_sha256=candidate_evaluation_sha256,
        performance_gate_sha256=performance_gate_sha256,
        comparison_identity_sha256=quality["comparison_identity_sha256"],
        current_runtime_source_sha256=tuple(sorted(content["runtime_source_sha256"].items())),
        target_session_tag=target["session_tag"],
        target_collector_root=_record_path(target["collector_root"]),
        target_learner_root=_record_path(target["learner_root"]),
        new_transitions=target["new_transitions"],
        source_profile=content.get("source_profile"),
        reference_control_preparation_sha256=(content["initial_preparation"]["preparation_sha256"]
            if content.get("initial_preparation") is not None else None),
        diagnostic_comparison_sha256=quality.get("diagnostic_comparison_sha256"),
    )
    prepared = _prepare(paths, expected, check_fresh_roots=False)
    original = {
        key: value
        for key, value in content.items()
        if key not in {"bounded_continuation_authorized", "external_fresh_identity_gate"}
    }
    _same(
        canonical_json_bytes(original),
        prepared.encoded_content,
        "immutable grant recomputed exactly",
    )
    encoded, now = canonical_json_bytes(content), time.monotonic_ns()
    return AdmittedSuccessorContinuation(encoded, now, _token_mac(encoded, now))


def publish_successor_continuation_admission(
    admission: AdmittedSuccessorContinuation,
    output: Path,
) -> str:
    """Exclusive new capability only, never mutate source history or stable roles."""
    if (
        type(admission) is not AdmittedSuccessorContinuation
        or _path(output).parent != successor_output_root()
    ):
        raise SuccessorContinuationAdmissionError("exact project-owned successor output required")
    if (
        output.suffix != ".json"
        or not output.name.startswith("bounded-full-successor-")
        or output.is_symlink()
    ):
        raise SuccessorContinuationAdmissionError(
            "distinct nonhistorical successor filename required"
        )
    content = validate_admitted_token(admission)
    raw = dict(content["external_fresh_identity_gate"])
    raw["controls"] = tuple(raw["controls"])
    FreshRaceIdentityGate(**raw).validate(prepared_at_ns=admission._validated_at_ns)
    with output.open("xb") as stream:
        stream.write(admission.encoded_content)
        stream.flush()
        os.fsync(stream.fileno())
    return admission.sha256
