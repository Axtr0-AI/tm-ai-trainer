"""Pure, explicitly profiled own-episode evidence admission for future consumers.

No protocol is inferred from a file and no historical record is normalized or
converted into fitness. A separately selected generic-anchor profile preserves
the original schema3 baseline envelope. OS custody remains pinned operator
evidence, not independent cryptographic observation of a live Windows session.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from tmrl_speedrun.evaluation import (
    DeterministicEvaluationError,
    ImmutableFileStamp,
    immutable_file_stamp,
    require_immutable_file_unchanged,
)

_REFS = frozenset({"summary", "attempts", "custody", "reset_events", "live_identity", "pre_native"})
_MAX_JSON_BYTES = 16 * 1024 * 1024
_COORDINATES = (
    "evaluation_generation",
    "evaluation_role",
    "actor_origin_generation",
    "actor_role",
)


class OwnEpisodeEvidenceError(ValueError):
    """Incomplete, contradictory, mutated or unsafe evidence has no fitness value."""


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise OwnEpisodeEvidenceError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise OwnEpisodeEvidenceError(f"{name} must be a nonempty string")
    return str(value)


def _sha(value: Any) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise OwnEpisodeEvidenceError("expected a complete lowercase SHA-256")
    return str(value)


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(type(k) is not str for k in value):
        raise OwnEpisodeEvidenceError(f"{name} must be a JSON object")
    return dict(value)


def _objects(value: Any, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise OwnEpisodeEvidenceError(f"{name} must be an array")
    return [_object(row, name) for row in value]


def _finite(value: Any) -> None:
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for row in value:
            _finite(row)
        return
    if isinstance(value, dict) and all(type(key) is str for key in value):
        for row in value.values():
            _finite(row)
        return
    raise OwnEpisodeEvidenceError("evidence must contain finite JSON values only")


def _encoded(value: Any) -> bytes:
    _finite(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def json_digest(value: Any) -> str:
    """Future-profile JSON digest, not a reinterpretation of historical state hashes."""
    return hashlib.sha256(_encoded(value)).hexdigest()


def _same(actual: Any, expected: Any, label: str) -> None:
    if _encoded(actual) != _encoded(expected):
        raise OwnEpisodeEvidenceError(f"{label} differs")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise OwnEpisodeEvidenceError("duplicate JSON key")
        result[key] = value
    return result


@dataclass(frozen=True)
class EvidenceProfile:
    case: str
    comparison_kind: str
    attempt_kind: str
    custody_kind: str
    comparison_schema_version: int = 1
    attempt_schema_version: int = 1
    case_field: str = "policy_search_case"
    stage_field: str = "policy_search_stage"
    authorization_field: str = "policy_search_context"
    source_anchor: bool = False
    bridge_version: str = "0.1.4"
    control_interruption_threshold_s: float = 0.25

    def __post_init__(self) -> None:
        for name in (
            "case",
            "comparison_kind",
            "attempt_kind",
            "custody_kind",
            "case_field",
            "stage_field",
            "authorization_field",
            "bridge_version",
        ):
            _text(getattr(self, name), name)
        for name in ("comparison_schema_version", "attempt_schema_version"):
            _integer(getattr(self, name), name, 1)
        if type(self.source_anchor) is not bool:
            raise OwnEpisodeEvidenceError("source-anchor mode must be explicit")
        if (
            type(self.control_interruption_threshold_s) not in (int, float)
            or not math.isfinite(self.control_interruption_threshold_s)
            or self.control_interruption_threshold_s <= 0
        ):
            raise OwnEpisodeEvidenceError("finite positive interruption threshold required")
        generic = (
            "tmrl_checkpoint_deterministic_comparison",
            "tmrl_deterministic_evaluation_attempt",
        )
        if self.source_anchor:
            if (self.comparison_kind, self.attempt_kind) != generic or (
                self.comparison_schema_version,
                self.attempt_schema_version,
            ) != (3, 3):
                raise OwnEpisodeEvidenceError("generic source anchors require unchanged schema3")
        elif self.comparison_kind == generic[0] or self.attempt_kind == generic[1]:
            raise OwnEpisodeEvidenceError("generic baselines need an explicit anchor profile")


def generic_source_anchor_profile(case: str, custody_kind: str) -> EvidenceProfile:
    """Explicit baseline adapter; never turns old or generic rows into candidate fitness."""
    return EvidenceProfile(
        case=case,
        comparison_kind="tmrl_checkpoint_deterministic_comparison",
        attempt_kind="tmrl_deterministic_evaluation_attempt",
        custody_kind=custody_kind,
        comparison_schema_version=3,
        attempt_schema_version=3,
        source_anchor=True,
    )


@dataclass(frozen=True)
class GameOwner:
    pid: int
    creation_filetime_100ns: int
    hwnd: int
    executable: str

    def __post_init__(self) -> None:
        for name in ("pid", "creation_filetime_100ns", "hwnd"):
            _integer(getattr(self, name), name, 1)
        _text(self.executable, "game executable")


@dataclass(frozen=True)
class BlockExpectation:
    profile: EvidenceProfile
    policy_source: dict[str, Any]
    actor_sha256: str
    stage: str
    evaluation_generation: int
    evaluation_role: str
    actor_origin_generation: int
    actor_role: str
    count: int
    comparison_identity_sha256: str
    map_fingerprint: int
    runtime_source_inventory_sha256: str
    authorization: ImmutableFileStamp
    nonfinish_penalty_ms: int = 180000
    game_owner: GameOwner | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.profile, EvidenceProfile):
            raise OwnEpisodeEvidenceError("explicit typed evidence profile required")
        _finite(self.policy_source)
        if not isinstance(self.policy_source, dict):
            raise OwnEpisodeEvidenceError("expected full source must be a JSON object")
        for name in (
            "actor_sha256",
            "comparison_identity_sha256",
            "runtime_source_inventory_sha256",
        ):
            _sha(getattr(self, name))
        _text(self.stage, "stage")
        for name in ("evaluation_role", "actor_role"):
            _text(getattr(self, name), name)
        _integer(self.evaluation_generation, "evaluation generation", 1)
        _integer(self.actor_origin_generation, "actor origin")
        if self.actor_origin_generation > self.evaluation_generation:
            raise OwnEpisodeEvidenceError("actor origin cannot follow its evaluation")
        if self.profile.source_anchor and (
            self.actor_origin_generation != 0 or self.actor_role != "source"
        ):
            raise OwnEpisodeEvidenceError("generic anchor must be the immutable root actor")
        _integer(self.count, "attempt count", 1)
        _integer(self.map_fingerprint, "map fingerprint", 1)
        _integer(self.nonfinish_penalty_ms, "nonfinish penalty", 1)
        if not isinstance(self.authorization, ImmutableFileStamp):
            raise OwnEpisodeEvidenceError("a sealed per-block context stamp is mandatory")
        if self.policy_source.get("parameter_digest") != self.actor_sha256:
            raise OwnEpisodeEvidenceError("expected source actor digest differs")

    def coordinates(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _COORDINATES}


@dataclass
class EvidenceContext:
    stamps: list[ImmutableFileStamp] = field(default_factory=list)
    protected_stamps: dict[str, ImmutableFileStamp] = field(default_factory=dict)

    def remember(self, stamp: ImmutableFileStamp) -> None:
        for previous in self.stamps:
            if previous.path == stamp.path and previous != stamp:
                raise OwnEpisodeEvidenceError("an immutable evidence path changed")
        if stamp not in self.stamps:
            self.stamps.append(stamp)

    def unchanged(self) -> None:
        for stamp in self.stamps:
            try:
                require_immutable_file_unchanged(stamp)
            except DeterministicEvaluationError as exc:
                raise OwnEpisodeEvidenceError("immutable own-episode evidence changed") from exc


def _read(context: EvidenceContext, reference: Any, *, jsonl: bool = False) -> Any:
    ref = _object(reference, "immutable reference")
    if set(ref) != {"path", "sha256"}:
        raise OwnEpisodeEvidenceError("immutable reference needs exact path/hash fields")
    path = Path(_text(ref["path"], "reference path"))
    expected = _sha(ref["sha256"])
    stamp = immutable_file_stamp(path)
    if stamp.sha256 != expected or stamp.size_bytes > _MAX_JSON_BYTES:
        raise OwnEpisodeEvidenceError("evidence hash or bounded JSON byte size differs")
    raw = Path(stamp.path).read_bytes()
    if len(raw) != stamp.size_bytes or hashlib.sha256(raw).hexdigest() != expected:
        raise OwnEpisodeEvidenceError("evidence changed during pinned read")
    try:
        value = (
            [json.loads(line, object_pairs_hook=_unique) for line in raw.splitlines()]
            if jsonl
            else json.loads(raw, object_pairs_hook=_unique)
        )
    except (UnicodeError, ValueError) as exc:
        raise OwnEpisodeEvidenceError("pinned evidence cannot be decoded") from exc
    _finite(value)
    require_immutable_file_unchanged(stamp)
    context.remember(stamp)
    return value


def _pre_native(value: Any, expected: BlockExpectation) -> GameOwner:
    record = _object(value, "pre-native")
    if (
        any(record.get(k) is not True for k in ("ok", "query_only"))
        or any(record.get(k) is not False for k in ("controllers_created", "inputs_sent"))
        or record.get("conflicting_driver_modules") != []
        or record.get("bridge_version") != expected.profile.bridge_version
    ):
        raise OwnEpisodeEvidenceError("pre-native safety/bridge/driver admission failed")
    fg, native = (
        _object(record.get("foreground"), "foreground"),
        _object(record.get("native"), "game"),
    )
    owner = GameOwner(
        pid=_integer(native.get("pid"), "game PID", 1),
        creation_filetime_100ns=_integer(native.get("creation_filetime_100ns"), "game birth", 1),
        hwnd=_integer(fg.get("trackmania_hwnd"), "game HWND", 1),
        executable=_text(native.get("executable"), "game executable"),
    )
    if (
        native.get("retained_query_only_handle") is not True
        or fg.get("foreground_pid") != owner.pid
        or fg.get("trackmania_pid") != owner.pid
        or fg.get("foreground_hwnd") != owner.hwnd
        or fg.get("foreground_process_path") != owner.executable
        or any(
            fg.get(k) is not True
            for k in (
                "foreground_is_trackmania",
                "trackmania_alive",
                "trackmania_visible",
                "input_desktop_opened",
            )
        )
        or any(
            fg.get(k) is not False
            for k in (
                "foreground_is_null",
                "workstation_locked",
                "trackmania_minimized",
                "trackmania_cloaked",
            )
        )
        or fg.get("input_desktop_name") != "Default"
        or _integer(fg.get("process_session_id"), "process session", 1)
        != _integer(fg.get("active_console_session_id"), "console session", 1)
        or (expected.game_owner is not None and owner != expected.game_owner)
    ):
        raise OwnEpisodeEvidenceError("pre-native exact game/window/session identity differs")
    rows = _objects(record.get("rows"), "pre-native neutral rows")
    if len(rows) < 8:
        raise OwnEpisodeEvidenceError("pre-native needs eight active neutral frames")
    previous = previous_timer = -1
    start: int | None = None
    for row in rows:
        sequence = _integer(row.get("sequence"), "pre-native sequence")
        generation = _integer(row.get("start_time_ms"), "pre-native start", 1)
        if (
            row.get("valid") is not True
            or row.get("finished") is not False
            or row.get("race_phase") != "ACTIVE"
            or row.get("race_state") != 1
            or row.get("spawn_status") != 2
            or row.get("map_fingerprint") != expected.map_fingerprint
            or (previous >= 0 and sequence != previous + 1)
            or (start is not None and generation != start)
            or _integer(row.get("race_time_ms"), "pre-native timer") < previous_timer
            or not isinstance(row.get("inputs"), list)
            or len(row["inputs"]) != 3
            or any(type(v) not in (int, float) or v != 0 for v in row["inputs"])
        ):
            raise OwnEpisodeEvidenceError("pre-native game is not the same active neutral race")
        previous, start, previous_timer = sequence, generation, row["race_time_ms"]
    return owner


def _retained_owners(
    live: dict[str, Any], terminal: dict[str, Any], custody: dict[str, Any]
) -> None:
    if (
        live.get("query_only") is not True
        or live.get("controls_sent") is not False
        or live.get("keepawake_active") is not True
        or terminal.get("kind") != "tmrl_frozen_eval_terminal_custody_v1"
        or terminal.get("ok") is not True
        or terminal.get("actual_exit_code") != 0
        or type(terminal.get("actual_exit_code")) is not int
        or terminal.get("errors") != []
        or terminal.get("persisted_neutral8_verified") is not True
        or terminal.get("keepawake_cleared_same_owner") is not True
        or terminal.get("signals_sent") is not False
        or _integer(terminal.get("order"), "terminal order", 1) != custody.get("order")
        or terminal["order"] != live.get("order")
    ):
        raise OwnEpisodeEvidenceError("live-to-normal-terminal custody failed")
    rows = _objects(live.get("rows"), "live owners")
    ends = _objects(terminal.get("original_objects"), "terminal owners")
    originals, finished = set(), set()
    if not rows or len(rows) != len(ends):
        raise OwnEpisodeEvidenceError("all retained owners must be present")
    for row in rows:
        n = _object(row.get("native"), "live native")
        key = (
            _integer(n.get("pid"), "native pid", 1),
            _integer(n.get("creation_filetime_100ns"), "native birth", 1),
            _text(row.get("executable"), "native image"),
        )
        if (
            row.get("exact_module_and_output_and_checkpoint_match") is not True
            or not (
                row.get("retained_spawn_handle") is True
                or row.get("retained_live_query_handle") is True
            )
            or n.get("exit_code") != 259
            or n.get("exit_filetime_100ns") != 0
        ):
            raise OwnEpisodeEvidenceError("positive retained live identity missing")
        originals.add(key)
    for row in ends:
        key = (
            _integer(row.get("pid"), "terminal pid", 1),
            _integer(row.get("creation_filetime_100ns"), "terminal birth", 1),
            _text(row.get("executable"), "terminal image"),
        )
        if (
            row.get("same_retained_handle") is not True
            or row.get("original_object_exited") is not True
            or type(row.get("exit_code")) is not int
            or row["exit_code"] != 0
            or _integer(row.get("exit_filetime_100ns"), "exit time", 1) <= key[1]
        ):
            raise OwnEpisodeEvidenceError("retained original owner did not exit normally")
        finished.add(key)
    absence = _objects(custody.get("exact_original_process_absence"), "absence")
    absent = {
        (
            _integer(row.get("pid"), "absence pid", 1),
            _integer(row.get("expected_creation_filetime_100ns"), "absence birth", 1),
        )
        for row in absence
    }
    if (
        len(originals) != len(rows)
        or originals != finished
        or len(finished) != len(ends)
        or len(absent) != len(absence)
        or absent != {(pid, birth) for pid, birth, _ in originals}
        or any(
            row.get("state") not in ("current_pid_absent", "original_process_exited", "pid_reused")
            for row in absence
        )
    ):
        raise OwnEpisodeEvidenceError("retained birth/image or post-exit identity differs")


def _neutral_and_awake(result: dict[str, Any], live: dict[str, Any]) -> None:
    n = _object(result.get("immediate_neutral_proof"), "neutral proof")
    count = _integer(n.get("frames"), "neutral frames", 8)
    if (
        n.get("ok") is not True
        or any(n.get(k) != 0 for k in ("max_abs_steer", "max_gas", "max_brake"))
        or _integer(n.get("last_sequence"), "neutral last")
        - _integer(n.get("first_sequence"), "neutral first")
        + 1
        != count
    ):
        raise OwnEpisodeEvidenceError("contiguous eight-frame neutral proof failed")
    awake = _object(result.get("keep_awake"), "keep-awake")
    a, z = (
        _object(awake.get("activation"), "activation"),
        _object(awake.get("shutdown"), "shutdown"),
    )
    if (
        any(
            awake.get(k) is not True
            for k in ("requested", "active_during_evaluation", "cleared_on_shutdown")
        )
        or a.get("status") != "active"
        or a.get("keep_awake_active") is not True
        or a.get("requested_flags") != 0x80000003
        or a.get("error") is not None
        or _integer(a.get("previous_execution_state"), "execution-state return", 1) < 1
        or z.get("status") != "cleared"
        or z.get("keep_awake_active") is not False
        or z.get("error") is not None
        or z.get("clear_flags") != 0x80000000
        or _integer(a.get("pid"), "guard pid", 1) != z.get("pid")
        or a["pid"] != live.get("runtime_safety_pid")
        or _integer(a.get("owner_thread_id"), "guard thread", 1) != z.get("owner_thread_id")
        or a["owner_thread_id"] != live.get("guard_owner_thread_id")
        or not any(row.get("native", {}).get("pid") == a["pid"] for row in live["rows"])
    ):
        raise OwnEpisodeEvidenceError("active/cleared same-owner keep-awake proof failed")


def _resets(
    rows: list[dict[str, Any]],
    expected: BlockExpectation,
    confirmation_s: Any,
) -> list[int]:
    commands: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        command = _text(row.get("command_id"), "reset command")
        if (
            row.get("event") != "reset_command"
            or type(row.get("schema_version")) is not int
            or row["schema_version"] != 1
            or row.get("error") is not None
            or row.get("map_fingerprint") != expected.map_fingerprint
        ):
            raise OwnEpisodeEvidenceError("invalid reset event")
        commands.setdefault(command, []).append(row)
    if len(commands) != expected.count + 1:
        raise OwnEpisodeEvidenceError("initial, between and final reset coverage differs")
    if [event for events in commands.values() for event in events] != rows:
        raise OwnEpisodeEvidenceError("reset commands cannot interleave")
    normal = [
        ("requested", "none"),
        ("authorized", "delete_once"),
        ("sent", "delete_once"),
        ("fresh_race_confirmed", "none"),
    ]
    fallback = [
        *normal[:3],
        ("results_screen_attested", "none"),
        ("authorized", "enter_once"),
        ("sent", "enter_once"),
        normal[-1],
    ]
    for events in commands.values():
        statuses = [(e.get("result"), e.get("action")) for e in events]
        if statuses not in (normal, fallback):
            raise OwnEpisodeEvidenceError("incomplete, duplicated or unauthorized reset cycle")
        for name in (
            "command_id",
            "session_id",
            "map_fingerprint",
            "episode_id",
            "telemetry_generation",
            "start_time_ms",
            "reason_code",
            "command_kind",
        ):
            if any(_encoded(row.get(name)) != _encoded(events[0].get(name)) for row in events):
                raise OwnEpisodeEvidenceError("reset lifecycle identity changed")
        for name in ("session_id", "episode_id", "telemetry_generation", "start_time_ms"):
            _integer(events[0].get(name), name)
        if (
            events[0].get("command_kind") != "episode_reset"
            or _integer(events[-1].get("new_start_time_ms"), "new race start", 1)
            <= events[0]["start_time_ms"]
        ):
            raise OwnEpisodeEvidenceError("reset did not advance the race generation")
        if statuses == fallback and (
            events[0].get("reason_code") != "valid_finish_normal_restart"
            or type(confirmation_s) not in (int, float)
            or confirmation_s <= 0
            or _integer(events[3].get("evidence_window_ms"), "results attestation")
            < confirmation_s * 1000
        ):
            raise OwnEpisodeEvidenceError("Improve Time fallback lacks stable finish attestation")
    starts = [events[-1]["new_start_time_ms"] for events in commands.values()]
    if any(right <= left for left, right in pairwise(starts)):
        raise OwnEpisodeEvidenceError("reset race generations must advance in order")
    return starts


def read_verified_block(
    context: EvidenceContext,
    descriptor: Any,
    expected: BlockExpectation,
) -> dict[str, Any]:
    """Validate pinned bytes under exactly the caller-selected future/anchor profile."""
    d = _object(descriptor, "six-reference block")
    if set(d) != _REFS:
        raise OwnEpisodeEvidenceError("exactly six immutable evidence references are required")
    result = _object(_read(context, d["summary"]), "summary")
    attempts = _objects(_read(context, d["attempts"], jsonl=True), "attempts")
    custody = _object(_read(context, d["custody"]), "custody")
    resets = _objects(_read(context, d["reset_events"], jsonl=True), "resets")
    live = _object(_read(context, d["live_identity"]), "live identity")
    pre_native = _object(_read(context, d["pre_native"]), "pre-native")
    owner = _pre_native(pre_native, expected)
    pre_observed = _integer(pre_native.get("observed_unix_ns"), "pre-native observation", 1)
    live_observed = _integer(live.get("observed_unix_ns"), "retained-live observation", 1)
    if not expected.authorization.mtime_ns <= pre_observed < live_observed:
        raise OwnEpisodeEvidenceError("sealed context/pre-native/live chronology differs")
    terminal = _object(_read(context, custody.get("retained_terminal")), "retained terminal")
    p = expected.profile
    metadata = {"case": p.case, "stage": expected.stage, **expected.coordinates()}
    if (
        result.get("kind") != p.comparison_kind
        or type(result.get("schema_version")) is not int
        or result["schema_version"] != p.comparison_schema_version
        or result.get("ok") is not True
        or result.get("status") != "complete"
        or result.get("error") is not None
        or result.get("post_verification_error") is not None
        or len(attempts) != expected.count
    ):
        raise OwnEpisodeEvidenceError("profile, complete status or exact attempt count differs")
    if not p.source_anchor:
        _same(result.get(p.case_field), p.case, "summary case")
        _same(result.get(p.stage_field), expected.stage, "summary stage")
        for name, value in expected.coordinates().items():
            _same(result.get(name), value, f"summary {name}")
        _same(result.get(p.authorization_field), asdict(expected.authorization), "sealed context")
    elif any(name in result for name in (p.case_field, p.stage_field, p.authorization_field)):
        raise OwnEpisodeEvidenceError("generic anchor cannot claim new-family summary metadata")
    for name in ("policy_source_before", "policy_source_after"):
        _same(result.get(name), expected.policy_source, "complete exact policy source")
    compare = _object(result.get("comparison_identity"), "comparison identity")
    content = _object(compare.get("content"), "comparison content")
    if (
        compare.get("sha256") != expected.comparison_identity_sha256
        or json_digest(content) != expected.comparison_identity_sha256
        or content.get("map", {}).get("uid_fingerprint") != expected.map_fingerprint
        or result.get("map_identity", {}).get("map_uid_fingerprint") != expected.map_fingerprint
    ):
        raise OwnEpisodeEvidenceError("comparison content, hash or map differs")
    if (
        type(custody.get("schema_version")) is not int
        or custody["schema_version"] != 1
        or custody.get("kind") != p.custody_kind
        or custody.get("actor_parameter_digest") != expected.actor_sha256
        or custody.get("comparison_identity_sha256") != expected.comparison_identity_sha256
        or custody.get("map_fingerprint") != expected.map_fingerprint
        or custody.get("runtime_source_inventory_sha256")
        != expected.runtime_source_inventory_sha256
        or type(custody.get("actual_tool_exit_code")) is not int
        or custody["actual_tool_exit_code"] != 0
        or custody.get("reset_cycles_verified") != expected.count + 1
        or custody.get(f"{p.authorization_field}_sha256") != expected.authorization.sha256
        or terminal.get("summary_sha256") != d["summary"]["sha256"]
        or any(
            custody.get(k) is not True
            for k in (
                "ok",
                "all_attempts_retained",
                "foreground_guard_passed",
                "neutral8_verified",
                "keepawake_cleared",
                "protected_files_unchanged",
                "runtime_sources_unchanged",
            )
        )
    ):
        raise OwnEpisodeEvidenceError("root custody does not bind this exact block/context")
    for name, value in metadata.items():
        _same(custody.get(name), value, f"custody {name}")
    for name in ("summary", "attempts", "live_identity", "pre_native"):
        _same(custody.get(f"{name}_sha256"), d[name]["sha256"], "custody raw file hash")
    _retained_owners(live, terminal, custody)
    _neutral_and_awake(result, live)
    _same(
        custody.get("neutral_proof"), result.get("immediate_neutral_proof"), "custody neutral proof"
    )
    protected = _objects(result.get("protected_files_before"), "protected stamps")
    _same(protected, result.get("protected_files_after"), "ordered protected before/after")
    if not protected or asdict(expected.authorization) not in protected:
        raise OwnEpisodeEvidenceError("sealed block context must be protected in every route")
    seen_paths = set()
    for value in protected:
        if set(value) != {"path", "sha256", "size_bytes", "mtime_ns"}:
            raise OwnEpisodeEvidenceError("protected file stamp fields differ")
        path = str(Path(_text(value.get("path"), "protected path")).resolve())
        if path in seen_paths or path != value["path"]:
            raise OwnEpisodeEvidenceError("duplicate or aliased protected path")
        seen_paths.add(path)
        stamp = context.protected_stamps.get(path)
        if stamp is None:
            stamp = immutable_file_stamp(path)
            context.protected_stamps[path] = stamp
        _same(asdict(stamp), value, "exact protected byte stamp")
        context.remember(stamp)
    if require_immutable_file_unchanged(expected.authorization) != expected.authorization:
        raise OwnEpisodeEvidenceError("sealed block context changed")
    context.remember(expected.authorization)
    reset_starts = _resets(
        resets,
        expected,
        content.get("evaluation", {}).get("finish_results_confirmation_s"),
    )
    isolation = _object(result.get("isolation"), "isolation")
    if (
        any(
            isolation.get(k) is not False
            for k in (
                "gradient_updates",
                "learner_service_contacted",
                "manual_or_demonstration_data",
                "optimizer_created",
                "replay_buffer_created",
                "replay_writes",
                "raw_observations_or_actions_persisted",
                "torch_gradient_mode_enabled",
            )
        )
        or isolation.get("parameters_frozen") is not True
        or isolation.get("deterministic_actor_mean_only") is not True
    ):
        raise OwnEpisodeEvidenceError("non-isolated deterministic own-policy evaluation")
    summary = _object(result.get("summary"), "numeric summary")
    for name, value in {
        "attempts_requested": expected.count,
        "attempts_completed": expected.count,
        "control_interruptions": 0,
        "between_attempt_restarts_confirmed": expected.count - 1,
        "parameter_digest_before": expected.actor_sha256,
        "parameter_digest_after": expected.actor_sha256,
        "initial_fresh_restart_confirmed": True,
    }.items():
        _same(summary.get(name), value, f"summary {name}")
    _same(
        summary.get("control_interruption_threshold_s"),
        p.control_interruption_threshold_s,
        "interruption threshold",
    )
    times, scores, bodies = [], [], []
    previous_end = previous_start = -1
    for index, attempt in enumerate(attempts, 1):
        envelope = {
            "schema_version": p.attempt_schema_version,
            "kind": p.attempt_kind,
            "training_data": False if p.source_anchor else expected.stage == "learning",
        }
        if not p.source_anchor:
            envelope.update(
                metadata,
                actor_parameter_digest=expected.actor_sha256,
                episode_fitness_learning=expected.stage == "learning",
                trajectory_training_data=False,
            )
        else:
            forbidden = {
                "case",
                "stage",
                *_COORDINATES,
                "episode_fitness_learning",
                "trajectory_training_data",
                "actor_parameter_digest",
            }
            if forbidden.intersection(attempt):
                raise OwnEpisodeEvidenceError("generic anchor contains new-family fitness metadata")
        for name, value in {
            **envelope,
            "attempt": index,
            "control_interruptions": 0,
            "gradient_update": False,
            "replay_write": False,
            "stochastic_sampling": False,
        }.items():
            _same(attempt.get(name), value, f"attempt {name}")
        start = _integer(attempt.get("start_sequence"), "attempt first")
        end = _integer(attempt.get("end_sequence"), "attempt last")
        generation = _integer(attempt.get("start_time_ms"), "attempt race start", 1)
        if start <= previous_end or end <= start or generation <= previous_start:
            raise OwnEpisodeEvidenceError("episode race custody is reused or unordered")
        previous_end, previous_start = end, generation
        if generation != reset_starts[index - 1]:
            raise OwnEpisodeEvidenceError("attempt does not match its preceding confirmed reset")
        steps = _integer(attempt.get("steps"), "attempt steps", 1)
        if _integer(attempt.get("control_health_samples"), "control health samples") != steps:
            raise OwnEpisodeEvidenceError("control health does not cover every accepted step")
        interval = attempt.get("max_control_interval_s")
        if not isinstance(interval, (int, float)) or isinstance(interval, bool):
            raise OwnEpisodeEvidenceError("control interval must be a finite real number")
        if interval < 0 or interval > p.control_interruption_threshold_s:
            raise OwnEpisodeEvidenceError("zero interruption count contradicts interval evidence")
        if not {"effective_spawned", "active_timer_progressed"}.issubset(
            set(attempt.get("reset_evidence", []))
        ):
            raise OwnEpisodeEvidenceError("fresh typed race admission missing")
        finish, reason = attempt.get("finish_time_ms"), attempt.get("reason")
        if reason == "finish":
            finish = _integer(finish, "current episode finish", 1)
            if (
                attempt.get("end_race_time_ms") != finish
                or attempt.get("terminated") is not True
                or attempt.get("truncated") is not False
            ):
                raise OwnEpisodeEvidenceError("successful current episode finish is inconsistent")
            times.append(finish)
            scores.append(finish)
        elif (
            reason not in ("stuck", "backward", "timeout", "no_progress")
            or finish is not None
            or type(attempt.get("terminated")) is not bool
            or type(attempt.get("truncated")) is not bool
            or not (attempt["terminated"] or attempt["truncated"])
        ):
            raise OwnEpisodeEvidenceError("invalid/unsafe failure cannot become scored fitness")
        else:
            scores.append(expected.nonfinish_penalty_ms)
        bodies.append(
            {
                k: v
                for k, v in attempt.items()
                if k
                not in {
                    *envelope,
                    "gradient_update",
                    "replay_write",
                    "stochastic_sampling",
                }
            }
        )
    _same(summary.get("attempts"), bodies, "exact raw numeric attempts versus summary")
    _same(summary.get("finish_times_ms"), times, "all current episode finishes")
    _same(summary.get("finish_count"), len(times), "finish count")
    if attempts[0]["start_sequence"] <= pre_native["rows"][-1]["sequence"]:
        raise OwnEpisodeEvidenceError("pre-native gate must precede the actual episode block")
    if reset_starts[-1] <= attempts[-1]["start_time_ms"]:
        raise OwnEpisodeEvidenceError("final reset must follow the last evaluated race")
    _same(custody.get("finish_times_ms"), times, "custody current finish times")
    _same(custody.get("finish_count"), len(times), "custody finish count")
    _same(custody.get("attempts"), expected.count, "custody attempts")
    _same(custody.get("control_interruptions"), 0, "custody interruptions")
    return {
        "attempt_count": expected.count,
        "valid_nonfinishes": expected.count - len(times),
        "finish_times_ms": times,
        "scores_ms": scores,
        "mean_score_ms": float(statistics.mean(scores)),
        "median_score_ms": float(statistics.median(scores)),
        "mean_finish_time_ms": float(statistics.mean(times)) if times else 0.0,
        "median_finish_time_ms": float(statistics.median(times)) if times else 0.0,
        "best_finish_time_ms": min(times) if times else expected.nonfinish_penalty_ms,
        "first_sequence": attempts[0]["start_sequence"],
        "last_sequence": attempts[-1]["end_sequence"],
        "attempt_sha256": [json_digest(a) for a in attempts],
        "protected_files_sha256": json_digest(protected),
        "game_owner": asdict(owner),
        "block": d,
    }


def ordered_blocks(blocks: dict[str, Any], sequence: tuple[str, ...]) -> None:
    """Require exact phase membership, disjoint ordered episodes and shared byte protections."""
    if not sequence or len(set(sequence)) != len(sequence) or set(blocks) != set(sequence):
        raise OwnEpisodeEvidenceError("phase block names/order are not exact")
    previous = -1
    attempts: list[str] = []
    protected, owners = set(), set()
    for role in sequence:
        block = _object(blocks[role], "verified block")
        first, last = (
            _integer(block.get("first_sequence"), "block first"),
            _integer(
                block.get("last_sequence"),
                "block last",
            ),
        )
        if first <= previous or last <= first:
            raise OwnEpisodeEvidenceError("phase blocks overlap, repeat or are out of order")
        previous = last
        values = block.get("attempt_sha256")
        if not isinstance(values, list) or len(values) != block.get("attempt_count"):
            raise OwnEpisodeEvidenceError("verified block attempt hashes/count differ")
        attempts.extend(_sha(value) for value in values)
        protected.add(_sha(block.get("protected_files_sha256")))
        owners.add(json_digest(block.get("game_owner")))
    if len(attempts) != len(set(attempts)) or len(protected) != 1 or len(owners) != 1:
        raise OwnEpisodeEvidenceError("reused episodes, different protections or game owner")
