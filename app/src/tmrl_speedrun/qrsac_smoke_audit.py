"""Fail-closed audit for the bounded production QR-SAC live smoke.

The auditor is intentionally post-hoc and read-only.  It binds the Windows collector
evidence to the WSL learner's clean-stop checkpoint, invokes the same strict resume loader
used by production, and publishes no success artifact until every check has passed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Literal, overload

import numpy as np

from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import (
    PolicyGuardDiagnostics,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    QRSAC_EXPLORATION_BRANCH_KIND,
    QRSAC_NSTEP5_BRANCH_KIND,
    QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
    QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
    QRSAC_SPEED_VNEXT_BRANCH_KIND,
    REFERENCE_PENALTY_BRANCH_KIND,
    TARGET_TRUNCATION_BRANCH_KIND,
    DistributedMigrationBundle,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.nstep import NStepAccumulator

EXPLORATION_BRANCH_KIND = QRSAC_EXPLORATION_BRANCH_KIND
INDEPENDENT_PEDALS_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_independent_pedals_v1"
CRITIC_CALIBRATED_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_critic_calibrated_v1"
ACTOR_CONTROL_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_actor_control_v1"


class QRSACSmokeAuditError(RuntimeError):
    """Raised when production smoke evidence is missing, ambiguous, or inconsistent."""


@dataclass(frozen=True, slots=True)
class SmokeExpectations:
    run_id: str
    lineage_id: str
    identity_sha256: str
    parent_sha256: str
    starting_environment_steps: int
    starting_training_updates: int
    chain_anchor_sha256: str
    new_steps: int = 1500

    def __post_init__(self) -> None:
        if not self.run_id or not self.lineage_id:
            raise ValueError("run and lineage IDs are required")
        _sha256_text(self.identity_sha256, "identity SHA-256")
        _sha256_text(self.parent_sha256, "parent SHA-256")
        _sha256_text(self.chain_anchor_sha256, "chain anchor SHA-256")
        for name, value in (
            ("starting_environment_steps", self.starting_environment_steps),
            ("starting_training_updates", self.starting_training_updates),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if isinstance(self.new_steps, bool) or self.new_steps not in {1500, 5000}:
            raise ValueError(
                "the production QR-SAC smoke must contain exactly 1500 legacy "
                "or 5000 speed-vNext steps"
            )

    @property
    def ending_environment_steps(self) -> int:
        return self.starting_environment_steps + self.new_steps

    @property
    def ending_training_updates(self) -> int:
        return self.starting_training_updates + self.new_steps


@dataclass(frozen=True, slots=True)
class StepEvidence:
    transition_id: int
    episode: int
    reward: float
    reward_components: dict[str, float]
    replay_action: tuple[float, float, float]
    executed_action: tuple[float, float, float]
    terminated: bool
    truncated: bool
    reason: str | None
    previous_sha256: str
    content_sha256: str
    requested_action: tuple[float, float, float] | None = None
    rich_input: tuple[float, float, float] | None = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise QRSACSmokeAuditError(f"could not hash {path}: {exc}") from exc
    return digest.hexdigest()


def _wsl_unc_payload_parts(raw: str) -> tuple[str, ...] | None:
    """Return the Linux-root-relative payload of a WSL UNC path.

    Migration reports are generated on Windows and deliberately retain their immutable source
    checkpoint provenance as ``\\\\wsl.localhost\\DISTRO\\...``.  The smoke auditor runs inside
    that distro, where treating the Windows string as ``Path`` would make it a relative filename.
    Only the two canonical WSL UNC hosts are translated, and traversal is rejected.
    """

    candidate = PureWindowsPath(raw)
    anchor = candidate.anchor.casefold()
    if not (
        anchor.startswith("\\\\wsl.localhost\\")
        or anchor.startswith("\\\\wsl$\\")
    ):
        return None
    parts = tuple(candidate.parts[1:])
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise QRSACSmokeAuditError("migration report WSL source path is unsafe")
    return parts


def _resolve_report_evidence_path(raw: str) -> Path:
    wsl_parts = _wsl_unc_payload_parts(raw)
    if os.name != "nt" and wsl_parts is not None:
        return Path("/", *wsl_parts).resolve()
    return Path(raw).expanduser().resolve()


def _sha256_text(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise QRSACSmokeAuditError(f"{context} must be a SHA-256 digest")
    normalized = value.lower()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise QRSACSmokeAuditError(f"{context} must be a SHA-256 digest")
    return normalized


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise QRSACSmokeAuditError(f"{context} must be a JSON object")
    return dict(value)


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise QRSACSmokeAuditError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _finite(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QRSACSmokeAuditError(f"{context} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise QRSACSmokeAuditError(f"{context} must be a finite number")
    return result


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise QRSACSmokeAuditError(f"{context} must be a boolean")
    return value


def _reject_json_constant(value: str) -> None:
    raise QRSACSmokeAuditError(f"JSON contains forbidden non-finite constant {value}")


def _load_json(path: Path, context: str) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        value = json.loads(text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise QRSACSmokeAuditError(f"could not read {context} {path}: {exc}") from exc
    return _mapping(value, context)


def _same(actual: Any, expected: Any, context: str) -> None:
    if actual != expected:
        raise QRSACSmokeAuditError(
            f"{context} mismatch: expected {expected!r}, observed {actual!r}"
        )


def _audit_frozen_actor_step_kl(value: Any) -> float | None:
    """Validate the learner's no-step sentinel while the actor is frozen.

    The optimizer reports ``0.0`` when an actor step is not due. Aggregate diagnostics remain
    authoritative about whether a step was measured: the smoke separately requires zero applied
    actor updates, zero rollbacks, and a zero step-KL count, then hashes the complete actor and
    actor-optimizer states against the migration bundle. Accepting only null or an exact finite
    zero here avoids mistaking the no-step sentinel for an actor update.
    """

    if value is None:
        return None
    observed = _finite(value, "frozen actor latest step KL sentinel")
    if observed != 0.0:
        raise QRSACSmokeAuditError("frozen actor unexpectedly emitted a nonzero step KL")
    return observed


def _approx(actual: float, expected: float, context: str, *, tolerance: float = 1e-5) -> None:
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise QRSACSmokeAuditError(
            f"{context} mismatch: expected {expected!r}, observed {actual!r}"
        )


def _vector3(value: Any, context: str) -> tuple[float, float, float]:
    mapping = _mapping(value, context)
    if set(mapping) != {"steering", "throttle", "brake"}:
        raise QRSACSmokeAuditError(f"{context} fields are not the canonical action schema")
    result = tuple(
        _finite(mapping[name], f"{context}.{name}")
        for name in (
            "steering",
            "throttle",
            "brake",
        )
    )
    return (result[0], result[1], result[2])


def _rolling_line_digest(lines: Sequence[bytes]) -> str:
    """Digest exact JSONL records with unambiguous lengths and an ordered predecessor."""

    previous = bytes(32)
    for line in lines:
        hasher = hashlib.sha256()
        hasher.update(previous)
        hasher.update(struct.pack(">Q", len(line)))
        hasher.update(line)
        previous = hasher.digest()
    return previous.hex()


def _transition_audit_digest(steps: Sequence[StepEvidence]) -> str:
    hasher = hashlib.sha256()
    for step in steps:
        hasher.update(struct.pack(">Q", step.transition_id))
        hasher.update(bytes.fromhex(step.previous_sha256))
        hasher.update(bytes.fromhex(step.content_sha256))
    return hasher.hexdigest()


class _EventFileSequence(Sequence[dict[str, Any]]):
    """Replay immutable JSONL passes without retaining every nested telemetry event.

    Exact byte and ordered-line digests retain their historical algorithms. Callers
    retain only their smaller verified evidence, not a multi-gigabyte JSON tree.
    """

    def __init__(self, path: Path, *, require_schema_version1: bool = False) -> None:
        self.path = path
        self.require_schema_version1 = require_schema_version1
        self.byte_count = 0
        self.record_count = 0
        hasher = hashlib.sha256()
        previous = bytes(32)
        try:
            with path.open("rb") as stream:
                for line in stream:
                    if not line.endswith(b"\n"):
                        raise QRSACSmokeAuditError(
                            "collector events must be non-empty and newline terminated"
                        )
                    self.record_count += 1
                    self.byte_count += len(line)
                    hasher.update(line)
                    rolling = hashlib.sha256()
                    rolling.update(previous)
                    rolling.update(struct.pack(">Q", len(line)))
                    rolling.update(line)
                    previous = rolling.digest()
        except OSError as exc:
            raise QRSACSmokeAuditError(f"could not read collector events {path}: {exc}") from exc
        if not self.record_count:
            raise QRSACSmokeAuditError(
                "collector events must be non-empty and newline terminated"
            )
        self.sha256 = hasher.hexdigest()
        self.rolling_sha256 = previous.hex()

    def __len__(self) -> int:
        return self.record_count

    def __iter__(self) -> Iterator[dict[str, Any]]:
        count, byte_count = 0, 0
        hasher, previous = hashlib.sha256(), bytes(32)
        try:
            with self.path.open("rb") as stream:
                for number, line in enumerate(stream, start=1):
                    if not line.endswith(b"\n"):
                        raise QRSACSmokeAuditError("collector events changed newline termination")
                    count += 1
                    byte_count += len(line)
                    hasher.update(line)
                    rolling = hashlib.sha256()
                    rolling.update(previous)
                    rolling.update(struct.pack(">Q", len(line)))
                    rolling.update(line)
                    previous = rolling.digest()
                    try:
                        value = json.loads(line, parse_constant=_reject_json_constant)
                    except (UnicodeError, json.JSONDecodeError) as exc:
                        raise QRSACSmokeAuditError(
                            f"collector event line {number} is invalid JSON: {exc}"
                        ) from exc
                    event = _mapping(value, f"collector event line {number}")
                    if self.require_schema_version1:
                        _same(event.get("schema_version"), 1,
                              f"collector event line {number} schema")
                    yield event
        except OSError as exc:
            raise QRSACSmokeAuditError(
                f"could not read collector events {self.path}: {exc}"
            ) from exc
        _same((count, byte_count, hasher.hexdigest(), previous.hex()),
              (self.record_count, self.byte_count, self.sha256, self.rolling_sha256),
              "immutable exact JSONL bytes in every semantic audit pass")

    @overload
    def __getitem__(self, key: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, key: slice) -> Sequence[dict[str, Any]]: ...

    def __getitem__(self, key: int | slice) -> dict[str, Any] | Sequence[dict[str, Any]]:
        if isinstance(key, slice):
            indices = range(*key.indices(len(self)))
            selected = set(indices)
            found = {index: row for index, row in enumerate(self) if index in selected}
            return [found[index] for index in indices]
        wanted = key + len(self) if key < 0 else key
        if not 0 <= wanted < len(self):
            raise IndexError(key)
        found_row: dict[str, Any] | None = None
        for index, row in enumerate(self):
            if index == wanted:
                found_row = row
        if found_row is None:
            raise QRSACSmokeAuditError("collector events changed during replayed audit")
        return found_row


def _read_event_evidence(
    path: Path,
    *,
    expectations: SmokeExpectations,
    replay_action_semantics: str = "legacy_path_v1",
    exact_reset_accounting: bool = False,
    require_rich_input: bool = False,
) -> tuple[list[StepEvidence], dict[str, Any]]:
    if replay_action_semantics not in {"legacy_path_v1", "requested_command_v2"}:
        raise QRSACSmokeAuditError(
            f"unsupported replay action semantics: {replay_action_semantics}"
        )
    events = _EventFileSequence(path, require_schema_version1=True)

    run_starts = [event for event in events if event.get("event") == "run_start"]
    run_ends = [event for event in events if event.get("event") == "run_end"]
    _same(len(run_starts), 1, "run_start count")
    _same(len(run_ends), 1, "run_end count")
    start_metrics = _mapping(run_starts[0].get("metrics"), "run_start metrics")
    _same(start_metrics.get("training_source"), "continued_pure_rl_policy", "training source")
    _same(start_metrics.get("manual_or_demonstration_data"), False, "run data isolation")
    _same(
        start_metrics.get("starting_environment_steps"),
        expectations.starting_environment_steps,
        "run starting environment steps",
    )
    _same(
        start_metrics.get("starting_training_updates"),
        expectations.starting_training_updates,
        "run starting training updates",
    )
    _same(
        start_metrics.get("run_environment_step_budget"), expectations.new_steps, "run step budget"
    )
    _same(
        _sha256_text(start_metrics.get("chain_anchor_sha256"), "event chain anchor"),
        expectations.chain_anchor_sha256.lower(),
        "event chain anchor",
    )
    start_action_semantics = start_metrics.get("replay_action_semantics")
    if replay_action_semantics == "requested_command_v2" or start_action_semantics is not None:
        _same(
            start_action_semantics,
            replay_action_semantics,
            "run replay action semantics",
        )

    step_events = (event for event in events if event.get("event") == "environment_step")
    steps: list[StepEvidence] = []
    previous = expectations.chain_anchor_sha256.lower()
    cumulative_rewards: dict[int, float] = defaultdict(float)
    cumulative_components: dict[int, dict[str, float]] = {}
    component_names: tuple[str, ...] | None = None
    requested_action_events = 0
    replay_action_equals_requested = True
    replay_action_equals_executed = True
    for offset, event in enumerate(step_events, start=1):
        expected_id = expectations.starting_environment_steps + offset
        _same(event.get("step"), expected_id, f"environment event {offset} step")
        metrics = _mapping(event.get("metrics"), f"environment event {offset} metrics")
        _same(metrics.get("environment_step"), expected_id, f"environment event {offset} counter")
        _same(metrics.get("transition_accepted"), True, f"transition {expected_id} acceptance")
        episode = _integer(metrics.get("episode"), f"transition {expected_id} episode", minimum=1)
        step_action_semantics = metrics.get("replay_action_semantics")
        if replay_action_semantics == "requested_command_v2" or step_action_semantics is not None:
            _same(
                step_action_semantics,
                replay_action_semantics,
                f"transition {expected_id} replay action semantics",
            )
        raw_requested_action = metrics.get("requested_action")
        requested_action = (
            None
            if raw_requested_action is None
            else _vector3(
                raw_requested_action,
                f"transition {expected_id} requested action",
            )
        )
        if requested_action is not None:
            requested_action_events += 1
        replay_action = _vector3(
            metrics.get("replay_action"), f"transition {expected_id} replay action"
        )
        executed_action = _vector3(
            metrics.get("executed_action"), f"transition {expected_id} executed action"
        )
        rich_input = None
        if require_rich_input:
            observed_input = _mapping(
                metrics.get("rich_input"), f"transition {expected_id} rich input"
            )
            _same(
                set(observed_input), {"input_steer", "input_gas", "input_brake"},
                f"transition {expected_id} rich input fields",
            )
            rich_input = (
                _finite(observed_input["input_steer"], "rich input steering"),
                _finite(observed_input["input_gas"], "rich input gas"),
                _finite(observed_input["input_brake"], "rich input brake"),
            )
        if requested_action is not None and replay_action != requested_action:
            replay_action_equals_requested = False
        if replay_action != executed_action:
            replay_action_equals_executed = False
        expected_replay_action = (
            requested_action
            if replay_action_semantics == "requested_command_v2"
            else executed_action
        )
        if expected_replay_action is None:
            raise QRSACSmokeAuditError(
                f"transition {expected_id} has no requested action for requested_command_v2"
            )
        if replay_action != expected_replay_action:
            binding = (
                "requested action"
                if replay_action_semantics == "requested_command_v2"
                else "executed action"
            )
            raise QRSACSmokeAuditError(
                f"transition {expected_id} replay action differs from {binding}"
            )
        reward = _finite(metrics.get("step_reward"), f"transition {expected_id} reward")
        raw_components = _mapping(
            metrics.get("step_reward_components"),
            f"transition {expected_id} reward components",
        )
        reward_components = {
            name: _finite(value, f"transition {expected_id} component {name}")
            for name, value in raw_components.items()
        }
        if component_names is None:
            component_names = tuple(reward_components)
            if not component_names:
                raise QRSACSmokeAuditError("reward component schema is empty")
        elif tuple(reward_components) != component_names:
            raise QRSACSmokeAuditError("reward component order/schema changed during smoke")
        _approx(sum(reward_components.values()), reward, f"transition {expected_id} reward sum")
        cumulative_rewards[episode] += reward
        episode_components = cumulative_components.setdefault(
            episode, {name: 0.0 for name in reward_components}
        )
        for name, value in reward_components.items():
            episode_components[name] += value
        _approx(
            _finite(metrics.get("episode_reward"), f"transition {expected_id} episode reward"),
            cumulative_rewards[episode],
            f"transition {expected_id} cumulative episode reward",
        )
        observed_episode_components = _mapping(
            metrics.get("episode_reward_components"),
            f"transition {expected_id} cumulative components",
        )
        if set(observed_episode_components) != set(episode_components):
            raise QRSACSmokeAuditError("cumulative episode reward component schema drifted")
        for name, expected_value in episode_components.items():
            _approx(
                _finite(observed_episode_components[name], f"cumulative component {name}"),
                expected_value,
                f"transition {expected_id} cumulative component {name}",
            )

        transition = _mapping(metrics.get("transition"), f"transition {expected_id} chain")
        _same(transition.get("transition_id"), expected_id, f"transition {expected_id} chain ID")
        predecessor = _sha256_text(
            transition.get("previous_sha256"), f"transition {expected_id} predecessor"
        )
        content = _sha256_text(
            transition.get("content_sha256"), f"transition {expected_id} content digest"
        )
        _same(predecessor, previous, f"transition {expected_id} predecessor")
        previous = content
        terminated = _boolean(metrics.get("terminated"), f"transition {expected_id} terminated")
        truncated = _boolean(metrics.get("truncated"), f"transition {expected_id} truncated")
        if terminated and truncated:
            raise QRSACSmokeAuditError(f"transition {expected_id} is both terminated and truncated")
        raw_reason = metrics.get("reason")
        if raw_reason is not None and (not isinstance(raw_reason, str) or not raw_reason):
            raise QRSACSmokeAuditError(f"transition {expected_id} reason is invalid")
        if (terminated or truncated) != (raw_reason is not None):
            raise QRSACSmokeAuditError(f"transition {expected_id} terminal reason is inconsistent")
        steps.append(
            StepEvidence(
                transition_id=expected_id,
                episode=episode,
                reward=reward,
                reward_components=reward_components,
                replay_action=replay_action,
                executed_action=executed_action,
                terminated=terminated,
                truncated=truncated,
                reason=raw_reason,
                previous_sha256=predecessor,
                content_sha256=content,
                requested_action=requested_action,
                rich_input=rich_input,
            )
        )

    _same(len(steps), expectations.new_steps, "accepted environment-step event count")
    terminal_steps = [step for step in steps if step.terminated or step.truncated]
    episode_events = [event for event in events if event.get("event") == "episode"]
    episode_event_by_step: dict[int, dict[str, Any]] = {}
    for event in episode_events:
        step = _integer(event.get("step"), "episode event step", minimum=1)
        if step in episode_event_by_step:
            raise QRSACSmokeAuditError(f"duplicate episode event at transition {step}")
        episode_event_by_step[step] = _mapping(event.get("metrics"), "episode event metrics")
    for terminal in terminal_steps:
        if terminal.transition_id not in episode_event_by_step:
            raise QRSACSmokeAuditError(
                f"terminal transition {terminal.transition_id} has no episode summary"
            )
        episode_metrics = episode_event_by_step[terminal.transition_id]
        _approx(
            _finite(episode_metrics.get("reward"), "episode summary reward"),
            cumulative_rewards[terminal.episode],
            f"episode {terminal.episode} reward",
        )
        _same(episode_metrics.get("reason"), terminal.reason, "episode terminal reason")
    terminal_ids = {step.transition_id for step in terminal_steps}
    if set(episode_event_by_step) != terminal_ids:
        raise QRSACSmokeAuditError(
            "episode summaries do not correspond exactly to terminal transitions"
        )

    requested: set[tuple[int, str]] = set()
    confirmed: set[tuple[int, str]] = set()
    for event in events:
        if event.get("event") != "reset":
            continue
        metrics = _mapping(event.get("metrics"), "reset event metrics")
        if metrics.get("kind") != "automatic":
            continue
        step = _integer(event.get("step"), "automatic reset step", minimum=1)
        trigger = metrics.get("trigger_reason")
        if not isinstance(trigger, str) or not trigger:
            raise QRSACSmokeAuditError("automatic reset has no trigger reason")
        key = (step, trigger)
        status = metrics.get("status")
        if status == "requested":
            requested.add(key)
        elif status == "confirmed":
            evidence = metrics.get("evidence")
            if not isinstance(evidence, list) or not evidence:
                raise QRSACSmokeAuditError("automatic reset confirmation has no safety evidence")
            confirmed.add(key)
        else:
            raise QRSACSmokeAuditError("automatic reset status is invalid")
    if requested != confirmed:
        raise QRSACSmokeAuditError("automatic reset requests and confirmations do not pair exactly")
    terminal_keys = {
        (step.transition_id, str(step.reason))
        for step in terminal_steps
        if step.transition_id != steps[-1].transition_id
    }
    if terminal_keys != requested:
        raise QRSACSmokeAuditError(
            "production smoke did not prove every non-final terminal through one automatic reset"
        )
    strict_reset_audit = (
        _audit_exact_reset_events(
            events, starting_environment_steps=expectations.starting_environment_steps,
            terminal_keys=terminal_keys,
        ) if exact_reset_accounting else None
    )

    end_metrics = _mapping(run_ends[0].get("metrics"), "run_end metrics")
    _same(end_metrics.get("stopped_reason"), "max_environment_steps", "collector stop reason")
    _same(end_metrics.get("interrupted"), False, "collector interrupted flag")
    _same(end_metrics.get("manual_or_demonstration_data"), False, "collector end data isolation")
    _same(end_metrics.get("run_environment_steps"), expectations.new_steps, "collector run steps")
    _same(
        end_metrics.get("environment_steps"),
        expectations.ending_environment_steps,
        "collector ending steps",
    )
    _same(
        end_metrics.get("last_transition_id"),
        expectations.ending_environment_steps,
        "collector ending transition",
    )
    _same(
        _sha256_text(end_metrics.get("last_transition_sha256"), "collector final transition"),
        previous,
        "collector final transition",
    )
    if (
        end_metrics.get("failure_type") is not None
        or end_metrics.get("failure_message") is not None
    ):
        raise QRSACSmokeAuditError("collector run_end contains a failure")
    if strict_reset_audit is not None:
        strict_reset_audit["ending_automatic_resets"] = _integer(
            end_metrics.get("automatic_resets"), "run_end automatic reset counter",
        )

    return steps, {
        "events": len(events),
        "events_jsonl_bytes": events.byte_count,
        "events_jsonl_sha256": events.sha256,
        "event_record_rolling_sha256": events.rolling_sha256,
        "event_record_digest_algorithm": "sha256(prev32 || uint64_be(length) || exact_line)",
        "environment_steps": len(steps),
        "first_transition_id": steps[0].transition_id,
        "last_transition_id": steps[-1].transition_id,
        "chain_anchor_sha256": expectations.chain_anchor_sha256.lower(),
        "last_transition_sha256": previous,
        "transition_link_audit_sha256": _transition_audit_digest(steps),
        "terminal_transitions": len(terminal_steps),
        "terminal_observation_status": (
            "observed_and_verified"
            if terminal_steps
            else "not_observed_within_bounded_smoke"
        ),
        "automatic_reset_cycles": len(requested),
        "automatic_reset_observation_status": (
            "observed_and_verified"
            if requested
            else "not_observed_within_bounded_smoke"
        ),
        "terminal_reasons": dict(Counter(str(step.reason) for step in terminal_steps)),
        "reward_sum": sum(step.reward for step in steps),
        "reward_component_sums": {
            name: sum(step.reward_components[name] for step in steps)
            for name in (component_names or ())
        },
        "replay_action_semantics": replay_action_semantics,
        "replay_action_binding": (
            "requested_action"
            if replay_action_semantics == "requested_command_v2"
            else "executed_action"
        ),
        "replay_action_binding_verified": True,
        "requested_action_events": requested_action_events,
        "replay_action_equals_requested": (
            replay_action_equals_requested
            if requested_action_events == len(steps)
            else None
        ),
        "replay_action_equals_executed": replay_action_equals_executed,
        "pure_rl": True,
        **({"exact_reset_accounting": strict_reset_audit} if exact_reset_accounting else {}),
    }


def _audit_exact_reset_events(
    events: Sequence[Mapping[str, Any]], *, starting_environment_steps: int,
    terminal_keys: set[tuple[int, str]],
) -> dict[str, Any]:
    """Count the initial restart too: it increments the production automatic counter."""
    requested: set[tuple[str, int, str]] = set()
    confirmed: set[tuple[str, int, str]] = set()
    for event in events:
        if event.get("event") != "reset":
            continue
        metrics = _mapping(event.get("metrics"), "exact reset event metrics")
        kind = metrics.get("kind")
        if kind not in {"automatic", "distributed_continue_initial"}:
            raise QRSACSmokeAuditError("exploration observed an unexpected reset kind")
        step = _integer(event.get("step"), "exact reset event step")
        trigger = metrics.get("trigger_reason")
        if not isinstance(trigger, str) or not trigger:
            raise QRSACSmokeAuditError("exact reset has no trigger reason")
        key = (str(kind), step, trigger)
        status = metrics.get("status")
        if status == "requested":
            if key in requested:
                raise QRSACSmokeAuditError("duplicate reset request")
            requested.add(key)
        elif status == "confirmed":
            if key in confirmed:
                raise QRSACSmokeAuditError("duplicate reset confirmation")
            if key not in requested:
                raise QRSACSmokeAuditError("reset confirmation precedes its request")
            evidence = metrics.get("evidence")
            if not isinstance(evidence, list) or not evidence:
                raise QRSACSmokeAuditError("exact reset confirmation has no safety evidence")
            confirmed.add(key)
        else:
            raise QRSACSmokeAuditError("exact reset status is invalid")
    expected = {("automatic", step, trigger) for step, trigger in terminal_keys}
    expected.add(("distributed_continue_initial", starting_environment_steps, "run_start"))
    _same(requested, expected, "exact requested initial/terminal resets")
    _same(confirmed, expected, "exact confirmed initial/terminal resets")
    return {
        "initial_restart_cycles": 1,
        "terminal_restart_cycles": len(terminal_keys),
        "confirmed_automatic_counter_increments": len(confirmed),
        "duplicate_requests_or_confirmations": 0,
        "unexpected_resets": 0,
    }


def _audit_exploration_reset_counters(
    *, source_counters: Mapping[str, Any], collector_summary: Mapping[str, Any],
    event_audit: Mapping[str, Any],
) -> dict[str, Any]:
    initial = _integer(source_counters.get("automatic_resets"), "source automatic resets")
    run = _mapping(collector_summary.get("summary"), "reset summary counters")
    final = _integer(run.get("automatic_resets"), "final automatic resets")
    reset_audit = _mapping(event_audit.get("exact_reset_accounting"), "exact reset accounting")
    observed = _integer(
        reset_audit.get("confirmed_automatic_counter_increments"), "confirmed reset increments",
    )
    _same(final - initial, observed, "automatic reset counter delta")
    _same(reset_audit.get("ending_automatic_resets"), final, "run_end reset counter")
    return {**reset_audit, "starting_automatic_resets": initial, "automatic_resets_added": observed}


def _expected_n_step_rows(
    steps: Sequence[StepEvidence], *, gamma: float, n_step: int
) -> Iterator[tuple[StepEvidence, float, dict[str, float], int, bool, bool]]:
    for index, first in enumerate(steps):
        window: list[StepEvidence] = []
        for candidate in steps[index : index + n_step]:
            if candidate.episode != first.episode:
                break
            window.append(candidate)
            if candidate.terminated or candidate.truncated:
                break
        if not window:
            raise QRSACSmokeAuditError("n-step reconstruction produced an empty window")
        reward = 0.0
        components = {name: 0.0 for name in first.reward_components}
        discount = 1.0
        for candidate in window:
            reward += discount * candidate.reward
            for name, value in candidate.reward_components.items():
                components[name] += discount * value
            discount *= gamma
        last = window[-1]
        tail_interrupted = len(window) < n_step and not (last.terminated or last.truncated)
        yield (
            first,
            reward,
            components,
            len(window),
            last.terminated,
            last.truncated or tail_interrupted,
        )


def _actor_updates_in_window(
    *, starting_updates: int, ending_updates: int, freeze_boundary: int, interval: int,
) -> int:
    """Count scheduled actor attempts in this window, excluding earlier services."""

    if interval < 1 or ending_updates < starting_updates:
        raise QRSACSmokeAuditError("actor-update window or interval is invalid")

    def through(boundary: int) -> int:
        unfrozen = max(0, boundary - freeze_boundary)
        return (unfrozen + interval - 1) // interval

    return through(ending_updates) - through(starting_updates)


def _collector_state_root_for_audit(
    *, collector_root: Path, collector_state_root: Path | None,
    collector_summary: Mapping[str, Any],
) -> Path:
    """Use the exact attested cloned spool for a resumed collector."""

    if collector_state_root is None:
        return collector_root.expanduser().resolve()
    result = collector_state_root.expanduser().resolve()
    declared = collector_summary.get("collector_state_root")
    if not isinstance(declared, str) or not declared:
        raise QRSACSmokeAuditError("resumed collector state root was not attested")
    if os.name != "nt" and len(declared) >= 3 and declared[1:3] == ":\\":
        declared = "/mnt/" + declared[0].lower() + "/" + declared[3:].replace("\\", "/")
    _same(
        str(Path(declared).expanduser().resolve()), str(result),
        "attested resumed collector state root",
    )
    return result


def _new_replay_indices(source_replay: Mapping[str, Any], new_steps: int) -> list[int]:
    capacity = _integer(source_replay.get("capacity"), "source replay capacity", minimum=1)
    position = _integer(source_replay.get("position"), "source replay position")
    size = _integer(source_replay.get("size"), "source replay size")
    if size < capacity and position != size:
        raise QRSACSmokeAuditError("source replay partial position is inconsistent")
    if position >= capacity and size == capacity:
        raise QRSACSmokeAuditError("source replay full position is inconsistent")
    return [(position + offset) % capacity for offset in range(new_steps)]


def _audit_replay_rows(
    *,
    source_replay: Mapping[str, Any],
    final_replay: Mapping[str, Any],
    steps: Sequence[StepEvidence],
    gamma: float,
    replay_action_semantics: str = "legacy_path_v1",
) -> dict[str, Any]:
    if replay_action_semantics not in {"legacy_path_v1", "requested_command_v2"}:
        raise QRSACSmokeAuditError(
            f"unsupported replay action semantics: {replay_action_semantics}"
        )
    for offset, step in enumerate(steps):
        expected_event_action = (
            step.requested_action
            if replay_action_semantics == "requested_command_v2"
            else step.executed_action
        )
        if expected_event_action is None:
            raise QRSACSmokeAuditError(
                f"event step {offset} has no requested action for requested_command_v2"
            )
        if step.replay_action != expected_event_action:
            binding = (
                "requested action"
                if replay_action_semantics == "requested_command_v2"
                else "executed action"
            )
            raise QRSACSmokeAuditError(
                f"event step {offset} replay action differs from its {binding}"
            )
    new_steps = len(steps)
    source_total = _integer(source_replay.get("total_inserted"), "source replay total")
    final_total = _integer(final_replay.get("total_inserted"), "final replay total")
    _same(final_total, source_total + new_steps, "replay inserted counter")
    capacity = _integer(source_replay.get("capacity"), "source replay capacity", minimum=1)
    _same(final_replay.get("capacity"), capacity, "replay capacity")
    source_position = _integer(source_replay.get("position"), "source replay position")
    expected_position = (source_position + new_steps) % capacity
    _same(final_replay.get("position"), expected_position, "final replay position")
    final_data = _mapping(final_replay.get("data"), "final replay arrays")
    actions = np.asarray(final_data.get("actions"))
    rewards = np.asarray(final_data.get("rewards"))
    terminated = np.asarray(final_data.get("terminated"))
    truncated = np.asarray(final_data.get("truncated"))
    horizons = np.asarray(final_data.get("n_steps"))
    components = np.asarray(final_data.get("reward_components"))
    component_names_raw = final_replay.get("component_names")
    if not isinstance(component_names_raw, (list, tuple)) or not all(
        isinstance(name, str) for name in component_names_raw
    ):
        raise QRSACSmokeAuditError("final replay component names are invalid")
    component_names = tuple(component_names_raw)
    indices = _new_replay_indices(source_replay, new_steps)
    expected_rows = list(_expected_n_step_rows(steps, gamma=gamma, n_step=5))
    for offset, (index, expected) in enumerate(zip(indices, expected_rows, strict=True)):
        first, reward, reward_components, horizon, expected_terminated, expected_truncated = (
            expected
        )
        try:
            action = np.asarray(actions[index], dtype=np.float64)
            observed_reward = float(rewards[index])
            observed_terminated = bool(terminated[index])
            observed_truncated = bool(truncated[index])
            observed_horizon = int(horizons[index])
            observed_components = np.asarray(components[index], dtype=np.float64)
        except (IndexError, TypeError, ValueError) as exc:
            raise QRSACSmokeAuditError(f"new replay row {offset} is invalid") from exc
        if action.shape != (3,) or not np.isfinite(action).all():
            raise QRSACSmokeAuditError(f"new replay row {offset} action is invalid")
        if not np.allclose(action, first.replay_action, rtol=1e-6, atol=1e-6):
            binding = (
                "requested action"
                if replay_action_semantics == "requested_command_v2"
                else "executed action"
            )
            raise QRSACSmokeAuditError(
                f"new replay row {offset} does not contain its {binding} from the event"
            )
        _approx(
            observed_reward, reward, f"new replay row {offset} discounted reward", tolerance=1e-4
        )
        _same(observed_horizon, horizon, f"new replay row {offset} horizon")
        _same(observed_terminated, expected_terminated, f"new replay row {offset} terminated")
        _same(observed_truncated, expected_truncated, f"new replay row {offset} truncated")
        if (
            observed_components.shape != (len(component_names),)
            or not np.isfinite(observed_components).all()
        ):
            raise QRSACSmokeAuditError(f"new replay row {offset} components are invalid")
        for component_index, name in enumerate(component_names):
            _approx(
                float(observed_components[component_index]),
                reward_components[name],
                f"new replay row {offset} component {name}",
                tolerance=1e-4,
            )
    observed_horizons = [int(horizons[index]) for index in indices]
    horizon_counts = Counter(observed_horizons)
    if set(horizon_counts) != {1, 2, 3, 4, 5}:
        raise QRSACSmokeAuditError("new replay rows do not prove every actual horizon 1..5")
    if horizon_counts[5] <= new_steps // 2 or any(
        value < 1 or value > 5 for value in horizon_counts
    ):
        raise QRSACSmokeAuditError("new replay horizon distribution is not majority five/bounded")
    return {
        "source_total_inserted": source_total,
        "final_total_inserted": final_total,
        "new_rows": new_steps,
        "new_physical_indices_first_last": [indices[0], indices[-1]],
        "n_step": 5,
        "horizon_counts": {str(key): horizon_counts[key] for key in range(1, 6)},
        "majority_horizon_5": True,
        "maximum_horizon": max(observed_horizons),
        "discounted_rewards_and_components_exact": True,
        "replay_action_semantics": replay_action_semantics,
        "replay_action_binding": (
            "requested_action"
            if replay_action_semantics == "requested_command_v2"
            else "executed_action"
        ),
        "replay_actions_match_event_replay_actions": True,
        "replay_actions_match_executed_events": all(
            first.replay_action == first.executed_action for first in steps
        ),
        "replay_actions_match_requested_events": (
            None
            if any(first.requested_action is None for first in steps)
            else all(first.replay_action == first.requested_action for first in steps)
        ),
    }


def _audit_retained_replay(
    *, source_replay: Mapping[str, Any], final_replay: Mapping[str, Any], new_steps: int,
) -> dict[str, Any]:
    """Prove that inserting new rows did not silently erase retained valid rows."""
    capacity = _integer(source_replay.get("capacity"), "retained replay capacity", minimum=1)
    size = _integer(source_replay.get("size"), "retained replay size")
    if size > capacity or new_steps > capacity:
        raise QRSACSmokeAuditError("retained replay size/window exceeds capacity")
    _same(final_replay.get("size"), min(capacity, size + new_steps), "retained final size")
    source_data = _mapping(source_replay.get("data"), "retained source replay arrays")
    final_data = _mapping(final_replay.get("data"), "retained final replay arrays")
    _same(set(final_data), set(source_data), "retained replay array fields")
    overwritten = set(_new_replay_indices(source_replay, new_steps))
    retained_indices = [index for index in range(size) if index not in overwritten]
    for name, value in source_data.items():
        before, after = np.asarray(value), np.asarray(final_data[name])
        if before.ndim < 1 or after.ndim != before.ndim:
            raise QRSACSmokeAuditError(f"retained replay {name} array rank is invalid")
        _same(before.shape[0], size, f"retained replay {name} starting length")
        _same(after.shape[0], min(capacity, size + new_steps), f"retained replay {name} length")
        _same(after.shape[1:], before.shape[1:], f"retained replay {name} row shape")
        _same(after.dtype, before.dtype, f"retained replay {name} dtype")
        if not np.array_equal(before[retained_indices], after[retained_indices]):
            raise QRSACSmokeAuditError(f"retained replay {name} valid rows changed")
    return {
        "starting_size": size, "ending_size": min(capacity, size + new_steps),
        "valid_prior_rows_preserved": len(retained_indices),
        "prior_valid_rows_outside_insert_window_unchanged": True,
    }


def _audit_exploration_report(
    report: Mapping[str, Any], *, bundle: DistributedMigrationBundle,
    config_sha256: str, bundle_sha256: str, expectations: SmokeExpectations,
) -> None:
    from tmrl_speedrun.qrsac_exploration_migration import (
        INITIAL_ALPHA,
        validate_qrsac_exploration_bundle,
    )

    validate_qrsac_exploration_bundle(bundle)
    for name, value in (
        ("schema_version", 1), ("kind", EXPLORATION_BRANCH_KIND),
        ("pure_rl", True), ("manual_or_demonstration_data", False),
        ("source_checkpoint_sha256", expectations.parent_sha256.lower()),
        ("target_config_sha256", config_sha256),
        ("target_continuation_identity_sha256", expectations.identity_sha256.lower()),
        ("target_lineage_id", expectations.lineage_id),
        ("bundle_sha256", bundle_sha256), ("initial_alpha", INITIAL_ALPHA),
        ("actor_preserved_exactly", True), ("critics_and_targets_preserved_exactly", True),
        ("critic_optimizer_preserved_exactly", True),
        ("main_and_protected_replay_preserved_exactly", True),
        ("branch", bundle.provenance["branch"]), ("integrity", bundle.integrity),
        ("source_unchanged", True), ("live_launch_performed", False),
    ):
        _same(report.get(name), value, f"exploration migration report {name}")
    replay = _mapping(bundle.migrated_checkpoint.get("replay"), "exploration initial replay")
    _same(replay.get("size"), 5000, "exploration retained replay size")
    _same(replay.get("position"), 5000, "exploration retained replay position")


def _audit_exploration_guard_counters(
    *, learner: Mapping[str, Any], source: PolicyGuardDiagnostics,
    scheduled_attempts: int, new_steps: int, maximum_step_kl: float,
) -> dict[str, int | float | None]:
    """Keep rejected attempted KL diagnostic while enforcing the accepted cap."""
    applied = _integer(learner.get("policy_guard_actor_updates_applied"), "actor applied")
    rollbacks = _integer(learner.get("policy_guard_actor_update_rollbacks"), "actor rollbacks")
    accepted = _integer(learner.get("policy_guard_accepted_step_kl_count"), "accepted KL count")
    applied_delta = applied - source.actor_updates_applied
    rollback_delta = rollbacks - source.actor_update_rollbacks
    accepted_delta = accepted - source.accepted_step_kl_count
    if min(applied_delta, rollback_delta, accepted_delta) < 0:
        raise QRSACSmokeAuditError("exploration policy counters regressed")
    _same(applied_delta + rollback_delta, scheduled_attempts, "scheduled actor attempts")
    _same(accepted_delta, applied_delta, "accepted actor KL evidence count")
    _same(
        learner.get("policy_guard_accepted_evidence_start_applied"),
        source.accepted_evidence_start_applied, "accepted KL evidence boundary",
    )
    _same(
        learner.get("policy_guard_actor_updates_skipped"),
        source.actor_updates_skipped + new_steps - applied_delta, "actor skipped updates",
    )
    _same(
        learner.get("policy_guard_actor_step_kl_count"),
        source.actor_step_kl_count + scheduled_attempts, "finite attempted actor KL count",
    )
    accepted_max = learner.get("policy_guard_accepted_step_kl_max")
    if accepted:
        accepted_max = _finite(accepted_max, "accepted actor step KL maximum")
        if not 0 <= accepted_max <= maximum_step_kl:
            raise QRSACSmokeAuditError("accepted actor step KL exceeded its production guard")
    elif accepted_max is not None:
        raise QRSACSmokeAuditError("empty accepted actor KL maximum is not null")
    if scheduled_attempts and not applied_delta:
        raise QRSACSmokeAuditError("exploration actor applied no safe update after unfreeze")
    return {
        "scheduled_attempts": scheduled_attempts, "accepted_updates": applied_delta,
        "rolled_back_attempts": rollback_delta, "accepted_step_kl_max": accepted_max,
    }


def _tensor_tree_audit(value: Any, context: str) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise QRSACSmokeAuditError("PyTorch is required for checkpoint tensor audit") from exc
    tensors: list[Any] = []

    def visit(item: Any) -> None:
        if torch.is_tensor(item):
            tensors.append(item)
        elif isinstance(item, Mapping):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    if not tensors:
        raise QRSACSmokeAuditError(f"{context} contains no tensors")
    for tensor in tensors:
        if not bool(torch.isfinite(tensor).all().item()):
            raise QRSACSmokeAuditError(f"{context} contains a non-finite tensor")
    return {
        "tensor_count": len(tensors),
        "element_count": sum(int(tensor.numel()) for tensor in tensors),
        "serialized_devices_after_cpu_strict_load": sorted(
            {str(tensor.device) for tensor in tensors}
        ),
        "finite": True,
    }


def _audit_gpu(ready_gpu: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "backend": "rocm",
        "cuda_api_available": True,
        "device_index": 0,
        "architecture": "gfx1100",
        "parameter_devices": ["cuda:0"],
        "update_generator_device": "cuda:0",
        "probe_device": "cuda:0",
        "probe_result": 1240.0,
        "silent_cpu_fallback": False,
    }
    for name, value in expected.items():
        _same(ready_gpu.get(name), value, f"ready GPU {name}")
    device_name = ready_gpu.get("device_name")
    if not isinstance(device_name, str) or "7900 XTX" not in device_name:
        raise QRSACSmokeAuditError("ready GPU is not the RX 7900 XTX")
    if _integer(ready_gpu.get("allocated_bytes"), "ready allocated GPU bytes", minimum=1) <= 0:
        raise QRSACSmokeAuditError("ready GPU attestation has no accelerator allocation")
    try:
        import torch
    except ImportError as exc:
        raise QRSACSmokeAuditError("ROCm PyTorch is required to run the smoke auditor") from exc
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise QRSACSmokeAuditError("smoke auditor is not executing under ROCm PyTorch")
    name = str(torch.cuda.get_device_name(0))
    architecture = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""))
    if "7900 XTX" not in name or architecture != "gfx1100":
        raise QRSACSmokeAuditError("auditor ROCm device is not RX 7900 XTX/gfx1100")
    probe = torch.arange(16, device="cuda:0", dtype=torch.float32)
    result = (probe * probe).sum()
    torch.cuda.synchronize()
    if str(result.device) != "cuda:0" or float(result.item()) != 1240.0:
        raise QRSACSmokeAuditError("auditor native ROCm tensor probe failed")
    return {
        "backend": "rocm",
        "torch_version": str(torch.__version__),
        "hip_version": str(torch.version.hip),
        "device_name": name,
        "architecture": architecture,
        "auditor_probe_device": str(result.device),
        "auditor_probe_result": float(result.item()),
        "production_parameter_devices": list(ready_gpu["parameter_devices"]),
        "production_update_generator_device": ready_gpu["update_generator_device"],
        "silent_cpu_fallback": False,
    }


def _audit_transport(
    metrics: Mapping[str, Any], *, end: int, transitions: int, context: str
) -> None:
    for name, expected_value in (
        ("healthy", True),
        ("cleanly_stopped", True),
        ("connected", False),
        ("worker_failure_type", None),
        ("queue_depth", 0),
        ("inflight", 0),
        ("transport_accepted_lag", 0),
        ("transport_checkpoint_lag", 0),
        ("spool_accepted_through", end),
        ("spool_checkpointed_through", end),
        ("transitions_sent", transitions),
        ("acknowledgements", transitions),
    ):
        _same(metrics.get(name), expected_value, f"{context} {name}")


def _audit_collector_summary(
    summary: Mapping[str, Any], *, expectations: SmokeExpectations, final_chain: str
) -> dict[str, Any]:
    _same(summary.get("schema_version"), 1, "collector summary schema")
    _same(summary.get("ok"), True, "collector summary status")
    _same(summary.get("pure_rl"), True, "collector pure-RL flag")
    _same(summary.get("manual_or_demonstration_data"), False, "collector data isolation")
    _same(summary.get("run_id"), expectations.run_id, "collector run ID")
    _same(summary.get("lineage_id"), expectations.lineage_id, "collector lineage ID")
    _same(
        summary.get("distributed_identity_sha256"),
        expectations.identity_sha256.lower(),
        "collector identity",
    )
    _same(
        summary.get("parent_checkpoint_sha256"),
        expectations.parent_sha256.lower(),
        "collector parent",
    )
    run = _mapping(summary.get("summary"), "collector summary counters")
    for name, expected_value in (
        ("stopped_reason", "max_environment_steps"),
        ("interrupted", False),
        ("starting_environment_steps", expectations.starting_environment_steps),
        ("learner_training_updates_at_start", expectations.starting_training_updates),
        ("run_environment_steps", expectations.new_steps),
        ("attempted_environment_steps", expectations.new_steps),
        ("environment_steps", expectations.ending_environment_steps),
        ("first_transition_id", expectations.starting_environment_steps + 1),
        ("last_transition_id", expectations.ending_environment_steps),
        ("last_transition_sha256", final_chain),
    ):
        _same(run.get(name), expected_value, f"collector summary {name}")
    transport = _mapping(summary.get("collector_transport"), "collector final transport")
    _audit_transport(
        transport,
        end=expectations.ending_environment_steps,
        transitions=expectations.new_steps,
        context="collector transport",
    )
    run_transport = _mapping(run.get("transport"), "collector run transport")
    _audit_transport(
        run_transport,
        end=expectations.ending_environment_steps,
        transitions=expectations.new_steps,
        context="collector run transport",
    )
    policy = _mapping(summary.get("collector_policy"), "collector final policy")
    _same(policy.get("ready"), True, "collector policy ready")
    _same(policy.get("healthy"), True, "collector policy healthy")
    _same(policy.get("failure_type"), None, "collector policy failure_type")
    _integer(policy.get("actor_revision"), "collector actor revision")
    _integer(policy.get("sample_count"), "collector policy sample count", minimum=1)
    neutral = _mapping(summary.get("immediate_neutral_proof"), "immediate neutral proof")
    _same(neutral.get("ok"), True, "neutral proof status")
    if _integer(neutral.get("frames"), "neutral proof frames", minimum=8) < 8:
        raise QRSACSmokeAuditError("neutral proof has fewer than eight frames")
    for name in ("max_abs_steer", "max_gas", "max_brake"):
        _same(_finite(neutral.get(name), f"neutral proof {name}"), 0.0, f"neutral proof {name}")
    return {
        "clean_stop": True,
        "drained": True,
        "immediate_neutral": True,
        "frames_neutral": neutral["frames"],
        "episodes_started": run.get("episodes_started"),
        "episodes_completed": run.get("episodes_completed"),
        "automatic_resets": run.get("automatic_resets"),
        "finishes": run.get("finishes"),
    }


def _audit_empty_manifest(
    manifest: Mapping[str, Any], *, role: str, expectations: SmokeExpectations, final_chain: str
) -> dict[str, Any]:
    expected_kind = "collector_spool" if role == "collector" else "learner_journal"
    _same(manifest.get("schema_version"), 1, f"{role} durable manifest schema")
    _same(manifest.get("kind"), expected_kind, f"{role} durable manifest kind")
    _same(
        manifest.get("base_transition_id"),
        expectations.ending_environment_steps + 1,
        f"{role} durable base transition",
    )
    _same(
        manifest.get("checkpointed_through"),
        expectations.ending_environment_steps,
        f"{role} durable checkpoint",
    )
    _same(manifest.get("chain_anchor_sha256"), final_chain, f"{role} durable chain anchor")
    hello = _mapping(manifest.get("hello"), f"{role} durable hello")
    _same(hello.get("role"), role, f"{role} hello role")
    _same(hello.get("run_id"), expectations.run_id, f"{role} hello run")
    _same(hello.get("lineage_id"), expectations.lineage_id, f"{role} hello lineage")
    _same(
        hello.get("continuation_identity_sha256"),
        expectations.identity_sha256.lower(),
        f"{role} hello identity",
    )
    _same(
        hello.get("parent_checkpoint_sha256"),
        expectations.parent_sha256.lower(),
        f"{role} hello parent",
    )
    return {
        "kind": expected_kind,
        "base_transition_id": manifest["base_transition_id"],
        "checkpointed_through": manifest["checkpointed_through"],
        "chain_anchor_sha256": manifest["chain_anchor_sha256"],
        "empty_clean_tail": True,
    }


@contextmanager
def _project_working_directory(config_path: Path) -> Iterator[None]:
    previous = Path.cwd()
    project_root = config_path.parent.parent
    os.chdir(project_root)
    try:
        yield
    finally:
        os.chdir(previous)


def _actor_control_gate_path(raw: str, checkpoint_root: Path) -> Path:
    """Map WSL-generated POSIX metadata only through the exact supplied UNC root."""
    if os.name == "nt" and raw.startswith("/"):
        root_parts = _wsl_unc_payload_parts(str(checkpoint_root))
        parts = tuple(raw.split("/")[1:])
        if root_parts is None or not parts or any(part in {"", ".", ".."} for part in parts):
            raise QRSACSmokeAuditError("evaluation gate POSIX path has no verified WSL root")
        _same(parts[:-1], root_parts, "evaluation gate exact WSL checkpoint directory")
        return checkpoint_root / parts[-1]
    if not Path(raw).is_absolute():
        raise QRSACSmokeAuditError("evaluation gate path must be absolute")
    return Path(raw).resolve()


def _audit_actor_control_evaluation_gates(
    *, config_path: Path, config: ProjectConfig, bundle: DistributedMigrationBundle,
    bundle_path: Path, bundle_sha256: str, checkpoint_root: Path,
    learner_summary: Mapping[str, Any], ready: Mapping[str, Any],
    migrated: Mapping[str, Any], final_payload: Mapping[str, Any],
    final_chain: str, expectations: SmokeExpectations,
) -> tuple[dict[str, Any], dict[str, Path], dict[str, str]]:
    """Bind two real play-only gate artifacts, never relabel ordinary initial/final files.

    The 5000 gate precedes clean-stop n-step flushing. Its full learner must match
    the final checkpoint, but replay/pending-tail core hashes need not be identical.
    """
    _same(
        config.checkpoint.evaluation_gate_relative_steps, (0, 5000), "actor-control gate schedule"
    )
    raw_gates = learner_summary.get("evaluation_gates")
    if not isinstance(raw_gates, list) or len(raw_gates) != 2:
        raise QRSACSmokeAuditError("actor-control requires exactly two evaluation gates")
    expected_fields = {
        "relative_environment_steps", "environment_steps", "training_updates", "path", "sha256",
        "bytes",
    }
    migrated_learner = _mapping(migrated.get("learner"), "gate migration learner")
    final_learner = _mapping(final_payload.get("learner"), "gate final learner")
    initial_watermark = _mapping(ready.get("initial_checkpoint"), "gate ready watermark")
    reference = _mapping(
        _mapping(migrated_learner.get("policy_guard"), "gate migration guard").get(
            "reference_actor"
        ),
        "gate migration fixed reference",
    )
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    proofs: list[dict[str, Any]] = []
    expected: Any
    expected_diagnostics: dict[str, Any]
    for expected_relative, raw in zip((0, 5000), raw_gates, strict=True):
        gate = _mapping(raw, "actor-control evaluation gate metadata")
        _same(set(gate), expected_fields, "actor-control evaluation gate metadata fields")
        relative = _integer(gate["relative_environment_steps"], "evaluation gate relative steps")
        _same(relative, expected_relative, "actor-control ordered unique evaluation gate steps")
        environment_steps = expectations.starting_environment_steps + relative
        training_updates = expectations.starting_training_updates + relative
        for name, expected in (
            ("environment_steps", environment_steps), ("training_updates", training_updates),
        ):
            _same(
                _integer(gate[name], f"gate {relative} {name}"), expected, f"gate {relative} {name}"
            )
        raw_path = gate["path"]
        if not isinstance(raw_path, str) or not raw_path:
            raise QRSACSmokeAuditError("evaluation gate path must be a nonempty string")
        path = _actor_control_gate_path(raw_path, checkpoint_root)
        if path.parent != checkpoint_root or path in paths.values():
            raise QRSACSmokeAuditError("evaluation gate path is outside root or duplicated")
        expected_filename = (
            f"evaluation-gate-rel-{relative:06d}-"
            f"env-{environment_steps:012d}-upd-{training_updates:012d}.pt"
        )
        _same(path.name, expected_filename, f"gate {relative} real checkpoint filename")
        if not path.is_file():
            raise QRSACSmokeAuditError(f"evaluation gate checkpoint is missing: {path}")
        size = _integer(gate["bytes"], "evaluation gate checkpoint bytes", minimum=1)
        _same(path.stat().st_size, size, f"gate {relative} checkpoint bytes")
        digest = _sha256_text(gate["sha256"], "evaluation gate checkpoint SHA-256")
        _same(file_sha256(path), digest, f"gate {relative} checkpoint SHA-256")
        with _project_working_directory(config_path):
            loaded = load_distributed_evaluation_checkpoint(
                path, expected_checkpoint_sha256=digest, config=config, bundle=bundle,
                bundle_path=bundle_path, expected_parent_sha256=expectations.parent_sha256,
                expected_distributed_identity_sha256=expectations.identity_sha256,
                run_id=expectations.run_id, lineage_id=expectations.lineage_id,
            )
        _same(loaded.source_sha256, digest, f"gate {relative} strict source SHA-256")
        _same(loaded.source_path, path, f"gate {relative} strict source path")
        _same(
            loaded.environment_steps, environment_steps, f"gate {relative} strict environment steps"
        )
        _same(loaded.training_updates, training_updates, f"gate {relative} strict training updates")
        _same(
            loaded.clean_stop_reason, "evaluation_gate_snapshot", "gate is play-only, not resumable"
        )
        chain = expectations.chain_anchor_sha256.lower() if relative == 0 else final_chain
        _same(loaded.transition_sha256, chain, f"gate {relative} strict transition chain")
        payload = _mapping(loaded.payload, f"gate {relative} strict payload")
        _same(_integer(payload.get("schema_version"), "evaluation gate schema"), 2, "gate schema")
        _same(payload.get("kind"), "distributed_evaluation_gate", "actual evaluation gate kind")
        runtime = _mapping(payload.get("distributed_runtime"), "evaluation gate runtime")
        for name, expected in (
            ("schema_version", 2), ("run_id", expectations.run_id),
            ("lineage_id", expectations.lineage_id), ("migration_bundle_sha256", bundle_sha256),
            ("parent_checkpoint_sha256", expectations.parent_sha256.lower()),
            ("transition_id", environment_steps), ("transition_sha256", chain),
            ("resume_eligible", False), ("clean_stop_reason", None), ("service_generation", 0),
        ):
            value = runtime.get(name)
            if isinstance(expected, bool):
                value = _boolean(value, f"gate runtime {name}")
            elif isinstance(expected, int):
                value = _integer(value, f"gate runtime {name}")
            _same(value, expected, f"gate {relative} runtime {name}")
        _same(
            _mapping(payload.get("continuation_identity"), "evaluation gate identity").get(
                "sha256"
            ),
            expectations.identity_sha256.lower(), f"gate {relative} identity",
        )
        status = _mapping(payload.get("status"), "evaluation gate status")
        _same(status.get("stopped_reason"), None, "evaluation gate stop reason")
        _same(_boolean(status.get("interrupted"), "evaluation gate interrupted"), False,
              "evaluation gate interruption")
        learner = _mapping(payload.get("learner"), "evaluation gate learner")
        guard = _mapping(learner.get("policy_guard"), "evaluation gate guard")
        _same(state_digest(guard.get("reference_actor")), state_digest(reference),
              f"gate {relative} fixed baseline reference")
        if relative == 0:
            for name in (
                "actor", "actor_optimizer", "policy_guard", "critic", "target_critic",
                "critic_optimizer", "log_alpha", "alpha_optimizer", "config", "seed", "updates",
                "numpy_random_state", "python_random_state", "torch_random_state",
            ):
                _same(state_digest(learner.get(name)), state_digest(migrated_learner.get(name)),
                      f"initial evaluation gate exact migrated {name}")
            for name, expected in (
                ("environment_steps", environment_steps), ("training_updates", training_updates),
                ("checkpointed_transition_sha256", chain),
            ):
                _same(initial_watermark.get(name), expected, f"gate initial ready {name}")
            expected_payload = migrated
            expected_diagnostics = PolicyGuardDiagnostics().to_state_dict()
            for name in (
                "replay", "protected_success_replay", "achievements", "normalization",
                "environment_state",
            ):
                _same(state_digest(payload.get(name)), state_digest(migrated.get(name)),
                      f"initial evaluation gate exact migrated {name}")
            source_nstep = _mapping(migrated.get("n_step_accumulator"), "gate source n-step state")
            _same(source_nstep.get("pending"), [], "initial gate source n-step pending tail")
            initial_replay = _mapping(migrated.get("replay"), "gate source replay")
            component_names = initial_replay.get("component_names")
            if not isinstance(component_names, (tuple, list)):
                raise QRSACSmokeAuditError("initial gate reward component names are missing")
            fresh_nstep = NStepAccumulator(
                n_step=config.algorithm.n_step, gamma=config.algorithm.gamma,
                observation_dim=_integer(migrated_learner.get("observation_dim"),
                                         "gate observation dimension", minimum=1),
                action_dim=_integer(migrated_learner.get("action_dim"),
                                    "gate action dimension", minimum=1),
                component_names=tuple(component_names),
            ).state_dict()
            _same(state_digest(payload.get("n_step_accumulator")), state_digest(fresh_nstep),
                  "initial evaluation gate exact fresh temporal n-step boundary")
        else:
            _same(
                state_digest(learner), state_digest(final_learner), "final gate full learner state"
            )
            expected_payload = final_payload
            expected_diagnostics = _mapping(
                _mapping(final_payload.get("distributed_runtime"), "gate final runtime").get(
                    "policy_guard_diagnostics"
                ),
                "gate final live diagnostics",
            )
        _same(state_digest(payload.get("counters")), state_digest(expected_payload.get("counters")),
              f"gate {relative} complete normal counters")
        _same(
            state_digest(runtime.get("policy_guard_diagnostics")),
            state_digest(expected_diagnostics),
            f"gate {relative} live diagnostics",
        )
        key = f"evaluation_gate_{relative:06d}"
        paths[key], hashes[key] = path, digest
        proofs.append({
            **gate, "strict_play_only_loader": True, "resume_eligible": False,
            "checkpoint_kind": "distributed_evaluation_gate",
            "learner_sha256": state_digest(learner),
            "actor_sha256": state_digest(learner.get("actor")),
            "actor_optimizer_sha256": state_digest(learner.get("actor_optimizer")),
            "fixed_reference_actor_sha256": state_digest(guard.get("reference_actor")),
            "core_state_sha256": loaded.core_state_sha256,
        })
    return {
        "relative_steps": [0, 5000], "artifacts": proofs,
        "initial_prepared_actor_and_adam_exact": True, "final_learner_exact": True,
        "initial_fresh_temporal_n_step_boundary": True,
        "historical_checkpoints_relabelled": False, "ordinary_initial_checkpoint_used": False,
        "final_core_equality_not_required_due_to_pending_tail": True,
    }, paths, hashes


def audit_qrsac_live_smoke(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    collector_root: Path,
    learner_root: Path,
    expectations: SmokeExpectations,
    collector_state_root: Path | None = None,
    starting_checkpoint_path: Path | None = None,
    expected_starting_checkpoint_sha256: str | None = None,
    expected_branch_kind: str | None = None,
) -> dict[str, Any]:
    """Return a complete success report, or raise without writing an audit artifact."""

    if (
        type(expectations) is not SmokeExpectations
        or isinstance(expectations.new_steps, bool)
        or not isinstance(expectations.new_steps, int)
        or expectations.new_steps not in {1500, 5000}
    ):
        raise QRSACSmokeAuditError("production smoke requires exact historical smoke expectations")
    return _audit_qrsac_live_window(
        config_path=config_path, expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path, expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        collector_root=collector_root, learner_root=learner_root, expectations=expectations,
        collector_state_root=collector_state_root,
        starting_checkpoint_path=starting_checkpoint_path,
        expected_starting_checkpoint_sha256=expected_starting_checkpoint_sha256,
        expected_branch_kind=expected_branch_kind, window_kind="validation_smoke",
    )


def _audit_qrsac_live_window(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    collector_root: Path,
    learner_root: Path,
    expectations: SmokeExpectations,
    collector_state_root: Path | None = None,
    starting_checkpoint_path: Path | None = None,
    expected_starting_checkpoint_sha256: str | None = None,
    expected_branch_kind: str | None = None,
    window_kind: Literal[
        "validation_smoke", "independent_pedals_learning_dose_probe_v1",
        "independent_pedals_long_learning_validation_v1",
        "reference_penalty_learning_validation_v1",
        "target_truncation_learning_validation_v1",
        "target_truncation_midpoint_validation_v1",
    ],
) -> dict[str, Any]:
    """Reuse the authenticated pipeline with an explicit, fixed versioned window contract."""

    if window_kind not in {
        "validation_smoke", "independent_pedals_learning_dose_probe_v1",
        "independent_pedals_long_learning_validation_v1",
        "reference_penalty_learning_validation_v1",
        "target_truncation_learning_validation_v1",
        "target_truncation_midpoint_validation_v1",
    }:
        raise QRSACSmokeAuditError("unsupported explicit audit window contract")
    learning_dose = window_kind == "independent_pedals_learning_dose_probe_v1"
    long_learning = window_kind == "independent_pedals_long_learning_validation_v1"
    reference_penalty = window_kind == "reference_penalty_learning_validation_v1"
    target_midpoint = window_kind == "target_truncation_midpoint_validation_v1"
    target_truncation = (
        window_kind == "target_truncation_learning_validation_v1" or target_midpoint
    )
    reference_kind = REFERENCE_PENALTY_BRANCH_KIND
    if target_truncation:
        from tmrl_speedrun.qrsac_target_truncation_learning_validation_audit import (
            _LEARNING_CONTRACT,
            _MIDPOINT_CONTRACT,
            _assert_target_expectations,
        )

        target_contract = _MIDPOINT_CONTRACT if target_midpoint else _LEARNING_CONTRACT
        _assert_target_expectations(expectations, contract=target_contract)
        if (
            expected_branch_kind != TARGET_TRUNCATION_BRANCH_KIND
            or starting_checkpoint_path is not None
            or expected_starting_checkpoint_sha256 is not None
        ):
            raise QRSACSmokeAuditError("target-truncation requires its preserved-state migration")
    elif reference_penalty:
        from tmrl_speedrun.qrsac_reference_penalty_learning_validation_audit import (
            _assert_reference_expectations,
        )
        _assert_reference_expectations(expectations)
        if expected_branch_kind != reference_kind or starting_checkpoint_path is not None or (
            expected_starting_checkpoint_sha256 is not None
        ):
            raise QRSACSmokeAuditError("reference-penalty requires its preserved-state migration")
    elif long_learning:
        from tmrl_speedrun.qrsac_independent_pedals_long_learning_validation_audit import (
            LongLearningExpectations,
            _assert_long_learning_source,
        )

        if (
            type(expectations) is not LongLearningExpectations
            or expected_branch_kind != INDEPENDENT_PEDALS_BRANCH_KIND
            or starting_checkpoint_path is None
            or expected_starting_checkpoint_sha256 is None
        ):
            raise QRSACSmokeAuditError(
                "long-learning validation requires its exact full-resume contract"
            )
        _assert_long_learning_source(expectations, expected_starting_checkpoint_sha256)
    elif learning_dose:
        from tmrl_speedrun.qrsac_independent_pedals_learning_dose_audit import (
            LearningDoseExpectations,
            _assert_probe_source,
        )

        if (
            type(expectations) is not LearningDoseExpectations
            or expectations.new_steps != 2000
            or expected_branch_kind != INDEPENDENT_PEDALS_BRANCH_KIND
            or starting_checkpoint_path is None
            or expected_starting_checkpoint_sha256 is None
        ):
            raise QRSACSmokeAuditError(
                "learning-dose probe requires its exact full-resume contract"
            )
        assert expected_starting_checkpoint_sha256 is not None
        _assert_probe_source(expectations, expected_starting_checkpoint_sha256)
    elif (
        type(expectations) is not SmokeExpectations
        or isinstance(expectations.new_steps, bool)
        or not isinstance(expectations.new_steps, int)
        or expectations.new_steps not in {1500, 5000}
    ):
        raise QRSACSmokeAuditError("production smoke requires exact historical smoke expectations")

    config_path = config_path.expanduser().resolve()
    bundle_path = bundle_path.expanduser().resolve()
    migration_report_path = migration_report_path.expanduser().resolve()
    collector_root = collector_root.expanduser().resolve()
    learner_root = learner_root.expanduser().resolve()
    if (starting_checkpoint_path is None) != (expected_starting_checkpoint_sha256 is None):
        raise QRSACSmokeAuditError(
            "starting checkpoint path and expected SHA-256 are required together"
        )
    resolved_starting_checkpoint = (
        None
        if starting_checkpoint_path is None
        else starting_checkpoint_path.expanduser().resolve()
    )
    starting_checkpoint_sha256 = (
        None
        if expected_starting_checkpoint_sha256 is None
        else _sha256_text(
            expected_starting_checkpoint_sha256,
            "expected starting checkpoint SHA-256",
        )
    )
    expected_hashes = {
        config_path: _sha256_text(expected_config_sha256, "expected config SHA-256"),
        bundle_path: _sha256_text(expected_bundle_sha256, "expected bundle SHA-256"),
        migration_report_path: _sha256_text(
            expected_migration_report_sha256, "expected migration report SHA-256"
        ),
    }
    hashes_before = {path: file_sha256(path) for path in expected_hashes}
    for path, expected_digest in expected_hashes.items():
        _same(hashes_before[path], expected_digest, f"immutable input {path} SHA-256")

    config: ProjectConfig = load_config(config_path)
    if expected_branch_kind not in {
        None, EXPLORATION_BRANCH_KIND, INDEPENDENT_PEDALS_BRANCH_KIND,
        CRITIC_CALIBRATED_BRANCH_KIND, ACTOR_CONTROL_BRANCH_KIND,
        reference_kind if reference_penalty else None,
        TARGET_TRUNCATION_BRANCH_KIND if target_truncation else None,
    }:
        raise QRSACSmokeAuditError("unsupported explicit smoke branch kind")
    exploration = expected_branch_kind == EXPLORATION_BRANCH_KIND
    independent_pedals = expected_branch_kind == INDEPENDENT_PEDALS_BRANCH_KIND
    critic_calibrated = expected_branch_kind == CRITIC_CALIBRATED_BRANCH_KIND
    actor_control = expected_branch_kind == ACTOR_CONTROL_BRANCH_KIND
    independent_controls = (
        independent_pedals or critic_calibrated or actor_control or reference_penalty
        or target_truncation
    )
    retained_branch = exploration or independent_controls
    if critic_calibrated and resolved_starting_checkpoint is not None:
        raise QRSACSmokeAuditError(
            "critic-calibrated smoke permits only the initial bounded window"
        )
    if actor_control:
        if resolved_starting_checkpoint is not None:
            raise QRSACSmokeAuditError(
                "actor-control smoke permits only the initial bounded window"
            )
        _same(expectations.new_steps, 5000, "actor-control bounded smoke length")
    algorithm = config.algorithm
    replay_action_semantics = config.replay.action_semantics
    speed_vnext = replay_action_semantics == "requested_command_v2"
    if learning_dose or long_learning or reference_penalty or target_truncation:
        _same(speed_vnext, True, "learning-dose requested-command replay")
        _same(
            config.observation.acceleration_timebase, "received_monotonic_v1",
            "learning-dose legacy observation timebase",
        )
    else:
        _same(
            expectations.new_steps,
            5000 if speed_vnext else 1500,
            "profile-specific production smoke length",
        )
    exact_algorithm = {
        "name": "qrsac",
        "device": "cuda:0",
        "critic_type": "quantile",
        "num_quantiles": 32,
        "num_critics": 2,
        "drop_top_quantiles": 0,
        "quantile_huber_kappa": 1.0,
        "n_step": 5,
        "max_actor_step_kl": 0.01 if speed_vnext else 0.02,
    }
    if speed_vnext:
        exact_algorithm["pedal_modes"] = 3
    if exploration:
        _same(speed_vnext, True, "exploration requested-command replay semantics")
        exact_algorithm["actor_lr"] = 0.0001
        exact_algorithm["actor_log_probability_semantics"] = "stable_pretanh_v2"
    if independent_pedals:
        from tmrl_speedrun.qrsac_independent_pedals_smoke_audit import (
            _audit_independent_algorithm,
        )

        exact_algorithm.update(_audit_independent_algorithm(config))
    if critic_calibrated:
        from tmrl_speedrun.qrsac_critic_calibrated_smoke_audit import (
            _audit_critic_calibrated_algorithm,
        )

        exact_algorithm.update(_audit_critic_calibrated_algorithm(config))
    if actor_control:
        from tmrl_speedrun.qrsac_actor_control_smoke_audit import (
            _audit_actor_control_algorithm,
        )

        exact_algorithm.update(_audit_actor_control_algorithm(config))
    if reference_penalty:
        from tmrl_speedrun.qrsac_reference_penalty_learning_validation_audit import (
            _audit_reference_algorithm,
        )
        exact_algorithm.update(_audit_reference_algorithm(config))
    if target_truncation:
        from tmrl_speedrun.qrsac_target_truncation_learning_validation_audit import (
            _audit_target_algorithm,
        )

        exact_algorithm.update(_audit_target_algorithm(config))
    for name, expected_value in exact_algorithm.items():
        _same(getattr(algorithm, name), expected_value, f"production algorithm {name}")
    if config.policy_guard is None:
        raise QRSACSmokeAuditError("production QR-SAC config has no reference policy guard")
    if exploration:
        from tmrl_speedrun.qrsac_exploration_migration import TARGET_GUARD

        _same(asdict(config.policy_guard), TARGET_GUARD, "exploration policy guard")

    bundle: DistributedMigrationBundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=expectations.parent_sha256,
        expected_distributed_identity_sha256=expectations.identity_sha256,
    )
    approved_bundle_kinds = {str(expected_branch_kind)} if retained_branch else (
        {QRSAC_SPEED_VNEXT_BRANCH_KIND}
        if speed_vnext
        else {
            QRSAC_NSTEP5_BRANCH_KIND,
            QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
            QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
        }
    )
    if bundle.kind not in approved_bundle_kinds:
        raise QRSACSmokeAuditError("migration bundle kind is not an approved QR-SAC branch")
    migrated = _mapping(bundle.migrated_checkpoint, "migrated checkpoint")
    migration_counters = _mapping(migrated.get("counters"), "migration source counters")
    migration_environment_steps = _integer(
        migration_counters.get("environment_steps"), "migration environment steps"
    )
    migration_training_updates = _integer(
        migration_counters.get("training_updates"), "migration training updates"
    )
    migrated_runtime = _mapping(migrated.get("distributed_runtime"), "migration runtime")
    migration_transition_sha256 = _sha256_text(
        migrated_runtime.get("transition_sha256"), "migration transition chain anchor"
    )

    migration_report = _load_json(migration_report_path, "migration report")
    additional_immutable_paths: dict[str, Path] = {}
    additional_immutable_hashes: dict[str, str] = {}
    if exploration:
        _audit_exploration_report(
            migration_report, bundle=bundle, config_sha256=hashes_before[config_path],
            bundle_sha256=hashes_before[bundle_path], expectations=expectations,
        )
    if independent_pedals:
        from tmrl_speedrun.qrsac_independent_pedals_smoke_audit import (
            _audit_independent_report,
        )

        _audit_independent_report(
            migration_report, bundle=bundle, config_sha256=hashes_before[config_path],
            bundle_sha256=hashes_before[bundle_path], expectations=expectations,
        )
    if critic_calibrated:
        from tmrl_speedrun.qrsac_critic_calibrated_smoke_audit import (
            _audit_critic_calibrated_report,
            _critic_calibrated_report_inputs,
        )

        _audit_critic_calibrated_report(
            migration_report, bundle=bundle, config_sha256=hashes_before[config_path],
            bundle_sha256=hashes_before[bundle_path], expectations=expectations,
        )
        additional_immutable_paths, additional_immutable_hashes = (
            _critic_calibrated_report_inputs(migration_report)
        )
    if actor_control:
        from tmrl_speedrun.qrsac_actor_control_smoke_audit import (
            _actor_control_report_inputs,
            _audit_actor_control_report,
        )

        _audit_actor_control_report(
            migration_report, bundle=bundle, config_sha256=hashes_before[config_path],
            bundle_sha256=hashes_before[bundle_path], expectations=expectations,
        )
        additional_immutable_paths, additional_immutable_hashes = (
            _actor_control_report_inputs(migration_report)
        )
    if reference_penalty:
        from tmrl_speedrun.qrsac_reference_penalty_learning_validation_audit import (
            _audit_reference_report,
        )
        _audit_reference_report(migration_report, bundle=bundle,
                               config_sha256=hashes_before[config_path],
                               bundle_sha256=hashes_before[bundle_path], expectations=expectations)
    if target_truncation:
        from tmrl_speedrun.qrsac_target_truncation_learning_validation_audit import (
            _audit_target_report,
        )

        _audit_target_report(
            migration_report, bundle=bundle, config_sha256=hashes_before[config_path],
            bundle_sha256=hashes_before[bundle_path], expectations=expectations,
            contract=target_contract,
        )
    for name, expected_value in (() if retained_branch else (
        (
            "kind",
            (
                "pure_rl_qrsac_speed_vnext_branch_creation"
                if speed_vnext
                else "pure_rl_qrsac_nstep5_branch_creation"
            ),
        ),
        ("pure_rl", True),
        ("manual_or_demonstration_data", False),
        ("source_checkpoint_sha256", expectations.parent_sha256.lower()),
        ("source_environment_steps", migration_environment_steps),
        ("source_training_updates", migration_training_updates),
        ("source_transition_sha256", migration_transition_sha256),
        ("target_config_sha256", hashes_before[config_path]),
        ("target_continuation_identity_sha256", expectations.identity_sha256.lower()),
        ("bundle_sha256", hashes_before[bundle_path]),
        ("source_unchanged", True),
    )):
        _same(migration_report.get(name), expected_value, f"migration report {name}")
    if speed_vnext and not retained_branch:
        for name, expected_value in (
            ("actor_tensors_preserved_exactly", True),
            ("physical_actor_distribution_preserved_exactly", True),
            ("log_alpha_preserved_exactly", True),
            ("actor_internal_pedal_rows", 4),
            ("physical_pedal_modes", 3),
        ):
            _same(
                migration_report.get(name),
                expected_value,
                f"speed-vNext migration report {name}",
            )
        main_replay_report = _mapping(
            migration_report.get("main_replay"),
            "speed-vNext migration report main replay",
        )
        for name, expected_value in (
            ("size", 0),
            ("position", 0),
            ("total_inserted", migration_environment_steps),
        ):
            _same(
                main_replay_report.get(name),
                expected_value,
                f"speed-vNext migration report main replay {name}",
            )
        protected_replay_report = _mapping(
            migration_report.get("protected_replay"),
            "speed-vNext migration report protected replay",
        )
        for name, expected_value in (
            ("size", 0),
            ("total_inserted", 0),
            ("successful_episodes_archived", 0),
            ("successful_transitions_archived", 0),
        ):
            _same(
                protected_replay_report.get(name),
                expected_value,
                f"speed-vNext migration report protected replay {name}",
            )
    elif not retained_branch:
        _same(
            migration_report.get("actor_preserved_exactly"),
            bundle.kind
            not in {
                QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
                QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
            },
            "migration report actor_preserved_exactly",
        )
    report_guard = _mapping(
        (
            _mapping(migrated.get("learner"), "exploration learner").get("policy_guard")
            if retained_branch else migration_report.get("policy_guard_bootstrap")
        ),
        "migration report policy guard",
    )
    if speed_vnext:
        report_guard_config = _mapping(
            report_guard.get("config"),
            "speed-vNext migration report policy guard config",
        )
        freeze_value = report_guard_config.get("actor_freeze_updates")
        if not retained_branch:
            _same(
                report_guard.get("reference_actor"),
                "exact_migrated_actor_snapshot",
                "speed-vNext migration report reference actor",
            )
        _same(
            report_guard.get("anchor_start_updates"),
            1250445 if reference_penalty or target_truncation else migration_training_updates,
            "speed-vNext migration report guard anchor",
        )
        _same(
            report_guard.get("unfreeze_update"),
            1255445 if reference_penalty or target_truncation else (
                migration_training_updates + config.policy_guard.actor_freeze_updates
            ),
            "speed-vNext migration report guard unfreeze update",
        )
    else:
        report_guard_config = report_guard
        freeze_value = report_guard.get(
            "actor_freeze_updates",
            report_guard.get("actor_freeze_new_updates"),
        )
    _same(
        freeze_value,
        config.policy_guard.actor_freeze_updates,
        "migration report policy guard actor freeze updates",
    )
    for name, expected_value in (
        ("actor_update_interval", config.policy_guard.actor_update_interval),
        ("kl_coefficient", config.policy_guard.kl_coefficient),
        ("max_reference_kl", config.policy_guard.max_reference_kl),
        ("freeze_alpha_with_actor", config.policy_guard.freeze_alpha_with_actor),
    ):
        _same(
            report_guard_config.get(name),
            expected_value,
            f"migration report policy guard {name}",
        )
    if not speed_vnext:
        _same(
            report_guard.get("max_actor_step_kl"),
            config.algorithm.max_actor_step_kl,
            "migration report policy guard max_actor_step_kl",
        )
    source_raw = migration_report.get("source_checkpoint")
    if not isinstance(source_raw, str) or not source_raw:
        raise QRSACSmokeAuditError("migration report source checkpoint path is invalid")
    if actor_control:
        _same(migration_report.get("source_kind"), "migration_bundle", "actor-control source kind")
        _same(source_raw, migration_report.get("source_bundle"), "actor-control source path alias")
        if "source_bundle" not in additional_immutable_paths or (
            "source_bundle" not in additional_immutable_hashes
        ):
            raise QRSACSmokeAuditError("actor-control verified source bundle is missing")
        source_path = additional_immutable_paths["source_bundle"]
    else:
        source_path = _resolve_report_evidence_path(source_raw)
    source_hash_before = file_sha256(source_path)
    _same(source_hash_before, expectations.parent_sha256.lower(), "source checkpoint SHA-256")
    if actor_control:
        _same(
            source_hash_before, additional_immutable_hashes["source_bundle"],
            "actor-control verified source bundle SHA-256",
        )

    source_payload = migrated
    source_mode = "migration_bundle"
    source_policy_guard_skips = 0
    source_policy_guard_applied = 0
    source_policy_guard_rollbacks = 0
    source_policy_guard_step_kl_count = 0
    source_guard_diagnostics = PolicyGuardDiagnostics()
    starting_checkpoint_hash_before: str | None = None
    if resolved_starting_checkpoint is None:
        _same(
            migration_environment_steps,
            expectations.starting_environment_steps,
            "migration environment steps",
        )
        _same(
            migration_training_updates,
            expectations.starting_training_updates,
            "migration training updates",
        )
        _same(
            migration_transition_sha256,
            expectations.chain_anchor_sha256.lower(),
            "migration transition chain anchor",
        )
    else:
        assert starting_checkpoint_sha256 is not None
        starting_checkpoint_hash_before = file_sha256(resolved_starting_checkpoint)
        _same(
            starting_checkpoint_hash_before,
            starting_checkpoint_sha256,
            "starting checkpoint file SHA-256",
        )
        with _project_working_directory(config_path):
            starting_resume = load_distributed_resume_checkpoint(
                resolved_starting_checkpoint,
                expected_checkpoint_sha256=starting_checkpoint_sha256,
                config=config,
                bundle=bundle,
                bundle_path=bundle_path,
                expected_parent_sha256=expectations.parent_sha256,
                expected_distributed_identity_sha256=expectations.identity_sha256,
                run_id=expectations.run_id,
                lineage_id=expectations.lineage_id,
            )
        _same(
            starting_resume.environment_steps,
            expectations.starting_environment_steps,
            "strict starting-resume environment steps",
        )
        _same(
            starting_resume.training_updates,
            expectations.starting_training_updates,
            "strict starting-resume training updates",
        )
        _same(
            starting_resume.transition_sha256,
            expectations.chain_anchor_sha256.lower(),
            "strict starting-resume transition chain",
        )
        if starting_resume.n_step_accumulator_state is None:
            raise QRSACSmokeAuditError("starting QR-SAC checkpoint has no n-step state")
        _same(
            starting_resume.n_step_accumulator_state.get("pending"),
            [],
            "starting clean-stop n-step pending tail",
        )
        source_payload = _mapping(starting_resume.payload, "strict starting-resume payload")
        source_mode = "stable_resume_checkpoint"
        source_policy_guard_skips = (
            starting_resume.policy_guard_diagnostics.actor_updates_skipped
        )
        source_policy_guard_applied = (
            starting_resume.policy_guard_diagnostics.actor_updates_applied
        )
        source_policy_guard_rollbacks = (
            starting_resume.policy_guard_diagnostics.actor_update_rollbacks
        )
        source_policy_guard_step_kl_count = (
            starting_resume.policy_guard_diagnostics.actor_step_kl_count
        )
        source_guard_diagnostics = starting_resume.policy_guard_diagnostics

    if reference_penalty or target_truncation:
        source_guard_diagnostics = PolicyGuardDiagnostics.from_state_dict(
            migrated_runtime.get("policy_guard_diagnostics")
        )
        source_policy_guard_skips = source_guard_diagnostics.actor_updates_skipped
        source_policy_guard_applied = source_guard_diagnostics.actor_updates_applied
        source_policy_guard_rollbacks = source_guard_diagnostics.actor_update_rollbacks
        source_policy_guard_step_kl_count = source_guard_diagnostics.actor_step_kl_count
    freeze_boundary = 1255445 if reference_penalty or target_truncation else (
        migration_training_updates + config.policy_guard.actor_freeze_updates
    )
    expected_new_actor_updates = _actor_updates_in_window(
        starting_updates=expectations.starting_training_updates,
        ending_updates=expectations.ending_training_updates,
        freeze_boundary=freeze_boundary,
        interval=config.policy_guard.actor_update_interval,
    )
    actor_frozen_for_entire_smoke = expected_new_actor_updates == 0
    if reference_penalty:
        _same(expected_new_actor_updates, 6250, "reference-penalty scheduled actor attempts")
    if target_truncation:
        _same(
            expected_new_actor_updates, target_contract.steps // 4,
            "target-truncation scheduled actor attempts",
        )
    if learning_dose:
        if expectations.starting_training_updates < freeze_boundary:
            raise QRSACSmokeAuditError(
                "learning-dose source has not completed original actor freeze"
            )
        _same(config.policy_guard.actor_update_interval, 4, "learning-dose actor interval")
        _same(expected_new_actor_updates, 500, "learning-dose scheduled actor attempts")
    if long_learning:
        if expectations.starting_training_updates < freeze_boundary:
            raise QRSACSmokeAuditError(
                "long-learning source has not completed original actor freeze"
            )
        _same(config.policy_guard.actor_update_interval, 4, "long-learning actor interval")
        _same(expected_new_actor_updates, 6250, "long-learning scheduled actor attempts")

    events_path = collector_root / "collector-metrics" / "events.jsonl"
    events_hash_before = file_sha256(events_path)
    steps, event_audit = _read_event_evidence(
        events_path,
        expectations=expectations,
        replay_action_semantics=replay_action_semantics,
        exact_reset_accounting=retained_branch,
        require_rich_input=independent_controls,
    )
    final_chain = str(event_audit["last_transition_sha256"])
    collector_summary_path = collector_root / "collector-summary.json"
    collector_summary_hash_before = file_sha256(collector_summary_path)
    collector_summary = _load_json(collector_summary_path, "collector summary")
    map_identity = _mapping(collector_summary.get("map_identity"), "collector map identity")
    _same(
        map_identity.get("map_uid_fingerprint"),
        config.progress.expected_map_uid_fingerprint,
        "collector map fingerprint",
    )
    if not isinstance(map_identity.get("map_uid"), str) or not map_identity["map_uid"]:
        raise QRSACSmokeAuditError("collector map UID is invalid")
    _sha256_text(map_identity.get("map_sha256"), "collector map SHA-256")
    collector_audit = _audit_collector_summary(
        collector_summary, expectations=expectations, final_chain=final_chain
    )
    if retained_branch:
        collector_audit["exact_reset_accounting"] = _audit_exploration_reset_counters(
            source_counters=_mapping(source_payload.get("counters"), "source counters"),
            collector_summary=collector_summary, event_audit=event_audit,
        )
    if independent_controls:
        from tmrl_speedrun.qrsac_independent_pedals_smoke_audit import (
            _audit_independent_pedal_evidence,
        )

        collector_audit["independent_pedal_evidence"] = _audit_independent_pedal_evidence(steps)
    resolved_collector_state_root = _collector_state_root_for_audit(
        collector_root=collector_root, collector_state_root=collector_state_root,
        collector_summary=collector_summary,
    )
    collector_manifest_path = (
        resolved_collector_state_root / "spool" / "transition-log-manifest.json"
    )
    collector_manifest = _load_json(collector_manifest_path, "collector spool manifest")
    collector_tail = _audit_empty_manifest(
        collector_manifest,
        role="collector",
        expectations=expectations,
        final_chain=final_chain,
    )

    ready_path = learner_root / "ready.json"
    summary_path = learner_root / "summary.json"
    ready = _load_json(ready_path, "learner ready attestation")
    learner_summary_hash_before = file_sha256(summary_path)
    learner_summary = _load_json(summary_path, "learner summary")
    for payload, context in ((ready, "ready"), (learner_summary, "summary")):
        _same(payload.get("schema_version"), 1, f"learner {context} schema")
        _same(payload.get("run_id"), expectations.run_id, f"learner {context} run ID")
        _same(payload.get("lineage_id"), expectations.lineage_id, f"learner {context} lineage ID")
    _same(ready.get("status"), "ready", "learner ready status")
    _same(
        ready.get("continuation_identity_sha256"),
        expectations.identity_sha256.lower(),
        "learner ready identity",
    )
    _same(
        ready.get("parent_checkpoint_sha256"),
        expectations.parent_sha256.lower(),
        "learner ready parent",
    )
    _same(
        ready.get("next_transition_id"),
        expectations.starting_environment_steps + 1,
        "learner ready next transition",
    )
    _same(
        ready.get("resume_checkpoint_sha256"),
        starting_checkpoint_sha256,
        "learner ready resume checkpoint",
    )
    initial_checkpoint = _mapping(ready.get("initial_checkpoint"), "initial checkpoint watermark")
    _same(
        initial_checkpoint.get("environment_steps"),
        expectations.starting_environment_steps,
        "initial checkpoint environment steps",
    )
    _same(
        initial_checkpoint.get("training_updates"),
        expectations.starting_training_updates,
        "initial checkpoint training updates",
    )
    _same(
        initial_checkpoint.get("checkpointed_transition_sha256"),
        expectations.chain_anchor_sha256.lower(),
        "initial checkpoint chain",
    )

    _same(learner_summary.get("status"), "clean_stop", "learner summary status")
    _same(learner_summary.get("error"), None, "learner summary error")
    _same(
        learner_summary.get("resume_checkpoint_sha256"),
        starting_checkpoint_sha256,
        "learner summary resume checkpoint",
    )
    learner = _mapping(learner_summary.get("learner"), "learner summary counters")
    for name, expected_value in (
        ("environment_steps", expectations.ending_environment_steps),
        ("training_updates", expectations.ending_training_updates),
        ("replay_total_inserted", expectations.ending_environment_steps),
        ("checkpointed_transition_id", expectations.ending_environment_steps),
        ("checkpointed_transition_sha256", final_chain),
    ):
        _same(learner.get(name), expected_value, f"learner summary {name}")
    actor_update_audit: dict[str, int | float | None] | None = None
    if retained_branch:
        assert algorithm.max_actor_step_kl is not None
        actor_update_audit = _audit_exploration_guard_counters(
            learner=learner, source=source_guard_diagnostics,
            scheduled_attempts=expected_new_actor_updates, new_steps=expectations.new_steps,
            maximum_step_kl=algorithm.max_actor_step_kl,
        )
    for name, expected_value in (() if retained_branch else (
        (
            "policy_guard_actor_updates_applied",
            source_policy_guard_applied + expected_new_actor_updates,
        ),
        ("policy_guard_actor_update_rollbacks", source_policy_guard_rollbacks),
        (
            "policy_guard_actor_step_kl_count",
            source_policy_guard_step_kl_count + expected_new_actor_updates,
        ),
    )):
        _same(learner.get(name), expected_value, f"learner summary {name}")
    skipped = _integer(
        learner.get("policy_guard_actor_updates_skipped"), "frozen actor skipped updates"
    )
    if not retained_branch:
        _same(
            skipped,
            source_policy_guard_skips + expectations.new_steps - expected_new_actor_updates,
            "policy-guard skipped updates",
        )
    learner_transport = _mapping(learner_summary.get("transport"), "learner transport")
    for name, expected_value in (
        ("accepted_through", expectations.ending_environment_steps),
        ("checkpointed_through", expectations.ending_environment_steps),
        ("queue_depth", 0),
        ("protocol_failures", 0),
        ("retryable_disconnects", 0),
        ("transitions_received", expectations.new_steps),
        ("clean_stops", 1),
    ):
        _same(learner_transport.get(name), expected_value, f"learner transport {name}")
    latest_step = _mapping(learner_summary.get("latest_step"), "learner latest step")
    _same(
        latest_step.get("transition_id"),
        expectations.ending_environment_steps,
        "latest learner transition",
    )
    _same(
        latest_step.get("training_updates"),
        expectations.ending_training_updates,
        "latest learner updates",
    )
    _same(latest_step.get("updates_performed"), 1, "latest learner updates performed")
    metrics = _mapping(latest_step.get("last_metrics"), "latest QR-SAC metrics")
    required_metrics = (
        "critic_loss",
        "actor_loss",
        "entropy_alpha_loss",
        "entropy_alpha",
        "policy_entropy",
        "q_mean",
        "target_q_mean",
        "critic_gradient_norm",
        "actor_gradient_norm",
        "base_actor_loss",
        "reference_kl",
        "weighted_reference_kl",
        "quantile_spread",
        "critic_disagreement",
    )
    finite_metrics = {
        name: _finite(metrics.get(name), f"QR-SAC metric {name}") for name in required_metrics
    }
    if (
        finite_metrics["critic_loss"] < 0
        or finite_metrics["quantile_spread"] < 0
        or finite_metrics["critic_disagreement"] < 0
    ):
        raise QRSACSmokeAuditError("QR-SAC loss/spread/disagreement metric is negative")
    latest_update_index = expectations.ending_training_updates - 1
    latest_actor_update_due = latest_update_index >= freeze_boundary and (
        (latest_update_index - freeze_boundary)
        % config.policy_guard.actor_update_interval
        == 0
    )
    latest_actor_step_kl: float | None
    latest_rolled_back = metrics.get("actor_update_rolled_back")
    if retained_branch and latest_actor_update_due:
        if (metrics.get("actor_update_applied"), latest_rolled_back) not in {
            (True, False), (False, True),
        }:
            raise QRSACSmokeAuditError("latest scheduled actor attempt has inconsistent flags")
    else:
        _same(metrics.get("actor_update_applied"), latest_actor_update_due, "latest actor update")
        _same(latest_rolled_back, False, "latest actor rollback")
    if latest_actor_update_due:
        latest_actor_step_kl = _finite(metrics.get("step_kl"), "latest actor step KL")
        if retained_branch and latest_rolled_back:
            if algorithm.max_actor_step_kl is None or latest_actor_step_kl <= (
                algorithm.max_actor_step_kl
            ):
                raise QRSACSmokeAuditError("latest rollback has no finite rejected step-KL proof")
        elif latest_actor_step_kl < 0 or (
            algorithm.max_actor_step_kl is not None
            and latest_actor_step_kl > algorithm.max_actor_step_kl
        ):
            raise QRSACSmokeAuditError("latest actor step KL exceeded its production guard")
    else:
        latest_actor_step_kl = _audit_frozen_actor_step_kl(metrics.get("step_kl"))

    ready_gpu = _mapping(ready.get("gpu"), "learner ready GPU attestation")
    summary_gpu = _mapping(learner_summary.get("gpu"), "learner summary GPU attestation")
    _same(summary_gpu, ready_gpu, "ready/final GPU attestation")
    gpu_audit = _audit_gpu(ready_gpu)

    stop_checkpoint = _mapping(learner_summary.get("stop_checkpoint"), "stop checkpoint")
    _same(stop_checkpoint.get("resume_eligible"), True, "stop checkpoint resume eligibility")
    checkpoint_raw = stop_checkpoint.get("path")
    if not isinstance(checkpoint_raw, str) or not checkpoint_raw:
        raise QRSACSmokeAuditError("stop checkpoint path is invalid")
    checkpoint_path = Path(checkpoint_raw).expanduser().resolve()
    checkpoint_root = (learner_root / "checkpoints").resolve()
    if not checkpoint_path.is_relative_to(checkpoint_root):
        raise QRSACSmokeAuditError("stop checkpoint is outside the learner checkpoint root")
    checkpoint_sha = _sha256_text(stop_checkpoint.get("sha256"), "stop checkpoint SHA-256")
    _same(file_sha256(checkpoint_path), checkpoint_sha, "stop checkpoint file SHA-256")
    latest_checkpoint = _mapping(learner_summary.get("latest_checkpoint"), "latest checkpoint")
    for name, expected_value in (
        ("checkpoint_filename", checkpoint_path.name),
        ("checkpoint_sha256", checkpoint_sha),
        ("environment_steps", expectations.ending_environment_steps),
        ("training_updates", expectations.ending_training_updates),
        ("checkpointed_transition_id", expectations.ending_environment_steps),
        ("checkpointed_transition_sha256", final_chain),
    ):
        _same(latest_checkpoint.get(name), expected_value, f"latest checkpoint {name}")

    with _project_working_directory(config_path):
        resume = load_distributed_resume_checkpoint(
            checkpoint_path,
            expected_checkpoint_sha256=checkpoint_sha,
            config=config,
            bundle=bundle,
            bundle_path=bundle_path,
            expected_parent_sha256=expectations.parent_sha256,
            expected_distributed_identity_sha256=expectations.identity_sha256,
            run_id=expectations.run_id,
            lineage_id=expectations.lineage_id,
        )
    _same(
        resume.environment_steps,
        expectations.ending_environment_steps,
        "strict resume environment steps",
    )
    _same(
        resume.training_updates,
        expectations.ending_training_updates,
        "strict resume training updates",
    )
    _same(resume.transition_sha256, final_chain, "strict resume transition chain")
    if retained_branch:
        for name, value in resume.policy_guard_diagnostics.to_snapshot_fields().items():
            _same(learner.get(name), value, f"strict checkpoint diagnostic {name}")
    if resume.n_step_accumulator_state is None:
        raise QRSACSmokeAuditError("QR-SAC checkpoint has no n-step accumulator state")
    _same(resume.n_step_accumulator_state.get("pending"), [], "clean-stop n-step pending tail")

    final_payload = _mapping(resume.payload, "strict resume payload")
    if retained_branch:
        _same(
            _mapping(final_payload.get("counters"), "final collector counters").get(
                "automatic_resets"
            ),
            _mapping(event_audit.get("exact_reset_accounting"), "exact reset accounting").get(
                "ending_automatic_resets"
            ),
            "strict checkpoint automatic reset counter",
        )
    final_learner = _mapping(final_payload.get("learner"), "final learner state")
    source_learner = _mapping(source_payload.get("learner"), "starting learner state")
    migrated_learner = _mapping(migrated.get("learner"), "migrated learner state")
    _same(final_learner.get("algorithm"), "qrsac", "final learner algorithm")
    final_algorithm = _mapping(final_learner.get("config"), "final algorithm config")
    for name, expected_value in exact_algorithm.items():
        _same(final_algorithm.get(name), expected_value, f"final algorithm {name}")
    actor_digest = state_digest(final_learner.get("actor"))
    source_actor_digest = state_digest(source_learner.get("actor"))
    migration_actor_digest = state_digest(migrated_learner.get("actor"))
    final_actor_optimizer_digest = state_digest(final_learner.get("actor_optimizer"))
    source_actor_optimizer_digest = state_digest(source_learner.get("actor_optimizer"))
    final_log_alpha_digest = state_digest(final_learner.get("log_alpha"))
    source_log_alpha_digest = state_digest(source_learner.get("log_alpha"))
    final_alpha_optimizer_digest = state_digest(final_learner.get("alpha_optimizer"))
    source_alpha_optimizer_digest = state_digest(source_learner.get("alpha_optimizer"))
    if actor_frozen_for_entire_smoke:
        _same(actor_digest, source_actor_digest, "frozen actor state")
        _same(
            final_actor_optimizer_digest,
            source_actor_optimizer_digest,
            "frozen actor optimizer",
        )
        _same(final_log_alpha_digest, source_log_alpha_digest, "frozen entropy temperature")
        _same(
            final_alpha_optimizer_digest,
            source_alpha_optimizer_digest,
            "frozen entropy optimizer",
        )
    else:
        if actor_digest == source_actor_digest:
            raise QRSACSmokeAuditError("unfrozen actor did not change")
        if final_actor_optimizer_digest == source_actor_optimizer_digest:
            raise QRSACSmokeAuditError("unfrozen actor optimizer did not change")
        if final_log_alpha_digest == source_log_alpha_digest:
            raise QRSACSmokeAuditError("unfrozen entropy temperature did not change")
        if final_alpha_optimizer_digest == source_alpha_optimizer_digest:
            raise QRSACSmokeAuditError("unfrozen entropy optimizer did not change")
        reference_actor = _mapping(
            _mapping(final_learner.get("policy_guard"), "final policy guard").get(
                "reference_actor"
            ),
            "final reference actor",
        )
        expected_reference_digest = (
            migration_actor_digest if retained_branch else source_actor_digest
        )
        if actor_control or reference_penalty or target_truncation:
            # The prepared actor is intentionally NOT the fixed baseline reference. The
            # strict new migration validator authenticates the complete retained source guard.
            migrated_reference = _mapping(
                _mapping(migrated_learner.get("policy_guard"), "migration policy guard").get(
                    "reference_actor"
                ),
                "migration fixed reference actor",
            )
            expected_reference_digest = state_digest(migrated_reference)
        _same(
            state_digest(reference_actor), expected_reference_digest,
            "fixed initial reference actor",
        )
        step_kl_max = _finite(
            learner.get("policy_guard_actor_step_kl_max"),
            "actor step KL maximum",
        )
        if step_kl_max < 0 or (not retained_branch and (
            algorithm.max_actor_step_kl is not None
            and step_kl_max > algorithm.max_actor_step_kl
        )):
            raise QRSACSmokeAuditError("actor step KL rollback guard was exceeded")
    critic_digest = state_digest(final_learner.get("critic"))
    target_digest = state_digest(final_learner.get("target_critic"))
    source_critic_digest = state_digest(source_learner.get("critic"))
    source_target_digest = state_digest(source_learner.get("target_critic"))
    migration_critic_digest = state_digest(migrated_learner.get("critic"))
    migration_target_digest = state_digest(migrated_learner.get("target_critic"))
    if critic_digest == source_critic_digest or target_digest == source_target_digest:
        raise QRSACSmokeAuditError("QR critic and target critic did not both change")
    independent_learning_audit: dict[str, Any] | None = None
    if independent_pedals:
        from tmrl_speedrun.qrsac_independent_pedals_smoke_audit import (
            _audit_independent_learning_state,
        )

        independent_learning_audit = _audit_independent_learning_state(
            final_learner=final_learner, source_learner=source_learner,
            migrated_learner=migrated_learner, scheduled_attempts=expected_new_actor_updates,
            resumed=resolved_starting_checkpoint is not None,
        )
    critic_calibrated_learning_audit: dict[str, Any] | None = None
    if critic_calibrated:
        from tmrl_speedrun.qrsac_critic_calibrated_smoke_audit import (
            _audit_critic_calibrated_learning_state,
        )

        critic_calibrated_learning_audit = _audit_critic_calibrated_learning_state(
            final_learner=final_learner, migrated_learner=migrated_learner,
            scheduled_attempts=expected_new_actor_updates,
        )
    actor_control_learning_audit: dict[str, Any] | None = None
    if actor_control:
        from tmrl_speedrun.qrsac_actor_control_smoke_audit import (
            _audit_actor_control_learning_state,
        )

        if actor_update_audit is None:
            raise QRSACSmokeAuditError("actor-control live attempt audit is missing")
        accepted_actor_updates = _integer(
            actor_update_audit.get("accepted_updates"), "actor-control accepted live actor updates"
        )
        actor_control_learning_audit = _audit_actor_control_learning_state(
            final_learner=final_learner, migrated_learner=migrated_learner,
            scheduled_attempts=expected_new_actor_updates,
            accepted_actor_updates=accepted_actor_updates,
        )
    actor_control_gate_audit: dict[str, Any] | None = None
    if actor_control:
        actor_control_gate_audit, gate_paths, gate_hashes = _audit_actor_control_evaluation_gates(
            config_path=config_path, config=config, bundle=bundle, bundle_path=bundle_path,
            bundle_sha256=hashes_before[bundle_path], checkpoint_root=checkpoint_root,
            learner_summary=learner_summary, ready=ready, migrated=migrated,
            final_payload=final_payload, final_chain=final_chain, expectations=expectations,
        )
        additional_immutable_paths.update(gate_paths)
        additional_immutable_hashes.update(gate_hashes)
    learning_dose_gate_audit: dict[str, Any] | None = None
    if learning_dose or long_learning:
        if long_learning:
            from tmrl_speedrun.qrsac_independent_pedals_long_learning_validation_audit import (
                _audit_long_learning_validation_evaluation_gates as audit_versioned_gates,
            )
        else:
            from tmrl_speedrun.qrsac_independent_pedals_learning_dose_audit import (
                _audit_learning_dose_evaluation_gates as audit_versioned_gates,
            )

        learning_dose_gate_audit, gate_paths, gate_hashes = audit_versioned_gates(
            config_path=config_path, config=config, bundle=bundle, bundle_path=bundle_path,
            bundle_sha256=hashes_before[bundle_path], checkpoint_root=checkpoint_root,
            learner_summary=learner_summary, ready=ready, source_payload=source_payload,
            final_payload=final_payload, steps=steps, expectations=expectations,
            source_diagnostics=source_guard_diagnostics, freeze_boundary=freeze_boundary,
        )
        additional_immutable_paths.update(gate_paths)
        additional_immutable_hashes.update(gate_hashes)
    tensor_audits = {
        name: _tensor_tree_audit(final_learner.get(name), f"final {name}")
        for name in ("actor", "critic", "target_critic")
    }

    source_replay = _mapping(source_payload.get("replay"), "starting replay")
    final_replay = _mapping(final_payload.get("replay"), "final replay")
    replay_audit = _audit_replay_rows(
        source_replay=source_replay,
        final_replay=final_replay,
        steps=steps,
        gamma=algorithm.gamma,
        replay_action_semantics=replay_action_semantics,
    )
    if retained_branch:
        replay_audit["retained_source_state"] = _audit_retained_replay(
            source_replay=source_replay, final_replay=final_replay,
            new_steps=expectations.new_steps,
        )
    if independent_controls:
        from tmrl_speedrun.qrsac_independent_pedals_smoke_audit import (
            _audit_independent_episode_boundaries,
            _audit_independent_protected_replay,
            _audit_independent_rich_input_replay,
        )

        replay_audit["independent_pedal_telemetry_binding"] = _audit_independent_rich_input_replay(
            source_replay=source_replay, final_replay=final_replay, steps=steps,
            gamma=algorithm.gamma,
        )
        episode_boundary_audit = _audit_independent_episode_boundaries(
            events_path=events_path, steps=steps,
            source_counters=_mapping(source_payload.get("counters"), "source episode counters"),
            final_counters=_mapping(final_payload.get("counters"), "final episode counters"),
        )
        collector_audit["independent_episode_boundaries"] = episode_boundary_audit
        replay_audit["protected_raw_fifo_proof"] = _audit_independent_protected_replay(
            source_payload=source_payload, final_payload=final_payload, steps=steps,
            episode_boundary_audit=episode_boundary_audit,
        )

    periodic = sorted(checkpoint_root.glob("*-periodic.pt"))
    finals = sorted(checkpoint_root.glob("*-final.pt"))
    initials = sorted(checkpoint_root.glob("*-initial.pt"))
    if not periodic or checkpoint_path not in finals or not initials:
        raise QRSACSmokeAuditError("checkpoint root lacks initial, periodic, or final evidence")
    checkpoint_files = {
        "initial": [path.name for path in initials],
        "periodic": [path.name for path in periodic],
        "final": [path.name for path in finals],
        "final_sha256": checkpoint_sha,
        **({"final_path": str(checkpoint_path)} if learning_dose or long_learning else {}),
        "strict_production_resume_load": True,
        "resume_core_state_sha256": resume.core_state_sha256,
        **({"evaluation_gates": actor_control_gate_audit} if actor_control else {}),
        **({"evaluation_gates": learning_dose_gate_audit}
           if learning_dose or long_learning else {}),
    }

    learner_manifest_path = learner_root / "journal" / "transition-log-manifest.json"
    learner_manifest = _load_json(learner_manifest_path, "learner journal manifest")
    learner_tail = _audit_empty_manifest(
        learner_manifest,
        role="learner",
        expectations=expectations,
        final_chain=final_chain,
    )

    immutable_paths = {
        "source_checkpoint": source_path,
        "config": config_path,
        "migration_bundle": bundle_path,
        "migration_report": migration_report_path,
    }
    immutable_before = {
        "source_checkpoint": source_hash_before,
        "config": hashes_before[config_path],
        "migration_bundle": hashes_before[bundle_path],
        "migration_report": hashes_before[migration_report_path],
    }
    immutable_paths.update(additional_immutable_paths)
    immutable_before.update(additional_immutable_hashes)
    if resolved_starting_checkpoint is not None:
        assert starting_checkpoint_hash_before is not None
        immutable_paths["starting_checkpoint"] = resolved_starting_checkpoint
        immutable_before["starting_checkpoint"] = starting_checkpoint_hash_before
    immutable_after = {name: file_sha256(path) for name, path in immutable_paths.items()}
    _same(immutable_after, immutable_before, "immutable source/config/bundle/report hashes")
    _same(file_sha256(events_path), events_hash_before, "collector events changed during audit")
    _same(
        file_sha256(collector_summary_path),
        collector_summary_hash_before,
        "collector summary changed during audit",
    )
    _same(
        file_sha256(summary_path),
        learner_summary_hash_before,
        "learner summary changed during audit",
    )
    _same(file_sha256(checkpoint_path), checkpoint_sha, "final checkpoint changed during audit")

    return {
        "schema_version": 1,
        "ok": True,
        "status": "passed",
        "kind": (
            target_contract.audit_kind
            if target_truncation else
            "qrsac_reference_penalty_learning_validation_audit_v1"
            if reference_penalty else "qrsac_independent_pedals_long_learning_validation_audit_v1"
            if long_learning else "qrsac_independent_pedals_learning_dose_probe_audit_v1"
            if learning_dose else "qrsac_actor_control_production_live_smoke_audit"
            if actor_control else "qrsac_critic_calibrated_production_live_smoke_audit"
            if critic_calibrated else "qrsac_independent_pedals_production_live_smoke_audit"
            if independent_pedals else "qrsac_exploration_production_live_smoke_audit"
            if exploration else "qrsac_nstep5_production_live_smoke_audit"
        ),
        "pure_rl": True,
        **({
            "nonpromotable": True, "continuation_authorized": False,
            "production_mode": target_contract.mode,
            "target_truncation_contract": {
                "schema_version": 1, "new_transitions": target_contract.steps,
                "original_unfreeze_training_update": freeze_boundary,
                "actor_freeze_restarted": False,
                "scheduled_actor_attempts": target_contract.steps // 4,
                "output_quantiles_per_critic": 32, "target_quantiles_to_drop": 4,
                "retained_target_atoms": 60, "reference_kl_coefficient": 0.1,
                "more_conservative_or_speed_improvement_claimed": False,
            },
        } if target_truncation else {}),
        **({
            "nonpromotable": True, "continuation_authorized": False,
            "production_mode": "ReferencePenaltyLearningValidation",
            "reference_penalty_contract": {
                "schema_version": 1, "new_transitions": 25000,
                "original_unfreeze_training_update": freeze_boundary,
                "actor_freeze_restarted": False, "scheduled_actor_attempts": 6250,
            },
        } if reference_penalty else {}),
        **({
            "nonpromotable": True, "continuation_authorized": False,
            "production_mode": "LearningDoseProbe",
            "learning_dose_contract": {
                "schema_version": 1, "new_transitions": 2000,
                "original_unfreeze_training_update": freeze_boundary,
                "actor_freeze_restarted": False, "scheduled_actor_attempts": 500,
            },
        } if learning_dose else {}),
        **({
            "nonpromotable": True, "continuation_authorized": False,
            "production_mode": "LongLearningValidation",
            "long_learning_contract": {
                "schema_version": 1, "new_transitions": 25000,
                "original_unfreeze_training_update": freeze_boundary,
                "actor_freeze_restarted": False, "scheduled_actor_attempts": 6250,
            },
        } if long_learning else {}),
        "manual_or_demonstration_data": False,
        "replay_action_semantics": replay_action_semantics,
        "identity": {
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "continuation_identity_sha256": expectations.identity_sha256.lower(),
            "parent_checkpoint_sha256": expectations.parent_sha256.lower(),
            "starting_checkpoint_sha256": starting_checkpoint_sha256,
            **({"source_kind": "migration_bundle"} if actor_control else {}),
        },
        "starting_state": {
            "mode": source_mode,
            "checkpoint_path": (
                None
                if resolved_starting_checkpoint is None
                else str(resolved_starting_checkpoint)
            ),
            "checkpoint_sha256": starting_checkpoint_sha256,
            "environment_steps": expectations.starting_environment_steps,
            "training_updates": expectations.starting_training_updates,
            "transition_sha256": expectations.chain_anchor_sha256.lower(),
            "policy_guard_actor_updates_skipped": source_policy_guard_skips,
        },
        "counters": {
            "starting_environment_steps": expectations.starting_environment_steps,
            "ending_environment_steps": expectations.ending_environment_steps,
            "environment_steps_added": expectations.new_steps,
            "starting_training_updates": expectations.starting_training_updates,
            "ending_training_updates": expectations.ending_training_updates,
            "training_updates_added": expectations.new_steps,
        },
        "event_and_transition_chain": event_audit,
        "collector": collector_audit,
        "durable_clean_tails": {
            "collector": collector_tail,
            "learner": learner_tail,
        },
        "learner": {
            "clean_stop": True,
            "algorithm": exact_algorithm,
            "finite_latest_metrics": finite_metrics,
            ("actor_frozen_for_entire_long_learning_validation" if long_learning
             else "actor_frozen_for_entire_dose" if learning_dose
             else "actor_frozen_for_entire_smoke"): actor_frozen_for_entire_smoke,
            ("actor_updates_applied_during_long_learning_validation" if long_learning
             else "actor_updates_applied_during_dose" if learning_dose
             else "actor_updates_applied_during_smoke"): (
                actor_update_audit["accepted_updates"]
                if actor_update_audit is not None else expected_new_actor_updates
            ),
            "actor_attempt_audit": actor_update_audit,
            **({"independent_pedals_learning": independent_learning_audit}
               if independent_pedals else {}),
            **({"critic_calibrated_learning": critic_calibrated_learning_audit}
               if critic_calibrated else {}),
            **({"actor_control_learning": actor_control_learning_audit}
               if actor_control else {}),
            "latest_actor_step_kl": latest_actor_step_kl,
            "actor_sha256": actor_digest,
            "source_actor_sha256": source_actor_digest,
            "migration_actor_sha256": migration_actor_digest,
            "critic_sha256": critic_digest,
            "source_critic_sha256": source_critic_digest,
            "migration_critic_sha256": migration_critic_digest,
            "target_critic_sha256": target_digest,
            "source_target_critic_sha256": source_target_digest,
            "migration_target_critic_sha256": migration_target_digest,
            "critic_and_target_changed": True,
            "tensor_state": tensor_audits,
            "n_step_accumulator_empty": True,
        },
        "replay": replay_audit,
        "gpu": gpu_audit,
        "checkpoints": checkpoint_files,
        "immutable_inputs": {
            name: {
                "path": str(immutable_paths[name]),
                "sha256_before": immutable_before[name],
                "sha256_after": immutable_after[name],
                "unchanged": True,
            }
            for name in immutable_paths
        },
    }
