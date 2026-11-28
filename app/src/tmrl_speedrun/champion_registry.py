"""Atomic, evaluation-gated champion selection for exact map and schema identities.

Training-observed ``best-time`` checkpoints are deliberately outside this registry.  A
checkpoint can be promoted only after a complete deterministic evaluation proves isolation,
unchanged policy state, no human input, and a passed safety gate.  Records are stored one file
per exact map/observation/action key so unrelated maps and schemas cannot replace one another.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tmrl_speedrun.checkpoint import atomic_json
from tmrl_speedrun.protocol import map_uid_fingerprint

REGISTRY_SCHEMA_VERSION = 1
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
_GIT_REVISION_PATTERN = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")


class ChampionRegistryError(RuntimeError):
    """Base error for fail-closed champion registry operations."""


class ChampionNotFoundError(ChampionRegistryError):
    """Raised when no champion exists for an exact registry key."""


class ChampionIntegrityError(ChampionRegistryError):
    """Raised when a registry record or one of its bound artifacts is invalid."""


class ChampionEligibilityError(ChampionRegistryError):
    """Raised when deterministic evaluation evidence is not champion-eligible."""


def _nonempty(value: str, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _sha256(value: str, context: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{context} must contain exactly 64 hexadecimal digits")
    return value.lower()


def _optional_sha256(value: str | None, context: str) -> str | None:
    return None if value is None else _sha256(value, context)


def _nonnegative_integer(value: int, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context} must be a non-negative integer")
    return value


def _positive_integer(value: int, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context} must be a positive integer")
    return value


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ChampionIntegrityError(f"{context} must be a JSON object")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], context: str) -> None:
    observed = set(value)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        details: list[str] = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if extra:
            details.append(f"unexpected {', '.join(extra)}")
        raise ChampionIntegrityError(f"{context} fields are invalid: {'; '.join(details)}")


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ChampionIntegrityError(f"{context} must be a string")
    return value


def _integer(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ChampionIntegrityError(f"{context} must be an integer")
    return int(value)


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ChampionIntegrityError(f"{context} must be a number")
    return float(value)


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise ChampionIntegrityError(f"{context} must be a boolean")
    return value


def _utc_timestamp(value: str, context: str) -> str:
    text = _nonempty(value, context)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{context} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{context} must include a UTC offset")
    return text


def _now_utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _hash_file(path: Path) -> tuple[str, int]:
    if not path.is_file():
        raise ChampionIntegrityError(f"artifact does not exist or is not a file: {path}")
    before = path.stat()
    if before.st_size <= 0:
        raise ChampionIntegrityError(f"artifact is empty: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise ChampionIntegrityError(f"artifact changed while it was being hashed: {path}")
    return digest.hexdigest(), after.st_size


@dataclass(frozen=True, slots=True)
class MapIdentity:
    map_uid: str
    map_uid_fingerprint: int
    map_sha256: str

    def __post_init__(self) -> None:
        _nonempty(self.map_uid, "map_uid")
        try:
            calculated = map_uid_fingerprint(self.map_uid)
        except ValueError as exc:
            raise ValueError(f"map_uid is invalid: {exc}") from exc
        if not 1 <= self.map_uid_fingerprint <= 0xFFFFFF:
            raise ValueError("map_uid_fingerprint must be a nonzero 24-bit integer")
        if self.map_uid_fingerprint != calculated:
            raise ValueError("map_uid_fingerprint does not match map_uid")
        object.__setattr__(self, "map_sha256", _sha256(self.map_sha256, "map_sha256"))

    def to_payload(self) -> dict[str, Any]:
        return {
            "map_uid": self.map_uid,
            "map_uid_fingerprint": self.map_uid_fingerprint,
            "map_sha256": self.map_sha256,
        }

    @classmethod
    def from_payload(cls, value: Any) -> MapIdentity:
        payload = _mapping(value, "map_identity")
        _exact_keys(payload, {"map_uid", "map_uid_fingerprint", "map_sha256"}, "map_identity")
        try:
            return cls(
                map_uid=_string(payload["map_uid"], "map_identity.map_uid"),
                map_uid_fingerprint=_integer(
                    payload["map_uid_fingerprint"], "map_identity.map_uid_fingerprint"
                ),
                map_sha256=_string(payload["map_sha256"], "map_identity.map_sha256"),
            )
        except ValueError as exc:
            raise ChampionIntegrityError(f"invalid map identity: {exc}") from exc


@dataclass(frozen=True, slots=True)
class SchemaIdentity:
    name: str
    version: str
    dimension: int
    sha256: str

    def __post_init__(self) -> None:
        _nonempty(self.name, "schema name")
        _nonempty(self.version, "schema version")
        _positive_integer(self.dimension, "schema dimension")
        object.__setattr__(self, "sha256", _sha256(self.sha256, "schema sha256"))

    def to_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "dimension": self.dimension,
            "sha256": self.sha256,
        }

    @classmethod
    def from_payload(cls, value: Any, context: str) -> SchemaIdentity:
        payload = _mapping(value, context)
        _exact_keys(payload, {"name", "version", "dimension", "sha256"}, context)
        try:
            return cls(
                name=_string(payload["name"], f"{context}.name"),
                version=_string(payload["version"], f"{context}.version"),
                dimension=_integer(payload["dimension"], f"{context}.dimension"),
                sha256=_string(payload["sha256"], f"{context}.sha256"),
            )
        except ValueError as exc:
            raise ChampionIntegrityError(f"invalid {context}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ChampionKey:
    map_identity: MapIdentity
    observation_schema: SchemaIdentity
    action_schema: SchemaIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.map_identity, MapIdentity):
            raise TypeError("map_identity must be a MapIdentity")
        if not isinstance(self.observation_schema, SchemaIdentity):
            raise TypeError("observation_schema must be a SchemaIdentity")
        if not isinstance(self.action_schema, SchemaIdentity):
            raise TypeError("action_schema must be a SchemaIdentity")

    def to_payload(self) -> dict[str, Any]:
        return {
            "map_identity": self.map_identity.to_payload(),
            "observation_schema": self.observation_schema.to_payload(),
            "action_schema": self.action_schema.to_payload(),
        }

    @property
    def sha256(self) -> str:
        encoded = json.dumps(
            self.to_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def from_payload(cls, value: Any) -> ChampionKey:
        payload = _mapping(value, "key")
        _exact_keys(
            payload,
            {"map_identity", "observation_schema", "action_schema"},
            "key",
        )
        return cls(
            map_identity=MapIdentity.from_payload(payload["map_identity"]),
            observation_schema=SchemaIdentity.from_payload(
                payload["observation_schema"], "observation_schema"
            ),
            action_schema=SchemaIdentity.from_payload(
                payload["action_schema"], "action_schema"
            ),
        )


@dataclass(frozen=True, slots=True)
class ArtifactIdentity:
    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        source = Path(_nonempty(self.path, "artifact path")).expanduser()
        if not source.is_absolute():
            raise ValueError("artifact path must be absolute")
        object.__setattr__(self, "path", str(source.resolve()))
        object.__setattr__(self, "sha256", _sha256(self.sha256, "artifact sha256"))
        _positive_integer(self.size_bytes, "artifact size_bytes")

    @classmethod
    def capture(cls, path: str | Path) -> ArtifactIdentity:
        source = Path(path).expanduser().resolve()
        digest, size = _hash_file(source)
        return cls(path=str(source), sha256=digest, size_bytes=size)

    def require_unchanged(self, context: str) -> None:
        try:
            observed = ArtifactIdentity.capture(self.path)
        except (OSError, ValueError, ChampionIntegrityError) as exc:
            raise ChampionIntegrityError(f"{context} could not be verified: {exc}") from exc
        if observed.size_bytes != self.size_bytes:
            raise ChampionIntegrityError(
                f"{context} byte length mismatch: expected {self.size_bytes}, "
                f"observed {observed.size_bytes}"
            )
        if observed.sha256 != self.sha256:
            raise ChampionIntegrityError(
                f"{context} SHA-256 mismatch: expected {self.sha256}, observed {observed.sha256}"
            )

    def to_payload(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size_bytes": self.size_bytes}

    @classmethod
    def from_payload(cls, value: Any, context: str) -> ArtifactIdentity:
        payload = _mapping(value, context)
        _exact_keys(payload, {"path", "sha256", "size_bytes"}, context)
        try:
            return cls(
                path=_string(payload["path"], f"{context}.path"),
                sha256=_string(payload["sha256"], f"{context}.sha256"),
                size_bytes=_integer(payload["size_bytes"], f"{context}.size_bytes"),
            )
        except ValueError as exc:
            raise ChampionIntegrityError(f"invalid {context}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class AlgorithmIdentity:
    name: str
    version: str

    def __post_init__(self) -> None:
        _nonempty(self.name, "algorithm name")
        _nonempty(self.version, "algorithm version")

    def to_payload(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version}

    @classmethod
    def from_payload(cls, value: Any) -> AlgorithmIdentity:
        payload = _mapping(value, "algorithm")
        _exact_keys(payload, {"name", "version"}, "algorithm")
        try:
            return cls(
                name=_string(payload["name"], "algorithm.name"),
                version=_string(payload["version"], "algorithm.version"),
            )
        except ValueError as exc:
            raise ChampionIntegrityError(f"invalid algorithm identity: {exc}") from exc


@dataclass(frozen=True, slots=True)
class TrainingCounters:
    environment_steps: int
    training_updates: int
    actor_revision: int
    source_transition_id: int

    def __post_init__(self) -> None:
        _nonnegative_integer(self.environment_steps, "environment_steps")
        _nonnegative_integer(self.training_updates, "training_updates")
        _nonnegative_integer(self.actor_revision, "actor_revision")
        _nonnegative_integer(self.source_transition_id, "source_transition_id")

    def to_payload(self) -> dict[str, int]:
        return {
            "environment_steps": self.environment_steps,
            "training_updates": self.training_updates,
            "actor_revision": self.actor_revision,
            "source_transition_id": self.source_transition_id,
        }

    @classmethod
    def from_payload(cls, value: Any) -> TrainingCounters:
        payload = _mapping(value, "counters")
        expected = {
            "environment_steps",
            "training_updates",
            "actor_revision",
            "source_transition_id",
        }
        _exact_keys(payload, expected, "counters")
        try:
            return cls(
                environment_steps=_integer(
                    payload["environment_steps"], "counters.environment_steps"
                ),
                training_updates=_integer(
                    payload["training_updates"], "counters.training_updates"
                ),
                actor_revision=_integer(payload["actor_revision"], "counters.actor_revision"),
                source_transition_id=_integer(
                    payload["source_transition_id"], "counters.source_transition_id"
                ),
            )
        except ValueError as exc:
            raise ChampionIntegrityError(f"invalid counters: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ChampionProvenance:
    run_id: str
    lineage_id: str
    evaluated_at_utc: str
    parent_checkpoint_sha256: str | None
    git_revision: str
    config_sha256: str
    evaluation_artifact: ArtifactIdentity

    def __post_init__(self) -> None:
        _nonempty(self.run_id, "run_id")
        _nonempty(self.lineage_id, "lineage_id")
        _utc_timestamp(self.evaluated_at_utc, "evaluated_at_utc")
        object.__setattr__(
            self,
            "parent_checkpoint_sha256",
            _optional_sha256(self.parent_checkpoint_sha256, "parent_checkpoint_sha256"),
        )
        if _GIT_REVISION_PATTERN.fullmatch(self.git_revision) is None:
            raise ValueError("git_revision must be a full 40- or 64-digit hexadecimal revision")
        object.__setattr__(self, "git_revision", self.git_revision.lower())
        object.__setattr__(self, "config_sha256", _sha256(self.config_sha256, "config_sha256"))
        if not isinstance(self.evaluation_artifact, ArtifactIdentity):
            raise TypeError("evaluation_artifact must be an ArtifactIdentity")

    def to_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "lineage_id": self.lineage_id,
            "evaluated_at_utc": self.evaluated_at_utc,
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
            "git_revision": self.git_revision,
            "config_sha256": self.config_sha256,
            "evaluation_artifact": self.evaluation_artifact.to_payload(),
        }

    @classmethod
    def from_payload(cls, value: Any) -> ChampionProvenance:
        payload = _mapping(value, "provenance")
        expected = {
            "run_id",
            "lineage_id",
            "evaluated_at_utc",
            "parent_checkpoint_sha256",
            "git_revision",
            "config_sha256",
            "evaluation_artifact",
        }
        _exact_keys(payload, expected, "provenance")
        parent = payload["parent_checkpoint_sha256"]
        if parent is not None and not isinstance(parent, str):
            raise ChampionIntegrityError(
                "provenance.parent_checkpoint_sha256 must be null or a string"
            )
        try:
            return cls(
                run_id=_string(payload["run_id"], "provenance.run_id"),
                lineage_id=_string(payload["lineage_id"], "provenance.lineage_id"),
                evaluated_at_utc=_string(
                    payload["evaluated_at_utc"], "provenance.evaluated_at_utc"
                ),
                parent_checkpoint_sha256=parent,
                git_revision=_string(payload["git_revision"], "provenance.git_revision"),
                config_sha256=_string(payload["config_sha256"], "provenance.config_sha256"),
                evaluation_artifact=ArtifactIdentity.from_payload(
                    payload["evaluation_artifact"], "provenance.evaluation_artifact"
                ),
            )
        except ValueError as exc:
            raise ChampionIntegrityError(f"invalid provenance: {exc}") from exc


@dataclass(frozen=True, slots=True)
class DeterministicEvaluationEvidence:
    attempts_planned: int
    attempts_completed: int
    finish_count: int
    top_lap_count: int
    best_lap_time_ms: int
    top_lap_mean_ms: float
    finish_rate: float
    status_complete: bool
    deterministic_actor_only: bool
    parameters_frozen: bool
    stochastic_action_sampling: bool
    replay_buffer_created: bool
    replay_writes: bool
    optimizer_created: bool
    gradient_updates: bool
    learner_service_contacted: bool
    manual_or_demonstration_data: bool
    human_intervention: bool
    safety_gate_passed: bool
    checkpoint_sha256_before: str
    checkpoint_sha256_after: str
    parameter_sha256_before: str
    parameter_sha256_after: str

    def __post_init__(self) -> None:
        _positive_integer(self.attempts_planned, "attempts_planned")
        _nonnegative_integer(self.attempts_completed, "attempts_completed")
        _nonnegative_integer(self.finish_count, "finish_count")
        if self.attempts_completed > self.attempts_planned:
            raise ValueError("attempts_completed cannot exceed attempts_planned")
        if self.finish_count > self.attempts_completed:
            raise ValueError("finish_count cannot exceed attempts_completed")
        if self.top_lap_count not in {3, 5}:
            raise ValueError("top_lap_count must be 3 or 5")
        if self.top_lap_count > self.finish_count:
            raise ValueError("top_lap_count cannot exceed finish_count")
        _positive_integer(self.best_lap_time_ms, "best_lap_time_ms")
        if not math.isfinite(self.top_lap_mean_ms) or self.top_lap_mean_ms <= 0:
            raise ValueError("top_lap_mean_ms must be finite and positive")
        if self.top_lap_mean_ms < self.best_lap_time_ms:
            raise ValueError("top_lap_mean_ms cannot be faster than best_lap_time_ms")
        if not math.isfinite(self.finish_rate) or not 0.0 <= self.finish_rate <= 1.0:
            raise ValueError("finish_rate must be finite and in [0, 1]")
        expected_rate = self.finish_count / self.attempts_completed
        if not math.isclose(self.finish_rate, expected_rate, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("finish_rate does not match finish_count / attempts_completed")
        for field_name in (
            "status_complete",
            "deterministic_actor_only",
            "parameters_frozen",
            "stochastic_action_sampling",
            "replay_buffer_created",
            "replay_writes",
            "optimizer_created",
            "gradient_updates",
            "learner_service_contacted",
            "manual_or_demonstration_data",
            "human_intervention",
            "safety_gate_passed",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"{field_name} must be a boolean")
        for field_name in (
            "checkpoint_sha256_before",
            "checkpoint_sha256_after",
            "parameter_sha256_before",
            "parameter_sha256_after",
        ):
            object.__setattr__(self, field_name, _sha256(getattr(self, field_name), field_name))

    @property
    def ranking_key(self) -> tuple[int, float, float]:
        """Smaller is better: fastest lap, top-lap mean, then highest finish rate."""

        return (self.best_lap_time_ms, self.top_lap_mean_ms, -self.finish_rate)

    def eligibility_reasons(self, checkpoint_sha256: str) -> tuple[str, ...]:
        reasons: list[str] = []
        if not self.status_complete:
            reasons.append("evaluation status is not complete")
        if self.attempts_completed != self.attempts_planned:
            reasons.append("deterministic evaluation did not complete every planned attempt")
        if not self.deterministic_actor_only:
            reasons.append("evaluation did not use deterministic actor actions only")
        if not self.parameters_frozen:
            reasons.append("policy parameters were not frozen")
        if self.stochastic_action_sampling:
            reasons.append("stochastic action sampling was enabled")
        if self.replay_buffer_created or self.replay_writes:
            reasons.append("evaluation created or wrote training replay")
        if self.optimizer_created or self.gradient_updates:
            reasons.append("evaluation created an optimizer or performed gradient updates")
        if self.learner_service_contacted:
            reasons.append("evaluation contacted the learner service")
        if self.manual_or_demonstration_data:
            reasons.append("evaluation used manual or demonstration data")
        if self.human_intervention:
            reasons.append("evaluation included human intervention")
        if not self.safety_gate_passed:
            reasons.append("evaluation safety gate failed")
        expected = checkpoint_sha256.lower()
        if self.checkpoint_sha256_before != expected or self.checkpoint_sha256_after != expected:
            reasons.append("checkpoint hash was not unchanged throughout evaluation")
        if self.parameter_sha256_before != self.parameter_sha256_after:
            reasons.append("policy parameters changed during evaluation")
        return tuple(reasons)

    def to_payload(self) -> dict[str, Any]:
        return {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
        }

    @classmethod
    def from_payload(cls, value: Any) -> DeterministicEvaluationEvidence:
        payload = _mapping(value, "evaluation")
        expected = set(cls.__dataclass_fields__)
        _exact_keys(payload, expected, "evaluation")
        try:
            return cls(
                attempts_planned=_integer(
                    payload["attempts_planned"], "evaluation.attempts_planned"
                ),
                attempts_completed=_integer(
                    payload["attempts_completed"], "evaluation.attempts_completed"
                ),
                finish_count=_integer(payload["finish_count"], "evaluation.finish_count"),
                top_lap_count=_integer(payload["top_lap_count"], "evaluation.top_lap_count"),
                best_lap_time_ms=_integer(
                    payload["best_lap_time_ms"], "evaluation.best_lap_time_ms"
                ),
                top_lap_mean_ms=_number(
                    payload["top_lap_mean_ms"], "evaluation.top_lap_mean_ms"
                ),
                finish_rate=_number(payload["finish_rate"], "evaluation.finish_rate"),
                status_complete=_boolean(
                    payload["status_complete"], "evaluation.status_complete"
                ),
                deterministic_actor_only=_boolean(
                    payload["deterministic_actor_only"], "evaluation.deterministic_actor_only"
                ),
                parameters_frozen=_boolean(
                    payload["parameters_frozen"], "evaluation.parameters_frozen"
                ),
                stochastic_action_sampling=_boolean(
                    payload["stochastic_action_sampling"],
                    "evaluation.stochastic_action_sampling",
                ),
                replay_buffer_created=_boolean(
                    payload["replay_buffer_created"], "evaluation.replay_buffer_created"
                ),
                replay_writes=_boolean(payload["replay_writes"], "evaluation.replay_writes"),
                optimizer_created=_boolean(
                    payload["optimizer_created"], "evaluation.optimizer_created"
                ),
                gradient_updates=_boolean(
                    payload["gradient_updates"], "evaluation.gradient_updates"
                ),
                learner_service_contacted=_boolean(
                    payload["learner_service_contacted"],
                    "evaluation.learner_service_contacted",
                ),
                manual_or_demonstration_data=_boolean(
                    payload["manual_or_demonstration_data"],
                    "evaluation.manual_or_demonstration_data",
                ),
                human_intervention=_boolean(
                    payload["human_intervention"], "evaluation.human_intervention"
                ),
                safety_gate_passed=_boolean(
                    payload["safety_gate_passed"], "evaluation.safety_gate_passed"
                ),
                checkpoint_sha256_before=_string(
                    payload["checkpoint_sha256_before"],
                    "evaluation.checkpoint_sha256_before",
                ),
                checkpoint_sha256_after=_string(
                    payload["checkpoint_sha256_after"],
                    "evaluation.checkpoint_sha256_after",
                ),
                parameter_sha256_before=_string(
                    payload["parameter_sha256_before"],
                    "evaluation.parameter_sha256_before",
                ),
                parameter_sha256_after=_string(
                    payload["parameter_sha256_after"],
                    "evaluation.parameter_sha256_after",
                ),
            )
        except ValueError as exc:
            raise ChampionIntegrityError(
                f"invalid deterministic evaluation evidence: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class ChampionCandidate:
    key: ChampionKey
    checkpoint: ArtifactIdentity
    algorithm: AlgorithmIdentity
    counters: TrainingCounters
    provenance: ChampionProvenance
    evaluation: DeterministicEvaluationEvidence

    def eligibility_reasons(self) -> tuple[str, ...]:
        return self.evaluation.eligibility_reasons(self.checkpoint.sha256)


@dataclass(frozen=True, slots=True)
class ChampionRecord:
    key: ChampionKey
    checkpoint: ArtifactIdentity
    algorithm: AlgorithmIdentity
    counters: TrainingCounters
    provenance: ChampionProvenance
    evaluation: DeterministicEvaluationEvidence
    promoted_at_utc: str

    def __post_init__(self) -> None:
        _utc_timestamp(self.promoted_at_utc, "promoted_at_utc")
        reasons = self.evaluation.eligibility_reasons(self.checkpoint.sha256)
        if reasons:
            raise ChampionEligibilityError("ineligible champion record: " + "; ".join(reasons))

    @property
    def ranking_key(self) -> tuple[int, float, float]:
        return self.evaluation.ranking_key

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "kind": "tmrl_evaluation_champion",
            "registry_key_sha256": self.key.sha256,
            "key": self.key.to_payload(),
            "checkpoint": self.checkpoint.to_payload(),
            "algorithm": self.algorithm.to_payload(),
            "counters": self.counters.to_payload(),
            "provenance": self.provenance.to_payload(),
            "evaluation": self.evaluation.to_payload(),
            "eligibility": {"eligible": True, "reasons": []},
            "promoted_at_utc": self.promoted_at_utc,
        }

    @classmethod
    def from_payload(cls, value: Any) -> ChampionRecord:
        payload = _mapping(value, "champion record")
        expected = {
            "schema_version",
            "kind",
            "registry_key_sha256",
            "key",
            "checkpoint",
            "algorithm",
            "counters",
            "provenance",
            "evaluation",
            "eligibility",
            "promoted_at_utc",
        }
        _exact_keys(payload, expected, "champion record")
        if payload["schema_version"] != REGISTRY_SCHEMA_VERSION:
            raise ChampionIntegrityError("champion registry schema version mismatch")
        if payload["kind"] != "tmrl_evaluation_champion":
            raise ChampionIntegrityError("champion registry record kind mismatch")
        key = ChampionKey.from_payload(payload["key"])
        digest = _string(payload["registry_key_sha256"], "registry_key_sha256")
        if digest != key.sha256:
            raise ChampionIntegrityError("champion registry key digest mismatch")
        eligibility = _mapping(payload["eligibility"], "eligibility")
        _exact_keys(eligibility, {"eligible", "reasons"}, "eligibility")
        if eligibility["eligible"] is not True or eligibility["reasons"] != []:
            raise ChampionIntegrityError("champion record is not marked eligible")
        try:
            return cls(
                key=key,
                checkpoint=ArtifactIdentity.from_payload(payload["checkpoint"], "checkpoint"),
                algorithm=AlgorithmIdentity.from_payload(payload["algorithm"]),
                counters=TrainingCounters.from_payload(payload["counters"]),
                provenance=ChampionProvenance.from_payload(payload["provenance"]),
                evaluation=DeterministicEvaluationEvidence.from_payload(payload["evaluation"]),
                promoted_at_utc=_string(payload["promoted_at_utc"], "promoted_at_utc"),
            )
        except (TypeError, ValueError, ChampionEligibilityError) as exc:
            raise ChampionIntegrityError(f"invalid champion record: {exc}") from exc


@dataclass(frozen=True, slots=True)
class PromotionResult:
    promoted: bool
    champion: ChampionRecord


class ChampionRegistry:
    """Per-key monotonic champion records with atomic publication and verified resolution."""

    def __init__(self, root: str | Path, *, lock_timeout_s: float = 5.0) -> None:
        if not math.isfinite(lock_timeout_s) or lock_timeout_s <= 0:
            raise ValueError("lock_timeout_s must be finite and positive")
        self.root = Path(root).expanduser().resolve()
        self.records_dir = self.root / "records"
        self.locks_dir = self.root / "locks"
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        self.lock_timeout_s = lock_timeout_s

    def record_path(self, key: ChampionKey) -> Path:
        return self.records_dir / f"champion-{key.sha256}.json"

    @staticmethod
    def _retryable_lock_creation_error(error: OSError, *, platform: str) -> bool:
        # Windows can report exclusive-create contention as EACCES while another
        # owner's lock is open or delete-pending. Retrying is not lock ownership:
        # only a successful O_EXCL open permits entry into the critical section.
        return isinstance(error, FileExistsError) or (
            platform == "nt"
            and isinstance(error, PermissionError)
            and (
                error.errno == errno.EACCES
                or getattr(error, "winerror", None) in {5, 32, 33}
            )
        )

    @contextmanager
    def _key_lock(self, key: ChampionKey) -> Iterator[None]:
        lock_path = self.locks_dir / f"champion-{key.sha256}.lock"
        deadline = time.monotonic() + self.lock_timeout_s
        descriptor: int | None = None
        while descriptor is None:
            try:
                descriptor = os.open(
                    lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
            except OSError as exc:
                if not self._retryable_lock_creation_error(exc, platform=os.name):
                    raise
                if time.monotonic() >= deadline:
                    raise ChampionRegistryError(
                        f"timed out waiting for champion registry key lock {lock_path}"
                    ) from exc
                time.sleep(0.01)
        try:
            os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
            yield
        finally:
            os.close(descriptor)
            with suppress(FileNotFoundError):
                lock_path.unlink()

    def _read(self, key: ChampionKey) -> ChampionRecord | None:
        path = self.record_path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            record = ChampionRecord.from_payload(payload)
        except (OSError, json.JSONDecodeError, ChampionRegistryError) as exc:
            raise ChampionIntegrityError(f"invalid champion registry record {path}: {exc}") from exc
        if record.key != key:
            raise ChampionIntegrityError(f"champion registry record key mismatch: {path}")
        return record

    @staticmethod
    def _require_candidate_eligible(candidate: ChampionCandidate) -> None:
        reasons = candidate.eligibility_reasons()
        if reasons:
            raise ChampionEligibilityError("candidate is not eligible: " + "; ".join(reasons))

    @staticmethod
    def _require_artifacts_unchanged(candidate: ChampionCandidate) -> None:
        candidate.checkpoint.require_unchanged("checkpoint")
        candidate.provenance.evaluation_artifact.require_unchanged("evaluation artifact")

    def promote(self, candidate: ChampionCandidate) -> PromotionResult:
        """Atomically promote an eligible candidate if its ordered score is strictly better."""

        if not isinstance(candidate, ChampionCandidate):
            raise TypeError("candidate must be a ChampionCandidate")
        self._require_candidate_eligible(candidate)
        self._require_artifacts_unchanged(candidate)
        with self._key_lock(candidate.key):
            existing = self._read(candidate.key)
            if existing is not None and candidate.evaluation.ranking_key >= existing.ranking_key:
                return PromotionResult(promoted=False, champion=existing)
            # Re-hash immediately before publication so a partially written or changed candidate
            # cannot win after passing an earlier preflight check.
            self._require_artifacts_unchanged(candidate)
            record = ChampionRecord(
                key=candidate.key,
                checkpoint=candidate.checkpoint,
                algorithm=candidate.algorithm,
                counters=candidate.counters,
                provenance=candidate.provenance,
                evaluation=candidate.evaluation,
                promoted_at_utc=_now_utc(),
            )
            atomic_json(self.record_path(candidate.key), record.to_payload())
            return PromotionResult(promoted=True, champion=record)

    def resolve(
        self,
        key: ChampionKey,
        *,
        expected_algorithm: AlgorithmIdentity | None = None,
    ) -> ChampionRecord:
        """Return a champion only after revalidating its key and immutable artifacts."""

        record = self._read(key)
        if record is None:
            raise ChampionNotFoundError(f"no eligible champion exists for key {key.sha256}")
        if expected_algorithm is not None and record.algorithm != expected_algorithm:
            raise ChampionIntegrityError(
                "champion algorithm does not match the requested algorithm identity"
            )
        reasons = record.evaluation.eligibility_reasons(record.checkpoint.sha256)
        if reasons:
            raise ChampionEligibilityError("stored champion is not eligible: " + "; ".join(reasons))
        record.checkpoint.require_unchanged("champion checkpoint")
        record.provenance.evaluation_artifact.require_unchanged(
            "champion evaluation artifact"
        )
        return record
