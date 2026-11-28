"""Explicit strict-v2 CPU to distributed ROCm migration without live or GPU calls.

The existing synchronous loader remains authoritative for the CPU parent. Migration permits
exactly one learning/environment identity change: ``algorithm.device`` from ``cpu`` to
``cuda:0``. Run labels and output roots remain outside the canonical continuation identity,
as they already are for strict v2 continuation.

The migrated checkpoint keeps every learner, target critic, optimizer, log-alpha, replay,
counter, achievement, normalization, and lineage value. Only device metadata and the identity
digest that covers it change. Action sampling and learner updates can no longer consume one
interleaved process RNG stream, so this module makes the split explicit, domain-separated,
reproducible, and intentionally *not* bitwise-equivalent to synchronous continuation.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import hmac
import json
import os
import random
import struct
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np

from tmrl_speedrun.algorithms.sac import (
    SACLearner,
    migrate_continuous_sac_state_to_hybrid,
    migrate_four_mode_actor_head_to_three,
    migrate_sac_actor_to_qrsac,
)
from tmrl_speedrun.config import ProjectConfig, config_summary, normalized_algorithm_config
from tmrl_speedrun.nstep import NStepAccumulator
from tmrl_speedrun.replay import ReplayBuffer, concatenate_replay_batches
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.training import (
    _continuation_identity,
    _load_resume_state,
    _normalized_continuation_config,
)

MIGRATION_KIND = "strict_v2_cpu_to_distributed_rocm"
PURE_RL_BRANCH_KIND = "pure_rl_distributed_branch_v1"
LATCHED_CONTROL_BRANCH_KIND = "pure_rl_latched_control_branch_v1"
HYBRID_PEDAL_BRANCH_KIND = "pure_rl_hybrid_pedal_branch_v1"
REWARD_TIME_BRANCH_KIND = "pure_rl_reward_time_branch_v1"
SPEED_OBJECTIVE_STABLE_BRANCH_KIND = "pure_rl_speed_objective_stable_v1"
SPEED_OBJECTIVE_GUARDED_BRANCH_KIND = "pure_rl_speed_objective_guarded_v1"
SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND = "pure_rl_speed_objective_guard_tuning_v1"
QRSAC_NSTEP5_BRANCH_KIND = "pure_rl_qrsac_nstep5_v1"
QRSAC_NSTEP5_CLEAN_BRANCH_KIND = "pure_rl_qrsac_nstep5_clean_v1"
QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND = "pure_rl_qrsac_nstep5_clean_v2"
QRSAC_SPEED_VNEXT_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_v1"
QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_replay_ab_v1"
QRSAC_EXPLORATION_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_exploration_v1"
QRSAC_INDEPENDENT_PEDALS_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_independent_pedals_v1"
QRSAC_CRITIC_CALIBRATED_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_critic_calibrated_v1"
QRSAC_ACTOR_CONTROL_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_actor_control_v1"
QRSAC_GEOMETRY_PREVIEW_BRANCH_KIND = "pure_rl_qrsac_geometry_preview_v1"
REFERENCE_PENALTY_BRANCH_KIND = "pure_rl_qrsac_reference_penalty_v1"
CRITIC_LR_BRANCH_KIND = "pure_rl_qrsac_critic_lr_v1"
TARGET_TRUNCATION_BRANCH_KIND = "pure_rl_qrsac_target_truncation_v1"
TARGET_ENTROPY_BRANCH_KIND = "pure_rl_qrsac_target_entropy_v1"
QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND = "pure_rl_qrsac_soft_return_pair_v1"
QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND = "pure_rl_qrsac_fixed_source_temperature_v1"
QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND = (
    "pure_rl_qrsac_full_state_fixed_source_temperature_n5_v1"
)
CROSSQ_BRANCH_KIND = "pure_rl_hybrid_crossq_v1"
QRSAC_SPEED_VNEXT_SOURCE_CHECKPOINT_SHA256 = (
    "56389333ef994eb451708d6daf052c78a4044620003a5d85eb4aeddbcce0e55a"
)
QRSAC_SPEED_VNEXT_SOURCE_CONTINUATION_IDENTITY_SHA256 = (
    "bda299381f692184f9b81c360686e4814d388f3dab383061c13344cfeec1225f"
)
QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS = 1_240_477
QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES = 1_240_445
QRSAC_SPEED_VNEXT_SOURCE_TRANSITION_SHA256 = (
    "874273e82df99ddaadf4f721dc0cb55704a0f8c1ac6ceb8ac588327d02593b69"
)
QRSAC_SPEED_VNEXT_TARGET_CONTINUATION_IDENTITY_SHA256 = (
    "78776523c4b7994a9ea799d203298a30d7ebdff498fe60ddd621a0f1ada6ced3"
)
QRSAC_SPEED_VNEXT_TARGET_CONFIG_SHA256 = (
    "1bf941d4b8a75b30e41293b9775e73b70c93769fd5c687e63bd187fc73aed2aa"
)
QRSAC_SPEED_VNEXT_TARGET_SEED = 20260827
QRSAC_SPEED_VNEXT_TARGET_MAX_ACTOR_STEP_KL = 0.01
QRSAC_SPEED_VNEXT_TARGET_SAVE_EVERY_ENV_STEPS = 2_000
QRSAC_NSTEP5_CLEAN_V2_CONTINUATION_IDENTITY_SHA256 = (
    "fe3b3b037e3d79ae91cf6a6671d57f5924ad2a34e7411abd14967f67a4a96e2a"
)
MIGRATION_SCHEMA_VERSION = 1
RNG_SPLIT_SCHEMA_VERSION = 1
RNG_DERIVATION = "hmac-sha256-domain-split-v1"
RNG_STATE_PRESERVATION = "exact-distributed-stream-state-v1"
LEARNER_GPU_EXACT_STATE_SEMANTICS = "exact_checkpoint_backend_native_state_on_cuda_0"
COLLECTOR_ACTION_EXACT_STATE_SEMANTICS = "exact_committed_cpu_torch_generator_state"
SPEED_OBJECTIVE_V44_SOURCE_ENVIRONMENT_STEPS = 1_238_977
SPEED_OBJECTIVE_V44_SOURCE_TRAINING_UPDATES = 1_238_945
SPEED_OBJECTIVE_V44_SOURCE_CHECKPOINT_SHA256 = (
    "e9facca0c59ee346faec44b188c8b15f9f639653dd88df9fd6bd55748c81362f"
)
SPEED_OBJECTIVE_V44_SOURCE_MIGRATION_BUNDLE_SHA256 = (
    "9243d974452407b68155c37934259eadb2e8c4dba722f9c9e53e7418596a3e9f"
)
SPEED_OBJECTIVE_V44_SOURCE_CONTINUATION_IDENTITY_SHA256 = (
    "296ee41a82efa5a0d39867b683c58007d803f157aec0796ba0aabaf3666d8445"
)
SPEED_OBJECTIVE_V44_SOURCE_BEST_FINISH_TIME_MS = 53_110
SPEED_OBJECTIVE_V44_SOURCE_TRANSITION_SHA256 = (
    "52a3996868f2c61d402701ac0fd16e65836e639ace9883a3d71bb0ade7f15587"
)
QRSAC_NSTEP5_SOURCE_CHECKPOINT_SHA256 = SPEED_OBJECTIVE_V44_SOURCE_CHECKPOINT_SHA256
QRSAC_NSTEP5_SOURCE_CONTINUATION_IDENTITY_SHA256 = (
    SPEED_OBJECTIVE_V44_SOURCE_CONTINUATION_IDENTITY_SHA256
)
QRSAC_NSTEP5_SOURCE_TRANSITION_SHA256 = SPEED_OBJECTIVE_V44_SOURCE_TRANSITION_SHA256
QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS = SPEED_OBJECTIVE_V44_SOURCE_ENVIRONMENT_STEPS
QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES = SPEED_OBJECTIVE_V44_SOURCE_TRAINING_UPDATES
QRSAC_NSTEP5_SOURCE_BEST_FINISH_TIME_MS = SPEED_OBJECTIVE_V44_SOURCE_BEST_FINISH_TIME_MS
SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_SAMPLES = 303_514
SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_JOURNAL_SHA256 = (
    "ee229f3bdbe8c9f855864ebad9cf6c7debe553eda3870f82270c22dd8e6d4326"
)
SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_RECORD_SHA256 = (
    "9d600c6de12d954a68755488d013870e3042fdfd78e7001098744ec2f3ee133a"
)
SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_STATE_SHA256 = (
    "d7253f71c7fc715a2ef6d054f7296a1721daa6765e383c192ae4b1beb727e003"
)
SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_STATE_BYTES = 5_056
SPEED_OBJECTIVE_V44_SOURCE_ACTOR_REVISION = 16_456
SPEED_OBJECTIVE_V44_SOURCE_ACTOR_TRANSITION_ID = 1_238_956
SPEED_OBJECTIVE_V44_SOURCE_ACTOR_TRAINING_UPDATES = 1_238_924
SPEED_OBJECTIVE_V44_SOURCE_ACTOR_PAYLOAD_SHA256 = (
    "e09a7894f3ec37a0e3150b82a360fdfee07cbd576a7383f435d985e362d2257c"
)
SPEED_OBJECTIVE_V44_SOURCE_ACTOR_PAYLOAD_BYTES = 49_293
SPEED_OBJECTIVE_V44_SOURCE_ACTOR_CREATED_UNIX_NS = 1_786_434_571_920_583_226
EQUIVALENCE_NOTE = (
    "The distributed learner and collector use domain-separated RNG streams and are "
    "intentionally not bitwise-equivalent to the prior synchronous interleaved stream."
)

RNGDomain = Literal["learner_gpu", "collector_action"]

_CRITICAL_PATHS: dict[str, tuple[str, ...]] = {
    "actor": ("learner", "actor"),
    "critic": ("learner", "critic"),
    "target_critic": ("learner", "target_critic"),
    "actor_optimizer": ("learner", "actor_optimizer"),
    "critic_optimizer": ("learner", "critic_optimizer"),
    "alpha_optimizer": ("learner", "alpha_optimizer"),
    "log_alpha": ("learner", "log_alpha"),
    "learner_numpy_rng": ("learner", "numpy_random_state"),
    "learner_python_rng": ("learner", "python_random_state"),
    "learner_torch_rng": ("learner", "torch_random_state"),
    "replay": ("replay",),
    "counters": ("counters",),
    "achievements": ("achievements",),
    "normalization": ("normalization",),
    "environment_boundary": ("environment_state",),
    "lineage": ("lineage",),
}


class DistributedMigrationError(ValueError):
    """Raised when a migration is not an exact, auditable substrate-only conversion."""


class StateDictLoader(Protocol):
    def load_state_dict(self, state: dict[str, Any]) -> None: ...


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for distributed checkpoint migration") from exc
    return torch


def _sha256(value: Any, context: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise DistributedMigrationError(f"{context} must be a 64-character SHA-256 hex digest")
    return value.lower()


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DistributedMigrationError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise DistributedMigrationError(f"could not hash {path}: {exc}") from exc
    return digest.hexdigest()


def _digest_blob(hasher: Any, value: bytes) -> None:
    hasher.update(struct.pack(">Q", len(value)))
    hasher.update(value)


def _update_state_digest(hasher: Any, value: Any) -> None:
    torch = _torch()
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        hasher.update(b"torch_tensor\x00")
        _digest_blob(hasher, str(tensor.dtype).encode("utf-8"))
        _digest_blob(hasher, repr(tuple(tensor.shape)).encode("ascii"))
        try:
            raw = tensor.numpy().tobytes(order="C")
        except (TypeError, RuntimeError) as exc:
            raise DistributedMigrationError(
                f"unsupported tensor dtype in migration digest: {tensor.dtype}"
            ) from exc
        _digest_blob(hasher, raw)
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        hasher.update(b"numpy_array\x00")
        _digest_blob(hasher, array.dtype.str.encode("ascii"))
        _digest_blob(hasher, repr(array.shape).encode("ascii"))
        _digest_blob(hasher, array.tobytes(order="C"))
        return
    if isinstance(value, np.generic):
        hasher.update(b"numpy_scalar\x00")
        _digest_blob(hasher, value.dtype.str.encode("ascii"))
        _digest_blob(hasher, value.tobytes())
        return
    if value is None:
        hasher.update(b"none\x00")
        return
    if isinstance(value, bool):
        hasher.update(b"bool\x00\x01" if value else b"bool\x00\x00")
        return
    if isinstance(value, int):
        hasher.update(b"int\x00")
        _digest_blob(hasher, str(value).encode("ascii"))
        return
    if isinstance(value, float):
        hasher.update(b"float\x00")
        hasher.update(struct.pack(">d", value))
        return
    if isinstance(value, str):
        hasher.update(b"str\x00")
        _digest_blob(hasher, value.encode("utf-8"))
        return
    if isinstance(value, bytes):
        hasher.update(b"bytes\x00")
        _digest_blob(hasher, value)
        return
    if isinstance(value, Mapping):
        hasher.update(b"mapping\x00")
        entries: list[tuple[str, Any, Any]] = []
        for key, item in value.items():
            entries.append((state_digest(key), key, item))
        for _key_digest, key, item in sorted(entries, key=lambda entry: entry[0]):
            _update_state_digest(hasher, key)
            _update_state_digest(hasher, item)
        hasher.update(b"mapping_end\x00")
        return
    if isinstance(value, tuple):
        hasher.update(b"tuple\x00")
        for item in value:
            _update_state_digest(hasher, item)
        hasher.update(b"tuple_end\x00")
        return
    if isinstance(value, list):
        hasher.update(b"list\x00")
        for item in value:
            _update_state_digest(hasher, item)
        hasher.update(b"list_end\x00")
        return
    raise DistributedMigrationError(
        f"unsupported checkpoint value type in migration digest: {type(value).__name__}"
    )


def state_digest(value: Any) -> str:
    """Return a deterministic value digest for nested torch/NumPy checkpoint state."""

    hasher = hashlib.sha256()
    _update_state_digest(hasher, value)
    return hasher.hexdigest()


def _nested(value: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = value
    for name in path:
        if not isinstance(current, Mapping) or name not in current:
            raise DistributedMigrationError(
                f"checkpoint is missing protected path {'.'.join(path)}"
            )
        current = current[name]
    return current


def _critical_digests(payload: Mapping[str, Any]) -> dict[str, str]:
    return {name: state_digest(_nested(payload, path)) for name, path in _CRITICAL_PATHS.items()}


def _identity_without_sha(identity: Mapping[str, Any]) -> dict[str, Any]:
    core = copy.deepcopy(dict(identity))
    core.pop("sha256", None)
    return core


def _identity_sha256(identity: Mapping[str, Any]) -> str:
    core = _identity_without_sha(identity)
    encoded = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_identity(identity: Any, context: str) -> dict[str, Any]:
    if not isinstance(identity, dict):
        raise DistributedMigrationError(f"{context} must be an object")
    observed = _sha256(identity.get("sha256"), f"{context} digest")
    expected = _identity_sha256(identity)
    if not hmac.compare_digest(observed, expected):
        raise DistributedMigrationError(f"{context} internal SHA-256 mismatch")
    return identity


def _expected_distributed_identity(source_identity: Mapping[str, Any]) -> dict[str, Any]:
    expected = _identity_without_sha(source_identity)
    try:
        algorithm = expected["config"]["algorithm"]
        source_device = algorithm["device"]
    except (KeyError, TypeError) as exc:
        raise DistributedMigrationError("continuation identity has no algorithm device") from exc
    if source_device != "cpu":
        raise DistributedMigrationError("migration source identity must use algorithm.device=cpu")
    algorithm["device"] = "cuda:0"
    digest = hashlib.sha256(
        json.dumps(expected, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return {**expected, "sha256": digest}


def _source_projection(
    migrated_checkpoint: Mapping[str, Any], source_identity: Mapping[str, Any]
) -> dict[str, Any]:
    projection = copy.deepcopy(dict(migrated_checkpoint))
    try:
        projection["effective_device"] = "cpu"
        projection["config"]["algorithm"]["device"] = "cpu"
        projection["continuation_identity"] = copy.deepcopy(dict(source_identity))
        projection["learner"]["config"]["device"] = "cpu"
    except (KeyError, TypeError) as exc:
        raise DistributedMigrationError(
            "migrated checkpoint device metadata is incomplete"
        ) from exc
    return projection


def _torch_rng_bytes(state: Any) -> bytes:
    torch = _torch()
    if not torch.is_tensor(state):
        raise DistributedMigrationError("parent torch RNG state is not a tensor")
    tensor = state.detach().cpu().contiguous()
    if tensor.dtype != torch.uint8 or tensor.ndim != 1 or tensor.numel() == 0:
        raise DistributedMigrationError("parent torch RNG state has an invalid shape or dtype")
    return cast(bytes, tensor.numpy().tobytes(order="C"))


@dataclass(frozen=True, slots=True)
class RNGStreamProvenance:
    domain: RNGDomain
    seed: int
    derivation_sha256: str
    reference_cpu_state: Any
    reference_cpu_state_sha256: str
    target_state_semantics: str

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "seed": self.seed,
            "derivation_sha256": self.derivation_sha256,
            "reference_cpu_state": self.reference_cpu_state,
            "reference_cpu_state_sha256": self.reference_cpu_state_sha256,
            "target_state_semantics": self.target_state_semantics,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> RNGStreamProvenance:
        expected = {
            "domain",
            "seed",
            "derivation_sha256",
            "reference_cpu_state",
            "reference_cpu_state_sha256",
            "target_state_semantics",
        }
        if set(state) != expected:
            raise DistributedMigrationError("RNG stream fields do not match schema")
        domain = state["domain"]
        if domain not in {"learner_gpu", "collector_action"}:
            raise DistributedMigrationError("RNG stream domain is invalid")
        semantics = state["target_state_semantics"]
        if not isinstance(semantics, str) or not semantics:
            raise DistributedMigrationError("RNG target-state semantics are invalid")
        return cls(
            domain=cast(RNGDomain, domain),
            seed=_integer(state["seed"], "RNG stream seed"),
            derivation_sha256=_sha256(state["derivation_sha256"], "RNG derivation material"),
            reference_cpu_state=state["reference_cpu_state"],
            reference_cpu_state_sha256=_sha256(
                state["reference_cpu_state_sha256"], "reference CPU RNG state"
            ),
            target_state_semantics=semantics,
        )


def _derive_rng_stream(
    *,
    extraction_key: bytes,
    domain: RNGDomain,
) -> RNGStreamProvenance:
    torch = _torch()
    material = hmac.new(
        extraction_key,
        b"tmrl-speedrun/distributed-rng/" + domain.encode("ascii") + b"\x01",
        hashlib.sha256,
    ).digest()
    seed = int.from_bytes(material[:8], "big") & ((1 << 63) - 1)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    reference_state = generator.get_state().clone()
    reference_sha = hashlib.sha256(_torch_rng_bytes(reference_state)).hexdigest()
    semantics = (
        "manual_seed_on_cuda_0_then_checkpoint_backend_native_state"
        if domain == "learner_gpu"
        else "exact_reference_cpu_torch_generator_state"
    )
    return RNGStreamProvenance(
        domain=domain,
        seed=seed,
        derivation_sha256=hashlib.sha256(material).hexdigest(),
        reference_cpu_state=reference_state,
        reference_cpu_state_sha256=reference_sha,
        target_state_semantics=semantics,
    )


def _derive_rng_split(
    parent_checkpoint_sha256: str, parent_torch_rng_state: Any
) -> tuple[str, RNGStreamProvenance, RNGStreamProvenance]:
    parent_sha = _sha256(parent_checkpoint_sha256, "parent checkpoint")
    parent_rng_bytes = _torch_rng_bytes(parent_torch_rng_state)
    parent_rng_sha = hashlib.sha256(parent_rng_bytes).hexdigest()
    extraction_input = (
        b"tmrl-speedrun/distributed-rng/source-v1\x00"
        + bytes.fromhex(parent_sha)
        + struct.pack(">Q", len(parent_rng_bytes))
        + parent_rng_bytes
    )
    extraction_key = hmac.new(
        b"tmrl-speedrun/distributed-rng/extract-v1",
        extraction_input,
        hashlib.sha256,
    ).digest()
    return (
        parent_rng_sha,
        _derive_rng_stream(extraction_key=extraction_key, domain="learner_gpu"),
        _derive_rng_stream(extraction_key=extraction_key, domain="collector_action"),
    )


def _preserve_distributed_rng_stream(
    source: Mapping[str, Any],
    exact_state: Any,
    *,
    domain: RNGDomain,
    target_state_semantics: str,
) -> RNGStreamProvenance:
    """Carry an already-advanced distributed RNG stream across a config-only branch.

    This is deliberately distinct from the one-time CPU-to-distributed RNG split. A live
    distributed branch must continue from the checkpointed/journaled generator state rather
    than replaying the original derived seed.
    """

    prior = RNGStreamProvenance.from_state_dict(source)
    if prior.domain != domain:
        raise DistributedMigrationError(f"source {domain} RNG provenance has the wrong domain")
    if not isinstance(target_state_semantics, str) or not target_state_semantics:
        raise DistributedMigrationError("preserved RNG semantics must be non-empty")
    torch = _torch()
    if not torch.is_tensor(exact_state):
        raise DistributedMigrationError(f"preserved {domain} RNG state is not a tensor")
    state = exact_state.detach().cpu().contiguous().clone()
    if state.dtype != torch.uint8 or state.ndim != 1 or state.numel() == 0:
        raise DistributedMigrationError(f"preserved {domain} RNG state is invalid")
    state_sha = hashlib.sha256(_torch_rng_bytes(state)).hexdigest()
    return RNGStreamProvenance(
        domain=domain,
        seed=prior.seed,
        derivation_sha256=prior.derivation_sha256,
        reference_cpu_state=state,
        reference_cpu_state_sha256=state_sha,
        target_state_semantics=target_state_semantics,
    )


@dataclass(frozen=True, slots=True)
class DistributedMigrationBundle:
    provenance: dict[str, Any]
    source_continuation_identity: dict[str, Any]
    distributed_continuation_identity: dict[str, Any]
    migrated_checkpoint: dict[str, Any]
    integrity: dict[str, Any]
    learner_gpu_rng: RNGStreamProvenance
    collector_action_rng: RNGStreamProvenance
    kind: str = MIGRATION_KIND

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MIGRATION_SCHEMA_VERSION,
            "kind": self.kind,
            "provenance": self.provenance,
            "source_continuation_identity": self.source_continuation_identity,
            "distributed_continuation_identity": self.distributed_continuation_identity,
            "migrated_checkpoint": self.migrated_checkpoint,
            "integrity": self.integrity,
            "rng_split": {
                "schema_version": RNG_SPLIT_SCHEMA_VERSION,
                "derivation": RNG_DERIVATION,
                "learner_gpu": self.learner_gpu_rng.to_state_dict(),
                "collector_action": self.collector_action_rng.to_state_dict(),
            },
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> DistributedMigrationBundle:
        expected = {
            "schema_version",
            "kind",
            "provenance",
            "source_continuation_identity",
            "distributed_continuation_identity",
            "migrated_checkpoint",
            "integrity",
            "rng_split",
        }
        if set(state) != expected:
            raise DistributedMigrationError("migration bundle fields do not match schema")
        if state["schema_version"] != MIGRATION_SCHEMA_VERSION:
            raise DistributedMigrationError("migration bundle schema version mismatch")
        if state["kind"] not in {
            MIGRATION_KIND,
            PURE_RL_BRANCH_KIND,
            LATCHED_CONTROL_BRANCH_KIND,
            HYBRID_PEDAL_BRANCH_KIND,
            REWARD_TIME_BRANCH_KIND,
            SPEED_OBJECTIVE_STABLE_BRANCH_KIND,
            SPEED_OBJECTIVE_GUARDED_BRANCH_KIND,
            SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND,
            QRSAC_NSTEP5_BRANCH_KIND,
            QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
            QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
            QRSAC_SPEED_VNEXT_BRANCH_KIND,
            QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND,
            QRSAC_EXPLORATION_BRANCH_KIND,
            QRSAC_INDEPENDENT_PEDALS_BRANCH_KIND,
            QRSAC_CRITIC_CALIBRATED_BRANCH_KIND,
            QRSAC_ACTOR_CONTROL_BRANCH_KIND,
            QRSAC_GEOMETRY_PREVIEW_BRANCH_KIND,
            REFERENCE_PENALTY_BRANCH_KIND,
            CRITIC_LR_BRANCH_KIND,
            TARGET_TRUNCATION_BRANCH_KIND,
            TARGET_ENTROPY_BRANCH_KIND,
            QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND,
            QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
            QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
            CROSSQ_BRANCH_KIND,
        }:
            raise DistributedMigrationError("migration bundle kind mismatch")
        mappings: dict[str, dict[str, Any]] = {}
        for name in (
            "provenance",
            "source_continuation_identity",
            "distributed_continuation_identity",
            "migrated_checkpoint",
            "integrity",
            "rng_split",
        ):
            value = state[name]
            if not isinstance(value, dict):
                raise DistributedMigrationError(f"migration {name} must be an object")
            mappings[name] = value
        rng_split = mappings["rng_split"]
        if set(rng_split) != {
            "schema_version",
            "derivation",
            "learner_gpu",
            "collector_action",
        }:
            raise DistributedMigrationError("migration RNG split fields do not match schema")
        if (
            rng_split["schema_version"] != RNG_SPLIT_SCHEMA_VERSION
            or rng_split["derivation"] != RNG_DERIVATION
        ):
            raise DistributedMigrationError("migration RNG split schema/derivation mismatch")
        learner_rng = rng_split["learner_gpu"]
        collector_rng = rng_split["collector_action"]
        if not isinstance(learner_rng, dict) or not isinstance(collector_rng, dict):
            raise DistributedMigrationError("migration RNG streams must be objects")
        return cls(
            provenance=mappings["provenance"],
            source_continuation_identity=mappings["source_continuation_identity"],
            distributed_continuation_identity=mappings["distributed_continuation_identity"],
            migrated_checkpoint=mappings["migrated_checkpoint"],
            integrity=mappings["integrity"],
            learner_gpu_rng=RNGStreamProvenance.from_state_dict(learner_rng),
            collector_action_rng=RNGStreamProvenance.from_state_dict(collector_rng),
            kind=str(state["kind"]),
        )


def _validate_rng_stream(observed: RNGStreamProvenance, expected: RNGStreamProvenance) -> None:
    if observed.domain != expected.domain:
        raise DistributedMigrationError("migration RNG stream domain mismatch")
    if observed.seed != expected.seed:
        raise DistributedMigrationError("migration RNG stream seed mismatch")
    if observed.derivation_sha256 != expected.derivation_sha256:
        raise DistributedMigrationError("migration RNG derivation digest mismatch")
    observed_state_sha = hashlib.sha256(_torch_rng_bytes(observed.reference_cpu_state)).hexdigest()
    if observed_state_sha != observed.reference_cpu_state_sha256:
        raise DistributedMigrationError("migration reference RNG state SHA-256 mismatch")
    if observed.reference_cpu_state_sha256 != expected.reference_cpu_state_sha256:
        raise DistributedMigrationError("migration reference RNG state differs from derivation")
    if observed.target_state_semantics != expected.target_state_semantics:
        raise DistributedMigrationError("migration RNG target-state semantics mismatch")


def _validate_exact_migration_bundle(bundle: DistributedMigrationBundle) -> None:
    provenance = bundle.provenance
    expected_provenance_keys = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
    }
    if set(provenance) != expected_provenance_keys:
        raise DistributedMigrationError("migration provenance fields do not match schema")
    if not isinstance(provenance["parent_checkpoint_path"], str):
        raise DistributedMigrationError("migration parent checkpoint path must be a string")
    parent_sha = _sha256(provenance["parent_checkpoint_sha256"], "parent checkpoint")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("migration parent must be strict checkpoint schema v2")
    if provenance["source_device"] != "cpu" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("migration device provenance is not cpu -> cuda:0")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("migration RNG derivation provenance mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("migration must not claim synchronous RNG equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("migration RNG equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "source continuation identity"
    )
    distributed_identity = _validate_identity(
        bundle.distributed_continuation_identity,
        "distributed continuation identity",
    )
    expected_identity = _expected_distributed_identity(source_identity)
    if distributed_identity != expected_identity:
        raise DistributedMigrationError(
            "distributed identity differs by more than algorithm.device cpu -> cuda:0"
        )

    migrated = bundle.migrated_checkpoint
    if migrated.get("schema_version") != 2:
        raise DistributedMigrationError("migrated learner checkpoint is not schema v2")
    if migrated.get("effective_device") != "cuda:0":
        raise DistributedMigrationError("migrated checkpoint effective device is not cuda:0")
    try:
        if migrated["config"]["algorithm"]["device"] != "cuda:0":
            raise DistributedMigrationError("migrated config device is not cuda:0")
        if migrated["learner"]["config"]["device"] != "cuda:0":
            raise DistributedMigrationError("migrated learner config device is not cuda:0")
    except (KeyError, TypeError) as exc:
        raise DistributedMigrationError(
            "migrated checkpoint device metadata is incomplete"
        ) from exc
    if migrated.get("continuation_identity") != distributed_identity:
        raise DistributedMigrationError("migrated checkpoint continuation identity mismatch")

    integrity = bundle.integrity
    expected_integrity_keys = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "critical_source_sha256",
        "critical_migrated_sha256",
    }
    if set(integrity) != expected_integrity_keys:
        raise DistributedMigrationError("migration integrity fields do not match schema")
    source_digest = _sha256(integrity["source_payload_sha256"], "source payload")
    migrated_digest = _sha256(integrity["migrated_payload_sha256"], "migrated payload")
    if state_digest(migrated) != migrated_digest:
        raise DistributedMigrationError("migrated checkpoint payload digest mismatch")
    if state_digest(_source_projection(migrated, source_identity)) != source_digest:
        raise DistributedMigrationError(
            "migrated checkpoint changed state beyond allowed device metadata"
        )
    source_critical = integrity["critical_source_sha256"]
    migrated_critical = integrity["critical_migrated_sha256"]
    if not isinstance(source_critical, dict) or not isinstance(migrated_critical, dict):
        raise DistributedMigrationError("migration critical digests must be objects")
    observed_critical = _critical_digests(migrated)
    if observed_critical != source_critical or observed_critical != migrated_critical:
        raise DistributedMigrationError("protected learner/replay/checkpoint value digest mismatch")

    parent_torch_rng_state = _nested(migrated, ("learner", "torch_random_state"))
    parent_rng_sha, expected_learner_rng, expected_collector_rng = _derive_rng_split(
        parent_sha, parent_torch_rng_state
    )
    if _sha256(provenance["parent_torch_rng_sha256"], "parent torch RNG") != parent_rng_sha:
        raise DistributedMigrationError("migration parent torch RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, expected_learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, expected_collector_rng)
    if bundle.learner_gpu_rng.seed == bundle.collector_action_rng.seed:
        raise DistributedMigrationError("migration RNG domains were not separated")


def _validate_pure_rl_branch_bundle(bundle: DistributedMigrationBundle) -> None:
    provenance = bundle.provenance
    required = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != required:
        raise DistributedMigrationError("pure-RL branch provenance fields do not match schema")
    if not isinstance(provenance["parent_checkpoint_path"], str):
        raise DistributedMigrationError("branch parent checkpoint path must be a string")
    parent_sha = _sha256(provenance["parent_checkpoint_sha256"], "branch parent checkpoint")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("pure-RL branch source must be checkpoint schema v2")
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("pure-RL branch must remain on cuda:0/ROCm")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("branch RNG derivation provenance mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("branch must not claim bitwise continuation equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("branch RNG equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "branch source continuation identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "branch target continuation identity"
    )
    if source_identity == target_identity:
        raise DistributedMigrationError("pure-RL branch target identity did not change")

    branch = provenance["branch"]
    if not isinstance(branch, dict):
        raise DistributedMigrationError("branch provenance must be an object")
    expected_branch_keys = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "target_continuation_identity_sha256",
        "config_changes",
        "replay_transformation",
    }
    if set(branch) != expected_branch_keys:
        raise DistributedMigrationError("branch provenance detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != PURE_RL_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] != "distributed_champion"
    ):
        raise DistributedMigrationError("branch provenance is not a pure-RL champion branch")
    _integer(branch["source_environment_steps"], "branch source environment steps")
    _integer(branch["source_training_updates"], "branch source training updates")
    _integer(branch["source_best_finish_time_ms"], "branch source best time", minimum=1)
    _sha256(branch["source_transition_sha256"], "branch source transition")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("branch source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("branch target identity provenance mismatch")
    expected_changes = {
        "replay.capacity": {"from": 10000, "to": 100000},
        "reward.stuck": {"from": -2.0, "to": -10.0},
        "algorithm.gamma": {"from": 0.99, "to": 0.99},
    }
    if branch["config_changes"] != expected_changes:
        raise DistributedMigrationError(
            "branch config changes are not the approved stable-replay v1 set"
        )

    migrated = bundle.migrated_checkpoint
    if migrated.get("schema_version") != 2:
        raise DistributedMigrationError("branch migrated checkpoint is not schema v2")
    if migrated.get("kind") != "distributed_branch_bootstrap":
        raise DistributedMigrationError("branch migrated checkpoint kind mismatch")
    if migrated.get("training_source") != "continued_pure_rl_policy":
        raise DistributedMigrationError("branch migrated checkpoint training source is not pure RL")
    if migrated.get("effective_device") != "cuda:0":
        raise DistributedMigrationError("branch migrated checkpoint device is not cuda:0")
    if migrated.get("continuation_identity") != target_identity:
        raise DistributedMigrationError("branch migrated checkpoint target identity mismatch")
    protected = migrated.get("protected_success_replay")
    if not isinstance(protected, dict) or protected.get("schema_version") != 1:
        raise DistributedMigrationError("branch protected-success replay state is missing")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "learner_source_sha256",
        "learner_migrated_sha256",
        "source_replay_rewards_sha256",
        "migrated_replay_rewards_sha256",
        "source_replay_sha256",
        "migrated_replay_sha256",
        "protected_success_replay_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("branch integrity fields do not match schema")
    if state_digest(migrated) != _sha256(
        integrity["migrated_payload_sha256"], "branch migrated payload"
    ):
        raise DistributedMigrationError("branch migrated payload digest mismatch")
    learner_digest = state_digest(migrated.get("learner"))
    if learner_digest != _sha256(integrity["learner_migrated_sha256"], "branch learner"):
        raise DistributedMigrationError("branch learner digest mismatch")
    if integrity["learner_source_sha256"] != integrity["learner_migrated_sha256"]:
        raise DistributedMigrationError("branch learner/optimizer state was not preserved exactly")
    if state_digest(migrated.get("replay")) != _sha256(
        integrity["migrated_replay_sha256"], "branch replay"
    ):
        raise DistributedMigrationError("branch replay digest mismatch")
    if state_digest(protected) != _sha256(
        integrity["protected_success_replay_sha256"], "branch protected replay"
    ):
        raise DistributedMigrationError("branch protected replay digest mismatch")

    parent_torch_rng_state = _nested(migrated, ("learner", "torch_random_state"))
    parent_rng_sha, expected_learner_rng, expected_collector_rng = _derive_rng_split(
        parent_sha, parent_torch_rng_state
    )
    if _sha256(provenance["parent_torch_rng_sha256"], "branch parent torch RNG") != parent_rng_sha:
        raise DistributedMigrationError("branch parent torch RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, expected_learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, expected_collector_rng)


def _validate_latched_control_branch_bundle(bundle: DistributedMigrationBundle) -> None:
    provenance = bundle.provenance
    required = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != required:
        raise DistributedMigrationError(
            "latched-control branch provenance fields do not match schema"
        )
    parent_sha = _sha256(provenance["parent_checkpoint_sha256"], "latched branch parent")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError(
            "latched-control branch source must be checkpoint schema v2"
        )
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("latched-control branch must remain on cuda:0/ROCm")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("latched-control branch RNG derivation mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("latched-control branch cannot claim bitwise equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("latched-control branch RNG equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "latched branch source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "latched branch target identity"
    )
    if source_identity == target_identity:
        raise DistributedMigrationError("latched-control target identity did not change")
    branch = provenance.get("branch")
    if not isinstance(branch, dict):
        raise DistributedMigrationError("latched-control branch provenance is missing")
    expected_branch_keys = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "target_continuation_identity_sha256",
        "config_changes",
    }
    if set(branch) != expected_branch_keys:
        raise DistributedMigrationError("latched-control branch detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != LATCHED_CONTROL_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] not in {"distributed_final", "distributed_champion"}
    ):
        raise DistributedMigrationError("latched-control branch provenance is not pure RL")
    _integer(branch["source_environment_steps"], "latched source environment steps")
    _integer(branch["source_training_updates"], "latched source training updates")
    _integer(branch["source_best_finish_time_ms"], "latched source best time", minimum=1)
    _sha256(branch["source_transition_sha256"], "latched source transition")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("latched source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("latched target identity provenance mismatch")
    changes = branch["config_changes"]
    if not isinstance(changes, dict) or changes.get("action.control_semantics") != {
        "from": "pulse_neutral_v1",
        "to": "latched_watchdog_v2",
    }:
        raise DistributedMigrationError("latched-control branch semantics change is invalid")
    watchdog = changes.get("action.hold_watchdog_timeout_s")
    if (
        not isinstance(watchdog, dict)
        or watchdog.get("from") is not None
        or not isinstance(watchdog.get("to"), (int, float))
        or float(watchdog["to"]) <= 0.0
    ):
        raise DistributedMigrationError("latched-control watchdog provenance is invalid")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("training_source") != "continued_pure_rl_policy"
        or migrated.get("effective_device") != "cuda:0"
        or migrated.get("continuation_identity") != target_identity
    ):
        raise DistributedMigrationError("latched-control migrated checkpoint metadata is invalid")
    protected = migrated.get("protected_success_replay")
    if not isinstance(protected, dict) or protected.get("schema_version") != 1:
        raise DistributedMigrationError("latched-control branch must preserve protected replay")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "learner_source_sha256",
        "learner_migrated_sha256",
        "replay_source_sha256",
        "replay_migrated_sha256",
        "protected_source_sha256",
        "protected_migrated_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("latched-control integrity fields do not match schema")
    if state_digest(migrated) != _sha256(
        integrity["migrated_payload_sha256"], "latched migrated payload"
    ):
        raise DistributedMigrationError("latched-control migrated payload digest mismatch")
    for label in ("learner", "replay", "protected"):
        if integrity[f"{label}_source_sha256"] != integrity[f"{label}_migrated_sha256"]:
            raise DistributedMigrationError(f"latched-control {label} state was not preserved")
    if state_digest(migrated.get("learner")) != integrity["learner_migrated_sha256"]:
        raise DistributedMigrationError("latched-control learner digest mismatch")
    if state_digest(migrated.get("replay")) != integrity["replay_migrated_sha256"]:
        raise DistributedMigrationError("latched-control replay digest mismatch")
    if state_digest(protected) != integrity["protected_migrated_sha256"]:
        raise DistributedMigrationError("latched-control protected replay digest mismatch")

    parent_torch_rng_state = _nested(migrated, ("learner", "torch_random_state"))
    parent_rng_sha, expected_learner_rng, expected_collector_rng = _derive_rng_split(
        parent_sha, parent_torch_rng_state
    )
    if _sha256(provenance["parent_torch_rng_sha256"], "latched parent torch RNG") != parent_rng_sha:
        raise DistributedMigrationError("latched-control parent torch RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, expected_learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, expected_collector_rng)


def _validate_hybrid_pedal_branch_bundle(bundle: DistributedMigrationBundle) -> None:
    provenance = bundle.provenance
    required = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != required:
        raise DistributedMigrationError("hybrid-pedal branch provenance fields do not match schema")
    parent_sha = _sha256(provenance["parent_checkpoint_sha256"], "hybrid branch parent")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("hybrid-pedal source must be checkpoint schema v2")
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("hybrid-pedal branch must remain on cuda:0/ROCm")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("hybrid-pedal branch RNG derivation mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("hybrid-pedal branch cannot claim bitwise equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("hybrid-pedal branch RNG equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "hybrid branch source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "hybrid branch target identity"
    )
    if source_identity == target_identity:
        raise DistributedMigrationError("hybrid-pedal target identity did not change")
    branch = provenance.get("branch")
    if not isinstance(branch, dict):
        raise DistributedMigrationError("hybrid-pedal branch provenance is missing")
    expected_branch_keys = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "target_continuation_identity_sha256",
        "config_changes",
        "learner_migration",
    }
    if set(branch) != expected_branch_keys:
        raise DistributedMigrationError("hybrid-pedal branch detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != HYBRID_PEDAL_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] not in {"distributed_final", "distributed_champion"}
    ):
        raise DistributedMigrationError("hybrid-pedal branch provenance is not pure RL")
    _integer(branch["source_environment_steps"], "hybrid source environment steps")
    _integer(branch["source_training_updates"], "hybrid source training updates")
    _integer(branch["source_best_finish_time_ms"], "hybrid source best time", minimum=1)
    _sha256(branch["source_transition_sha256"], "hybrid source transition")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("hybrid source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("hybrid target identity provenance mismatch")
    expected_changes = {
        "algorithm.name": {"from": "sac", "to": "hybrid_sac"},
        "action.control_semantics": {
            "from": "latched_watchdog_v2",
            "to": "latched_recoverable_watchdog_v3",
        },
        "action.mutually_exclusive_pedals": {"from": True, "to": False},
    }
    if branch["config_changes"] != expected_changes:
        raise DistributedMigrationError("hybrid branch config changes are not the approved set")
    if branch["learner_migration"] != {
        "actor_hidden_and_steering_transferred": True,
        "pedal_head_initialized_from_continuous_means": True,
        "critic_q_function_preserved_for_all_four_binary_pedal_tuples": True,
        "actor_optimizer_reset": True,
        "critic_optimizer_reset": True,
        "alpha_optimizer_reset": True,
        "entropy_alpha_value_preserved": True,
        "replay_preserved_exactly": True,
        "protected_replay_preserved_exactly": True,
    }:
        raise DistributedMigrationError("hybrid learner migration provenance mismatch")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
    ):
        raise DistributedMigrationError("hybrid migrated checkpoint schema/kind mismatch")
    if migrated.get("training_source") != "continued_pure_rl_policy":
        raise DistributedMigrationError("hybrid migrated checkpoint is not pure RL")
    if migrated.get("effective_device") != "cuda:0":
        raise DistributedMigrationError("hybrid migrated checkpoint device is not cuda:0")
    if migrated.get("continuation_identity") != target_identity:
        raise DistributedMigrationError("hybrid migrated checkpoint target identity mismatch")
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    if not all(isinstance(value, dict) for value in (learner, replay, protected, counters)):
        raise DistributedMigrationError("hybrid migrated learner/replay state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert isinstance(counters, dict)
    if learner.get("algorithm") != "hybrid_sac" or learner.get("action_dim") != 3:
        raise DistributedMigrationError(
            "hybrid migrated learner algorithm/action dimension mismatch"
        )
    if learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("hybrid learner updates differ from counters")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError("hybrid replay count differs from counters")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "learner_source_sha256",
        "learner_migrated_sha256",
        "replay_source_sha256",
        "replay_migrated_sha256",
        "protected_source_sha256",
        "protected_migrated_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("hybrid branch integrity fields do not match schema")
    if state_digest(migrated) != _sha256(integrity["migrated_payload_sha256"], "hybrid payload"):
        raise DistributedMigrationError("hybrid migrated payload digest mismatch")
    if state_digest(learner) != _sha256(integrity["learner_migrated_sha256"], "hybrid learner"):
        raise DistributedMigrationError("hybrid learner digest mismatch")
    if integrity["learner_source_sha256"] == integrity["learner_migrated_sha256"]:
        raise DistributedMigrationError("hybrid learner unexpectedly remained bitwise identical")
    if state_digest(replay) != _sha256(integrity["replay_migrated_sha256"], "hybrid replay"):
        raise DistributedMigrationError("hybrid replay digest mismatch")
    if integrity["replay_source_sha256"] != integrity["replay_migrated_sha256"]:
        raise DistributedMigrationError("hybrid main replay was not preserved exactly")
    if state_digest(protected) != _sha256(
        integrity["protected_migrated_sha256"], "hybrid protected replay"
    ):
        raise DistributedMigrationError("hybrid protected replay digest mismatch")
    if integrity["protected_source_sha256"] != integrity["protected_migrated_sha256"]:
        raise DistributedMigrationError("hybrid protected replay was not preserved exactly")

    parent_torch_rng_state = _nested(migrated, ("learner", "torch_random_state"))
    parent_rng_sha, expected_learner_rng, expected_collector_rng = _derive_rng_split(
        parent_sha, parent_torch_rng_state
    )
    if _sha256(provenance["parent_torch_rng_sha256"], "hybrid parent torch RNG") != parent_rng_sha:
        raise DistributedMigrationError("hybrid parent torch RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, expected_learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, expected_collector_rng)


def _validate_reward_time_branch_bundle(bundle: DistributedMigrationBundle) -> None:
    provenance = bundle.provenance
    required = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != required:
        raise DistributedMigrationError("reward-time branch provenance fields do not match schema")
    parent_sha = _sha256(provenance["parent_checkpoint_sha256"], "reward-time parent")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("reward-time source must be checkpoint schema v2")
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("reward-time branch must remain on cuda:0/ROCm")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("reward-time branch RNG derivation mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("reward-time branch cannot claim bitwise equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("reward-time branch RNG equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "reward-time source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "reward-time target identity"
    )
    if source_identity == target_identity:
        raise DistributedMigrationError("reward-time target identity did not change")
    source_algorithm = source_identity.get("config", {}).get("algorithm")
    target_algorithm_identity = target_identity.get("config", {}).get("algorithm")
    if (
        not isinstance(source_algorithm, Mapping)
        or float(source_algorithm.get("gamma", 0.0)) != 0.99
        or not isinstance(target_algorithm_identity, Mapping)
        or float(target_algorithm_identity.get("gamma", 0.0)) != 0.999
    ):
        raise DistributedMigrationError("reward-time branch gamma identity mismatch")

    branch = provenance.get("branch")
    if not isinstance(branch, dict):
        raise DistributedMigrationError("reward-time branch provenance is missing")
    expected_branch_keys = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "target_continuation_identity_sha256",
        "config_changes",
        "reward_replay_transform",
    }
    if set(branch) != expected_branch_keys:
        raise DistributedMigrationError("reward-time branch detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != REWARD_TIME_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] not in {"distributed_final", "distributed_champion"}
    ):
        raise DistributedMigrationError("reward-time branch provenance is not pure RL")
    _integer(branch["source_environment_steps"], "reward-time source environment steps")
    _integer(branch["source_training_updates"], "reward-time source training updates")
    _integer(branch["source_best_finish_time_ms"], "reward-time source best time", minimum=1)
    _sha256(branch["source_transition_sha256"], "reward-time source transition")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("reward-time source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("reward-time target identity provenance mismatch")
    expected_changes = {
        "reward.time_per_s": {"from": -0.10, "to": -1.0},
        "algorithm.gamma": {"from": 0.99, "to": 0.999},
    }
    if branch["config_changes"] != expected_changes:
        raise DistributedMigrationError("reward-time branch config change is not approved")
    transform = branch["reward_replay_transform"]
    if not isinstance(transform, dict) or set(transform) != {
        "method",
        "source_time_per_s",
        "target_time_per_s",
        "main_changed_transitions",
        "protected_changed_transitions",
        "main_source_time_sum",
        "main_target_time_sum",
        "protected_source_time_sum",
        "protected_target_time_sum",
        "reward_component_schema_preserved",
        "historical_rewards_recomputed",
    }:
        raise DistributedMigrationError("reward-time replay transform provenance is invalid")
    if (
        transform["method"] != "rescale_existing_time_component_v1"
        or float(transform["source_time_per_s"]) != -0.10
        or float(transform["target_time_per_s"]) != -1.0
        or transform["reward_component_schema_preserved"] is not True
        or transform["historical_rewards_recomputed"] is not True
    ):
        raise DistributedMigrationError("reward-time replay transform semantics mismatch")
    _integer(transform["main_changed_transitions"], "reward-time main changed transitions")
    _integer(
        transform["protected_changed_transitions"],
        "reward-time protected changed transitions",
    )
    for name in (
        "main_source_time_sum",
        "main_target_time_sum",
        "protected_source_time_sum",
        "protected_target_time_sum",
    ):
        try:
            value = float(transform[name])
        except (TypeError, ValueError) as exc:
            raise DistributedMigrationError(f"reward-time {name} must be numeric") from exc
        if not np.isfinite(value):
            raise DistributedMigrationError(f"reward-time {name} must be finite")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("training_source") != "continued_pure_rl_policy"
        or migrated.get("effective_device") != "cuda:0"
        or migrated.get("continuation_identity") != target_identity
    ):
        raise DistributedMigrationError("reward-time migrated checkpoint metadata is invalid")
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    if not all(isinstance(value, dict) for value in (learner, replay, protected, counters)):
        raise DistributedMigrationError("reward-time migrated state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict)
    assert isinstance(protected, dict) and isinstance(counters, dict)
    protected_replay = protected.get("replay")
    if not isinstance(protected_replay, dict):
        raise DistributedMigrationError("reward-time protected replay is invalid")
    if learner.get("algorithm") != "hybrid_sac" or learner.get("action_dim") != 3:
        raise DistributedMigrationError("reward-time learner is not hybrid SAC")
    if learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("reward-time learner update count is inconsistent")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError("reward-time replay count differs from environment steps")
    _validate_replay_reward_totals(replay, "reward-time main")
    _validate_replay_reward_totals(protected_replay, "reward-time protected")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "learner_source_sha256",
        "learner_migrated_sha256",
        "learner_state_except_gamma_source_sha256",
        "learner_state_except_gamma_migrated_sha256",
        "replay_source_sha256",
        "replay_migrated_sha256",
        "protected_source_sha256",
        "protected_migrated_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("reward-time integrity fields do not match schema")
    if state_digest(migrated) != _sha256(
        integrity["migrated_payload_sha256"], "reward-time migrated payload"
    ):
        raise DistributedMigrationError("reward-time migrated payload digest mismatch")
    if state_digest(learner) != _sha256(
        integrity["learner_migrated_sha256"], "reward-time learner"
    ):
        raise DistributedMigrationError("reward-time learner digest mismatch")
    learner_config = learner.get("config")
    if not isinstance(learner_config, Mapping):
        raise DistributedMigrationError("reward-time learner config is missing")
    if float(learner_config.get("gamma", 0.0)) != 0.999:
        raise DistributedMigrationError("reward-time learner gamma was not migrated to 0.999")
    target_algorithm = target_identity.get("config", {}).get("algorithm")
    if not isinstance(target_algorithm, Mapping):
        raise DistributedMigrationError("reward-time target algorithm identity is missing")
    expected_learner_config = normalized_algorithm_config(target_algorithm)
    if normalized_algorithm_config(learner_config) != expected_learner_config:
        raise DistributedMigrationError("reward-time learner config does not match target identity")
    if integrity["learner_source_sha256"] == integrity["learner_migrated_sha256"]:
        raise DistributedMigrationError("reward-time learner config gamma was not changed")
    migrated_except_gamma = state_digest(_learner_state_except_gamma(learner))
    if migrated_except_gamma != _sha256(
        integrity["learner_state_except_gamma_migrated_sha256"],
        "reward-time learner state except gamma",
    ):
        raise DistributedMigrationError("reward-time learner state-except-gamma digest mismatch")
    if (
        integrity["learner_state_except_gamma_source_sha256"]
        != integrity["learner_state_except_gamma_migrated_sha256"]
    ):
        raise DistributedMigrationError(
            "reward-time changed learner trainable/RNG state beyond algorithm.gamma"
        )
    if state_digest(replay) != _sha256(integrity["replay_migrated_sha256"], "reward-time replay"):
        raise DistributedMigrationError("reward-time replay digest mismatch")
    if integrity["replay_source_sha256"] == integrity["replay_migrated_sha256"]:
        raise DistributedMigrationError("reward-time main replay was not transformed")
    if state_digest(protected) != _sha256(
        integrity["protected_migrated_sha256"], "reward-time protected replay"
    ):
        raise DistributedMigrationError("reward-time protected replay digest mismatch")
    if integrity["protected_source_sha256"] == integrity["protected_migrated_sha256"]:
        raise DistributedMigrationError("reward-time protected replay was not transformed")

    parent_torch_rng_state = _nested(migrated, ("learner", "torch_random_state"))
    parent_rng_sha, expected_learner_rng, expected_collector_rng = _derive_rng_split(
        parent_sha, parent_torch_rng_state
    )
    if (
        _sha256(provenance["parent_torch_rng_sha256"], "reward-time parent torch RNG")
        != parent_rng_sha
    ):
        raise DistributedMigrationError("reward-time parent torch RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, expected_learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, expected_collector_rng)


def _validate_speed_objective_stable_branch_bundle(
    bundle: DistributedMigrationBundle,
) -> None:
    """Validate the conservative v4.2 speed-objective bootstrap.

    v4.2 deliberately combines the latest clean pure-RL replay/counters with the saved
    pure-RL best-time actor.  Reward and gamma keep the v4.1 speed semantics, while actor
    learning is made conservative and the critics are recalibrated offline with the actor
    frozen before any new Trackmania transition is collected.
    """

    provenance = bundle.provenance
    required = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != required:
        raise DistributedMigrationError(
            "stable speed-objective provenance fields do not match schema"
        )
    parent_sha = _sha256(provenance["parent_checkpoint_sha256"], "stable speed parent")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("stable speed source must be checkpoint schema v2")
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("stable speed branch must remain on cuda:0/ROCm")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("stable speed RNG derivation mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("stable speed branch cannot claim bitwise equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("stable speed RNG equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "stable speed source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "stable speed target identity"
    )
    if source_identity == target_identity:
        raise DistributedMigrationError("stable speed target identity did not change")
    source_cfg = source_identity.get("config")
    target_cfg = target_identity.get("config")
    if not isinstance(source_cfg, Mapping) or not isinstance(target_cfg, Mapping):
        raise DistributedMigrationError("stable speed continuation config identity is missing")
    source_algorithm = source_cfg.get("algorithm")
    target_algorithm = target_cfg.get("algorithm")
    source_reward = source_cfg.get("reward")
    target_reward = target_cfg.get("reward")
    if not all(
        isinstance(value, Mapping)
        for value in (source_algorithm, target_algorithm, source_reward, target_reward)
    ):
        raise DistributedMigrationError("stable speed algorithm/reward identity is missing")
    assert isinstance(source_algorithm, Mapping) and isinstance(target_algorithm, Mapping)
    assert isinstance(source_reward, Mapping) and isinstance(target_reward, Mapping)
    if (
        float(source_algorithm.get("gamma", 0.0)) != 0.99
        or float(target_algorithm.get("gamma", 0.0)) != 0.999
        or float(source_algorithm.get("actor_lr", 0.0)) != 0.0003
        or float(target_algorithm.get("actor_lr", 0.0)) != 0.0001
        or float(source_reward.get("time_per_s", 0.0)) != -0.10
        or float(target_reward.get("time_per_s", 0.0)) != -1.0
    ):
        raise DistributedMigrationError("stable speed approved objective/optimizer change mismatch")

    branch = provenance.get("branch")
    if not isinstance(branch, dict):
        raise DistributedMigrationError("stable speed branch provenance is missing")
    expected_branch_keys = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "champion_checkpoint_sha256",
        "champion_kind",
        "champion_environment_steps",
        "champion_training_updates",
        "champion_best_finish_time_ms",
        "champion_actor_sha256",
        "target_continuation_identity_sha256",
        "config_changes",
        "reward_replay_transform",
        "optimizer_reset",
        "critic_recalibration",
    }
    if set(branch) != expected_branch_keys:
        raise DistributedMigrationError("stable speed branch detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != SPEED_OBJECTIVE_STABLE_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] != "distributed_final"
        or branch["champion_kind"] != "distributed_champion"
    ):
        raise DistributedMigrationError("stable speed branch provenance is not pure RL")
    _integer(branch["source_environment_steps"], "stable speed source env steps")
    _integer(branch["source_training_updates"], "stable speed source updates")
    _integer(branch["source_best_finish_time_ms"], "stable speed source best", minimum=1)
    _integer(branch["champion_environment_steps"], "stable speed champion env steps")
    _integer(branch["champion_training_updates"], "stable speed champion updates")
    _integer(branch["champion_best_finish_time_ms"], "stable speed champion best", minimum=1)
    _sha256(branch["source_transition_sha256"], "stable speed source transition")
    _sha256(branch["champion_checkpoint_sha256"], "stable speed champion checkpoint")
    champion_actor_sha = _sha256(branch["champion_actor_sha256"], "stable speed champion actor")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("stable speed source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("stable speed target identity provenance mismatch")
    if branch["champion_best_finish_time_ms"] != branch["source_best_finish_time_ms"]:
        raise DistributedMigrationError(
            "stable speed actor anchor is not the saved best-time champion"
        )
    expected_changes = {
        "reward.time_per_s": {"from": -0.10, "to": -1.0},
        "algorithm.gamma": {"from": 0.99, "to": 0.999},
        "algorithm.actor_lr": {"from": 0.0003, "to": 0.0001},
    }
    if branch["config_changes"] != expected_changes:
        raise DistributedMigrationError("stable speed config change is not approved")

    transform = branch["reward_replay_transform"]
    if not isinstance(transform, dict) or set(transform) != {
        "method",
        "source_time_per_s",
        "target_time_per_s",
        "main_changed_transitions",
        "protected_changed_transitions",
        "main_source_time_sum",
        "main_target_time_sum",
        "protected_source_time_sum",
        "protected_target_time_sum",
        "reward_component_schema_preserved",
        "historical_rewards_recomputed",
    }:
        raise DistributedMigrationError("stable speed replay transform provenance is invalid")
    if (
        transform["method"] != "rescale_existing_time_component_v1"
        or float(transform["source_time_per_s"]) != -0.10
        or float(transform["target_time_per_s"]) != -1.0
        or transform["reward_component_schema_preserved"] is not True
        or transform["historical_rewards_recomputed"] is not True
    ):
        raise DistributedMigrationError("stable speed replay transform semantics mismatch")
    _integer(transform["main_changed_transitions"], "stable speed main changed")
    _integer(transform["protected_changed_transitions"], "stable speed protected changed")

    optimizer_reset = branch["optimizer_reset"]
    if optimizer_reset != {
        "actor_optimizer": True,
        "critic_optimizer_before_recalibration": True,
        "alpha_optimizer": True,
        "log_alpha_preserved": True,
    }:
        raise DistributedMigrationError("stable speed optimizer reset provenance mismatch")

    recalibration = branch["critic_recalibration"]
    expected_recalibration_keys = {
        "method",
        "updates",
        "actor_frozen",
        "alpha_frozen",
        "sampling",
        "source_critic_warm_start",
        "first_critic_loss",
        "last_critic_loss",
        "mean_critic_loss",
        "first_q_mean",
        "last_q_mean",
        "first_target_q_mean",
        "last_target_q_mean",
    }
    if not isinstance(recalibration, dict) or set(recalibration) != expected_recalibration_keys:
        raise DistributedMigrationError("stable speed critic recalibration provenance is invalid")
    if (
        recalibration["method"] != "fixed_actor_offline_td_v1"
        or recalibration["actor_frozen"] is not True
        or recalibration["alpha_frozen"] is not True
        or recalibration["sampling"] != "28_main_4_protected"
        or recalibration["source_critic_warm_start"] is not True
    ):
        raise DistributedMigrationError("stable speed critic recalibration semantics mismatch")
    _integer(recalibration["updates"], "stable speed critic recalibration updates", minimum=1)
    for name in (
        "first_critic_loss",
        "last_critic_loss",
        "mean_critic_loss",
        "first_q_mean",
        "last_q_mean",
        "first_target_q_mean",
        "last_target_q_mean",
    ):
        try:
            value = float(recalibration[name])
        except (TypeError, ValueError) as exc:
            raise DistributedMigrationError(f"stable speed {name} must be numeric") from exc
        if not np.isfinite(value):
            raise DistributedMigrationError(f"stable speed {name} must be finite")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("training_source") != "continued_pure_rl_policy"
        or migrated.get("effective_device") != "cuda:0"
        or migrated.get("continuation_identity") != target_identity
    ):
        raise DistributedMigrationError("stable speed migrated checkpoint metadata is invalid")
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    achievements = migrated.get("achievements")
    if not all(
        isinstance(value, dict) for value in (learner, replay, protected, counters, achievements)
    ):
        raise DistributedMigrationError("stable speed migrated state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert isinstance(counters, dict) and isinstance(achievements, dict)
    protected_replay = protected.get("replay")
    if not isinstance(protected_replay, dict):
        raise DistributedMigrationError("stable speed protected replay is invalid")
    if learner.get("algorithm") != "hybrid_sac" or learner.get("action_dim") != 3:
        raise DistributedMigrationError("stable speed learner is not hybrid SAC")
    if learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("stable speed learner update count is inconsistent")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError("stable speed replay count differs from environment steps")
    if achievements.get("best_finish_time_ms") != branch["source_best_finish_time_ms"]:
        raise DistributedMigrationError("stable speed best-time achievement was not preserved")
    _validate_replay_reward_totals(replay, "stable speed main")
    _validate_replay_reward_totals(protected_replay, "stable speed protected")

    learner_config = learner.get("config")
    if not isinstance(learner_config, Mapping):
        raise DistributedMigrationError("stable speed learner config is missing")
    expected_learner_config = normalized_algorithm_config(target_algorithm)
    if normalized_algorithm_config(learner_config) != expected_learner_config:
        raise DistributedMigrationError(
            "stable speed learner config does not match target identity"
        )
    actor_optimizer = learner.get("actor_optimizer")
    critic_optimizer = learner.get("critic_optimizer")
    alpha_optimizer = learner.get("alpha_optimizer")
    if not all(
        isinstance(value, Mapping) for value in (actor_optimizer, critic_optimizer, alpha_optimizer)
    ):
        raise DistributedMigrationError("stable speed optimizer state is missing")
    assert isinstance(actor_optimizer, Mapping) and isinstance(critic_optimizer, Mapping)
    assert isinstance(alpha_optimizer, Mapping)
    if actor_optimizer.get("state") != {} or alpha_optimizer.get("state") != {}:
        raise DistributedMigrationError("stable speed actor/alpha optimizer was not reset")
    critic_state = critic_optimizer.get("state")
    if not isinstance(critic_state, Mapping) or len(critic_state) == 0:
        raise DistributedMigrationError("stable speed critic optimizer has no recalibration state")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "champion_payload_sha256",
        "migrated_payload_sha256",
        "source_learner_sha256",
        "migrated_learner_sha256",
        "source_actor_sha256",
        "champion_actor_sha256",
        "migrated_actor_sha256",
        "source_critic_sha256",
        "calibrated_critic_sha256",
        "source_target_critic_sha256",
        "calibrated_target_critic_sha256",
        "source_log_alpha_sha256",
        "migrated_log_alpha_sha256",
        "replay_source_sha256",
        "replay_migrated_sha256",
        "protected_source_sha256",
        "protected_migrated_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("stable speed integrity fields do not match schema")
    if state_digest(migrated) != _sha256(
        integrity["migrated_payload_sha256"], "stable speed migrated payload"
    ):
        raise DistributedMigrationError("stable speed migrated payload digest mismatch")
    if state_digest(learner) != _sha256(
        integrity["migrated_learner_sha256"], "stable speed learner"
    ):
        raise DistributedMigrationError("stable speed learner digest mismatch")
    if state_digest(learner.get("actor")) != _sha256(
        integrity["migrated_actor_sha256"], "stable speed migrated actor"
    ):
        raise DistributedMigrationError("stable speed migrated actor digest mismatch")
    if integrity["migrated_actor_sha256"] != integrity["champion_actor_sha256"]:
        raise DistributedMigrationError("stable speed actor is not the pure-RL champion actor")
    if integrity["champion_actor_sha256"] != champion_actor_sha:
        raise DistributedMigrationError("stable speed champion actor provenance mismatch")
    if state_digest(learner.get("critic")) != _sha256(
        integrity["calibrated_critic_sha256"], "stable speed calibrated critic"
    ):
        raise DistributedMigrationError("stable speed calibrated critic digest mismatch")
    if state_digest(learner.get("target_critic")) != _sha256(
        integrity["calibrated_target_critic_sha256"], "stable speed calibrated target critic"
    ):
        raise DistributedMigrationError("stable speed calibrated target critic digest mismatch")
    if integrity["source_critic_sha256"] == integrity["calibrated_critic_sha256"]:
        raise DistributedMigrationError("stable speed critic was not recalibrated")
    if integrity["source_target_critic_sha256"] == integrity["calibrated_target_critic_sha256"]:
        raise DistributedMigrationError("stable speed target critic was not recalibrated")
    if (
        state_digest(learner.get("log_alpha"))
        != _sha256(integrity["migrated_log_alpha_sha256"], "stable speed log alpha")
        or integrity["source_log_alpha_sha256"] != integrity["migrated_log_alpha_sha256"]
    ):
        raise DistributedMigrationError("stable speed log-alpha was not preserved")
    if state_digest(replay) != _sha256(integrity["replay_migrated_sha256"], "stable speed replay"):
        raise DistributedMigrationError("stable speed replay digest mismatch")
    if integrity["replay_source_sha256"] == integrity["replay_migrated_sha256"]:
        raise DistributedMigrationError("stable speed main replay was not transformed")
    if state_digest(protected) != _sha256(
        integrity["protected_migrated_sha256"], "stable speed protected replay"
    ):
        raise DistributedMigrationError("stable speed protected replay digest mismatch")
    if integrity["protected_source_sha256"] == integrity["protected_migrated_sha256"]:
        raise DistributedMigrationError("stable speed protected replay was not transformed")

    parent_torch_rng_state = _nested(migrated, ("learner", "torch_random_state"))
    parent_rng_sha, expected_learner_rng, expected_collector_rng = _derive_rng_split(
        parent_sha, parent_torch_rng_state
    )
    if (
        _sha256(provenance["parent_torch_rng_sha256"], "stable speed parent torch RNG")
        != parent_rng_sha
    ):
        raise DistributedMigrationError("stable speed parent torch RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, expected_learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, expected_collector_rng)


def _validate_speed_objective_guarded_branch_bundle(
    bundle: DistributedMigrationBundle,
) -> None:
    """Validate v4.3: exact best-lap actor + explicit KL policy guard."""

    provenance = bundle.provenance
    required = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != required:
        raise DistributedMigrationError("guarded speed provenance fields do not match schema")
    parent_sha = _sha256(provenance["parent_checkpoint_sha256"], "guarded speed parent")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("guarded speed source must be checkpoint schema v2")
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("guarded speed branch must remain on cuda:0")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("guarded speed RNG derivation mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("guarded speed cannot claim bitwise equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("guarded speed equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "guarded speed source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "guarded speed target identity"
    )
    if source_identity == target_identity:
        raise DistributedMigrationError("guarded speed target identity did not change")
    source_cfg = source_identity.get("config")
    target_cfg = target_identity.get("config")
    if not isinstance(source_cfg, Mapping) or not isinstance(target_cfg, Mapping):
        raise DistributedMigrationError("guarded speed continuation config is missing")
    source_algorithm = source_cfg.get("algorithm")
    target_algorithm = target_cfg.get("algorithm")
    source_reward = source_cfg.get("reward")
    target_reward = target_cfg.get("reward")
    guard_cfg = target_cfg.get("policy_guard")
    if not all(
        isinstance(value, Mapping)
        for value in (source_algorithm, target_algorithm, source_reward, target_reward, guard_cfg)
    ):
        raise DistributedMigrationError("guarded speed algorithm/reward/guard identity is missing")
    assert isinstance(source_algorithm, Mapping) and isinstance(target_algorithm, Mapping)
    assert isinstance(source_reward, Mapping) and isinstance(target_reward, Mapping)
    assert isinstance(guard_cfg, Mapping)
    if (
        source_algorithm.get("name") != "hybrid_sac"
        or target_algorithm.get("name") != "hybrid_sac"
        or float(source_algorithm.get("gamma", 0.0)) != 0.99
        or float(target_algorithm.get("gamma", 0.0)) != 0.999
        or float(source_algorithm.get("actor_lr", 0.0)) != 0.0003
        or float(target_algorithm.get("actor_lr", 0.0)) != 0.00003
        or float(source_reward.get("time_per_s", 0.0)) != -0.10
        or float(target_reward.get("time_per_s", 0.0)) != -1.0
    ):
        raise DistributedMigrationError(
            "guarded speed approved objective/optimizer change mismatch"
        )
    expected_guard = {
        "kind": "reference_kl_v1",
        "actor_freeze_updates": 2000,
        "actor_update_interval": 4,
        "kl_coefficient": 100.0,
        "max_reference_kl": 0.05,
        "freeze_alpha_with_actor": True,
    }
    if dict(guard_cfg) != expected_guard:
        raise DistributedMigrationError("guarded speed policy guard configuration mismatch")

    branch = provenance.get("branch")
    if not isinstance(branch, dict):
        raise DistributedMigrationError("guarded speed branch provenance is missing")
    expected_branch_keys = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "reference_snapshot_sha256",
        "reference_snapshot_identity_sha256",
        "reference_actor_revision",
        "reference_source_transition_id",
        "reference_source_training_updates",
        "reference_actor_sha256",
        "reference_best_finish_time_ms",
        "reference_events_sha256",
        "reference_finish_transition_id",
        "target_continuation_identity_sha256",
        "config_changes",
        "reward_replay_transform",
        "optimizer_reset",
        "critic_recalibration",
        "policy_guard",
    }
    if set(branch) != expected_branch_keys:
        raise DistributedMigrationError("guarded speed branch detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != SPEED_OBJECTIVE_GUARDED_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] != "distributed_final"
        or branch["reference_best_finish_time_ms"] != 53110
    ):
        raise DistributedMigrationError("guarded speed branch provenance is invalid")
    _integer(branch["source_environment_steps"], "guarded source env")
    _integer(branch["source_training_updates"], "guarded source updates")
    _integer(branch["source_best_finish_time_ms"], "guarded source best", minimum=1)
    _sha256(branch["source_transition_sha256"], "guarded source transition")
    _sha256(branch["reference_snapshot_sha256"], "guarded reference snapshot")
    _sha256(branch["reference_snapshot_identity_sha256"], "guarded reference identity")
    reference_actor_sha = _sha256(branch["reference_actor_sha256"], "guarded reference actor")
    _sha256(branch["reference_events_sha256"], "guarded reference events")
    if (
        _integer(branch["reference_finish_transition_id"], "guarded reference finish transition")
        != 896788
    ):
        raise DistributedMigrationError("guarded reference finish transition provenance mismatch")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("guarded source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("guarded target identity provenance mismatch")
    if (
        _integer(branch["reference_actor_revision"], "guarded reference revision") != 4846
        or _integer(branch["reference_source_transition_id"], "guarded reference transition")
        != 896778
        or _integer(branch["reference_source_training_updates"], "guarded reference updates")
        != 896746
    ):
        raise DistributedMigrationError("guarded speed reference actor provenance mismatch")
    expected_changes = {
        "reward.time_per_s": {"from": -0.10, "to": -1.0},
        "algorithm.gamma": {"from": 0.99, "to": 0.999},
        "algorithm.actor_lr": {"from": 0.0003, "to": 0.00003},
        "policy_guard": {"from": None, "to": expected_guard},
    }
    if branch["config_changes"] != expected_changes:
        raise DistributedMigrationError("guarded speed config change is not approved")

    transform = branch["reward_replay_transform"]
    if not isinstance(transform, dict):
        raise DistributedMigrationError("guarded speed replay transform is missing")
    if (
        transform.get("method") != "rescale_existing_time_component_v1"
        or float(transform.get("source_time_per_s", 0.0)) != -0.10
        or float(transform.get("target_time_per_s", 0.0)) != -1.0
        or transform.get("reward_component_schema_preserved") is not True
        or transform.get("historical_rewards_recomputed") is not True
    ):
        raise DistributedMigrationError("guarded speed replay transform semantics mismatch")

    if branch["optimizer_reset"] != {
        "actor_optimizer": True,
        "critic_optimizer_before_recalibration": True,
        "alpha_optimizer": True,
        "log_alpha_preserved": True,
    }:
        raise DistributedMigrationError("guarded speed optimizer reset mismatch")
    recalibration = branch["critic_recalibration"]
    if not isinstance(recalibration, dict):
        raise DistributedMigrationError("guarded speed recalibration provenance is missing")
    if (
        recalibration.get("method") != "fixed_actor_offline_td_v1"
        or recalibration.get("actor_frozen") is not True
        or recalibration.get("alpha_frozen") is not True
        or recalibration.get("sampling") != "28_main_4_protected"
        or recalibration.get("source_critic_warm_start") is not True
        or _integer(recalibration.get("updates"), "guarded recalibration updates", minimum=1)
        != 20000
    ):
        raise DistributedMigrationError("guarded speed recalibration semantics mismatch")
    if branch["policy_guard"] != {
        "method": "frozen_reference_distribution_kl_v1",
        "actor_freeze_updates": 2000,
        "actor_update_interval": 4,
        "kl_coefficient": 100.0,
        "max_reference_kl": 0.05,
        "freeze_alpha_with_actor": True,
        "reference_actor_revision": 4846,
        "reference_source_transition_id": 896778,
        "reference_source_training_updates": 896746,
    }:
        raise DistributedMigrationError("guarded speed policy guard provenance mismatch")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("training_source") != "continued_pure_rl_policy"
        or migrated.get("effective_device") != "cuda:0"
        or migrated.get("continuation_identity") != target_identity
    ):
        raise DistributedMigrationError("guarded speed migrated checkpoint metadata is invalid")
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    achievements = migrated.get("achievements")
    if not all(
        isinstance(value, dict) for value in (learner, replay, protected, counters, achievements)
    ):
        raise DistributedMigrationError("guarded speed migrated state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert isinstance(counters, dict) and isinstance(achievements, dict)
    protected_replay = protected.get("replay")
    if not isinstance(protected_replay, dict):
        raise DistributedMigrationError("guarded protected replay is invalid")
    if learner.get("algorithm") != "hybrid_sac" or learner.get("action_dim") != 3:
        raise DistributedMigrationError("guarded learner is not hybrid SAC")
    if learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("guarded learner update count mismatch")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError("guarded replay count mismatch")
    if achievements.get("best_finish_time_ms") != branch["source_best_finish_time_ms"]:
        raise DistributedMigrationError("guarded best-time achievement was not preserved")
    _validate_replay_reward_totals(replay, "guarded speed main")
    _validate_replay_reward_totals(protected_replay, "guarded speed protected")

    learner_config = learner.get("config")
    if not isinstance(learner_config, Mapping):
        raise DistributedMigrationError("guarded learner config is missing")
    expected_learner_config = normalized_algorithm_config(target_algorithm)
    if normalized_algorithm_config(learner_config) != expected_learner_config:
        raise DistributedMigrationError("guarded learner config differs from target")
    guard_state = learner.get("policy_guard")
    if not isinstance(guard_state, Mapping):
        raise DistributedMigrationError("guarded learner policy guard state is missing")
    if (
        guard_state.get("schema_version") != 1
        or guard_state.get("config") != expected_guard
        or _integer(guard_state.get("anchor_start_updates"), "guarded anchor start")
        != counters.get("training_updates")
        or _integer(guard_state.get("unfreeze_update"), "guarded unfreeze")
        != _integer(counters.get("training_updates"), "guarded training updates") + 2000
    ):
        raise DistributedMigrationError("guarded learner policy guard state is invalid")
    if state_digest(guard_state.get("reference_actor")) != reference_actor_sha:
        raise DistributedMigrationError("guarded learner reference actor digest mismatch")
    if state_digest(learner.get("actor")) != reference_actor_sha:
        raise DistributedMigrationError("guarded initial actor is not exact reference actor")

    actor_optimizer = learner.get("actor_optimizer")
    critic_optimizer = learner.get("critic_optimizer")
    alpha_optimizer = learner.get("alpha_optimizer")
    if not all(
        isinstance(value, Mapping) for value in (actor_optimizer, critic_optimizer, alpha_optimizer)
    ):
        raise DistributedMigrationError("guarded optimizer state is missing")
    assert isinstance(actor_optimizer, Mapping) and isinstance(critic_optimizer, Mapping)
    assert isinstance(alpha_optimizer, Mapping)
    if actor_optimizer.get("state") != {} or alpha_optimizer.get("state") != {}:
        raise DistributedMigrationError("guarded actor/alpha optimizer was not reset")
    critic_state = critic_optimizer.get("state")
    if not isinstance(critic_state, Mapping) or len(critic_state) == 0:
        raise DistributedMigrationError("guarded critic optimizer has no recalibration state")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "source_learner_sha256",
        "migrated_learner_sha256",
        "source_actor_sha256",
        "reference_actor_sha256",
        "migrated_actor_sha256",
        "policy_guard_reference_actor_sha256",
        "source_critic_sha256",
        "calibrated_critic_sha256",
        "source_target_critic_sha256",
        "calibrated_target_critic_sha256",
        "source_log_alpha_sha256",
        "migrated_log_alpha_sha256",
        "replay_source_sha256",
        "replay_migrated_sha256",
        "protected_source_sha256",
        "protected_migrated_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("guarded speed integrity fields do not match schema")
    if state_digest(migrated) != _sha256(integrity["migrated_payload_sha256"], "guarded payload"):
        raise DistributedMigrationError("guarded migrated payload digest mismatch")
    if state_digest(learner) != _sha256(integrity["migrated_learner_sha256"], "guarded learner"):
        raise DistributedMigrationError("guarded migrated learner digest mismatch")
    if integrity["migrated_actor_sha256"] != integrity["reference_actor_sha256"]:
        raise DistributedMigrationError("guarded migrated actor differs from reference")
    if integrity["policy_guard_reference_actor_sha256"] != integrity["reference_actor_sha256"]:
        raise DistributedMigrationError("guarded stored reference actor differs from reference")
    if state_digest(learner.get("critic")) != integrity["calibrated_critic_sha256"]:
        raise DistributedMigrationError("guarded calibrated critic digest mismatch")
    if state_digest(learner.get("target_critic")) != integrity["calibrated_target_critic_sha256"]:
        raise DistributedMigrationError("guarded calibrated target critic digest mismatch")
    if integrity["source_critic_sha256"] == integrity["calibrated_critic_sha256"]:
        raise DistributedMigrationError("guarded critic was not recalibrated")
    if integrity["source_target_critic_sha256"] == integrity["calibrated_target_critic_sha256"]:
        raise DistributedMigrationError("guarded target critic was not recalibrated")
    if (
        state_digest(learner.get("log_alpha")) != integrity["migrated_log_alpha_sha256"]
        or integrity["source_log_alpha_sha256"] != integrity["migrated_log_alpha_sha256"]
    ):
        raise DistributedMigrationError("guarded log-alpha was not preserved")
    if state_digest(replay) != integrity["replay_migrated_sha256"]:
        raise DistributedMigrationError("guarded replay digest mismatch")
    if state_digest(protected) != integrity["protected_migrated_sha256"]:
        raise DistributedMigrationError("guarded protected replay digest mismatch")

    parent_torch_rng_state = _nested(migrated, ("learner", "torch_random_state"))
    parent_rng_sha, expected_learner_rng, expected_collector_rng = _derive_rng_split(
        parent_sha, parent_torch_rng_state
    )
    if _sha256(provenance["parent_torch_rng_sha256"], "guarded parent torch RNG") != parent_rng_sha:
        raise DistributedMigrationError("guarded parent torch RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, expected_learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, expected_collector_rng)


def _validate_speed_objective_guard_tuning_branch_bundle(
    bundle: DistributedMigrationBundle,
) -> None:
    """Validate the config-only v4.3 -> v4.4 KL-coefficient branch."""

    provenance = bundle.provenance
    required = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != required:
        raise DistributedMigrationError("guard-tuning provenance fields do not match schema")
    if (
        _sha256(provenance["parent_checkpoint_sha256"], "guard-tuning parent")
        != SPEED_OBJECTIVE_V44_SOURCE_CHECKPOINT_SHA256
    ):
        raise DistributedMigrationError("guard-tuning parent is not the approved checkpoint")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("guard-tuning source must be checkpoint schema v2")
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("guard-tuning branch must remain on cuda:0")
    if provenance["rng_derivation"] != RNG_STATE_PRESERVATION:
        raise DistributedMigrationError("guard-tuning RNG state-preservation method mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("guard-tuning branch cannot claim synchronous equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("guard-tuning equivalence note mismatch")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "guard-tuning source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "guard-tuning target identity"
    )
    if source_identity["sha256"] != SPEED_OBJECTIVE_V44_SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("guard-tuning source continuation identity mismatch")
    source_cfg = source_identity.get("config")
    target_cfg = target_identity.get("config")
    if not isinstance(source_cfg, Mapping) or not isinstance(target_cfg, Mapping):
        raise DistributedMigrationError("guard-tuning continuation config is missing")
    source_guard = source_cfg.get("policy_guard")
    target_guard = target_cfg.get("policy_guard")
    if not isinstance(source_guard, Mapping) or not isinstance(target_guard, Mapping):
        raise DistributedMigrationError("guard-tuning policy guard config is missing")
    expected_source_guard = {
        "kind": "reference_kl_v1",
        "actor_freeze_updates": 2000,
        "actor_update_interval": 4,
        "kl_coefficient": 100.0,
        "max_reference_kl": 0.05,
        "freeze_alpha_with_actor": True,
    }
    expected_target_guard = {**expected_source_guard, "kl_coefficient": 2.0}
    if dict(source_guard) != expected_source_guard or dict(target_guard) != expected_target_guard:
        raise DistributedMigrationError("guard-tuning source/target guard is not v4.3 -> v4.4")
    expected_target_cfg = copy.deepcopy(dict(source_cfg))
    expected_target_cfg["policy_guard"] = expected_target_guard
    if dict(target_cfg) != expected_target_cfg:
        raise DistributedMigrationError(
            "guard-tuning target differs beyond policy_guard.kl_coefficient"
        )

    branch = provenance.get("branch")
    expected_branch_keys = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "target_continuation_identity_sha256",
        "config_changes",
        "optimizer_reset",
        "state_preservation",
        "rng_preservation",
    }
    if not isinstance(branch, dict) or set(branch) != expected_branch_keys:
        raise DistributedMigrationError("guard-tuning branch detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] != "distributed_final"
    ):
        raise DistributedMigrationError("guard-tuning branch provenance is invalid")
    if (
        _integer(branch["source_environment_steps"], "guard-tuning source env")
        != SPEED_OBJECTIVE_V44_SOURCE_ENVIRONMENT_STEPS
        or _integer(branch["source_training_updates"], "guard-tuning source updates")
        != SPEED_OBJECTIVE_V44_SOURCE_TRAINING_UPDATES
    ):
        raise DistributedMigrationError("guard-tuning source is not the approved final boundary")
    if (
        _integer(branch["source_best_finish_time_ms"], "guard-tuning source best", minimum=1)
        != SPEED_OBJECTIVE_V44_SOURCE_BEST_FINISH_TIME_MS
    ):
        raise DistributedMigrationError("guard-tuning source best-time boundary mismatch")
    if (
        _sha256(branch["source_transition_sha256"], "guard-tuning source transition")
        != SPEED_OBJECTIVE_V44_SOURCE_TRANSITION_SHA256
    ):
        raise DistributedMigrationError("guard-tuning source transition anchor mismatch")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("guard-tuning source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("guard-tuning target identity provenance mismatch")
    if branch["config_changes"] != {"policy_guard.kl_coefficient": {"from": 100.0, "to": 2.0}}:
        raise DistributedMigrationError("guard-tuning config change is not isolated")
    if branch["optimizer_reset"] != {
        "actor_optimizer": True,
        "critic_optimizer": False,
        "alpha_optimizer": False,
        "log_alpha_preserved": True,
        "reason": "discard_v4.3_kl100_actor_adam_moments",
    }:
        raise DistributedMigrationError("guard-tuning optimizer reset provenance mismatch")
    expected_preservation = {
        "actor": True,
        "reference_actor": True,
        "critic": True,
        "target_critic": True,
        "actor_optimizer": False,
        "critic_optimizer": True,
        "alpha_optimizer": True,
        "log_alpha": True,
        "policy_guard_runtime": True,
        "replay": True,
        "protected_replay": True,
        "counters": True,
        "achievements": True,
        "normalization": True,
        "environment_boundary": True,
        "lineage": True,
        "status": True,
        "parameter_change": True,
        "learner_numpy_rng": True,
        "learner_python_rng": True,
        "learner_torch_rng": True,
    }
    if branch["state_preservation"] != expected_preservation:
        raise DistributedMigrationError("guard-tuning state preservation declaration mismatch")

    rng = branch["rng_preservation"]
    expected_rng_keys = {
        "method",
        "learner_gpu_state_sha256",
        "collector_action_state_sha256",
        "source_migration_bundle_sha256",
        "source_collector_rng_journal_path",
        "source_collector_rng_journal_sha256",
        "source_collector_rng_record_sha256",
        "source_collector_rng_sample_count",
        "source_collector_required_actor_revision",
        "source_collector_applied_actor",
    }
    if not isinstance(rng, dict) or set(rng) != expected_rng_keys:
        raise DistributedMigrationError("guard-tuning RNG preservation evidence is invalid")
    if rng["method"] != RNG_STATE_PRESERVATION:
        raise DistributedMigrationError("guard-tuning RNG preservation method mismatch")
    learner_rng_sha = _sha256(rng["learner_gpu_state_sha256"], "learner GPU state")
    collector_rng_sha = _sha256(rng["collector_action_state_sha256"], "collector state")
    if collector_rng_sha != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_STATE_SHA256:
        raise DistributedMigrationError("guard-tuning collector RNG state is not authoritative")
    source_bundle_sha = _sha256(rng["source_migration_bundle_sha256"], "source migration bundle")
    if source_bundle_sha != SPEED_OBJECTIVE_V44_SOURCE_MIGRATION_BUNDLE_SHA256:
        raise DistributedMigrationError("guard-tuning source migration bundle is not authoritative")
    if (
        _sha256(rng["source_collector_rng_journal_sha256"], "collector RNG journal")
        != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_JOURNAL_SHA256
    ):
        raise DistributedMigrationError(
            "guard-tuning source collector journal is not authoritative"
        )
    if (
        _sha256(rng["source_collector_rng_record_sha256"], "collector RNG record")
        != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_RECORD_SHA256
    ):
        raise DistributedMigrationError("guard-tuning collector RNG record is not authoritative")
    if (
        _integer(
            rng["source_collector_rng_sample_count"],
            "collector RNG sample count",
            minimum=1,
        )
        != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_SAMPLES
    ):
        raise DistributedMigrationError("guard-tuning collector RNG boundary mismatch")
    _integer(
        rng["source_collector_required_actor_revision"],
        "collector RNG required actor revision",
        minimum=0,
    )
    if (
        not isinstance(rng["source_collector_rng_journal_path"], str)
        or not rng["source_collector_rng_journal_path"]
    ):
        raise DistributedMigrationError("collector RNG journal path is missing")
    source_actor = rng["source_collector_applied_actor"]
    expected_actor_keys = {
        "schema_version",
        "actor_revision",
        "continuation_identity_sha256",
        "source_training_updates",
        "source_transition_id",
        "payload_sha256",
        "payload_bytes",
        "filename",
        "created_unix_ns",
        "serialization",
    }
    if not isinstance(source_actor, Mapping) or set(source_actor) != expected_actor_keys:
        raise DistributedMigrationError("source collector actor provenance is invalid")
    source_actor_revision = _integer(
        source_actor.get("actor_revision"), "source collector actor revision"
    )
    if (
        source_actor.get("schema_version") != 1
        or source_actor_revision != SPEED_OBJECTIVE_V44_SOURCE_ACTOR_REVISION
        or source_actor_revision != rng["source_collector_required_actor_revision"]
        or source_actor.get("continuation_identity_sha256") != source_identity["sha256"]
        or _integer(source_actor.get("source_training_updates"), "source actor updates")
        != SPEED_OBJECTIVE_V44_SOURCE_ACTOR_TRAINING_UPDATES
        or _integer(source_actor.get("source_transition_id"), "source actor transition")
        != SPEED_OBJECTIVE_V44_SOURCE_ACTOR_TRANSITION_ID
        or _integer(source_actor.get("payload_bytes"), "source actor bytes", minimum=1)
        != SPEED_OBJECTIVE_V44_SOURCE_ACTOR_PAYLOAD_BYTES
        or _integer(source_actor.get("created_unix_ns"), "source actor created", minimum=1)
        != SPEED_OBJECTIVE_V44_SOURCE_ACTOR_CREATED_UNIX_NS
        or source_actor.get("filename") != f"actor-{source_actor_revision:012d}.bin"
        or source_actor.get("serialization") != "torch_actor_state_bytes_v1"
    ):
        raise DistributedMigrationError("source collector actor provenance mismatch")
    if (
        _sha256(source_actor.get("payload_sha256"), "source collector actor payload")
        != SPEED_OBJECTIVE_V44_SOURCE_ACTOR_PAYLOAD_SHA256
    ):
        raise DistributedMigrationError("source collector actor payload mismatch")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("training_source") != "continued_pure_rl_policy"
        or migrated.get("effective_device") != "cuda:0"
        or migrated.get("continuation_identity") != target_identity
    ):
        raise DistributedMigrationError("guard-tuning migrated checkpoint metadata is invalid")
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    achievements = migrated.get("achievements")
    runtime = migrated.get("distributed_runtime")
    if not all(
        isinstance(value, dict)
        for value in (learner, replay, protected, counters, achievements, runtime)
    ):
        raise DistributedMigrationError("guard-tuning migrated state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert (
        isinstance(counters, dict) and isinstance(achievements, dict) and isinstance(runtime, dict)
    )
    if learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("guard-tuning learner update count mismatch")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError("guard-tuning replay count mismatch")
    if runtime.get("transition_id") != counters.get("environment_steps"):
        raise DistributedMigrationError("guard-tuning runtime transition count mismatch")
    if runtime.get("migration_bundle_sha256") != source_bundle_sha:
        raise DistributedMigrationError("guard-tuning source bundle/runtime binding mismatch")
    if _integer(runtime.get("actor_revision"), "guard-tuning runtime actor revision") < _integer(
        rng["source_collector_required_actor_revision"],
        "guard-tuning source collector actor revision",
    ):
        raise DistributedMigrationError("guard-tuning collector actor revision exceeds runtime")
    if achievements.get("best_finish_time_ms") != branch["source_best_finish_time_ms"]:
        raise DistributedMigrationError("guard-tuning best time was not preserved")

    learner_config = learner.get("config")
    target_algorithm = target_cfg.get("algorithm")
    if not isinstance(learner_config, Mapping) or not isinstance(target_algorithm, Mapping):
        raise DistributedMigrationError("guard-tuning learner algorithm config is missing")
    expected_learner_config = normalized_algorithm_config(target_algorithm)
    if normalized_algorithm_config(learner_config) != expected_learner_config:
        raise DistributedMigrationError("guard-tuning learner config differs from target")
    parent_torch_rng_sha = hashlib.sha256(
        _torch_rng_bytes(learner.get("torch_random_state"))
    ).hexdigest()
    if parent_torch_rng_sha != _sha256(
        provenance["parent_torch_rng_sha256"], "guard-tuning parent torch RNG"
    ):
        raise DistributedMigrationError("guard-tuning parent torch RNG digest mismatch")
    guard_state = learner.get("policy_guard")
    if (
        not isinstance(guard_state, Mapping)
        or guard_state.get("schema_version") != 1
        or guard_state.get("config") != expected_target_guard
    ):
        raise DistributedMigrationError("guard-tuning learner guard state is invalid")
    anchor = _integer(guard_state.get("anchor_start_updates"), "guard-tuning anchor")
    unfreeze = _integer(guard_state.get("unfreeze_update"), "guard-tuning unfreeze")
    if unfreeze - anchor != 2000:
        raise DistributedMigrationError("guard-tuning guard schedule changed")
    last_kl_value = guard_state.get("last_kl")
    if last_kl_value is None:
        raise DistributedMigrationError("guard-tuning last KL is invalid")
    try:
        last_kl = float(last_kl_value)
    except (TypeError, ValueError) as exc:
        raise DistributedMigrationError("guard-tuning last KL is invalid") from exc
    if not np.isfinite(last_kl) or last_kl < 0.0:
        raise DistributedMigrationError("guard-tuning last KL is invalid")

    actor_optimizer = learner.get("actor_optimizer")
    critic_optimizer = learner.get("critic_optimizer")
    alpha_optimizer = learner.get("alpha_optimizer")
    if not all(
        isinstance(value, Mapping) for value in (actor_optimizer, critic_optimizer, alpha_optimizer)
    ):
        raise DistributedMigrationError("guard-tuning optimizer state is missing")
    assert isinstance(actor_optimizer, Mapping)
    if actor_optimizer.get("state") != {}:
        raise DistributedMigrationError("guard-tuning actor optimizer was not reset")

    integrity = bundle.integrity
    expected_integrity_keys = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "source_learner_sha256",
        "migrated_learner_sha256",
        "source_actor_sha256",
        "migrated_actor_sha256",
        "source_reference_actor_sha256",
        "migrated_reference_actor_sha256",
        "source_critic_sha256",
        "migrated_critic_sha256",
        "source_target_critic_sha256",
        "migrated_target_critic_sha256",
        "source_actor_optimizer_sha256",
        "migrated_actor_optimizer_sha256",
        "source_actor_optimizer_param_groups_sha256",
        "migrated_actor_optimizer_param_groups_sha256",
        "source_critic_optimizer_sha256",
        "migrated_critic_optimizer_sha256",
        "source_alpha_optimizer_sha256",
        "migrated_alpha_optimizer_sha256",
        "source_log_alpha_sha256",
        "migrated_log_alpha_sha256",
        "source_policy_guard_runtime_sha256",
        "migrated_policy_guard_runtime_sha256",
        "source_replay_sha256",
        "migrated_replay_sha256",
        "source_protected_sha256",
        "migrated_protected_sha256",
        "source_counters_sha256",
        "migrated_counters_sha256",
        "source_achievements_sha256",
        "migrated_achievements_sha256",
        "source_normalization_sha256",
        "migrated_normalization_sha256",
        "source_environment_sha256",
        "migrated_environment_sha256",
        "source_lineage_sha256",
        "migrated_lineage_sha256",
        "source_status_sha256",
        "migrated_status_sha256",
        "source_parameter_change_sha256",
        "migrated_parameter_change_sha256",
        "source_numpy_rng_sha256",
        "migrated_numpy_rng_sha256",
        "source_python_rng_sha256",
        "migrated_python_rng_sha256",
        "source_torch_rng_sha256",
        "migrated_torch_rng_sha256",
        "source_distributed_runtime_sha256",
        "migrated_distributed_runtime_sha256",
        "source_learner_gpu_rng_state_sha256",
        "source_collector_action_rng_state_sha256",
    }
    if set(integrity) != expected_integrity_keys:
        raise DistributedMigrationError("guard-tuning integrity fields do not match schema")
    if state_digest(migrated) != integrity["migrated_payload_sha256"]:
        raise DistributedMigrationError("guard-tuning migrated payload digest mismatch")
    observed = {
        "migrated_learner_sha256": learner,
        "migrated_actor_sha256": learner.get("actor"),
        "migrated_reference_actor_sha256": guard_state.get("reference_actor"),
        "migrated_critic_sha256": learner.get("critic"),
        "migrated_target_critic_sha256": learner.get("target_critic"),
        "migrated_actor_optimizer_sha256": actor_optimizer,
        "migrated_actor_optimizer_param_groups_sha256": actor_optimizer.get("param_groups"),
        "migrated_critic_optimizer_sha256": critic_optimizer,
        "migrated_alpha_optimizer_sha256": alpha_optimizer,
        "migrated_log_alpha_sha256": learner.get("log_alpha"),
        "migrated_policy_guard_runtime_sha256": {
            "anchor_start_updates": anchor,
            "unfreeze_update": unfreeze,
            "last_kl": last_kl,
        },
        "migrated_replay_sha256": replay,
        "migrated_protected_sha256": protected,
        "migrated_counters_sha256": counters,
        "migrated_achievements_sha256": achievements,
        "migrated_normalization_sha256": migrated.get("normalization"),
        "migrated_environment_sha256": migrated.get("environment_state"),
        "migrated_lineage_sha256": migrated.get("lineage"),
        "migrated_status_sha256": migrated.get("status"),
        "migrated_parameter_change_sha256": migrated.get("parameter_change"),
        "migrated_numpy_rng_sha256": learner.get("numpy_random_state"),
        "migrated_python_rng_sha256": learner.get("python_random_state"),
        "migrated_torch_rng_sha256": learner.get("torch_random_state"),
        "migrated_distributed_runtime_sha256": runtime,
    }
    for name, value in observed.items():
        if state_digest(value) != integrity[name]:
            raise DistributedMigrationError(f"guard-tuning {name} digest mismatch")
    preserved_pairs = (
        "actor",
        "reference_actor",
        "critic",
        "target_critic",
        "actor_optimizer_param_groups",
        "critic_optimizer",
        "alpha_optimizer",
        "log_alpha",
        "policy_guard_runtime",
        "replay",
        "protected",
        "counters",
        "achievements",
        "normalization",
        "environment",
        "lineage",
        "status",
        "parameter_change",
        "numpy_rng",
        "python_rng",
        "torch_rng",
        "distributed_runtime",
    )
    for name in preserved_pairs:
        if integrity[f"source_{name}_sha256"] != integrity[f"migrated_{name}_sha256"]:
            raise DistributedMigrationError(f"guard-tuning {name} was not preserved")
    if integrity["source_actor_optimizer_sha256"] == integrity["migrated_actor_optimizer_sha256"]:
        raise DistributedMigrationError("guard-tuning actor optimizer reset is not observable")

    for stream, domain, semantics, expected_sha in (
        (
            bundle.learner_gpu_rng,
            "learner_gpu",
            LEARNER_GPU_EXACT_STATE_SEMANTICS,
            learner_rng_sha,
        ),
        (
            bundle.collector_action_rng,
            "collector_action",
            COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
            collector_rng_sha,
        ),
    ):
        if stream.domain != domain or stream.target_state_semantics != semantics:
            raise DistributedMigrationError(f"guard-tuning {domain} RNG semantics mismatch")
        observed_sha = hashlib.sha256(_torch_rng_bytes(stream.reference_cpu_state)).hexdigest()
        if observed_sha != stream.reference_cpu_state_sha256 or observed_sha != expected_sha:
            raise DistributedMigrationError(f"guard-tuning {domain} RNG state digest mismatch")
        if (
            domain == "collector_action"
            and len(_torch_rng_bytes(stream.reference_cpu_state))
            != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_STATE_BYTES
        ):
            raise DistributedMigrationError("guard-tuning collector RNG state length mismatch")
    source_learner_derivation = runtime.get("learner_gpu_rng_derivation")
    source_collector_derivation = runtime.get("collector_action_rng_derivation")
    if not isinstance(source_learner_derivation, Mapping) or not isinstance(
        source_collector_derivation, Mapping
    ):
        raise DistributedMigrationError("guard-tuning source RNG derivation is missing")
    source_learner_stream = RNGStreamProvenance.from_state_dict(source_learner_derivation)
    source_collector_stream = RNGStreamProvenance.from_state_dict(source_collector_derivation)
    if (
        bundle.learner_gpu_rng.seed != source_learner_stream.seed
        or bundle.learner_gpu_rng.derivation_sha256 != source_learner_stream.derivation_sha256
        or bundle.collector_action_rng.seed != source_collector_stream.seed
        or bundle.collector_action_rng.derivation_sha256
        != source_collector_stream.derivation_sha256
    ):
        raise DistributedMigrationError("guard-tuning RNG derivation lineage changed")
    runtime_generator = runtime.get("learner_gpu_generator_state")
    if state_digest(runtime_generator) != state_digest(bundle.learner_gpu_rng.reference_cpu_state):
        raise DistributedMigrationError("guard-tuning learner GPU RNG state was not continued")
    if integrity["source_learner_gpu_rng_state_sha256"] != learner_rng_sha:
        raise DistributedMigrationError("guard-tuning learner GPU RNG integrity mismatch")
    if integrity["source_collector_action_rng_state_sha256"] != collector_rng_sha:
        raise DistributedMigrationError("guard-tuning collector RNG integrity mismatch")


_QRSAC_NSTEP5_TARGET_GUARD: dict[str, Any] = {
    "kind": "reference_kl_v1",
    "actor_freeze_updates": 5000,
    "actor_update_interval": 4,
    "kl_coefficient": 2.0,
    "max_reference_kl": 0.05,
    "freeze_alpha_with_actor": True,
}

_QRSAC_NSTEP5_ALGORITHM_OVERRIDES: dict[str, Any] = {
    "name": "qrsac",
    "critic_type": "quantile",
    "num_quantiles": 32,
    "num_critics": 2,
    "drop_top_quantiles": 0,
    "quantile_huber_kappa": 1.0,
    "n_step": 5,
    "max_actor_step_kl": 0.02,
}

_QRSAC_NSTEP5_CLEAN_V2_TARGET_GUARD: dict[str, Any] = {
    "kind": "reference_kl_v1",
    "actor_freeze_updates": 1000,
    "actor_update_interval": 2,
    "kl_coefficient": 0.01,
    "max_reference_kl": 5.0,
    "freeze_alpha_with_actor": True,
}

_QRSAC_NSTEP5_CLEAN_V2_REWARD: dict[str, Any] = {
    "progress_per_m": 0.10,
    "new_max_progress_per_m": 0.02,
    "checkpoint": 5.0,
    "finish": 100.0,
    "time_per_s": -0.10,
    "backward_per_m": -0.20,
    "off_track_per_s": -1.0,
    "stuck": -10.0,
    "invalid_reset": -1.0,
    "control_jerk": -0.001,
    "max_progress_delta_m": 12.0,
}

_QRSAC_NSTEP5_CLEAN_V2_ALGORITHM: dict[str, Any] = {
    **_QRSAC_NSTEP5_ALGORITHM_OVERRIDES,
    "actor_lr": 0.0001,
    "critic_lr": 0.0003,
    "entropy_lr": 0.0001,
    "target_entropy": "auto",
}


def _replay_without_n_steps(replay: Mapping[str, Any], context: str) -> dict[str, Any]:
    projected = copy.deepcopy(dict(replay))
    data = projected.get("data")
    if not isinstance(data, dict):
        raise DistributedMigrationError(f"{context} replay transition arrays are missing")
    data.pop("n_steps", None)
    return projected


def _protected_replay_without_n_steps(protected: Mapping[str, Any], context: str) -> dict[str, Any]:
    projected = copy.deepcopy(dict(protected))
    replay = projected.get("replay")
    if not isinstance(replay, Mapping):
        raise DistributedMigrationError(f"{context} protected replay is missing")
    projected["replay"] = _replay_without_n_steps(replay, context)
    return projected


def _validate_explicit_one_step_horizons(replay: Mapping[str, Any], context: str) -> None:
    size = _integer(replay.get("size"), f"{context} replay size")
    data = replay.get("data")
    if not isinstance(data, Mapping):
        raise DistributedMigrationError(f"{context} replay transition arrays are missing")
    horizons = np.asarray(data.get("n_steps"))
    if horizons.shape != (size,) or horizons.dtype != np.uint8:
        raise DistributedMigrationError(f"{context} replay n-step horizon schema is invalid")
    if not np.all(horizons == 1):
        raise DistributedMigrationError(
            f"{context} legacy replay horizons must all be synthesized as one"
        )


def _validate_qrsac_nstep5_branch_bundle(bundle: DistributedMigrationBundle) -> None:
    provenance = bundle.provenance
    expected_provenance = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != expected_provenance:
        raise DistributedMigrationError("QR-SAC branch provenance fields do not match schema")
    if (
        _sha256(provenance["parent_checkpoint_sha256"], "QR-SAC parent checkpoint")
        != QRSAC_NSTEP5_SOURCE_CHECKPOINT_SHA256
    ):
        raise DistributedMigrationError("QR-SAC parent is not the approved stable checkpoint")
    if provenance["parent_checkpoint_schema_version"] != 2:
        raise DistributedMigrationError("QR-SAC source must use checkpoint schema v2")
    if provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0":
        raise DistributedMigrationError("QR-SAC branch must remain on cuda:0/ROCm")
    if provenance["rng_derivation"] != RNG_DERIVATION:
        raise DistributedMigrationError("QR-SAC branch RNG derivation mismatch")
    if provenance["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedMigrationError("QR-SAC branch cannot claim bitwise equivalence")
    if provenance["equivalence_note"] != EQUIVALENCE_NOTE:
        raise DistributedMigrationError("QR-SAC branch equivalence note mismatch")
    _sha256(provenance["parent_torch_rng_sha256"], "QR-SAC parent torch RNG")

    source_identity = _validate_identity(
        bundle.source_continuation_identity, "QR-SAC source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "QR-SAC target identity"
    )
    if source_identity["sha256"] != QRSAC_NSTEP5_SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("QR-SAC source continuation identity mismatch")
    source_config = source_identity.get("config")
    target_config = target_identity.get("config")
    if not isinstance(source_config, Mapping) or not isinstance(target_config, Mapping):
        raise DistributedMigrationError("QR-SAC continuation config is missing")
    source_algorithm = source_config.get("algorithm")
    if not isinstance(source_algorithm, Mapping) or source_algorithm.get("name") != "hybrid_sac":
        raise DistributedMigrationError("QR-SAC source is not the approved hybrid SAC mode")
    expected_target_config = copy.deepcopy(dict(source_config))
    source_experiment = expected_target_config.get("experiment")
    target_experiment = target_config.get("experiment")
    if not isinstance(source_experiment, dict) or not isinstance(target_experiment, Mapping):
        raise DistributedMigrationError("QR-SAC continuation experiment config is missing")
    target_seed = _integer(target_experiment.get("seed"), "QR-SAC target initialization seed")
    source_experiment["seed"] = target_seed
    expected_algorithm = copy.deepcopy(dict(source_algorithm))
    expected_algorithm.update(_QRSAC_NSTEP5_ALGORITHM_OVERRIDES)
    expected_target_config["algorithm"] = expected_algorithm
    expected_target_config["policy_guard"] = copy.deepcopy(_QRSAC_NSTEP5_TARGET_GUARD)
    if dict(target_config) != expected_target_config:
        raise DistributedMigrationError(
            "QR-SAC target changed more than the approved algorithm/guard branch"
        )

    branch = provenance.get("branch")
    expected_branch_fields = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_best_finish_time_ms",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "target_continuation_identity_sha256",
        "algorithm_migration",
        "optimizer_reset",
        "policy_guard_bootstrap",
        "replay_horizon_migration",
        "rng_split",
        "state_preservation",
    }
    if not isinstance(branch, dict) or set(branch) != expected_branch_fields:
        raise DistributedMigrationError("QR-SAC branch detail fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != QRSAC_NSTEP5_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] != "distributed_final"
    ):
        raise DistributedMigrationError("QR-SAC branch is not an approved pure-RL branch")
    if (
        _integer(branch["source_environment_steps"], "QR-SAC source environment steps")
        != QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
        or _integer(branch["source_training_updates"], "QR-SAC source training updates")
        != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
        or _integer(branch["source_best_finish_time_ms"], "QR-SAC source best time", minimum=1)
        != QRSAC_NSTEP5_SOURCE_BEST_FINISH_TIME_MS
    ):
        raise DistributedMigrationError("QR-SAC source counters are not the stable boundary")
    if (
        _sha256(branch["source_transition_sha256"], "QR-SAC source transition")
        != QRSAC_NSTEP5_SOURCE_TRANSITION_SHA256
    ):
        raise DistributedMigrationError("QR-SAC source transition anchor mismatch")
    if branch["source_continuation_identity_sha256"] != source_identity["sha256"]:
        raise DistributedMigrationError("QR-SAC source identity provenance mismatch")
    if branch["target_continuation_identity_sha256"] != target_identity["sha256"]:
        raise DistributedMigrationError("QR-SAC target identity provenance mismatch")
    if branch["algorithm_migration"] != {
        "source": "hybrid_sac_scalar_twin_q",
        "target": "qrsac_quantile_twin_q",
        "actor": "exact_state_dict_copy",
        "scalar_critics": "discarded_not_interpreted",
        "quantile_critics": "fresh_seeded_initialization",
        "target_quantile_critics": "exact_initial_hard_copy",
        "num_quantiles": 32,
        "num_critics": 2,
        "drop_top_quantiles": 0,
        "quantile_huber_kappa": 1.0,
        "n_step": 5,
    }:
        raise DistributedMigrationError("QR-SAC algorithm migration declaration mismatch")
    if branch["optimizer_reset"] != {
        "actor_optimizer": True,
        "critic_optimizer": True,
        "alpha_optimizer": True,
        "log_alpha_preserved": True,
        "reason": "new_distributional_objective_and_fresh_optimizer_lineage",
    }:
        raise DistributedMigrationError("QR-SAC optimizer reset declaration mismatch")
    if branch["policy_guard_bootstrap"] != {
        "reference_actor": "exact_migrated_actor_snapshot",
        "anchor_start_updates": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
        "unfreeze_update": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES + 5000,
        "actor_freeze_new_updates": 5000,
        "actor_update_interval": 4,
        "kl_coefficient": 2.0,
        "max_reference_kl": 0.05,
        "max_actor_step_kl": 0.02,
    }:
        raise DistributedMigrationError("QR-SAC policy guard bootstrap mismatch")
    horizon = branch["replay_horizon_migration"]
    if not isinstance(horizon, dict) or set(horizon) != {
        "method",
        "legacy_main_rows",
        "legacy_protected_rows",
        "synthesized_horizon",
        "future_n_step",
    }:
        raise DistributedMigrationError("QR-SAC replay horizon provenance mismatch")
    if (
        horizon["method"] != "explicit_legacy_one_step_horizon_v1"
        or horizon["synthesized_horizon"] != 1
        or horizon["future_n_step"] != 5
    ):
        raise DistributedMigrationError("QR-SAC replay horizon migration is invalid")
    _integer(horizon["legacy_main_rows"], "QR-SAC legacy main rows", minimum=1)
    _integer(horizon["legacy_protected_rows"], "QR-SAC legacy protected rows", minimum=1)

    state_preservation = {
        "actor": True,
        "replay_transitions": True,
        "protected_replay_transitions": True,
        "counters": True,
        "achievements": True,
        "normalization": True,
        "environment_boundary": True,
        "lineage": True,
        "status": True,
        "parameter_change": True,
        "distributed_runtime_source_record": True,
        "scalar_critic": False,
        "target_scalar_critic": False,
        "actor_optimizer": False,
        "critic_optimizer": False,
        "alpha_optimizer": False,
        "log_alpha": True,
        "learner_rng": False,
        "collector_rng": False,
    }
    if branch["state_preservation"] != state_preservation:
        raise DistributedMigrationError("QR-SAC state preservation declaration mismatch")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("training_source") != "continued_pure_rl_policy"
        or migrated.get("effective_device") != "cuda:0"
        or migrated.get("continuation_identity") != target_identity
    ):
        raise DistributedMigrationError("QR-SAC migrated checkpoint metadata is invalid")
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    achievements = migrated.get("achievements")
    if not all(
        isinstance(value, dict) for value in (learner, replay, protected, counters, achievements)
    ):
        raise DistributedMigrationError("QR-SAC migrated checkpoint state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert isinstance(counters, dict) and isinstance(achievements, dict)
    migrated_config = migrated.get("config")
    if not isinstance(migrated_config, dict) or _normalized_continuation_config(
        migrated_config
    ) != target_identity.get("config"):
        raise DistributedMigrationError("QR-SAC migrated config snapshot is invalid")
    if (
        counters.get("environment_steps") != QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
        or counters.get("training_updates") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
        or learner.get("updates") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
        or replay.get("total_inserted") != QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
        or achievements.get("best_finish_time_ms") != QRSAC_NSTEP5_SOURCE_BEST_FINISH_TIME_MS
    ):
        raise DistributedMigrationError("QR-SAC migrated counters differ from the source")
    if learner.get("seed") != target_seed:
        raise DistributedMigrationError("QR-SAC learner initialization seed mismatch")
    if learner.get("algorithm") != "qrsac" or normalized_algorithm_config(
        cast(Mapping[str, Any], learner.get("config", {}))
    ) != normalized_algorithm_config(expected_algorithm):
        raise DistributedMigrationError("QR-SAC learner algorithm metadata mismatch")
    guard = learner.get("policy_guard")
    if not isinstance(guard, dict) or guard.get("schema_version") != 1:
        raise DistributedMigrationError("QR-SAC learner policy guard is missing")
    if (
        guard.get("config") != _QRSAC_NSTEP5_TARGET_GUARD
        or guard.get("anchor_start_updates") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
        or guard.get("unfreeze_update") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES + 5000
        or guard.get("last_kl") != 0.0
    ):
        raise DistributedMigrationError("QR-SAC learner guard schedule mismatch")
    if state_digest(guard.get("reference_actor")) != state_digest(learner.get("actor")):
        raise DistributedMigrationError("QR-SAC reference actor is not the exact migrated actor")
    if state_digest(learner.get("critic")) != state_digest(learner.get("target_critic")):
        raise DistributedMigrationError("QR-SAC target critics are not an initial hard copy")
    for name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
        optimizer = learner.get(name)
        if not isinstance(optimizer, Mapping) or optimizer.get("state") != {}:
            raise DistributedMigrationError(f"QR-SAC {name} is not freshly initialized")

    protected_replay = protected.get("replay")
    if not isinstance(protected_replay, Mapping):
        raise DistributedMigrationError("QR-SAC protected replay is missing")
    _validate_explicit_one_step_horizons(replay, "QR-SAC main")
    _validate_explicit_one_step_horizons(protected_replay, "QR-SAC protected")
    if (
        horizon["legacy_main_rows"] != replay["size"]
        or horizon["legacy_protected_rows"] != protected_replay["size"]
    ):
        raise DistributedMigrationError("QR-SAC replay horizon row counts mismatch")

    rng = branch["rng_split"]
    if not isinstance(rng, dict) or set(rng) != {
        "method",
        "source_distributed_streams_reused",
        "learner_derivation_sha256",
        "collector_derivation_sha256",
        "learner_seed",
        "collector_seed",
    }:
        raise DistributedMigrationError("QR-SAC RNG split provenance is invalid")
    if rng["method"] != RNG_DERIVATION or rng["source_distributed_streams_reused"] is not False:
        raise DistributedMigrationError("QR-SAC RNG streams were not freshly domain-separated")
    if (
        bundle.learner_gpu_rng.domain != "learner_gpu"
        or bundle.collector_action_rng.domain != "collector_action"
    ):
        raise DistributedMigrationError("QR-SAC RNG stream domains are invalid")
    if bundle.learner_gpu_rng.seed == bundle.collector_action_rng.seed:
        raise DistributedMigrationError("QR-SAC learner and collector RNG seeds collided")
    for stream in (bundle.learner_gpu_rng, bundle.collector_action_rng):
        observed = hashlib.sha256(_torch_rng_bytes(stream.reference_cpu_state)).hexdigest()
        if observed != stream.reference_cpu_state_sha256:
            raise DistributedMigrationError("QR-SAC RNG reference-state digest mismatch")
    if (
        rng["learner_derivation_sha256"] != bundle.learner_gpu_rng.derivation_sha256
        or rng["collector_derivation_sha256"] != bundle.collector_action_rng.derivation_sha256
        or rng["learner_seed"] != bundle.learner_gpu_rng.seed
        or rng["collector_seed"] != bundle.collector_action_rng.seed
    ):
        raise DistributedMigrationError("QR-SAC RNG split declaration mismatch")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "source_actor_sha256",
        "migrated_actor_sha256",
        "migrated_reference_actor_sha256",
        "source_scalar_critic_sha256",
        "migrated_quantile_critic_sha256",
        "migrated_target_quantile_critic_sha256",
        "source_actor_optimizer_sha256",
        "source_critic_optimizer_sha256",
        "source_alpha_optimizer_sha256",
        "migrated_actor_optimizer_sha256",
        "migrated_critic_optimizer_sha256",
        "migrated_alpha_optimizer_sha256",
        "source_log_alpha_sha256",
        "migrated_log_alpha_sha256",
        "source_replay_projection_sha256",
        "migrated_replay_projection_sha256",
        "migrated_replay_sha256",
        "source_protected_projection_sha256",
        "migrated_protected_projection_sha256",
        "migrated_protected_sha256",
        "source_numpy_rng_sha256",
        "source_python_rng_sha256",
        "source_torch_rng_sha256",
        "migrated_numpy_rng_sha256",
        "migrated_python_rng_sha256",
        "migrated_torch_rng_sha256",
        "source_counters_sha256",
        "migrated_counters_sha256",
        "source_achievements_sha256",
        "migrated_achievements_sha256",
        "source_normalization_sha256",
        "migrated_normalization_sha256",
        "source_environment_sha256",
        "migrated_environment_sha256",
        "source_lineage_sha256",
        "migrated_lineage_sha256",
        "source_status_sha256",
        "migrated_status_sha256",
        "source_parameter_change_sha256",
        "migrated_parameter_change_sha256",
        "source_distributed_runtime_sha256",
        "migrated_distributed_runtime_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("QR-SAC integrity fields do not match schema")
    for name, value in integrity.items():
        _sha256(value, f"QR-SAC integrity {name}")
    if integrity["migrated_payload_sha256"] != state_digest(migrated):
        raise DistributedMigrationError("QR-SAC migrated payload digest mismatch")
    actual_digests = {
        "migrated_actor_sha256": learner["actor"],
        "migrated_reference_actor_sha256": guard["reference_actor"],
        "migrated_quantile_critic_sha256": learner["critic"],
        "migrated_target_quantile_critic_sha256": learner["target_critic"],
        "migrated_actor_optimizer_sha256": learner["actor_optimizer"],
        "migrated_critic_optimizer_sha256": learner["critic_optimizer"],
        "migrated_alpha_optimizer_sha256": learner["alpha_optimizer"],
        "migrated_log_alpha_sha256": learner["log_alpha"],
        "migrated_replay_sha256": replay,
        "migrated_protected_sha256": protected,
        "migrated_numpy_rng_sha256": learner["numpy_random_state"],
        "migrated_python_rng_sha256": learner["python_random_state"],
        "migrated_torch_rng_sha256": learner["torch_random_state"],
        "migrated_counters_sha256": counters,
        "migrated_achievements_sha256": achievements,
        "migrated_normalization_sha256": migrated["normalization"],
        "migrated_environment_sha256": migrated["environment_state"],
        "migrated_lineage_sha256": migrated["lineage"],
        "migrated_status_sha256": migrated["status"],
        "migrated_parameter_change_sha256": migrated["parameter_change"],
        "migrated_distributed_runtime_sha256": migrated["distributed_runtime"],
    }
    for name, value in actual_digests.items():
        if integrity[name] != state_digest(value):
            raise DistributedMigrationError(f"QR-SAC {name} digest mismatch")
    if integrity["source_actor_sha256"] != integrity["migrated_actor_sha256"]:
        raise DistributedMigrationError("QR-SAC actor was not preserved exactly")
    if integrity["source_log_alpha_sha256"] != integrity["migrated_log_alpha_sha256"]:
        raise DistributedMigrationError("QR-SAC log-alpha was not preserved exactly")
    if integrity["source_scalar_critic_sha256"] == integrity["migrated_quantile_critic_sha256"]:
        raise DistributedMigrationError("QR-SAC scalar critic was incorrectly reused")
    for source_name, migrated_name in (
        ("source_actor_optimizer_sha256", "migrated_actor_optimizer_sha256"),
        ("source_critic_optimizer_sha256", "migrated_critic_optimizer_sha256"),
        ("source_alpha_optimizer_sha256", "migrated_alpha_optimizer_sha256"),
    ):
        if integrity[source_name] == integrity[migrated_name]:
            raise DistributedMigrationError("QR-SAC optimizer reset is not observable")
    if (
        integrity["source_replay_projection_sha256"]
        != integrity["migrated_replay_projection_sha256"]
    ):
        raise DistributedMigrationError("QR-SAC main replay transitions changed")
    if integrity["migrated_replay_projection_sha256"] != state_digest(
        _replay_without_n_steps(replay, "QR-SAC main")
    ):
        raise DistributedMigrationError("QR-SAC main replay projection digest mismatch")
    if (
        integrity["source_protected_projection_sha256"]
        != integrity["migrated_protected_projection_sha256"]
    ):
        raise DistributedMigrationError("QR-SAC protected replay transitions changed")
    if integrity["migrated_protected_projection_sha256"] != state_digest(
        _protected_replay_without_n_steps(protected, "QR-SAC protected")
    ):
        raise DistributedMigrationError("QR-SAC protected replay projection digest mismatch")
    for name in (
        "counters",
        "achievements",
        "normalization",
        "environment",
        "lineage",
        "status",
        "parameter_change",
        "distributed_runtime",
    ):
        if integrity[f"source_{name}_sha256"] != integrity[f"migrated_{name}_sha256"]:
            raise DistributedMigrationError(f"QR-SAC preserved {name} state changed")
    for name in ("numpy", "python", "torch"):
        if integrity[f"source_{name}_rng_sha256"] == integrity[f"migrated_{name}_rng_sha256"]:
            raise DistributedMigrationError(f"QR-SAC {name} RNG was not freshly branched")


def validate_migration_bundle(bundle: DistributedMigrationBundle) -> None:
    if bundle.kind == CROSSQ_BRANCH_KIND:
        from tmrl_speedrun.crossq_migration import validate_crossq_bundle

        validate_crossq_bundle(bundle)
        return
    if bundle.kind == MIGRATION_KIND:
        _validate_exact_migration_bundle(bundle)
        return
    if bundle.kind == PURE_RL_BRANCH_KIND:
        _validate_pure_rl_branch_bundle(bundle)
        return
    if bundle.kind == LATCHED_CONTROL_BRANCH_KIND:
        _validate_latched_control_branch_bundle(bundle)
        return
    if bundle.kind == HYBRID_PEDAL_BRANCH_KIND:
        _validate_hybrid_pedal_branch_bundle(bundle)
        return
    if bundle.kind == REWARD_TIME_BRANCH_KIND:
        _validate_reward_time_branch_bundle(bundle)
        return
    if bundle.kind == SPEED_OBJECTIVE_STABLE_BRANCH_KIND:
        _validate_speed_objective_stable_branch_bundle(bundle)
        return
    if bundle.kind == SPEED_OBJECTIVE_GUARDED_BRANCH_KIND:
        _validate_speed_objective_guarded_branch_bundle(bundle)
        return
    if bundle.kind == SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND:
        _validate_speed_objective_guard_tuning_branch_bundle(bundle)
        return
    if bundle.kind == QRSAC_NSTEP5_BRANCH_KIND:
        _validate_qrsac_nstep5_branch_bundle(bundle)
        return
    if bundle.kind in {
        QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
        QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
    }:
        _validate_qrsac_nstep5_clean_branch_bundle(bundle)
        return
    if bundle.kind == QRSAC_SPEED_VNEXT_BRANCH_KIND:
        _validate_qrsac_speed_vnext_branch_bundle(bundle)
        return
    if bundle.kind == QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND:
        from tmrl_speedrun.qrsac_soft_return_pair_migration import (
            validate_qrsac_soft_return_pair_bundle,
        )

        validate_qrsac_soft_return_pair_bundle(bundle)
        return
    if bundle.kind == QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
        from tmrl_speedrun.qrsac_fixed_source_temperature_migration import (
            validate_qrsac_fixed_source_temperature_bundle,
        )

        validate_qrsac_fixed_source_temperature_bundle(bundle)
        return
    if bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
        from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
            validate_qrsac_full_state_fixed_source_temperature_bundle,
        )

        validate_qrsac_full_state_fixed_source_temperature_bundle(bundle)
        return
    if bundle.kind == QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND:
        from tmrl_speedrun.qrsac_replay_ab_migration_hardened import (
            validate_qrsac_speed_vnext_replay_ab_bundle,
        )

        validate_qrsac_speed_vnext_replay_ab_bundle(bundle)
        return
    if bundle.kind == QRSAC_EXPLORATION_BRANCH_KIND:
        from tmrl_speedrun.qrsac_exploration_migration import validate_qrsac_exploration_bundle

        validate_qrsac_exploration_bundle(bundle)
        return
    if bundle.kind == QRSAC_INDEPENDENT_PEDALS_BRANCH_KIND:
        from tmrl_speedrun.qrsac_independent_pedals_migration import (
            validate_qrsac_independent_pedals_bundle,
        )

        validate_qrsac_independent_pedals_bundle(bundle)
        return
    if bundle.kind == QRSAC_CRITIC_CALIBRATED_BRANCH_KIND:
        from tmrl_speedrun.qrsac_critic_calibrated_migration import (
            validate_qrsac_critic_calibrated_bundle,
        )

        validate_qrsac_critic_calibrated_bundle(bundle)
        return
    if bundle.kind == QRSAC_ACTOR_CONTROL_BRANCH_KIND:
        from tmrl_speedrun.qrsac_actor_control_migration import validate_qrsac_actor_control_bundle

        validate_qrsac_actor_control_bundle(bundle)
        return
    if bundle.kind == QRSAC_GEOMETRY_PREVIEW_BRANCH_KIND:
        from tmrl_speedrun.qrsac_geometry_preview_migration import (
            validate_qrsac_geometry_preview_bundle,
        )

        validate_qrsac_geometry_preview_bundle(bundle)
        return
    if bundle.kind == REFERENCE_PENALTY_BRANCH_KIND:
        from tmrl_speedrun.qrsac_reference_penalty_migration import (
            validate_qrsac_reference_penalty_bundle,
        )

        validate_qrsac_reference_penalty_bundle(bundle)
        return
    if bundle.kind == CRITIC_LR_BRANCH_KIND:
        from tmrl_speedrun.qrsac_critic_lr_migration import validate_qrsac_critic_lr_bundle

        validate_qrsac_critic_lr_bundle(bundle)
        return
    if bundle.kind == TARGET_TRUNCATION_BRANCH_KIND:
        from tmrl_speedrun.qrsac_target_truncation_migration import (
            validate_qrsac_target_truncation_bundle,
        )

        validate_qrsac_target_truncation_bundle(bundle)
        return
    if bundle.kind == TARGET_ENTROPY_BRANCH_KIND:
        from tmrl_speedrun.qrsac_target_entropy_migration import (
            validate_qrsac_target_entropy_bundle,
        )

        validate_qrsac_target_entropy_bundle(bundle)
        return
    raise DistributedMigrationError("unsupported migration bundle kind")


def validate_migration_target_lineage(
    bundle: DistributedMigrationBundle,
    lineage_id: str,
) -> None:
    """Bind replay-A/B runtime ownership to its immutable target lineage."""
    if bundle.kind not in {
        QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND,
        QRSAC_EXPLORATION_BRANCH_KIND,
        QRSAC_INDEPENDENT_PEDALS_BRANCH_KIND,
        QRSAC_CRITIC_CALIBRATED_BRANCH_KIND,
        QRSAC_ACTOR_CONTROL_BRANCH_KIND,
        QRSAC_GEOMETRY_PREVIEW_BRANCH_KIND,
        REFERENCE_PENALTY_BRANCH_KIND,
        CRITIC_LR_BRANCH_KIND,
        TARGET_TRUNCATION_BRANCH_KIND,
        TARGET_ENTROPY_BRANCH_KIND,
        QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND,
        QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        CROSSQ_BRANCH_KIND,
    }:
        return
    branch = bundle.provenance.get("branch")
    if not isinstance(branch, Mapping):
        raise DistributedMigrationError("target branch provenance is missing")
    target_lineage_id = branch.get("target_lineage_id")
    if (
        not isinstance(lineage_id, str)
        or not lineage_id
        or not isinstance(target_lineage_id, str)
        or not target_lineage_id
        or not hmac.compare_digest(lineage_id, target_lineage_id)
    ):
        raise DistributedMigrationError("runtime lineage differs from immutable target lineage")


def _chronological_replay_state(
    replay_state: Mapping[str, Any], *, target_capacity: int
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    source_capacity = _integer(replay_state.get("capacity"), "source replay capacity", minimum=1)
    size = _integer(replay_state.get("size"), "source replay size")
    position = _integer(replay_state.get("position"), "source replay position")
    total_inserted = _integer(replay_state.get("total_inserted"), "source replay total inserted")
    if size > source_capacity or target_capacity < size:
        raise DistributedMigrationError("branch replay capacity/size is invalid")
    data = replay_state.get("data")
    if not isinstance(data, Mapping):
        raise DistributedMigrationError("branch source replay has no transition arrays")
    if size < source_capacity:
        if position != size:
            raise DistributedMigrationError("partially filled source replay has invalid position")
        indices = np.arange(size, dtype=np.int64)
    else:
        if not 0 <= position < source_capacity:
            raise DistributedMigrationError("full source replay has invalid position")
        indices = np.concatenate(
            (np.arange(position, source_capacity), np.arange(0, position))
        ).astype(np.int64, copy=False)
    arrays: dict[str, np.ndarray] = {}
    for name in (
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "terminated",
        "truncated",
        "reward_components",
    ):
        value = np.asarray(data.get(name))
        if value.shape[0] != size:
            raise DistributedMigrationError(f"source replay {name} length mismatch")
        arrays[name] = value[indices].copy()
    transformed = copy.deepcopy(dict(replay_state))
    transformed["capacity"] = target_capacity
    transformed["position"] = 0 if size == target_capacity else size
    transformed["size"] = size
    transformed["total_inserted"] = total_inserted
    transformed["data"] = arrays
    return transformed, arrays


def _transform_stuck_rewards(
    replay_state: dict[str, Any], *, old_weight: float, new_weight: float
) -> int:
    if old_weight == 0.0:
        raise DistributedMigrationError(
            "cannot transform historical stuck rewards from zero weight"
        )
    names = tuple(replay_state.get("component_names", ()))
    try:
        stuck_index = names.index("stuck")
    except ValueError as exc:
        raise DistributedMigrationError("source replay has no stuck reward component") from exc
    data = replay_state["data"]
    components = np.asarray(data["reward_components"])
    rewards = np.asarray(data["rewards"])
    old_stuck = components[:, stuck_index].copy()
    changed_mask = old_stuck != 0.0
    new_stuck = old_stuck.copy()
    new_stuck[changed_mask] = old_stuck[changed_mask] * (new_weight / old_weight)
    components[:, stuck_index] = new_stuck
    rewards[:] = rewards + (new_stuck - old_stuck).astype(rewards.dtype, copy=False)
    totals = components.sum(axis=1, dtype=np.float64)
    if not np.allclose(rewards.astype(np.float64), totals, rtol=1e-5, atol=2e-5):
        raise DistributedMigrationError("branch replay rewards no longer equal reward components")
    return int(np.count_nonzero(changed_mask))


def _transform_time_rewards(
    replay_state: dict[str, Any], *, old_weight: float, new_weight: float
) -> tuple[int, float, float]:
    """Rescale historical dense time rewards without changing any transition semantics."""

    if old_weight == 0.0:
        raise DistributedMigrationError("cannot transform historical time rewards from zero weight")
    names = tuple(replay_state.get("component_names", ()))
    try:
        time_index = names.index("time")
    except ValueError as exc:
        raise DistributedMigrationError("source replay has no time reward component") from exc
    data = replay_state.get("data")
    if not isinstance(data, Mapping):
        raise DistributedMigrationError("source replay has no transition arrays")
    components = np.asarray(data.get("reward_components"))
    rewards = np.asarray(data.get("rewards"))
    if components.ndim != 2 or components.shape[1] != len(names):
        raise DistributedMigrationError("source replay reward component shape is invalid")
    if rewards.shape != (components.shape[0],):
        raise DistributedMigrationError("source replay rewards shape is invalid")
    old_time = components[:, time_index].copy()
    new_time = old_time * (new_weight / old_weight)
    components[:, time_index] = new_time.astype(components.dtype, copy=False)
    rewards[:] = rewards + (new_time - old_time).astype(rewards.dtype, copy=False)
    totals = components.sum(axis=1, dtype=np.float64)
    if not np.allclose(rewards.astype(np.float64), totals, rtol=1e-5, atol=2e-5):
        raise DistributedMigrationError(
            "reward-time branch replay rewards no longer equal reward components"
        )
    changed = int(np.count_nonzero(old_time != new_time))
    return changed, float(old_time.sum(dtype=np.float64)), float(new_time.sum(dtype=np.float64))


def _validate_replay_reward_totals(replay_state: Mapping[str, Any], context: str) -> None:
    names = tuple(replay_state.get("component_names", ()))
    data = replay_state.get("data")
    if not names or not isinstance(data, Mapping):
        raise DistributedMigrationError(f"{context} replay schema is incomplete")
    components = np.asarray(data.get("reward_components"))
    rewards = np.asarray(data.get("rewards"))
    if components.ndim != 2 or components.shape[1] != len(names):
        raise DistributedMigrationError(f"{context} reward component shape is invalid")
    if rewards.shape != (components.shape[0],):
        raise DistributedMigrationError(f"{context} rewards shape is invalid")
    totals = components.sum(axis=1, dtype=np.float64)
    if not np.allclose(rewards.astype(np.float64), totals, rtol=1e-5, atol=2e-5):
        raise DistributedMigrationError(f"{context} rewards do not equal component totals")


def _learner_state_except_gamma(learner_state: Mapping[str, Any]) -> dict[str, Any]:
    """Return learner state normalized so only algorithm.gamma may differ across the branch."""

    normalized = copy.deepcopy(dict(learner_state))
    config = normalized.get("config")
    if not isinstance(config, dict) or "gamma" not in config:
        raise DistributedMigrationError("learner state has no algorithm.gamma for speed branch")
    config = copy.deepcopy(config)
    config.pop("gamma")
    normalized["config"] = config
    return normalized


def _protected_success_state(
    replay_state: Mapping[str, Any],
    *,
    capacity: int,
    samples_per_batch: int,
    seed_material: str,
) -> tuple[dict[str, Any], int, int]:
    data = replay_state.get("data")
    if not isinstance(data, Mapping):
        raise DistributedMigrationError("branch replay has no data for success seeding")
    names = tuple(replay_state.get("component_names", ()))
    try:
        finish_index = names.index("finish")
    except ValueError as exc:
        raise DistributedMigrationError("source replay has no finish reward component") from exc
    terminated = np.asarray(data["terminated"], dtype=np.bool_)
    truncated = np.asarray(data["truncated"], dtype=np.bool_)
    components = np.asarray(data["reward_components"])
    boundaries = terminated | truncated
    episodes: list[tuple[int, int]] = []
    have_start_boundary = False
    start = 0
    for index, is_boundary in enumerate(boundaries):
        if not bool(is_boundary):
            continue
        if have_start_boundary and float(components[index, finish_index]) > 0.0:
            episodes.append((start, index + 1))
        start = index + 1
        have_start_boundary = True

    kept: list[tuple[int, int]] = []
    used = 0
    for begin, end in reversed(episodes):
        length = end - begin
        if length > capacity:
            continue
        if used + length > capacity:
            break
        kept.append((begin, end))
        used += length
    kept.reverse()
    indices = (
        np.concatenate([np.arange(begin, end, dtype=np.int64) for begin, end in kept])
        if kept
        else np.empty(0, dtype=np.int64)
    )
    rng_seed = int(seed_material[:16], 16) & ((1 << 63) - 1)
    rng_state = copy.deepcopy(np.random.default_rng(rng_seed).bit_generator.state)
    protected_data = {name: np.asarray(data[name])[indices].copy() for name in data}
    replay = {
        "schema_version": 2,
        "capacity": capacity,
        "observation_dim": replay_state["observation_dim"],
        "action_dim": replay_state["action_dim"],
        "storage_dtype": replay_state["storage_dtype"],
        "component_names": tuple(names),
        "position": 0 if used == capacity else used,
        "size": used,
        "total_inserted": used,
        "rng_state": rng_state,
        "data": protected_data,
    }
    return (
        {
            "schema_version": 1,
            "kind": "protected_success_replay",
            "capacity": capacity,
            "samples_per_batch": samples_per_batch,
            "successful_episodes_archived": len(kept),
            "successful_transitions_archived": used,
            "retained_episode_lengths": [end - begin for begin, end in kept],
            "replay": replay,
        },
        len(kept),
        used,
    )


def create_pure_rl_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
) -> DistributedMigrationBundle:
    """Create stable-replay-v1 from one immutable AI-generated distributed champion."""

    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("pure-RL branch target must use cuda:0")
    if target_config.protected_replay is None:
        raise DistributedMigrationError("pure-RL branch target must enable protected replay")
    source_path = Path(source_checkpoint).expanduser().resolve()
    observed_sha = _file_sha256(source_path)
    if not hmac.compare_digest(
        observed_sha, _sha256(expected_source_sha256, "expected branch source checkpoint")
    ):
        raise DistributedMigrationError("pure-RL branch source checkpoint SHA-256 mismatch")
    torch = _torch()
    try:
        raw = torch.load(source_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(f"could not load pure-RL branch source: {exc}") from exc
    if _file_sha256(source_path) != observed_sha:
        raise DistributedMigrationError("pure-RL branch source changed while loading")
    if not isinstance(raw, dict):
        raise DistributedMigrationError("pure-RL branch source root must be an object")
    source = copy.deepcopy(raw)
    if (
        source.get("schema_version") != 2
        or source.get("kind") != "distributed_champion"
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError("branch source is not a pure-RL distributed champion")
    source_identity = _validate_identity(
        source.get("continuation_identity"), "branch source continuation identity"
    )
    source_config_snapshot = source.get("config")
    if not isinstance(source_config_snapshot, dict):
        raise DistributedMigrationError("branch source has no config snapshot")
    from tmrl_speedrun.training import _normalized_continuation_config

    if _normalized_continuation_config(source_config_snapshot) != source_identity.get("config"):
        raise DistributedMigrationError("branch source configuration identity is invalid")
    learner = source.get("learner")
    replay = source.get("replay")
    counters = source.get("counters")
    achievements = source.get("achievements")
    runtime = source.get("distributed_runtime")
    if not all(
        isinstance(value, dict) for value in (learner, replay, counters, achievements, runtime)
    ):
        raise DistributedMigrationError(
            "branch source learner/replay/counter/runtime state is missing"
        )
    assert isinstance(learner, dict) and isinstance(replay, dict)
    assert isinstance(counters, dict) and isinstance(achievements, dict)
    assert isinstance(runtime, dict)
    observation_dim = _integer(learner.get("observation_dim"), "branch observation dim", minimum=1)
    if learner.get("action_dim") != 3 or learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("branch source learner counters are inconsistent")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError("branch source replay count differs from environment steps")
    if learner.get("config") != dataclasses.asdict(target_config.algorithm):
        raise DistributedMigrationError(
            "branch target changes the SAC algorithm; stable-replay-v1 must keep "
            "gamma/network/optimizers"
        )
    target_identity = _continuation_identity(target_config, observation_dim=observation_dim)

    source_norm = copy.deepcopy(source_identity["config"])
    target_norm = copy.deepcopy(target_identity["config"])
    expected_target = copy.deepcopy(source_norm)
    expected_target["replay"]["capacity"] = 100000
    expected_target["reward"]["stuck"] = -10.0
    expected_target["protected_replay"] = {
        "capacity": 20000,
        "samples_per_batch": 4,
    }
    if target_norm != expected_target:
        raise DistributedMigrationError(
            "branch target config differs from source by more than replay capacity, stuck penalty, "
            "and protected-success replay settings"
        )

    transformed_replay, _arrays = _chronological_replay_state(
        replay, target_capacity=target_config.replay.capacity
    )
    source_reward_digest = state_digest(
        {
            "rewards": replay["data"]["rewards"],
            "reward_components": replay["data"]["reward_components"],
        }
    )
    changed_stuck = _transform_stuck_rewards(
        transformed_replay,
        old_weight=float(source_norm["reward"]["stuck"]),
        new_weight=target_config.reward.stuck,
    )
    protected, finish_episodes, protected_transitions = _protected_success_state(
        transformed_replay,
        capacity=target_config.protected_replay.capacity,
        samples_per_batch=target_config.protected_replay.samples_per_batch,
        seed_material=observed_sha,
    )

    environment_steps = _integer(counters.get("environment_steps"), "branch source env steps")
    training_updates = _integer(counters.get("training_updates"), "branch source updates")
    best_time = _integer(
        achievements.get("best_finish_time_ms"), "branch source best time", minimum=1
    )
    transition_id = _integer(runtime.get("transition_id"), "branch source transition ID")
    if transition_id != environment_steps:
        raise DistributedMigrationError("branch source runtime transition differs from counters")
    transition_sha = _sha256(runtime.get("transition_sha256"), "branch source transition")

    migrated = copy.deepcopy(source)
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(target_identity)
    migrated["replay"] = transformed_replay
    migrated["protected_success_replay"] = protected

    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        observed_sha, learner["torch_random_state"]
    )
    learner_source_digest = state_digest(learner)
    migrated_digest = state_digest(migrated)
    migrated_reward_digest = state_digest(
        {
            "rewards": transformed_replay["data"]["rewards"],
            "reward_components": transformed_replay["data"]["reward_components"],
        }
    )
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": observed_sha,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": {
                "schema_version": 1,
                "kind": PURE_RL_BRANCH_KIND,
                "pure_rl": True,
                "manual_or_demonstration_data": False,
                "source_kind": "distributed_champion",
                "source_environment_steps": environment_steps,
                "source_training_updates": training_updates,
                "source_best_finish_time_ms": best_time,
                "source_transition_sha256": transition_sha,
                "source_continuation_identity_sha256": source_identity["sha256"],
                "target_continuation_identity_sha256": target_identity["sha256"],
                "config_changes": {
                    "replay.capacity": {
                        "from": int(replay["capacity"]),
                        "to": target_config.replay.capacity,
                    },
                    "reward.stuck": {
                        "from": float(source_norm["reward"]["stuck"]),
                        "to": target_config.reward.stuck,
                    },
                    "algorithm.gamma": {
                        "from": float(source_norm["algorithm"]["gamma"]),
                        "to": target_config.algorithm.gamma,
                    },
                },
                "replay_transformation": {
                    "source_size": int(replay["size"]),
                    "target_size": int(transformed_replay["size"]),
                    "source_capacity": int(replay["capacity"]),
                    "target_capacity": int(transformed_replay["capacity"]),
                    "target_position": int(transformed_replay["position"]),
                    "historical_stuck_transitions_changed": changed_stuck,
                    "protected_finish_episodes_seeded": finish_episodes,
                    "protected_transitions_seeded": protected_transitions,
                },
            },
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": state_digest(source),
            "migrated_payload_sha256": migrated_digest,
            "learner_source_sha256": learner_source_digest,
            "learner_migrated_sha256": state_digest(migrated["learner"]),
            "source_replay_rewards_sha256": source_reward_digest,
            "migrated_replay_rewards_sha256": migrated_reward_digest,
            "source_replay_sha256": state_digest(replay),
            "migrated_replay_sha256": state_digest(transformed_replay),
            "protected_success_replay_sha256": state_digest(protected),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
        kind=PURE_RL_BRANCH_KIND,
    )
    validate_migration_bundle(bundle)
    return bundle


def create_latched_control_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
) -> DistributedMigrationBundle:
    """Create a pure-RL branch that changes only pulse-neutral -> latched-watchdog control."""

    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("latched-control target must use cuda:0")
    if target_config.action.control_semantics != "latched_watchdog_v2":
        raise DistributedMigrationError(
            "latched-control target config must select latched_watchdog_v2"
        )
    if target_config.protected_replay is None:
        raise DistributedMigrationError("latched-control branch must keep protected success replay")
    source_path = Path(source_checkpoint).expanduser().resolve()
    observed_sha = _file_sha256(source_path)
    if not hmac.compare_digest(
        observed_sha, _sha256(expected_source_sha256, "expected latched branch source")
    ):
        raise DistributedMigrationError("latched-control source checkpoint SHA-256 mismatch")
    torch = _torch()
    try:
        raw = torch.load(source_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(f"could not load latched-control source: {exc}") from exc
    if _file_sha256(source_path) != observed_sha:
        raise DistributedMigrationError("latched-control source changed while loading")
    if not isinstance(raw, dict):
        raise DistributedMigrationError("latched-control source root must be an object")
    source = copy.deepcopy(raw)
    if (
        source.get("schema_version") != 2
        or source.get("kind") not in {"distributed_final", "distributed_champion"}
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError(
            "latched-control source is not a pure-RL distributed checkpoint"
        )
    source_identity = _validate_identity(
        source.get("continuation_identity"), "latched source continuation identity"
    )
    source_config_snapshot = source.get("config")
    if not isinstance(source_config_snapshot, dict):
        raise DistributedMigrationError("latched-control source has no config snapshot")
    from tmrl_speedrun.training import _normalized_continuation_config

    source_norm = _normalized_continuation_config(source_config_snapshot)
    if source_norm != source_identity.get("config"):
        raise DistributedMigrationError("latched-control source config identity is invalid")
    if source_norm.get("action", {}).get("control_semantics") is not None:
        raise DistributedMigrationError(
            "latched-control source is not legacy pulse-neutral semantics"
        )

    learner = source.get("learner")
    replay = source.get("replay")
    protected = source.get("protected_success_replay")
    counters = source.get("counters")
    achievements = source.get("achievements")
    runtime = source.get("distributed_runtime")
    if not all(
        isinstance(value, dict)
        for value in (learner, replay, protected, counters, achievements, runtime)
    ):
        raise DistributedMigrationError("latched-control source state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert (
        isinstance(counters, dict) and isinstance(achievements, dict) and isinstance(runtime, dict)
    )
    observation_dim = _integer(learner.get("observation_dim"), "latched observation dim", minimum=1)
    if learner.get("action_dim") != 3 or learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("latched-control learner counters are inconsistent")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError(
            "latched-control replay count differs from environment steps"
        )
    if learner.get("config") != dataclasses.asdict(target_config.algorithm):
        raise DistributedMigrationError(
            "latched-control branch must keep the SAC algorithm unchanged"
        )

    target_identity = _continuation_identity(target_config, observation_dim=observation_dim)
    target_norm = copy.deepcopy(target_identity["config"])
    expected_target = copy.deepcopy(source_norm)
    expected_target["action"]["control_semantics"] = "latched_watchdog_v2"
    expected_target["action"]["hold_watchdog_timeout_s"] = (
        target_config.action.hold_watchdog_timeout_s
    )
    if target_norm != expected_target:
        raise DistributedMigrationError(
            "latched-control target differs from source by more than control semantics/watchdog"
        )

    environment_steps = _integer(counters.get("environment_steps"), "latched source env steps")
    training_updates = _integer(counters.get("training_updates"), "latched source updates")
    best_time = _integer(
        achievements.get("best_finish_time_ms"), "latched source best time", minimum=1
    )
    transition_id = _integer(runtime.get("transition_id"), "latched source transition ID")
    if transition_id != environment_steps:
        raise DistributedMigrationError(
            "latched-control source runtime transition differs from counters"
        )
    transition_sha = _sha256(runtime.get("transition_sha256"), "latched source transition")

    migrated = copy.deepcopy(source)
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(target_identity)

    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        observed_sha, learner["torch_random_state"]
    )
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": observed_sha,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": {
                "schema_version": 1,
                "kind": LATCHED_CONTROL_BRANCH_KIND,
                "pure_rl": True,
                "manual_or_demonstration_data": False,
                "source_kind": source["kind"],
                "source_environment_steps": environment_steps,
                "source_training_updates": training_updates,
                "source_best_finish_time_ms": best_time,
                "source_transition_sha256": transition_sha,
                "source_continuation_identity_sha256": source_identity["sha256"],
                "target_continuation_identity_sha256": target_identity["sha256"],
                "config_changes": {
                    "action.control_semantics": {
                        "from": "pulse_neutral_v1",
                        "to": "latched_watchdog_v2",
                    },
                    "action.hold_watchdog_timeout_s": {
                        "from": None,
                        "to": target_config.action.hold_watchdog_timeout_s,
                    },
                },
            },
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": state_digest(source),
            "migrated_payload_sha256": state_digest(migrated),
            "learner_source_sha256": state_digest(learner),
            "learner_migrated_sha256": state_digest(migrated["learner"]),
            "replay_source_sha256": state_digest(replay),
            "replay_migrated_sha256": state_digest(migrated["replay"]),
            "protected_source_sha256": state_digest(protected),
            "protected_migrated_sha256": state_digest(migrated["protected_success_replay"]),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
        kind=LATCHED_CONTROL_BRANCH_KIND,
    )
    validate_migration_bundle(bundle)
    return bundle


def create_hybrid_pedal_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
) -> DistributedMigrationBundle:
    """Create a pure-RL hybrid steering/categorical-pedal branch from latched-control v2."""

    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("hybrid-pedal target must use cuda:0")
    if target_config.algorithm.name != "hybrid_sac":
        raise DistributedMigrationError("hybrid-pedal target must select algorithm.name=hybrid_sac")
    if target_config.action.control_semantics != "latched_recoverable_watchdog_v3":
        raise DistributedMigrationError(
            "hybrid-pedal target must select latched_recoverable_watchdog_v3"
        )
    if target_config.action.pedal_mode != "binary":
        raise DistributedMigrationError("hybrid-pedal target must keep binary physical pedals")
    if target_config.action.mutually_exclusive_pedals:
        raise DistributedMigrationError("hybrid-pedal target must allow simultaneous gas+brake")
    if target_config.protected_replay is None:
        raise DistributedMigrationError("hybrid-pedal branch must keep protected success replay")

    source_path = Path(source_checkpoint).expanduser().resolve()
    observed_sha = _file_sha256(source_path)
    if not hmac.compare_digest(
        observed_sha, _sha256(expected_source_sha256, "expected hybrid branch source")
    ):
        raise DistributedMigrationError("hybrid-pedal source checkpoint SHA-256 mismatch")
    torch = _torch()
    try:
        raw = torch.load(source_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(f"could not load hybrid-pedal source: {exc}") from exc
    if _file_sha256(source_path) != observed_sha:
        raise DistributedMigrationError("hybrid-pedal source changed while loading")
    if not isinstance(raw, dict):
        raise DistributedMigrationError("hybrid-pedal source root must be an object")
    source = copy.deepcopy(raw)
    if (
        source.get("schema_version") != 2
        or source.get("kind") not in {"distributed_final", "distributed_champion"}
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError(
            "hybrid-pedal source is not a pure-RL distributed checkpoint"
        )

    source_identity = _validate_identity(
        source.get("continuation_identity"), "hybrid source continuation identity"
    )
    source_config_snapshot = source.get("config")
    if not isinstance(source_config_snapshot, dict):
        raise DistributedMigrationError("hybrid-pedal source has no config snapshot")
    from tmrl_speedrun.training import _normalized_continuation_config

    source_norm = _normalized_continuation_config(source_config_snapshot)
    if source_norm != source_identity.get("config"):
        raise DistributedMigrationError("hybrid-pedal source config identity is invalid")
    if source_norm.get("algorithm", {}).get("name") != "sac":
        raise DistributedMigrationError("hybrid-pedal source must use continuous SAC")
    if source_norm.get("action", {}).get("control_semantics") != "latched_watchdog_v2":
        raise DistributedMigrationError("hybrid-pedal source must use latched_watchdog_v2")

    learner = source.get("learner")
    replay = source.get("replay")
    protected = source.get("protected_success_replay")
    counters = source.get("counters")
    achievements = source.get("achievements")
    runtime = source.get("distributed_runtime")
    if not all(
        isinstance(value, dict)
        for value in (learner, replay, protected, counters, achievements, runtime)
    ):
        raise DistributedMigrationError("hybrid-pedal source state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert (
        isinstance(counters, dict) and isinstance(achievements, dict) and isinstance(runtime, dict)
    )
    observation_dim = _integer(learner.get("observation_dim"), "hybrid observation dim", minimum=1)
    if learner.get("algorithm") != "sac" or learner.get("action_dim") != 3:
        raise DistributedMigrationError("hybrid-pedal source learner is not continuous SAC")
    if learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("hybrid-pedal source learner counters are inconsistent")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError(
            "hybrid-pedal source replay count differs from environment steps"
        )

    target_identity = _continuation_identity(target_config, observation_dim=observation_dim)
    target_norm = copy.deepcopy(target_identity["config"])
    expected_target = copy.deepcopy(source_norm)
    expected_target["algorithm"]["name"] = "hybrid_sac"
    expected_target["action"]["control_semantics"] = "latched_recoverable_watchdog_v3"
    expected_target["action"]["mutually_exclusive_pedals"] = False
    if target_norm != expected_target:
        raise DistributedMigrationError(
            "hybrid-pedal target differs from source beyond algorithm.name, four-state "
            "pedals, and recoverable watchdog semantics"
        )

    # Migration is intentionally architecture-changing but keeps replay/counters/achievements.
    python_rng_before = copy.deepcopy(random.getstate())
    numpy_rng_before = copy.deepcopy(np.random.get_state())
    torch_rng_before = torch.random.get_rng_state().clone()
    try:
        migrated_learner = migrate_continuous_sac_state_to_hybrid(
            learner,
            target_config=target_config.algorithm,
        )
        # Validate the generated state can be strictly loaded on CPU without requiring ROCm.
        cpu_algorithm = dataclasses.replace(target_config.algorithm, device="cpu")
        probe = SACLearner(observation_dim, cpu_algorithm, seed=target_config.experiment.seed)
        probe_state = copy.deepcopy(migrated_learner)
        probe_state["config"]["device"] = "cpu"
        probe.load_state_dict(probe_state)
    finally:
        random.setstate(python_rng_before)
        np.random.set_state(numpy_rng_before)
        torch.random.set_rng_state(torch_rng_before)

    environment_steps = _integer(counters.get("environment_steps"), "hybrid source env steps")
    training_updates = _integer(counters.get("training_updates"), "hybrid source updates")
    best_time = _integer(
        achievements.get("best_finish_time_ms"), "hybrid source best time", minimum=1
    )
    transition_id = _integer(runtime.get("transition_id"), "hybrid source transition ID")
    if transition_id != environment_steps:
        raise DistributedMigrationError("hybrid source runtime transition differs from counters")
    transition_sha = _sha256(runtime.get("transition_sha256"), "hybrid source transition")

    migrated = copy.deepcopy(source)
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(target_identity)
    migrated["learner"] = migrated_learner

    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        observed_sha, learner["torch_random_state"]
    )
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": observed_sha,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": {
                "schema_version": 1,
                "kind": HYBRID_PEDAL_BRANCH_KIND,
                "pure_rl": True,
                "manual_or_demonstration_data": False,
                "source_kind": source["kind"],
                "source_environment_steps": environment_steps,
                "source_training_updates": training_updates,
                "source_best_finish_time_ms": best_time,
                "source_transition_sha256": transition_sha,
                "source_continuation_identity_sha256": source_identity["sha256"],
                "target_continuation_identity_sha256": target_identity["sha256"],
                "config_changes": {
                    "algorithm.name": {"from": "sac", "to": "hybrid_sac"},
                    "action.control_semantics": {
                        "from": "latched_watchdog_v2",
                        "to": "latched_recoverable_watchdog_v3",
                    },
                    "action.mutually_exclusive_pedals": {"from": True, "to": False},
                },
                "learner_migration": {
                    "actor_hidden_and_steering_transferred": True,
                    "pedal_head_initialized_from_continuous_means": True,
                    "critic_q_function_preserved_for_all_four_binary_pedal_tuples": True,
                    "actor_optimizer_reset": True,
                    "critic_optimizer_reset": True,
                    "alpha_optimizer_reset": True,
                    "entropy_alpha_value_preserved": True,
                    "replay_preserved_exactly": True,
                    "protected_replay_preserved_exactly": True,
                },
            },
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": state_digest(source),
            "migrated_payload_sha256": state_digest(migrated),
            "learner_source_sha256": state_digest(learner),
            "learner_migrated_sha256": state_digest(migrated_learner),
            "replay_source_sha256": state_digest(replay),
            "replay_migrated_sha256": state_digest(migrated["replay"]),
            "protected_source_sha256": state_digest(protected),
            "protected_migrated_sha256": state_digest(migrated["protected_success_replay"]),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
        kind=HYBRID_PEDAL_BRANCH_KIND,
    )
    validate_migration_bundle(bundle)
    return bundle


def create_reward_time_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
) -> DistributedMigrationBundle:
    """Create pure-RL speed-objective v4.1 with stronger time cost and lap-scale gamma."""

    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("reward-time target must use cuda:0")
    if target_config.algorithm.name != "hybrid_sac":
        raise DistributedMigrationError("reward-time target must remain hybrid_sac")
    if target_config.action.control_semantics != "latched_recoverable_watchdog_v3":
        raise DistributedMigrationError(
            "reward-time target must keep latched_recoverable_watchdog_v3"
        )
    if target_config.protected_replay is None:
        raise DistributedMigrationError("reward-time branch must keep protected success replay")
    if float(target_config.reward.time_per_s) != -1.0:
        raise DistributedMigrationError("reward-time v4.1 requires reward.time_per_s = -1.0")
    if float(target_config.algorithm.gamma) != 0.999:
        raise DistributedMigrationError("reward-time v4.1 requires algorithm.gamma = 0.999")

    source_path = Path(source_checkpoint).expanduser().resolve()
    observed_sha = _file_sha256(source_path)
    if not hmac.compare_digest(
        observed_sha, _sha256(expected_source_sha256, "expected reward-time source")
    ):
        raise DistributedMigrationError("reward-time source checkpoint SHA-256 mismatch")
    torch = _torch()
    try:
        raw = torch.load(source_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(f"could not load reward-time source: {exc}") from exc
    if _file_sha256(source_path) != observed_sha:
        raise DistributedMigrationError("reward-time source changed while loading")
    if not isinstance(raw, dict):
        raise DistributedMigrationError("reward-time source root must be an object")
    source = copy.deepcopy(raw)
    if (
        source.get("schema_version") != 2
        or source.get("kind") not in {"distributed_final", "distributed_champion"}
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError(
            "reward-time source is not a pure-RL distributed checkpoint"
        )

    source_identity = _validate_identity(
        source.get("continuation_identity"), "reward-time source continuation identity"
    )
    source_config_snapshot = source.get("config")
    if not isinstance(source_config_snapshot, dict):
        raise DistributedMigrationError("reward-time source has no config snapshot")
    from tmrl_speedrun.training import _normalized_continuation_config

    source_norm = _normalized_continuation_config(source_config_snapshot)
    if source_norm != source_identity.get("config"):
        raise DistributedMigrationError("reward-time source config identity is invalid")
    if source_norm.get("algorithm", {}).get("name") != "hybrid_sac":
        raise DistributedMigrationError("reward-time source must already use hybrid_sac")
    if source_norm.get("action", {}).get("control_semantics") != "latched_recoverable_watchdog_v3":
        raise DistributedMigrationError("reward-time source control semantics are not v3")
    source_time = float(source_norm.get("reward", {}).get("time_per_s", 0.0))
    if source_time != -0.10:
        raise DistributedMigrationError(
            f"reward-time v4.1 expects source reward.time_per_s=-0.10, observed {source_time}"
        )
    source_gamma = float(source_norm.get("algorithm", {}).get("gamma", 0.0))
    if source_gamma != 0.99:
        raise DistributedMigrationError(
            f"reward-time v4.1 expects source algorithm.gamma=0.99, observed {source_gamma}"
        )

    learner = source.get("learner")
    replay = source.get("replay")
    protected = source.get("protected_success_replay")
    counters = source.get("counters")
    achievements = source.get("achievements")
    runtime = source.get("distributed_runtime")
    if not all(
        isinstance(value, dict)
        for value in (learner, replay, protected, counters, achievements, runtime)
    ):
        raise DistributedMigrationError("reward-time source state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict) and isinstance(protected, dict)
    assert (
        isinstance(counters, dict) and isinstance(achievements, dict) and isinstance(runtime, dict)
    )
    observation_dim = _integer(
        learner.get("observation_dim"), "reward-time observation dim", minimum=1
    )
    if learner.get("algorithm") != "hybrid_sac" or learner.get("action_dim") != 3:
        raise DistributedMigrationError("reward-time source learner is not hybrid SAC")
    if learner.get("updates") != counters.get("training_updates"):
        raise DistributedMigrationError("reward-time source learner counters are inconsistent")
    if replay.get("total_inserted") != counters.get("environment_steps"):
        raise DistributedMigrationError(
            "reward-time source replay count differs from environment steps"
        )
    expected_source_learner_config = dataclasses.asdict(target_config.algorithm)
    expected_source_learner_config["gamma"] = 0.99
    source_learner_config = learner.get("config")
    if (
        not isinstance(source_learner_config, Mapping)
        or normalized_algorithm_config(source_learner_config) != expected_source_learner_config
    ):
        raise DistributedMigrationError(
            "reward-time source learner config differs from expected pre-branch algorithm config"
        )

    target_identity = _continuation_identity(target_config, observation_dim=observation_dim)
    target_norm = copy.deepcopy(target_identity["config"])
    expected_target = copy.deepcopy(source_norm)
    expected_target["reward"]["time_per_s"] = -1.0
    expected_target["algorithm"]["gamma"] = 0.999
    if target_norm != expected_target:
        raise DistributedMigrationError(
            "reward-time target differs from source by more than reward.time_per_s and "
            "algorithm.gamma"
        )

    environment_steps = _integer(counters.get("environment_steps"), "reward-time source env steps")
    training_updates = _integer(counters.get("training_updates"), "reward-time source updates")
    best_time = _integer(
        achievements.get("best_finish_time_ms"), "reward-time source best time", minimum=1
    )
    transition_id = _integer(runtime.get("transition_id"), "reward-time source transition ID")
    if transition_id != environment_steps:
        raise DistributedMigrationError(
            "reward-time source runtime transition differs from counters"
        )
    transition_sha = _sha256(runtime.get("transition_sha256"), "reward-time source transition")

    migrated = copy.deepcopy(source)
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(target_identity)
    migrated_learner = migrated.get("learner")
    if not isinstance(migrated_learner, dict):
        raise DistributedMigrationError("reward-time migrated learner state is missing")
    migrated_learner_config = migrated_learner.get("config")
    if not isinstance(migrated_learner_config, dict):
        raise DistributedMigrationError("reward-time migrated learner config is missing")
    migrated_learner_config["gamma"] = 0.999

    migrated_replay = migrated.get("replay")
    migrated_protected = migrated.get("protected_success_replay")
    if not isinstance(migrated_replay, dict) or not isinstance(migrated_protected, dict):
        raise DistributedMigrationError("reward-time migrated replay state is missing")
    protected_replay = migrated_protected.get("replay")
    if not isinstance(protected_replay, dict):
        raise DistributedMigrationError("reward-time protected replay buffer is missing")

    main_changed, main_old_sum, main_new_sum = _transform_time_rewards(
        migrated_replay, old_weight=-0.10, new_weight=-1.0
    )
    protected_changed, protected_old_sum, protected_new_sum = _transform_time_rewards(
        protected_replay, old_weight=-0.10, new_weight=-1.0
    )

    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        observed_sha, learner["torch_random_state"]
    )
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": observed_sha,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": {
                "schema_version": 1,
                "kind": REWARD_TIME_BRANCH_KIND,
                "pure_rl": True,
                "manual_or_demonstration_data": False,
                "source_kind": source["kind"],
                "source_environment_steps": environment_steps,
                "source_training_updates": training_updates,
                "source_best_finish_time_ms": best_time,
                "source_transition_sha256": transition_sha,
                "source_continuation_identity_sha256": source_identity["sha256"],
                "target_continuation_identity_sha256": target_identity["sha256"],
                "config_changes": {
                    "reward.time_per_s": {"from": -0.10, "to": -1.0},
                    "algorithm.gamma": {"from": 0.99, "to": 0.999},
                },
                "reward_replay_transform": {
                    "method": "rescale_existing_time_component_v1",
                    "source_time_per_s": -0.10,
                    "target_time_per_s": -1.0,
                    "main_changed_transitions": main_changed,
                    "protected_changed_transitions": protected_changed,
                    "main_source_time_sum": main_old_sum,
                    "main_target_time_sum": main_new_sum,
                    "protected_source_time_sum": protected_old_sum,
                    "protected_target_time_sum": protected_new_sum,
                    "reward_component_schema_preserved": True,
                    "historical_rewards_recomputed": True,
                },
            },
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": state_digest(source),
            "migrated_payload_sha256": state_digest(migrated),
            "learner_source_sha256": state_digest(learner),
            "learner_migrated_sha256": state_digest(migrated["learner"]),
            "learner_state_except_gamma_source_sha256": state_digest(
                _learner_state_except_gamma(learner)
            ),
            "learner_state_except_gamma_migrated_sha256": state_digest(
                _learner_state_except_gamma(migrated["learner"])
            ),
            "replay_source_sha256": state_digest(replay),
            "replay_migrated_sha256": state_digest(migrated_replay),
            "protected_source_sha256": state_digest(protected),
            "protected_migrated_sha256": state_digest(migrated_protected),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
        kind=REWARD_TIME_BRANCH_KIND,
    )
    validate_migration_bundle(bundle)
    return bundle


def create_stabilized_speed_objective_branch_migration(
    source_checkpoint: str | Path,
    champion_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    expected_champion_sha256: str,
    target_config: ProjectConfig,
    critic_recalibration_updates: int = 20_000,
) -> DistributedMigrationBundle:
    """Create the v4.2 conservative speed-objective branch.

    The latest clean v3 checkpoint remains the replay/counter parent.  Only the actor is
    restored from the saved pure-RL best-time champion.  Replay time rewards are transformed
    to the v4.1 speed scale, gamma is lengthened, actor learning rate is reduced, all optimizer
    moments are reset, and the critics are evaluated for the fixed champion actor offline before
    the branch is allowed to collect another Trackmania transition.
    """

    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("stable speed target must use cuda:0")
    if target_config.algorithm.name != "hybrid_sac":
        raise DistributedMigrationError("stable speed target must remain hybrid_sac")
    if target_config.action.control_semantics != "latched_recoverable_watchdog_v3":
        raise DistributedMigrationError(
            "stable speed target must keep latched_recoverable_watchdog_v3"
        )
    if target_config.protected_replay is None:
        raise DistributedMigrationError("stable speed branch must keep protected success replay")
    if (
        target_config.replay.batch_size != 32
        or target_config.protected_replay.samples_per_batch != 4
    ):
        raise DistributedMigrationError(
            "stable speed recalibration requires the proven 28+4 replay batch"
        )
    if float(target_config.reward.time_per_s) != -1.0:
        raise DistributedMigrationError("stable speed v4.2 requires reward.time_per_s = -1.0")
    if float(target_config.algorithm.gamma) != 0.999:
        raise DistributedMigrationError("stable speed v4.2 requires algorithm.gamma = 0.999")
    if float(target_config.algorithm.actor_lr) != 0.0001:
        raise DistributedMigrationError("stable speed v4.2 requires algorithm.actor_lr = 0.0001")
    recalibration_updates = _integer(
        critic_recalibration_updates, "stable speed critic recalibration updates", minimum=1
    )

    source_path = Path(source_checkpoint).expanduser().resolve()
    champion_path = Path(champion_checkpoint).expanduser().resolve()
    source_sha = _file_sha256(source_path)
    champion_sha = _file_sha256(champion_path)
    if not hmac.compare_digest(
        source_sha, _sha256(expected_source_sha256, "expected stable speed source")
    ):
        raise DistributedMigrationError("stable speed source checkpoint SHA-256 mismatch")
    if not hmac.compare_digest(
        champion_sha, _sha256(expected_champion_sha256, "expected stable speed champion")
    ):
        raise DistributedMigrationError("stable speed champion checkpoint SHA-256 mismatch")

    torch = _torch()
    try:
        raw_source = torch.load(source_path, map_location="cpu", weights_only=False)
        raw_champion = torch.load(champion_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(
            f"could not load stable speed source/champion: {exc}"
        ) from exc
    if _file_sha256(source_path) != source_sha or _file_sha256(champion_path) != champion_sha:
        raise DistributedMigrationError("stable speed source/champion changed while loading")
    if not isinstance(raw_source, dict) or not isinstance(raw_champion, dict):
        raise DistributedMigrationError("stable speed source/champion root must be an object")
    source = copy.deepcopy(raw_source)
    champion = copy.deepcopy(raw_champion)
    if (
        source.get("schema_version") != 2
        or source.get("kind") != "distributed_final"
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError(
            "stable speed parent is not a clean pure-RL distributed final"
        )
    if (
        champion.get("schema_version") != 2
        or champion.get("kind") != "distributed_champion"
        or champion.get("training_source") != "continued_pure_rl_policy"
        or champion.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError("stable speed actor anchor is not a pure-RL champion")

    source_identity = _validate_identity(
        source.get("continuation_identity"), "stable speed source continuation identity"
    )
    champion_identity = _validate_identity(
        champion.get("continuation_identity"), "stable speed champion continuation identity"
    )
    if champion_identity != source_identity:
        raise DistributedMigrationError(
            "stable speed champion and final checkpoint identities differ"
        )
    source_config_snapshot = source.get("config")
    champion_config_snapshot = champion.get("config")
    if not isinstance(source_config_snapshot, dict) or not isinstance(
        champion_config_snapshot, dict
    ):
        raise DistributedMigrationError("stable speed source/champion config snapshot is missing")
    from tmrl_speedrun.training import _normalized_continuation_config

    source_norm = _normalized_continuation_config(source_config_snapshot)
    champion_norm = _normalized_continuation_config(champion_config_snapshot)
    if source_norm != source_identity.get("config") or champion_norm != source_norm:
        raise DistributedMigrationError("stable speed source/champion config identity is invalid")
    source_algorithm_identity = source_norm.get("algorithm")
    source_reward_identity = source_norm.get("reward")
    if not isinstance(source_algorithm_identity, Mapping) or not isinstance(
        source_reward_identity, Mapping
    ):
        raise DistributedMigrationError("stable speed source algorithm/reward config is missing")
    if (
        source_algorithm_identity.get("name") != "hybrid_sac"
        or float(source_algorithm_identity.get("gamma", 0.0)) != 0.99
        or float(source_algorithm_identity.get("actor_lr", 0.0)) != 0.0003
        or float(source_reward_identity.get("time_per_s", 0.0)) != -0.10
    ):
        raise DistributedMigrationError("stable speed source is not the expected v3.1 objective")
    if source_norm.get("action", {}).get("control_semantics") != "latched_recoverable_watchdog_v3":
        raise DistributedMigrationError("stable speed source control semantics are not v3")

    source_learner = source.get("learner")
    champion_learner = champion.get("learner")
    replay = source.get("replay")
    protected = source.get("protected_success_replay")
    counters = source.get("counters")
    achievements = source.get("achievements")
    runtime = source.get("distributed_runtime")
    champion_counters = champion.get("counters")
    champion_achievements = champion.get("achievements")
    if not all(
        isinstance(value, dict)
        for value in (
            source_learner,
            champion_learner,
            replay,
            protected,
            counters,
            achievements,
            runtime,
            champion_counters,
            champion_achievements,
        )
    ):
        raise DistributedMigrationError("stable speed source/champion state is incomplete")
    assert isinstance(source_learner, dict) and isinstance(champion_learner, dict)
    assert isinstance(replay, dict) and isinstance(protected, dict)
    assert (
        isinstance(counters, dict) and isinstance(achievements, dict) and isinstance(runtime, dict)
    )
    assert isinstance(champion_counters, dict) and isinstance(champion_achievements, dict)

    observation_dim = _integer(
        source_learner.get("observation_dim"), "stable speed observation dim", minimum=1
    )
    if (
        source_learner.get("algorithm") != "hybrid_sac"
        or source_learner.get("action_dim") != 3
        or champion_learner.get("algorithm") != "hybrid_sac"
        or champion_learner.get("observation_dim") != observation_dim
        or champion_learner.get("action_dim") != 3
    ):
        raise DistributedMigrationError(
            "stable speed source/champion learner is not compatible hybrid SAC"
        )
    environment_steps = _integer(counters.get("environment_steps"), "stable speed source env steps")
    training_updates = _integer(counters.get("training_updates"), "stable speed source updates")
    if source_learner.get("updates") != training_updates:
        raise DistributedMigrationError("stable speed final learner counters are inconsistent")
    if replay.get("total_inserted") != environment_steps:
        raise DistributedMigrationError(
            "stable speed replay count differs from final environment steps"
        )
    best_time = _integer(
        achievements.get("best_finish_time_ms"), "stable speed source best time", minimum=1
    )
    champion_best_time = _integer(
        champion_achievements.get("best_finish_time_ms"),
        "stable speed champion best time",
        minimum=1,
    )
    if champion_best_time != best_time:
        raise DistributedMigrationError(
            "stable speed champion is not the final checkpoint best-time record"
        )
    champion_environment_steps = _integer(
        champion_counters.get("environment_steps"), "stable speed champion env steps"
    )
    champion_training_updates = _integer(
        champion_counters.get("training_updates"), "stable speed champion updates"
    )
    transition_id = _integer(runtime.get("transition_id"), "stable speed source transition ID")
    if transition_id != environment_steps:
        raise DistributedMigrationError(
            "stable speed final runtime transition differs from counters"
        )
    transition_sha = _sha256(runtime.get("transition_sha256"), "stable speed source transition")

    expected_source_learner_config = dataclasses.asdict(target_config.algorithm)
    expected_source_learner_config["gamma"] = 0.99
    expected_source_learner_config["actor_lr"] = 0.0003
    source_learner_config = source_learner.get("config")
    champion_learner_config = champion_learner.get("config")
    if (
        not isinstance(source_learner_config, Mapping)
        or normalized_algorithm_config(source_learner_config) != expected_source_learner_config
    ):
        raise DistributedMigrationError(
            "stable speed final learner config differs from expected v3.1"
        )
    if (
        not isinstance(champion_learner_config, Mapping)
        or normalized_algorithm_config(champion_learner_config) != expected_source_learner_config
    ):
        raise DistributedMigrationError("stable speed champion learner config differs from final")

    target_identity = _continuation_identity(target_config, observation_dim=observation_dim)
    target_norm = copy.deepcopy(target_identity["config"])
    expected_target = copy.deepcopy(source_norm)
    expected_target["reward"]["time_per_s"] = -1.0
    expected_target["algorithm"]["gamma"] = 0.999
    expected_target["algorithm"]["actor_lr"] = 0.0001
    if target_norm != expected_target:
        raise DistributedMigrationError(
            "stable speed target differs from source by more than time_per_s, gamma, and actor_lr"
        )

    migrated = copy.deepcopy(source)
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(target_identity)
    migrated_replay = migrated.get("replay")
    migrated_protected = migrated.get("protected_success_replay")
    if not isinstance(migrated_replay, dict) or not isinstance(migrated_protected, dict):
        raise DistributedMigrationError("stable speed migrated replay state is missing")
    protected_replay_state = migrated_protected.get("replay")
    if not isinstance(protected_replay_state, dict):
        raise DistributedMigrationError("stable speed protected replay buffer is missing")
    main_changed, main_old_sum, main_new_sum = _transform_time_rewards(
        migrated_replay, old_weight=-0.10, new_weight=-1.0
    )
    protected_changed, protected_old_sum, protected_new_sum = _transform_time_rewards(
        protected_replay_state, old_weight=-0.10, new_weight=-1.0
    )

    construction_config = dataclasses.replace(target_config.algorithm, device="cpu")
    calibration_learner = SACLearner(
        observation_dim,
        construction_config,
        action_dim=3,
        seed=target_config.experiment.seed,
    )
    if calibration_learner.target_critic is None:
        raise DistributedMigrationError("stable speed calibration requires its target critic")
    try:
        calibration_learner.actor.load_state_dict(champion_learner["actor"], strict=True)
        calibration_learner.critic.load_state_dict(source_learner["critic"], strict=True)
        calibration_learner.target_critic.load_state_dict(
            source_learner["target_critic"], strict=True
        )
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(
            "stable speed could not restore champion actor/final critics"
        ) from exc
    with calibration_learner.torch.no_grad():
        calibration_learner.log_alpha.copy_(source_learner["log_alpha"].detach().cpu())
    calibration_learner.updates = training_updates

    champion_actor_digest = state_digest(champion_learner["actor"])
    actor_before_recalibration = state_digest(calibration_learner.actor_state_cpu())
    if actor_before_recalibration != champion_actor_digest:
        raise DistributedMigrationError("stable speed champion actor did not load exactly")

    main_calibration = ReplayBuffer(
        target_config.replay.capacity,
        observation_dim,
        storage_dtype=target_config.replay.storage_dtype,
        seed=target_config.experiment.seed,
    )
    protected_calibration = ReplayBuffer(
        target_config.protected_replay.capacity,
        observation_dim,
        storage_dtype=target_config.replay.storage_dtype,
        seed=target_config.experiment.seed,
    )
    main_calibration.load_state_dict(copy.deepcopy(migrated_replay))
    protected_calibration.load_state_dict(copy.deepcopy(protected_replay_state))
    if protected_calibration.size < target_config.protected_replay.samples_per_batch:
        raise DistributedMigrationError(
            "stable speed protected replay is too small for recalibration"
        )

    calibration_material = (
        f"stable-speed-v4.2|{source_sha}|{champion_sha}|{target_identity['sha256']}"
    ).encode()
    calibration_digest = hashlib.sha256(calibration_material).hexdigest()
    calibration_seed = int(calibration_digest[:16], 16) % (2**63 - 1)
    calibration_generator = calibration_learner.torch.Generator(device="cpu")
    calibration_generator.manual_seed(calibration_seed)

    protected_count = target_config.protected_replay.samples_per_batch
    main_count = target_config.replay.batch_size - protected_count
    first_metrics = None
    last_metrics = None
    critic_loss_sum = 0.0
    for _ in range(recalibration_updates):
        batch = concatenate_replay_batches(
            main_calibration.sample(main_count),
            protected_calibration.sample(protected_count),
        )
        metrics = calibration_learner.critic_only_update(batch, generator=calibration_generator)
        if first_metrics is None:
            first_metrics = metrics
        last_metrics = metrics
        critic_loss_sum += metrics.critic_loss
    assert first_metrics is not None and last_metrics is not None
    if state_digest(calibration_learner.actor_state_cpu()) != champion_actor_digest:
        raise DistributedMigrationError("stable speed critic recalibration modified champion actor")
    if calibration_learner.updates != training_updates:
        raise DistributedMigrationError(
            "stable speed critic recalibration changed SAC update counter"
        )

    migrated_learner = calibration_learner.state_dict()
    migrated_learner["config"] = dataclasses.asdict(target_config.algorithm)
    migrated_learner["updates"] = training_updates
    # Calibration uses explicit temporary sampling streams; preserve the production learner's
    # global RNG lineage exactly from the latest clean final checkpoint.
    migrated_learner["numpy_random_state"] = copy.deepcopy(source_learner["numpy_random_state"])
    migrated_learner["python_random_state"] = copy.deepcopy(source_learner["python_random_state"])
    migrated_learner["torch_random_state"] = (
        source_learner["torch_random_state"].detach().cpu().clone()
    )
    migrated["learner"] = migrated_learner

    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        source_sha, migrated_learner["torch_random_state"]
    )
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": source_sha,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": {
                "schema_version": 1,
                "kind": SPEED_OBJECTIVE_STABLE_BRANCH_KIND,
                "pure_rl": True,
                "manual_or_demonstration_data": False,
                "source_kind": source["kind"],
                "source_environment_steps": environment_steps,
                "source_training_updates": training_updates,
                "source_best_finish_time_ms": best_time,
                "source_transition_sha256": transition_sha,
                "source_continuation_identity_sha256": source_identity["sha256"],
                "champion_checkpoint_sha256": champion_sha,
                "champion_kind": champion["kind"],
                "champion_environment_steps": champion_environment_steps,
                "champion_training_updates": champion_training_updates,
                "champion_best_finish_time_ms": champion_best_time,
                "champion_actor_sha256": champion_actor_digest,
                "target_continuation_identity_sha256": target_identity["sha256"],
                "config_changes": {
                    "reward.time_per_s": {"from": -0.10, "to": -1.0},
                    "algorithm.gamma": {"from": 0.99, "to": 0.999},
                    "algorithm.actor_lr": {"from": 0.0003, "to": 0.0001},
                },
                "reward_replay_transform": {
                    "method": "rescale_existing_time_component_v1",
                    "source_time_per_s": -0.10,
                    "target_time_per_s": -1.0,
                    "main_changed_transitions": main_changed,
                    "protected_changed_transitions": protected_changed,
                    "main_source_time_sum": main_old_sum,
                    "main_target_time_sum": main_new_sum,
                    "protected_source_time_sum": protected_old_sum,
                    "protected_target_time_sum": protected_new_sum,
                    "reward_component_schema_preserved": True,
                    "historical_rewards_recomputed": True,
                },
                "optimizer_reset": {
                    "actor_optimizer": True,
                    "critic_optimizer_before_recalibration": True,
                    "alpha_optimizer": True,
                    "log_alpha_preserved": True,
                },
                "critic_recalibration": {
                    "method": "fixed_actor_offline_td_v1",
                    "updates": recalibration_updates,
                    "actor_frozen": True,
                    "alpha_frozen": True,
                    "sampling": "28_main_4_protected",
                    "source_critic_warm_start": True,
                    "first_critic_loss": first_metrics.critic_loss,
                    "last_critic_loss": last_metrics.critic_loss,
                    "mean_critic_loss": critic_loss_sum / recalibration_updates,
                    "first_q_mean": first_metrics.q_mean,
                    "last_q_mean": last_metrics.q_mean,
                    "first_target_q_mean": first_metrics.target_q_mean,
                    "last_target_q_mean": last_metrics.target_q_mean,
                },
            },
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": state_digest(source),
            "champion_payload_sha256": state_digest(champion),
            "migrated_payload_sha256": state_digest(migrated),
            "source_learner_sha256": state_digest(source_learner),
            "migrated_learner_sha256": state_digest(migrated_learner),
            "source_actor_sha256": state_digest(source_learner["actor"]),
            "champion_actor_sha256": champion_actor_digest,
            "migrated_actor_sha256": state_digest(migrated_learner["actor"]),
            "source_critic_sha256": state_digest(source_learner["critic"]),
            "calibrated_critic_sha256": state_digest(migrated_learner["critic"]),
            "source_target_critic_sha256": state_digest(source_learner["target_critic"]),
            "calibrated_target_critic_sha256": state_digest(migrated_learner["target_critic"]),
            "source_log_alpha_sha256": state_digest(source_learner["log_alpha"]),
            "migrated_log_alpha_sha256": state_digest(migrated_learner["log_alpha"]),
            "replay_source_sha256": state_digest(replay),
            "replay_migrated_sha256": state_digest(migrated_replay),
            "protected_source_sha256": state_digest(protected),
            "protected_migrated_sha256": state_digest(migrated_protected),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
        kind=SPEED_OBJECTIVE_STABLE_BRANCH_KIND,
    )
    validate_migration_bundle(bundle)
    return bundle


def create_guarded_speed_objective_branch_migration(
    source_checkpoint: str | Path,
    reference_actor_snapshot: str | Path,
    reference_events_path: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    expected_reference_actor_revision: int = 4846,
    expected_reference_finish_transition_id: int = 896788,
    expected_reference_finish_time_ms: int = 53110,
    critic_recalibration_updates: int = 20_000,
) -> DistributedMigrationBundle:
    """Create v4.3 from the exact actor revision that physically drove the best lap.

    Replay/counters come from the latest clean v3.1 final checkpoint. The actor is loaded from
    the immutable portable actor snapshot named in the best-lap collector event, then stored
    twice: as the live initial actor and as a frozen distributional KL reference. Critics are
    recalibrated offline under the new reward/gamma while the exact reference actor is fixed.
    """

    guard = target_config.policy_guard
    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("guarded speed target must use cuda:0")
    if target_config.algorithm.name != "hybrid_sac":
        raise DistributedMigrationError("guarded speed target must remain hybrid_sac")
    if target_config.action.control_semantics != "latched_recoverable_watchdog_v3":
        raise DistributedMigrationError("guarded speed target must keep v3 control semantics")
    if target_config.protected_replay is None:
        raise DistributedMigrationError("guarded speed target requires protected success replay")
    if guard is None:
        raise DistributedMigrationError("guarded speed target requires [policy_guard]")
    if dataclasses.asdict(guard) != {
        "kind": "reference_kl_v1",
        "actor_freeze_updates": 2000,
        "actor_update_interval": 4,
        "kl_coefficient": 100.0,
        "max_reference_kl": 0.05,
        "freeze_alpha_with_actor": True,
    }:
        raise DistributedMigrationError("guarded speed v4.3 policy guard parameters differ")
    if (
        target_config.replay.batch_size != 32
        or target_config.protected_replay.samples_per_batch != 4
    ):
        raise DistributedMigrationError("guarded speed recalibration requires 28+4 replay sampling")
    if float(target_config.reward.time_per_s) != -1.0:
        raise DistributedMigrationError("guarded speed requires reward.time_per_s = -1.0")
    if float(target_config.algorithm.gamma) != 0.999:
        raise DistributedMigrationError("guarded speed requires algorithm.gamma = 0.999")
    if float(target_config.algorithm.actor_lr) != 0.00003:
        raise DistributedMigrationError("guarded speed requires algorithm.actor_lr = 0.00003")
    recalibration_updates = _integer(
        critic_recalibration_updates, "guarded speed critic recalibration updates", minimum=1
    )
    if recalibration_updates != 20_000:
        raise DistributedMigrationError(
            "guarded speed v4.3 requires exactly 20,000 recalibration updates"
        )

    source_path = Path(source_checkpoint).expanduser().resolve()
    actor_path = Path(reference_actor_snapshot).expanduser().resolve()
    events_path = Path(reference_events_path).expanduser().resolve()
    source_sha = _file_sha256(source_path)
    actor_snapshot_sha = _file_sha256(actor_path)
    events_sha = _file_sha256(events_path)
    if not hmac.compare_digest(
        source_sha, _sha256(expected_source_sha256, "expected guarded speed source")
    ):
        raise DistributedMigrationError("guarded speed source checkpoint SHA-256 mismatch")

    torch = _torch()
    try:
        raw_source = torch.load(source_path, map_location="cpu", weights_only=False)
        raw_actor_payload = torch.load(actor_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(
            f"could not load guarded speed source/reference actor: {exc}"
        ) from exc
    if (
        _file_sha256(source_path) != source_sha
        or _file_sha256(actor_path) != actor_snapshot_sha
        or _file_sha256(events_path) != events_sha
    ):
        raise DistributedMigrationError(
            "guarded speed source/reference evidence changed while loading"
        )
    if not isinstance(raw_source, dict) or not isinstance(raw_actor_payload, dict):
        raise DistributedMigrationError(
            "guarded speed source/reference actor root must be an object"
        )
    source = copy.deepcopy(raw_source)

    if (
        source.get("schema_version") != 2
        or source.get("kind") != "distributed_final"
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError(
            "guarded speed parent is not clean pure-RL distributed final"
        )
    source_identity = _validate_identity(
        source.get("continuation_identity"), "guarded speed source continuation identity"
    )
    source_config_snapshot = source.get("config")
    if not isinstance(source_config_snapshot, dict):
        raise DistributedMigrationError("guarded speed source config snapshot is missing")
    from tmrl_speedrun.training import _normalized_continuation_config

    source_norm = _normalized_continuation_config(source_config_snapshot)
    if source_norm != source_identity.get("config"):
        raise DistributedMigrationError("guarded speed source continuation identity is invalid")
    source_algorithm_identity = source_norm.get("algorithm")
    source_reward_identity = source_norm.get("reward")
    if not isinstance(source_algorithm_identity, Mapping) or not isinstance(
        source_reward_identity, Mapping
    ):
        raise DistributedMigrationError("guarded speed source algorithm/reward config is missing")
    if (
        source_algorithm_identity.get("name") != "hybrid_sac"
        or float(source_algorithm_identity.get("gamma", 0.0)) != 0.99
        or float(source_algorithm_identity.get("actor_lr", 0.0)) != 0.0003
        or float(source_reward_identity.get("time_per_s", 0.0)) != -0.10
    ):
        raise DistributedMigrationError("guarded speed source is not the expected v3.1 objective")

    source_learner = source.get("learner")
    replay = source.get("replay")
    protected = source.get("protected_success_replay")
    counters = source.get("counters")
    achievements = source.get("achievements")
    runtime = source.get("distributed_runtime")
    if not all(
        isinstance(value, dict)
        for value in (source_learner, replay, protected, counters, achievements, runtime)
    ):
        raise DistributedMigrationError("guarded speed source state is incomplete")
    assert (
        isinstance(source_learner, dict)
        and isinstance(replay, dict)
        and isinstance(protected, dict)
    )
    assert (
        isinstance(counters, dict) and isinstance(achievements, dict) and isinstance(runtime, dict)
    )
    observation_dim = _integer(
        source_learner.get("observation_dim"), "guarded observation dim", minimum=1
    )
    environment_steps = _integer(counters.get("environment_steps"), "guarded source env steps")
    training_updates = _integer(counters.get("training_updates"), "guarded source updates")
    if source_learner.get("algorithm") != "hybrid_sac" or source_learner.get("action_dim") != 3:
        raise DistributedMigrationError("guarded source learner is not hybrid SAC")
    if source_learner.get("updates") != training_updates:
        raise DistributedMigrationError("guarded source learner counters are inconsistent")
    if replay.get("total_inserted") != environment_steps:
        raise DistributedMigrationError(
            "guarded source replay count differs from environment steps"
        )
    best_time = _integer(
        achievements.get("best_finish_time_ms"), "guarded source best time", minimum=1
    )
    if best_time != expected_reference_finish_time_ms:
        raise DistributedMigrationError(
            "guarded source best-time achievement differs from reference"
        )
    transition_id = _integer(runtime.get("transition_id"), "guarded source transition ID")
    if transition_id != environment_steps:
        raise DistributedMigrationError("guarded source runtime transition differs from counters")
    transition_sha = _sha256(runtime.get("transition_sha256"), "guarded source transition")

    expected_source_learner_config = dataclasses.asdict(target_config.algorithm)
    expected_source_learner_config["gamma"] = 0.99
    expected_source_learner_config["actor_lr"] = 0.0003
    source_learner_config = source_learner.get("config")
    if (
        not isinstance(source_learner_config, Mapping)
        or normalized_algorithm_config(source_learner_config) != expected_source_learner_config
    ):
        raise DistributedMigrationError("guarded source learner config differs from expected v3.1")

    # Cryptographically bind the reference actor snapshot to the exact collector finish event.
    actor_payload = raw_actor_payload
    expected_payload_fields = {
        "schema_version",
        "kind",
        "continuation_identity_sha256",
        "observation_dim",
        "action_dim",
        "algorithm",
        "actor_revision",
        "source_training_updates",
        "source_transition_id",
        "actor",
    }
    if set(actor_payload) != expected_payload_fields:
        raise DistributedMigrationError("guarded reference actor payload fields differ from schema")
    if (
        actor_payload.get("schema_version") != 1
        or actor_payload.get("kind") != "tmrl_hybrid_sac_actor"
    ):
        raise DistributedMigrationError("guarded reference actor payload schema/kind mismatch")
    if actor_payload.get("continuation_identity_sha256") != source_identity["sha256"]:
        raise DistributedMigrationError(
            "guarded reference actor belongs to a different continuation"
        )
    if (
        actor_payload.get("observation_dim") != observation_dim
        or actor_payload.get("action_dim") != 3
        or actor_payload.get("algorithm") != source_learner.get("config")
    ):
        raise DistributedMigrationError("guarded reference actor dimensions/config mismatch")
    reference_revision = _integer(actor_payload.get("actor_revision"), "reference actor revision")
    reference_source_updates = _integer(
        actor_payload.get("source_training_updates"), "reference source training updates"
    )
    reference_source_transition = _integer(
        actor_payload.get("source_transition_id"), "reference source transition"
    )
    if reference_revision != expected_reference_actor_revision:
        raise DistributedMigrationError("guarded reference actor revision mismatch")
    reference_actor_state = actor_payload.get("actor")
    if not isinstance(reference_actor_state, Mapping):
        raise DistributedMigrationError("guarded reference actor state is missing")
    reference_actor_state = copy.deepcopy(dict(reference_actor_state))
    reference_actor_digest = state_digest(reference_actor_state)

    finish_transition = _integer(
        expected_reference_finish_transition_id, "reference finish transition", minimum=1
    )
    evidence_record: dict[str, Any] | None = None
    try:
        with events_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    continue
                if (
                    value.get("event") == "environment_step"
                    and value.get("step") == finish_transition
                ):
                    if evidence_record is not None:
                        raise DistributedMigrationError(
                            "duplicate reference finish transition in events"
                        )
                    evidence_record = value
    except (OSError, json.JSONDecodeError) as exc:
        raise DistributedMigrationError(f"could not parse guarded reference events: {exc}") from exc
    if evidence_record is None:
        raise DistributedMigrationError("guarded reference finish transition was not found")
    metrics = evidence_record.get("metrics")
    if not isinstance(metrics, Mapping):
        raise DistributedMigrationError("guarded reference finish event has no metrics")
    policy = metrics.get("policy")
    if not isinstance(policy, Mapping):
        raise DistributedMigrationError("guarded reference finish event has no policy provenance")
    if (
        metrics.get("finished") is not True
        or _integer(metrics.get("race_time_ms"), "reference finish time", minimum=1)
        != expected_reference_finish_time_ms
        or _integer(policy.get("actor_revision"), "reference event actor revision")
        != reference_revision
        or _integer(policy.get("source_transition_id"), "reference event source transition")
        != reference_source_transition
        or _integer(policy.get("source_training_updates"), "reference event source updates")
        != reference_source_updates
    ):
        raise DistributedMigrationError(
            "guarded reference actor does not match the 53.110 finish event"
        )

    target_identity = _continuation_identity(target_config, observation_dim=observation_dim)
    target_norm = copy.deepcopy(target_identity["config"])
    expected_target = copy.deepcopy(source_norm)
    expected_target["reward"]["time_per_s"] = -1.0
    expected_target["algorithm"]["gamma"] = 0.999
    expected_target["algorithm"]["actor_lr"] = 0.00003
    expected_target["policy_guard"] = dataclasses.asdict(guard)
    if target_norm != expected_target:
        raise DistributedMigrationError(
            "guarded target differs from source beyond approved reward/gamma/lr/policy-guard "
            "changes"
        )

    migrated = copy.deepcopy(source)
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(target_identity)
    migrated_replay = migrated.get("replay")
    migrated_protected = migrated.get("protected_success_replay")
    if not isinstance(migrated_replay, dict) or not isinstance(migrated_protected, dict):
        raise DistributedMigrationError("guarded migrated replay state is missing")
    protected_replay_state = migrated_protected.get("replay")
    if not isinstance(protected_replay_state, dict):
        raise DistributedMigrationError("guarded protected replay buffer is missing")
    main_changed, main_old_sum, main_new_sum = _transform_time_rewards(
        migrated_replay, old_weight=-0.10, new_weight=-1.0
    )
    protected_changed, protected_old_sum, protected_new_sum = _transform_time_rewards(
        protected_replay_state, old_weight=-0.10, new_weight=-1.0
    )

    construction_config = dataclasses.replace(target_config.algorithm, device="cpu")
    calibration_learner = SACLearner(
        observation_dim,
        construction_config,
        action_dim=3,
        seed=target_config.experiment.seed,
        policy_guard=guard,
    )
    if calibration_learner.target_critic is None:
        raise DistributedMigrationError("guarded speed calibration requires its target critic")
    try:
        calibration_learner.actor.load_state_dict(reference_actor_state, strict=True)
        calibration_learner.critic.load_state_dict(source_learner["critic"], strict=True)
        calibration_learner.target_critic.load_state_dict(
            source_learner["target_critic"], strict=True
        )
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(
            "guarded speed could not restore reference actor/final critics"
        ) from exc
    with calibration_learner.torch.no_grad():
        calibration_learner.log_alpha.copy_(source_learner["log_alpha"].detach().cpu())
    calibration_learner.updates = training_updates
    calibration_learner.configure_reference_policy(
        reference_actor_state, anchor_start_updates=training_updates
    )
    if state_digest(calibration_learner.actor_state_cpu()) != reference_actor_digest:
        raise DistributedMigrationError("guarded exact reference actor did not load exactly")

    main_calibration = ReplayBuffer(
        target_config.replay.capacity,
        observation_dim,
        storage_dtype=target_config.replay.storage_dtype,
        seed=target_config.experiment.seed,
    )
    protected_calibration = ReplayBuffer(
        target_config.protected_replay.capacity,
        observation_dim,
        storage_dtype=target_config.replay.storage_dtype,
        seed=target_config.experiment.seed,
    )
    main_calibration.load_state_dict(copy.deepcopy(migrated_replay))
    protected_calibration.load_state_dict(copy.deepcopy(protected_replay_state))
    if protected_calibration.size < target_config.protected_replay.samples_per_batch:
        raise DistributedMigrationError("guarded protected replay is too small for recalibration")

    calibration_material = (
        f"guarded-speed-v4.3|{source_sha}|{actor_snapshot_sha}|{events_sha}|"
        f"{target_identity['sha256']}"
    ).encode()
    calibration_digest = hashlib.sha256(calibration_material).hexdigest()
    calibration_seed = int(calibration_digest[:16], 16) % (2**63 - 1)
    calibration_generator = calibration_learner.torch.Generator(device="cpu")
    calibration_generator.manual_seed(calibration_seed)
    protected_count = target_config.protected_replay.samples_per_batch
    main_count = target_config.replay.batch_size - protected_count
    first_metrics = None
    last_metrics = None
    critic_loss_sum = 0.0
    for _ in range(recalibration_updates):
        batch = concatenate_replay_batches(
            main_calibration.sample(main_count),
            protected_calibration.sample(protected_count),
        )
        update_metrics = calibration_learner.critic_only_update(
            batch, generator=calibration_generator
        )
        if first_metrics is None:
            first_metrics = update_metrics
        last_metrics = update_metrics
        critic_loss_sum += update_metrics.critic_loss
    assert first_metrics is not None and last_metrics is not None
    if state_digest(calibration_learner.actor_state_cpu()) != reference_actor_digest:
        raise DistributedMigrationError("guarded critic recalibration modified reference actor")
    if calibration_learner.updates != training_updates:
        raise DistributedMigrationError("guarded critic recalibration changed SAC update counter")

    migrated_learner = calibration_learner.state_dict()
    migrated_learner["config"] = dataclasses.asdict(target_config.algorithm)
    migrated_learner["updates"] = training_updates
    migrated_learner["numpy_random_state"] = copy.deepcopy(source_learner["numpy_random_state"])
    migrated_learner["python_random_state"] = copy.deepcopy(source_learner["python_random_state"])
    migrated_learner["torch_random_state"] = (
        source_learner["torch_random_state"].detach().cpu().clone()
    )
    migrated["learner"] = migrated_learner

    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        source_sha, migrated_learner["torch_random_state"]
    )
    guard_config_dict = dataclasses.asdict(guard)
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": source_sha,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": {
                "schema_version": 1,
                "kind": SPEED_OBJECTIVE_GUARDED_BRANCH_KIND,
                "pure_rl": True,
                "manual_or_demonstration_data": False,
                "source_kind": source["kind"],
                "source_environment_steps": environment_steps,
                "source_training_updates": training_updates,
                "source_best_finish_time_ms": best_time,
                "source_transition_sha256": transition_sha,
                "source_continuation_identity_sha256": source_identity["sha256"],
                "reference_snapshot_sha256": actor_snapshot_sha,
                "reference_snapshot_identity_sha256": actor_payload["continuation_identity_sha256"],
                "reference_actor_revision": reference_revision,
                "reference_source_transition_id": reference_source_transition,
                "reference_source_training_updates": reference_source_updates,
                "reference_actor_sha256": reference_actor_digest,
                "reference_best_finish_time_ms": expected_reference_finish_time_ms,
                "reference_events_sha256": events_sha,
                "reference_finish_transition_id": finish_transition,
                "target_continuation_identity_sha256": target_identity["sha256"],
                "config_changes": {
                    "reward.time_per_s": {"from": -0.10, "to": -1.0},
                    "algorithm.gamma": {"from": 0.99, "to": 0.999},
                    "algorithm.actor_lr": {"from": 0.0003, "to": 0.00003},
                    "policy_guard": {"from": None, "to": guard_config_dict},
                },
                "reward_replay_transform": {
                    "method": "rescale_existing_time_component_v1",
                    "source_time_per_s": -0.10,
                    "target_time_per_s": -1.0,
                    "main_changed_transitions": main_changed,
                    "protected_changed_transitions": protected_changed,
                    "main_source_time_sum": main_old_sum,
                    "main_target_time_sum": main_new_sum,
                    "protected_source_time_sum": protected_old_sum,
                    "protected_target_time_sum": protected_new_sum,
                    "reward_component_schema_preserved": True,
                    "historical_rewards_recomputed": True,
                },
                "optimizer_reset": {
                    "actor_optimizer": True,
                    "critic_optimizer_before_recalibration": True,
                    "alpha_optimizer": True,
                    "log_alpha_preserved": True,
                },
                "critic_recalibration": {
                    "method": "fixed_actor_offline_td_v1",
                    "updates": recalibration_updates,
                    "actor_frozen": True,
                    "alpha_frozen": True,
                    "sampling": "28_main_4_protected",
                    "source_critic_warm_start": True,
                    "first_critic_loss": first_metrics.critic_loss,
                    "last_critic_loss": last_metrics.critic_loss,
                    "mean_critic_loss": critic_loss_sum / recalibration_updates,
                    "first_q_mean": first_metrics.q_mean,
                    "last_q_mean": last_metrics.q_mean,
                    "first_target_q_mean": first_metrics.target_q_mean,
                    "last_target_q_mean": last_metrics.target_q_mean,
                },
                "policy_guard": {
                    "method": "frozen_reference_distribution_kl_v1",
                    "actor_freeze_updates": guard.actor_freeze_updates,
                    "actor_update_interval": guard.actor_update_interval,
                    "kl_coefficient": guard.kl_coefficient,
                    "max_reference_kl": guard.max_reference_kl,
                    "freeze_alpha_with_actor": guard.freeze_alpha_with_actor,
                    "reference_actor_revision": reference_revision,
                    "reference_source_transition_id": reference_source_transition,
                    "reference_source_training_updates": reference_source_updates,
                },
            },
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": state_digest(source),
            "migrated_payload_sha256": state_digest(migrated),
            "source_learner_sha256": state_digest(source_learner),
            "migrated_learner_sha256": state_digest(migrated_learner),
            "source_actor_sha256": state_digest(source_learner["actor"]),
            "reference_actor_sha256": reference_actor_digest,
            "migrated_actor_sha256": state_digest(migrated_learner["actor"]),
            "policy_guard_reference_actor_sha256": state_digest(
                migrated_learner["policy_guard"]["reference_actor"]
            ),
            "source_critic_sha256": state_digest(source_learner["critic"]),
            "calibrated_critic_sha256": state_digest(migrated_learner["critic"]),
            "source_target_critic_sha256": state_digest(source_learner["target_critic"]),
            "calibrated_target_critic_sha256": state_digest(migrated_learner["target_critic"]),
            "source_log_alpha_sha256": state_digest(source_learner["log_alpha"]),
            "migrated_log_alpha_sha256": state_digest(migrated_learner["log_alpha"]),
            "replay_source_sha256": state_digest(replay),
            "replay_migrated_sha256": state_digest(migrated_replay),
            "protected_source_sha256": state_digest(protected),
            "protected_migrated_sha256": state_digest(migrated_protected),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
        kind=SPEED_OBJECTIVE_GUARDED_BRANCH_KIND,
    )
    validate_migration_bundle(bundle)
    return bundle


def create_speed_objective_guard_tuning_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    collector_action_rng_state: Any,
    collector_rng_evidence: Mapping[str, Any],
) -> DistributedMigrationBundle:
    """Create the strict v4.3 -> v4.4 coefficient-only branch.

    Every learned tensor, target, non-actor optimizer, replay buffer, counter, achievement,
    RNG, and lineage value is copied exactly. Only the guard coefficient changes from 100 to
    2 and actor Adam's accumulated moments are cleared. The externally journaled collector
    action RNG must be supplied with immutable source-journal evidence; no fresh stream is
    derived here.
    """

    guard = target_config.policy_guard
    expected_target_guard = {
        "kind": "reference_kl_v1",
        "actor_freeze_updates": 2000,
        "actor_update_interval": 4,
        "kl_coefficient": 2.0,
        "max_reference_kl": 0.05,
        "freeze_alpha_with_actor": True,
    }
    expected_source_guard = {**expected_target_guard, "kl_coefficient": 100.0}
    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("guard-tuning target must use cuda:0")
    if target_config.algorithm.name != "hybrid_sac":
        raise DistributedMigrationError("guard-tuning target must remain hybrid_sac")
    if target_config.action.control_semantics != "latched_recoverable_watchdog_v3":
        raise DistributedMigrationError("guard-tuning target changed control semantics")
    if target_config.protected_replay is None:
        raise DistributedMigrationError("guard-tuning target requires protected replay")
    if guard is None or dataclasses.asdict(guard) != expected_target_guard:
        raise DistributedMigrationError("guard-tuning target policy guard is not v4.4")
    if (
        target_config.replay.batch_size != 32
        or target_config.protected_replay.samples_per_batch != 4
        or float(target_config.algorithm.gamma) != 0.999
        or float(target_config.algorithm.actor_lr) != 0.00003
        or float(target_config.reward.time_per_s) != -1.0
    ):
        raise DistributedMigrationError("guard-tuning target changed the validated v4.3 objective")

    expected_source = _sha256(expected_source_sha256, "expected guard-tuning source")
    if expected_source != SPEED_OBJECTIVE_V44_SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("expected source is not the approved v4.3 checkpoint")

    evidence_keys = {
        "source_migration_bundle_sha256",
        "source_collector_rng_journal_path",
        "source_collector_rng_journal_sha256",
        "source_collector_rng_record_sha256",
        "source_collector_rng_sample_count",
        "source_collector_required_actor_revision",
        "source_collector_applied_actor",
    }
    if set(collector_rng_evidence) != evidence_keys:
        raise DistributedMigrationError("collector RNG evidence fields do not match schema")
    source_bundle_sha = _sha256(
        collector_rng_evidence["source_migration_bundle_sha256"],
        "source migration bundle",
    )
    if source_bundle_sha != SPEED_OBJECTIVE_V44_SOURCE_MIGRATION_BUNDLE_SHA256:
        raise DistributedMigrationError("source migration bundle is not authoritative")
    source_journal_sha = _sha256(
        collector_rng_evidence["source_collector_rng_journal_sha256"],
        "source collector RNG journal",
    )
    if source_journal_sha != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_JOURNAL_SHA256:
        raise DistributedMigrationError("source collector RNG journal is not authoritative")
    source_record_sha = _sha256(
        collector_rng_evidence["source_collector_rng_record_sha256"],
        "source collector RNG record",
    )
    if source_record_sha != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_RECORD_SHA256:
        raise DistributedMigrationError("source collector RNG record is not authoritative")
    source_sample_count = _integer(
        collector_rng_evidence["source_collector_rng_sample_count"],
        "source collector RNG sample count",
        minimum=1,
    )
    source_required_revision = _integer(
        collector_rng_evidence["source_collector_required_actor_revision"],
        "source collector required actor revision",
        minimum=0,
    )
    if source_required_revision != SPEED_OBJECTIVE_V44_SOURCE_ACTOR_REVISION:
        raise DistributedMigrationError("source collector actor revision is not authoritative")
    source_journal_path = collector_rng_evidence["source_collector_rng_journal_path"]
    if not isinstance(source_journal_path, str) or not source_journal_path:
        raise DistributedMigrationError("source collector RNG journal path is missing")
    source_applied_actor = collector_rng_evidence["source_collector_applied_actor"]
    if not isinstance(source_applied_actor, Mapping):
        raise DistributedMigrationError("source collector actor provenance is missing")

    source_path = Path(source_checkpoint).expanduser().resolve()
    source_sha = _file_sha256(source_path)
    if not hmac.compare_digest(source_sha, expected_source):
        raise DistributedMigrationError("guard-tuning source checkpoint SHA-256 mismatch")
    torch = _torch()
    try:
        raw_source = torch.load(source_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(f"could not load guard-tuning source: {exc}") from exc
    if _file_sha256(source_path) != source_sha:
        raise DistributedMigrationError("guard-tuning source changed while loading")
    if not isinstance(raw_source, dict):
        raise DistributedMigrationError("guard-tuning source root must be an object")
    source = copy.deepcopy(raw_source)
    if (
        source.get("schema_version") != 2
        or source.get("kind") != "distributed_final"
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError("guard-tuning parent is not a distributed pure-RL final")
    source_identity = _validate_identity(
        source.get("continuation_identity"), "guard-tuning source continuation identity"
    )
    if source_identity["sha256"] != SPEED_OBJECTIVE_V44_SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("guard-tuning source continuation identity mismatch")
    source_config_snapshot = source.get("config")
    if not isinstance(source_config_snapshot, dict):
        raise DistributedMigrationError("guard-tuning source config snapshot is missing")
    from tmrl_speedrun.training import _normalized_continuation_config

    source_norm = _normalized_continuation_config(source_config_snapshot)
    if source_norm != source_identity.get("config"):
        raise DistributedMigrationError("guard-tuning source continuation identity is invalid")
    source_guard = source_norm.get("policy_guard")
    if not isinstance(source_guard, Mapping) or dict(source_guard) != expected_source_guard:
        raise DistributedMigrationError("guard-tuning source is not the v4.3 policy guard")
    target_identity = _continuation_identity(
        target_config, observation_dim=int(_nested(source, ("learner", "observation_dim")))
    )
    expected_target_norm = copy.deepcopy(source_norm)
    expected_target_norm["policy_guard"] = expected_target_guard
    if target_identity.get("config") != expected_target_norm:
        raise DistributedMigrationError(
            "guard-tuning target differs beyond policy_guard.kl_coefficient"
        )

    source_learner = source.get("learner")
    replay = source.get("replay")
    protected = source.get("protected_success_replay")
    counters = source.get("counters")
    achievements = source.get("achievements")
    runtime = source.get("distributed_runtime")
    if not all(
        isinstance(value, dict)
        for value in (source_learner, replay, protected, counters, achievements, runtime)
    ):
        raise DistributedMigrationError("guard-tuning source state is incomplete")
    assert isinstance(source_learner, dict) and isinstance(replay, dict)
    assert isinstance(protected, dict) and isinstance(counters, dict)
    assert isinstance(achievements, dict) and isinstance(runtime, dict)
    environment_steps = _integer(counters.get("environment_steps"), "guard-tuning env steps")
    training_updates = _integer(counters.get("training_updates"), "guard-tuning updates")
    if (
        environment_steps != SPEED_OBJECTIVE_V44_SOURCE_ENVIRONMENT_STEPS
        or training_updates != SPEED_OBJECTIVE_V44_SOURCE_TRAINING_UPDATES
        or source_sample_count != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_SAMPLES
    ):
        raise DistributedMigrationError("guard-tuning source is not the approved final boundary")
    best_time = _integer(
        achievements.get("best_finish_time_ms"), "guard-tuning best time", minimum=1
    )
    if best_time != SPEED_OBJECTIVE_V44_SOURCE_BEST_FINISH_TIME_MS:
        raise DistributedMigrationError("guard-tuning source best-time boundary mismatch")
    if source_learner.get("updates") != training_updates:
        raise DistributedMigrationError("guard-tuning source learner counter mismatch")
    if replay.get("total_inserted") != environment_steps:
        raise DistributedMigrationError("guard-tuning source replay counter mismatch")
    if runtime.get("schema_version") != 2 or runtime.get("transition_id") != environment_steps:
        raise DistributedMigrationError("guard-tuning source runtime counter mismatch")
    if runtime.get("resume_eligible") is not True or not isinstance(
        runtime.get("clean_stop_reason"), str
    ):
        raise DistributedMigrationError("guard-tuning source is not a resumable clean stop")
    transition_sha = _sha256(runtime.get("transition_sha256"), "guard-tuning transition")
    if transition_sha != SPEED_OBJECTIVE_V44_SOURCE_TRANSITION_SHA256:
        raise DistributedMigrationError("guard-tuning source transition anchor mismatch")
    if runtime.get("migration_bundle_sha256") != source_bundle_sha:
        raise DistributedMigrationError("collector evidence belongs to another migration bundle")
    runtime_actor_revision = _integer(
        runtime.get("actor_revision"), "guard-tuning source actor revision"
    )
    if source_required_revision > runtime_actor_revision:
        raise DistributedMigrationError("collector RNG actor revision exceeds learner runtime")
    protected_replay = protected.get("replay")
    if not isinstance(protected_replay, dict):
        raise DistributedMigrationError("guard-tuning protected replay is invalid")
    _validate_replay_reward_totals(replay, "guard-tuning main")
    _validate_replay_reward_totals(protected_replay, "guard-tuning protected")

    source_guard_state = source_learner.get("policy_guard")
    if not isinstance(source_guard_state, dict):
        raise DistributedMigrationError("guard-tuning source learner guard is missing")
    if (
        source_guard_state.get("schema_version") != 1
        or source_guard_state.get("config") != expected_source_guard
    ):
        raise DistributedMigrationError("guard-tuning source learner guard config mismatch")
    anchor = _integer(source_guard_state.get("anchor_start_updates"), "guard anchor")
    unfreeze = _integer(source_guard_state.get("unfreeze_update"), "guard unfreeze")
    if unfreeze - anchor != 2000:
        raise DistributedMigrationError("guard-tuning source guard schedule is invalid")
    source_last_kl_value = source_guard_state.get("last_kl")
    if source_last_kl_value is None:
        raise DistributedMigrationError("guard-tuning source last KL is invalid")
    try:
        source_last_kl = float(source_last_kl_value)
    except (TypeError, ValueError) as exc:
        raise DistributedMigrationError("guard-tuning source last KL is invalid") from exc
    if not np.isfinite(source_last_kl) or source_last_kl < 0.0:
        raise DistributedMigrationError("guard-tuning source last KL is invalid")
    source_actor_optimizer = source_learner.get("actor_optimizer")
    source_critic_optimizer = source_learner.get("critic_optimizer")
    source_alpha_optimizer = source_learner.get("alpha_optimizer")
    if not all(
        isinstance(value, Mapping)
        for value in (source_actor_optimizer, source_critic_optimizer, source_alpha_optimizer)
    ):
        raise DistributedMigrationError("guard-tuning source optimizer state is missing")
    assert isinstance(source_actor_optimizer, Mapping)
    actor_moments = source_actor_optimizer.get("state")
    if not isinstance(actor_moments, Mapping) or len(actor_moments) == 0:
        raise DistributedMigrationError("guard-tuning source actor optimizer has no moments")

    learner_generator_state = runtime.get("learner_gpu_generator_state")
    learner_derivation = runtime.get("learner_gpu_rng_derivation")
    collector_derivation = runtime.get("collector_action_rng_derivation")
    if not isinstance(learner_derivation, Mapping) or not isinstance(collector_derivation, Mapping):
        raise DistributedMigrationError("guard-tuning source RNG derivation is missing")
    learner_rng = _preserve_distributed_rng_stream(
        learner_derivation,
        learner_generator_state,
        domain="learner_gpu",
        target_state_semantics=LEARNER_GPU_EXACT_STATE_SEMANTICS,
    )
    collector_rng = _preserve_distributed_rng_stream(
        collector_derivation,
        collector_action_rng_state,
        domain="collector_action",
        target_state_semantics=COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
    )
    if (
        collector_rng.reference_cpu_state_sha256
        != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_STATE_SHA256
        or len(_torch_rng_bytes(collector_rng.reference_cpu_state))
        != SPEED_OBJECTIVE_V44_SOURCE_COLLECTOR_STATE_BYTES
    ):
        raise DistributedMigrationError("source collector RNG state is not authoritative")
    try:
        collector_probe = torch.Generator(device="cpu")
        collector_probe.set_state(collector_rng.reference_cpu_state.clone())
    except (RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError("collector RNG evidence is not a valid state") from exc
    source_core = {
        "learner": source_learner,
        "replay": replay,
        "generator": learner_rng.reference_cpu_state,
        "protected_success_replay": protected,
    }
    if state_digest(source_core) != _sha256(
        runtime.get("core_state_sha256"), "guard-tuning source core"
    ):
        raise DistributedMigrationError("guard-tuning source core-state digest mismatch")

    migrated = copy.deepcopy(source)
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(target_identity)
    migrated_learner = migrated["learner"]
    migrated_guard = migrated_learner["policy_guard"]
    migrated_guard["config"] = copy.deepcopy(expected_target_guard)
    migrated_actor_optimizer = migrated_learner["actor_optimizer"]
    migrated_actor_optimizer["state"] = {}

    source_guard_runtime = {
        "anchor_start_updates": anchor,
        "unfreeze_update": unfreeze,
        "last_kl": source_last_kl,
    }
    migrated_guard_runtime = {
        "anchor_start_updates": migrated_guard["anchor_start_updates"],
        "unfreeze_update": migrated_guard["unfreeze_update"],
        "last_kl": migrated_guard["last_kl"],
    }
    state_preservation = {
        "actor": True,
        "reference_actor": True,
        "critic": True,
        "target_critic": True,
        "actor_optimizer": False,
        "critic_optimizer": True,
        "alpha_optimizer": True,
        "log_alpha": True,
        "policy_guard_runtime": True,
        "replay": True,
        "protected_replay": True,
        "counters": True,
        "achievements": True,
        "normalization": True,
        "environment_boundary": True,
        "lineage": True,
        "status": True,
        "parameter_change": True,
        "learner_numpy_rng": True,
        "learner_python_rng": True,
        "learner_torch_rng": True,
    }
    rng_preservation = {
        "method": RNG_STATE_PRESERVATION,
        "learner_gpu_state_sha256": learner_rng.reference_cpu_state_sha256,
        "collector_action_state_sha256": collector_rng.reference_cpu_state_sha256,
        "source_migration_bundle_sha256": source_bundle_sha,
        "source_collector_rng_journal_path": source_journal_path,
        "source_collector_rng_journal_sha256": source_journal_sha,
        "source_collector_rng_record_sha256": source_record_sha,
        "source_collector_rng_sample_count": source_sample_count,
        "source_collector_required_actor_revision": source_required_revision,
        "source_collector_applied_actor": copy.deepcopy(dict(source_applied_actor)),
    }
    parent_torch_rng_sha = hashlib.sha256(
        _torch_rng_bytes(source_learner["torch_random_state"])
    ).hexdigest()
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": source_sha,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_STATE_PRESERVATION,
            "parent_torch_rng_sha256": parent_torch_rng_sha,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": {
                "schema_version": 1,
                "kind": SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND,
                "pure_rl": True,
                "manual_or_demonstration_data": False,
                "source_kind": source["kind"],
                "source_environment_steps": environment_steps,
                "source_training_updates": training_updates,
                "source_best_finish_time_ms": best_time,
                "source_transition_sha256": transition_sha,
                "source_continuation_identity_sha256": source_identity["sha256"],
                "target_continuation_identity_sha256": target_identity["sha256"],
                "config_changes": {"policy_guard.kl_coefficient": {"from": 100.0, "to": 2.0}},
                "optimizer_reset": {
                    "actor_optimizer": True,
                    "critic_optimizer": False,
                    "alpha_optimizer": False,
                    "log_alpha_preserved": True,
                    "reason": "discard_v4.3_kl100_actor_adam_moments",
                },
                "state_preservation": state_preservation,
                "rng_preservation": rng_preservation,
            },
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": state_digest(source),
            "migrated_payload_sha256": state_digest(migrated),
            "source_learner_sha256": state_digest(source_learner),
            "migrated_learner_sha256": state_digest(migrated_learner),
            "source_actor_sha256": state_digest(source_learner["actor"]),
            "migrated_actor_sha256": state_digest(migrated_learner["actor"]),
            "source_reference_actor_sha256": state_digest(source_guard_state["reference_actor"]),
            "migrated_reference_actor_sha256": state_digest(migrated_guard["reference_actor"]),
            "source_critic_sha256": state_digest(source_learner["critic"]),
            "migrated_critic_sha256": state_digest(migrated_learner["critic"]),
            "source_target_critic_sha256": state_digest(source_learner["target_critic"]),
            "migrated_target_critic_sha256": state_digest(migrated_learner["target_critic"]),
            "source_actor_optimizer_sha256": state_digest(source_actor_optimizer),
            "migrated_actor_optimizer_sha256": state_digest(migrated_actor_optimizer),
            "source_actor_optimizer_param_groups_sha256": state_digest(
                source_actor_optimizer["param_groups"]
            ),
            "migrated_actor_optimizer_param_groups_sha256": state_digest(
                migrated_actor_optimizer["param_groups"]
            ),
            "source_critic_optimizer_sha256": state_digest(source_critic_optimizer),
            "migrated_critic_optimizer_sha256": state_digest(migrated_learner["critic_optimizer"]),
            "source_alpha_optimizer_sha256": state_digest(source_alpha_optimizer),
            "migrated_alpha_optimizer_sha256": state_digest(migrated_learner["alpha_optimizer"]),
            "source_log_alpha_sha256": state_digest(source_learner["log_alpha"]),
            "migrated_log_alpha_sha256": state_digest(migrated_learner["log_alpha"]),
            "source_policy_guard_runtime_sha256": state_digest(source_guard_runtime),
            "migrated_policy_guard_runtime_sha256": state_digest(migrated_guard_runtime),
            "source_replay_sha256": state_digest(replay),
            "migrated_replay_sha256": state_digest(migrated["replay"]),
            "source_protected_sha256": state_digest(protected),
            "migrated_protected_sha256": state_digest(migrated["protected_success_replay"]),
            "source_counters_sha256": state_digest(counters),
            "migrated_counters_sha256": state_digest(migrated["counters"]),
            "source_achievements_sha256": state_digest(achievements),
            "migrated_achievements_sha256": state_digest(migrated["achievements"]),
            "source_normalization_sha256": state_digest(source["normalization"]),
            "migrated_normalization_sha256": state_digest(migrated["normalization"]),
            "source_environment_sha256": state_digest(source["environment_state"]),
            "migrated_environment_sha256": state_digest(migrated["environment_state"]),
            "source_lineage_sha256": state_digest(source["lineage"]),
            "migrated_lineage_sha256": state_digest(migrated["lineage"]),
            "source_status_sha256": state_digest(source["status"]),
            "migrated_status_sha256": state_digest(migrated["status"]),
            "source_parameter_change_sha256": state_digest(source["parameter_change"]),
            "migrated_parameter_change_sha256": state_digest(migrated["parameter_change"]),
            "source_numpy_rng_sha256": state_digest(source_learner["numpy_random_state"]),
            "migrated_numpy_rng_sha256": state_digest(migrated_learner["numpy_random_state"]),
            "source_python_rng_sha256": state_digest(source_learner["python_random_state"]),
            "migrated_python_rng_sha256": state_digest(migrated_learner["python_random_state"]),
            "source_torch_rng_sha256": state_digest(source_learner["torch_random_state"]),
            "migrated_torch_rng_sha256": state_digest(migrated_learner["torch_random_state"]),
            "source_distributed_runtime_sha256": state_digest(runtime),
            "migrated_distributed_runtime_sha256": state_digest(migrated["distributed_runtime"]),
            "source_learner_gpu_rng_state_sha256": learner_rng.reference_cpu_state_sha256,
            "source_collector_action_rng_state_sha256": (collector_rng.reference_cpu_state_sha256),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
        kind=SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND,
    )
    validate_migration_bundle(bundle)
    if _file_sha256(source_path) != source_sha:
        raise DistributedMigrationError("guard-tuning source changed during migration")
    return bundle


def _synthesize_legacy_one_step_horizons(replay: Mapping[str, Any], context: str) -> dict[str, Any]:
    migrated = copy.deepcopy(dict(replay))
    size = _integer(migrated.get("size"), f"{context} replay size")
    data = migrated.get("data")
    if not isinstance(data, dict):
        raise DistributedMigrationError(f"{context} replay transition arrays are missing")
    if "n_steps" in data:
        raise DistributedMigrationError(
            f"{context} source unexpectedly already contains explicit n-step horizons"
        )
    data["n_steps"] = np.ones(size, dtype=np.uint8)
    return migrated


def create_qrsac_nstep5_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    _allow_clean_target_changes: bool = False,
) -> DistributedMigrationBundle:
    """Create the fail-closed stable-v4.3 -> QR-SAC/n-step-5 branch.

    The learned hybrid actor, replay transitions, protected replay, counters, achievements,
    map/schema identity inputs, and pure-RL lineage are copied exactly. Scalar critics are
    deliberately uninterpreted. Quantile critics/targets and all optimizer states start from
    a deterministic fresh branch, while the entropy temperature value itself is retained.
    """

    expected_source = _sha256(expected_source_sha256, "expected QR-SAC source checkpoint")
    if expected_source != QRSAC_NSTEP5_SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("expected source is not the approved stable checkpoint")
    if target_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("QR-SAC target must use cuda:0")
    if target_config.algorithm.name != "qrsac" or target_config.policy_guard is None:
        raise DistributedMigrationError("QR-SAC target algorithm/guard is not enabled")
    if (
        not _allow_clean_target_changes
        and dataclasses.asdict(target_config.policy_guard) != _QRSAC_NSTEP5_TARGET_GUARD
    ):
        raise DistributedMigrationError(
            "QR-SAC target policy guard differs from the approved profile"
        )
    target_algorithm = dataclasses.asdict(target_config.algorithm)
    for name, value in _QRSAC_NSTEP5_ALGORITHM_OVERRIDES.items():
        if target_algorithm.get(name) != value:
            raise DistributedMigrationError(f"QR-SAC target algorithm.{name} is not approved")

    source_path = Path(source_checkpoint).expanduser().resolve()
    source_sha = _file_sha256(source_path)
    if not hmac.compare_digest(source_sha, expected_source):
        raise DistributedMigrationError("QR-SAC source checkpoint SHA-256 mismatch")
    torch = _torch()
    python_rng_before = copy.deepcopy(random.getstate())
    numpy_rng_before = copy.deepcopy(np.random.get_state())
    torch_rng_before = torch.random.get_rng_state().clone()
    try:
        try:
            raw_source = torch.load(source_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise DistributedMigrationError(f"could not load QR-SAC source: {exc}") from exc
        if _file_sha256(source_path) != source_sha:
            raise DistributedMigrationError("QR-SAC source changed while loading")
        if not isinstance(raw_source, dict):
            raise DistributedMigrationError("QR-SAC source root must be an object")
        source = copy.deepcopy(raw_source)
        if (
            source.get("schema_version") != 2
            or source.get("kind") != "distributed_final"
            or source.get("training_source") != "continued_pure_rl_policy"
            or source.get("effective_device") != "cuda:0"
        ):
            raise DistributedMigrationError("QR-SAC source is not a distributed pure-RL final")
        source_identity = _validate_identity(
            source.get("continuation_identity"), "QR-SAC source continuation identity"
        )
        if source_identity["sha256"] != QRSAC_NSTEP5_SOURCE_CONTINUATION_IDENTITY_SHA256:
            raise DistributedMigrationError("QR-SAC source continuation identity is not approved")
        source_config_snapshot = source.get("config")
        if not isinstance(source_config_snapshot, dict) or _normalized_continuation_config(
            source_config_snapshot
        ) != source_identity.get("config"):
            raise DistributedMigrationError("QR-SAC source config/identity is inconsistent")

        source_learner = source.get("learner")
        source_replay = source.get("replay")
        source_protected = source.get("protected_success_replay")
        counters = source.get("counters")
        achievements = source.get("achievements")
        runtime = source.get("distributed_runtime")
        if not all(
            isinstance(value, dict)
            for value in (
                source_learner,
                source_replay,
                source_protected,
                counters,
                achievements,
                runtime,
            )
        ):
            raise DistributedMigrationError("QR-SAC source state is incomplete")
        assert isinstance(source_learner, dict) and isinstance(source_replay, dict)
        assert isinstance(source_protected, dict) and isinstance(counters, dict)
        assert isinstance(achievements, dict) and isinstance(runtime, dict)
        if (
            counters.get("environment_steps") != QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
            or counters.get("training_updates") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
            or source_learner.get("updates") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
            or source_replay.get("total_inserted") != QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
            or achievements.get("best_finish_time_ms") != QRSAC_NSTEP5_SOURCE_BEST_FINISH_TIME_MS
        ):
            raise DistributedMigrationError("QR-SAC source counters are not the stable boundary")
        if (
            runtime.get("schema_version") != 2
            or runtime.get("transition_id") != QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
            or runtime.get("transition_sha256") != QRSAC_NSTEP5_SOURCE_TRANSITION_SHA256
            or runtime.get("resume_eligible") is not True
        ):
            raise DistributedMigrationError("QR-SAC source runtime is not the resumable boundary")
        if source_learner.get("algorithm") != "hybrid_sac":
            raise DistributedMigrationError("QR-SAC source learner is not hybrid scalar SAC")
        source_algorithm = source_identity.get("config", {}).get("algorithm")
        if not isinstance(source_algorithm, Mapping) or normalized_algorithm_config(
            cast(Mapping[str, Any], source_learner.get("config", {}))
        ) != normalized_algorithm_config(source_algorithm):
            raise DistributedMigrationError("QR-SAC source learner/config metadata mismatch")

        observation_dim = _integer(
            source_learner.get("observation_dim"), "QR-SAC observation dimension", minimum=1
        )
        target_identity = _continuation_identity(target_config, observation_dim=observation_dim)
        expected_target_config = copy.deepcopy(dict(source_identity["config"]))
        expected_experiment = expected_target_config.get("experiment")
        if not isinstance(expected_experiment, dict):
            raise DistributedMigrationError("QR-SAC source experiment config is missing")
        expected_experiment["seed"] = target_config.experiment.seed
        expected_target_algorithm = copy.deepcopy(dict(source_algorithm))
        expected_target_algorithm.update(_QRSAC_NSTEP5_ALGORITHM_OVERRIDES)
        expected_target_config["algorithm"] = expected_target_algorithm
        expected_target_config["policy_guard"] = copy.deepcopy(_QRSAC_NSTEP5_TARGET_GUARD)
        if (
            not _allow_clean_target_changes
            and target_identity.get("config") != expected_target_config
        ):
            raise DistributedMigrationError(
                "QR-SAC target changes more than the algorithm and guard bootstrap"
            )

        migrated_learner = migrate_sac_actor_to_qrsac(
            source_learner,
            target_config=target_config.algorithm,
            target_policy_guard=target_config.policy_guard,
            reference_actor_state=source_learner["actor"],
            anchor_start_updates=QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
            initialization_seed=target_config.experiment.seed,
        )
        parent_torch_rng_sha, learner_rng, collector_rng = _derive_rng_split(
            source_sha, source_learner["torch_random_state"]
        )
        migrated_learner["torch_random_state"] = (
            learner_rng.reference_cpu_state.detach().cpu().clone()
        )
        migrated_learner["numpy_random_state"] = np.random.RandomState(
            learner_rng.seed & 0xFFFFFFFF
        ).get_state()
        migrated_learner["python_random_state"] = random.Random(learner_rng.seed).getstate()

        migrated_replay = _synthesize_legacy_one_step_horizons(source_replay, "QR-SAC main")
        source_protected_replay = source_protected.get("replay")
        if not isinstance(source_protected_replay, Mapping):
            raise DistributedMigrationError("QR-SAC source protected replay is missing")
        migrated_protected = copy.deepcopy(source_protected)
        migrated_protected["replay"] = _synthesize_legacy_one_step_horizons(
            source_protected_replay, "QR-SAC protected"
        )

        migrated = copy.deepcopy(source)
        migrated["kind"] = "distributed_branch_bootstrap"
        migrated["config"] = config_summary(target_config)
        migrated["continuation_identity"] = copy.deepcopy(target_identity)
        migrated["learner"] = migrated_learner
        migrated["replay"] = migrated_replay
        migrated["protected_success_replay"] = migrated_protected

        state_preservation = {
            "actor": True,
            "replay_transitions": True,
            "protected_replay_transitions": True,
            "counters": True,
            "achievements": True,
            "normalization": True,
            "environment_boundary": True,
            "lineage": True,
            "status": True,
            "parameter_change": True,
            "distributed_runtime_source_record": True,
            "scalar_critic": False,
            "target_scalar_critic": False,
            "actor_optimizer": False,
            "critic_optimizer": False,
            "alpha_optimizer": False,
            "log_alpha": True,
            "learner_rng": False,
            "collector_rng": False,
        }
        bundle = DistributedMigrationBundle(
            provenance={
                "parent_checkpoint_path": str(source_path),
                "parent_checkpoint_sha256": source_sha,
                "parent_checkpoint_schema_version": 2,
                "source_device": "cuda:0",
                "target_device": "cuda:0",
                "rng_derivation": RNG_DERIVATION,
                "parent_torch_rng_sha256": parent_torch_rng_sha,
                "bitwise_equivalent_to_synchronous_stream": False,
                "equivalence_note": EQUIVALENCE_NOTE,
                "branch": {
                    "schema_version": 1,
                    "kind": QRSAC_NSTEP5_BRANCH_KIND,
                    "pure_rl": True,
                    "manual_or_demonstration_data": False,
                    "source_kind": source["kind"],
                    "source_environment_steps": QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS,
                    "source_training_updates": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
                    "source_best_finish_time_ms": QRSAC_NSTEP5_SOURCE_BEST_FINISH_TIME_MS,
                    "source_transition_sha256": QRSAC_NSTEP5_SOURCE_TRANSITION_SHA256,
                    "source_continuation_identity_sha256": source_identity["sha256"],
                    "target_continuation_identity_sha256": target_identity["sha256"],
                    "algorithm_migration": {
                        "source": "hybrid_sac_scalar_twin_q",
                        "target": "qrsac_quantile_twin_q",
                        "actor": "exact_state_dict_copy",
                        "scalar_critics": "discarded_not_interpreted",
                        "quantile_critics": "fresh_seeded_initialization",
                        "target_quantile_critics": "exact_initial_hard_copy",
                        "num_quantiles": 32,
                        "num_critics": 2,
                        "drop_top_quantiles": 0,
                        "quantile_huber_kappa": 1.0,
                        "n_step": 5,
                    },
                    "optimizer_reset": {
                        "actor_optimizer": True,
                        "critic_optimizer": True,
                        "alpha_optimizer": True,
                        "log_alpha_preserved": True,
                        "reason": ("new_distributional_objective_and_fresh_optimizer_lineage"),
                    },
                    "policy_guard_bootstrap": {
                        "reference_actor": "exact_migrated_actor_snapshot",
                        "anchor_start_updates": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
                        "unfreeze_update": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES + 5000,
                        "actor_freeze_new_updates": 5000,
                        "actor_update_interval": 4,
                        "kl_coefficient": 2.0,
                        "max_reference_kl": 0.05,
                        "max_actor_step_kl": 0.02,
                    },
                    "replay_horizon_migration": {
                        "method": "explicit_legacy_one_step_horizon_v1",
                        "legacy_main_rows": source_replay["size"],
                        "legacy_protected_rows": source_protected_replay["size"],
                        "synthesized_horizon": 1,
                        "future_n_step": 5,
                    },
                    "rng_split": {
                        "method": RNG_DERIVATION,
                        "source_distributed_streams_reused": False,
                        "learner_derivation_sha256": learner_rng.derivation_sha256,
                        "collector_derivation_sha256": collector_rng.derivation_sha256,
                        "learner_seed": learner_rng.seed,
                        "collector_seed": collector_rng.seed,
                    },
                    "state_preservation": state_preservation,
                },
            },
            source_continuation_identity=copy.deepcopy(source_identity),
            distributed_continuation_identity=copy.deepcopy(target_identity),
            migrated_checkpoint=migrated,
            integrity={
                "source_payload_sha256": state_digest(source),
                "migrated_payload_sha256": state_digest(migrated),
                "source_actor_sha256": state_digest(source_learner["actor"]),
                "migrated_actor_sha256": state_digest(migrated_learner["actor"]),
                "migrated_reference_actor_sha256": state_digest(
                    migrated_learner["policy_guard"]["reference_actor"]
                ),
                "source_scalar_critic_sha256": state_digest(source_learner["critic"]),
                "migrated_quantile_critic_sha256": state_digest(migrated_learner["critic"]),
                "migrated_target_quantile_critic_sha256": state_digest(
                    migrated_learner["target_critic"]
                ),
                "source_actor_optimizer_sha256": state_digest(source_learner["actor_optimizer"]),
                "source_critic_optimizer_sha256": state_digest(source_learner["critic_optimizer"]),
                "source_alpha_optimizer_sha256": state_digest(source_learner["alpha_optimizer"]),
                "migrated_actor_optimizer_sha256": state_digest(
                    migrated_learner["actor_optimizer"]
                ),
                "migrated_critic_optimizer_sha256": state_digest(
                    migrated_learner["critic_optimizer"]
                ),
                "migrated_alpha_optimizer_sha256": state_digest(
                    migrated_learner["alpha_optimizer"]
                ),
                "source_log_alpha_sha256": state_digest(source_learner["log_alpha"]),
                "migrated_log_alpha_sha256": state_digest(migrated_learner["log_alpha"]),
                "source_replay_projection_sha256": state_digest(
                    _replay_without_n_steps(source_replay, "QR-SAC source main")
                ),
                "migrated_replay_projection_sha256": state_digest(
                    _replay_without_n_steps(migrated_replay, "QR-SAC migrated main")
                ),
                "migrated_replay_sha256": state_digest(migrated_replay),
                "source_protected_projection_sha256": state_digest(
                    _protected_replay_without_n_steps(source_protected, "QR-SAC source protected")
                ),
                "migrated_protected_projection_sha256": state_digest(
                    _protected_replay_without_n_steps(
                        migrated_protected, "QR-SAC migrated protected"
                    )
                ),
                "migrated_protected_sha256": state_digest(migrated_protected),
                "source_numpy_rng_sha256": state_digest(source_learner["numpy_random_state"]),
                "source_python_rng_sha256": state_digest(source_learner["python_random_state"]),
                "source_torch_rng_sha256": state_digest(source_learner["torch_random_state"]),
                "migrated_numpy_rng_sha256": state_digest(migrated_learner["numpy_random_state"]),
                "migrated_python_rng_sha256": state_digest(migrated_learner["python_random_state"]),
                "migrated_torch_rng_sha256": state_digest(migrated_learner["torch_random_state"]),
                **{
                    f"source_{name}_sha256": state_digest(source[source_key])
                    for name, source_key in (
                        ("counters", "counters"),
                        ("achievements", "achievements"),
                        ("normalization", "normalization"),
                        ("environment", "environment_state"),
                        ("lineage", "lineage"),
                        ("status", "status"),
                        ("parameter_change", "parameter_change"),
                        ("distributed_runtime", "distributed_runtime"),
                    )
                },
                **{
                    f"migrated_{name}_sha256": state_digest(migrated[source_key])
                    for name, source_key in (
                        ("counters", "counters"),
                        ("achievements", "achievements"),
                        ("normalization", "normalization"),
                        ("environment", "environment_state"),
                        ("lineage", "lineage"),
                        ("status", "status"),
                        ("parameter_change", "parameter_change"),
                        ("distributed_runtime", "distributed_runtime"),
                    )
                },
            },
            learner_gpu_rng=learner_rng,
            collector_action_rng=collector_rng,
            kind=QRSAC_NSTEP5_BRANCH_KIND,
        )
        if not _allow_clean_target_changes:
            validate_migration_bundle(bundle)
        if _file_sha256(source_path) != source_sha:
            raise DistributedMigrationError("QR-SAC source changed during migration")
        return bundle
    finally:
        random.setstate(python_rng_before)
        np.random.set_state(numpy_rng_before)
        torch.random.set_rng_state(torch_rng_before)


def _validate_qrsac_nstep5_clean_branch_bundle(
    bundle: DistributedMigrationBundle,
) -> None:
    """Validate a random-policy/empty-replay QR branch anchored to the durable source chain."""

    provenance = bundle.provenance
    if set(provenance) != {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }:
        raise DistributedMigrationError("clean QR-SAC provenance fields do not match schema")
    if (
        provenance["parent_checkpoint_sha256"] != QRSAC_NSTEP5_SOURCE_CHECKPOINT_SHA256
        or provenance["source_device"] != "cuda:0"
        or provenance["target_device"] != "cuda:0"
        or provenance["rng_derivation"] != RNG_DERIVATION
    ):
        raise DistributedMigrationError("clean QR-SAC source/device/RNG provenance mismatch")
    source_identity = _validate_identity(
        bundle.source_continuation_identity, "clean QR-SAC source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "clean QR-SAC target identity"
    )
    if source_identity["sha256"] != QRSAC_NSTEP5_SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("clean QR-SAC source identity mismatch")
    is_clean_v2 = bundle.kind == QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND
    if is_clean_v2:
        if target_identity["sha256"] != QRSAC_NSTEP5_CLEAN_V2_CONTINUATION_IDENTITY_SHA256:
            raise DistributedMigrationError("clean QR-SAC v2 target identity mismatch")
        expected_target_config = copy.deepcopy(dict(source_identity["config"]))
        expected_experiment = expected_target_config.get("experiment")
        expected_algorithm = expected_target_config.get("algorithm")
        if not isinstance(expected_experiment, dict) or not isinstance(expected_algorithm, dict):
            raise DistributedMigrationError("clean QR-SAC source config is incomplete")
        expected_experiment["seed"] = 20260823
        expected_algorithm.update(_QRSAC_NSTEP5_CLEAN_V2_ALGORITHM)
        expected_target_config["algorithm"] = expected_algorithm
        expected_target_config["reward"] = copy.deepcopy(_QRSAC_NSTEP5_CLEAN_V2_REWARD)
        expected_target_config["policy_guard"] = copy.deepcopy(_QRSAC_NSTEP5_CLEAN_V2_TARGET_GUARD)
        if target_identity.get("config") != expected_target_config:
            raise DistributedMigrationError("clean QR-SAC v2 target configuration mismatch")
    branch = provenance.get("branch")
    expected_reset: dict[str, Any] = {
        "actor": (
            "fresh_forward_exploration_prior_v1" if is_clean_v2 else "fresh_random_initialization"
        ),
        "critics": "fresh_random_initialization",
        "optimizers": "fresh_empty_state",
        "entropy_temperature": "fresh_alpha_0.1",
        "main_replay": "empty_physical_buffer_chain_counter_preserved",
        "protected_replay": "empty",
        "episode_statistics": "zero",
        "achievements": "zero",
    }
    if is_clean_v2:
        expected_reset["exploration_prior"] = {
            "steering_mean": 0.0,
            "steering_log_std": -0.5,
            "pedal_logits": [0.0, 2.0, -2.0, -2.0],
            "learned_policy_or_replay_reused": False,
        }
    if not isinstance(branch, dict) or branch != {
        "schema_version": 1,
        "kind": bundle.kind,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "source_transition_sha256": QRSAC_NSTEP5_SOURCE_TRANSITION_SHA256,
        "source_environment_steps": QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
        "target_continuation_identity_sha256": target_identity["sha256"],
        "reset": expected_reset,
    }:
        raise DistributedMigrationError("clean QR-SAC branch declaration mismatch")
    migrated = bundle.migrated_checkpoint
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    achievements = migrated.get("achievements")
    if not all(
        isinstance(value, dict) for value in (learner, replay, protected, counters, achievements)
    ):
        raise DistributedMigrationError("clean QR-SAC migrated state is incomplete")
    assert isinstance(learner, dict) and isinstance(replay, dict)
    assert isinstance(protected, dict) and isinstance(counters, dict)
    assert isinstance(achievements, dict)
    if (
        migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("continuation_identity") != target_identity
        or learner.get("algorithm") != "qrsac"
        or learner.get("updates") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
    ):
        raise DistributedMigrationError("clean QR-SAC learner metadata mismatch")
    target_config = target_identity.get("config")
    if not isinstance(target_config, Mapping):
        raise DistributedMigrationError("clean QR-SAC target config is missing")
    target_algorithm = target_config.get("algorithm")
    if not isinstance(target_algorithm, Mapping) or normalized_algorithm_config(
        cast(Mapping[str, Any], learner.get("config", {}))
    ) != normalized_algorithm_config(target_algorithm):
        raise DistributedMigrationError("clean QR-SAC learner/config metadata mismatch")
    guard = learner.get("policy_guard")
    expected_guard = target_config.get("policy_guard")
    if not isinstance(guard, dict) or (
        not isinstance(expected_guard, dict)
        or guard.get("config") != expected_guard
        or guard.get("anchor_start_updates") != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
        or guard.get("unfreeze_update")
        != QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
        + _integer(
            expected_guard.get("actor_freeze_updates"),
            "clean QR-SAC actor freeze updates",
        )
        or state_digest(guard.get("reference_actor")) != state_digest(learner.get("actor"))
    ):
        raise DistributedMigrationError("clean QR-SAC policy guard mismatch")
    if is_clean_v2:
        torch = _torch()
        actor = learner.get("actor")
        if not isinstance(actor, Mapping):
            raise DistributedMigrationError("clean QR-SAC v2 actor is missing")
        try:
            steering_weight = actor["steering_head.weight"]
            steering_bias = actor["steering_head.bias"]
            pedal_weight = actor["pedal_logits.weight"]
            pedal_bias = actor["pedal_logits.bias"]
        except KeyError as exc:
            raise DistributedMigrationError("clean QR-SAC v2 actor head is missing") from exc
        if (
            not torch.equal(steering_weight, torch.zeros_like(steering_weight))
            or not torch.equal(
                steering_bias,
                torch.tensor(
                    [0.0, -0.5],
                    dtype=steering_bias.dtype,
                    device=steering_bias.device,
                ),
            )
            or not torch.equal(pedal_weight, torch.zeros_like(pedal_weight))
            or not torch.equal(
                pedal_bias,
                torch.tensor(
                    [0.0, 2.0, -2.0, -2.0],
                    dtype=pedal_bias.dtype,
                    device=pedal_bias.device,
                ),
            )
        ):
            raise DistributedMigrationError("clean QR-SAC v2 exploration prior mismatch")
    if state_digest(learner.get("critic")) != state_digest(learner.get("target_critic")):
        raise DistributedMigrationError("clean QR-SAC target critics are not a hard copy")
    for name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
        optimizer = learner.get(name)
        if not isinstance(optimizer, Mapping) or optimizer.get("state") != {}:
            raise DistributedMigrationError(f"clean QR-SAC {name} is not empty")
    if counters != {
        "environment_steps": QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS,
        "training_updates": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
        "episodes_started": 0,
        "episodes_completed": 0,
        "automatic_resets": 0,
        "finishes": 0,
    } or achievements != {"best_progress_m": 0.0, "best_finish_time_ms": None}:
        raise DistributedMigrationError("clean QR-SAC counters/achievements were not reset")
    if (
        replay.get("size") != 0
        or replay.get("position") != 0
        or replay.get("total_inserted") != QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
    ):
        raise DistributedMigrationError("clean QR-SAC main replay is not physically empty")
    protected_replay = protected.get("replay")
    if not isinstance(protected_replay, Mapping) or (
        protected.get("successful_episodes_archived") != 0
        or protected.get("successful_transitions_archived") != 0
        or protected.get("retained_episode_lengths") != []
        or protected_replay.get("size") != 0
        or protected_replay.get("total_inserted") != 0
    ):
        raise DistributedMigrationError("clean QR-SAC protected replay is not empty")
    expected_integrity = {
        "migrated_payload_sha256",
        "random_actor_sha256",
        "random_critic_sha256",
        "empty_replay_sha256",
        "empty_protected_sha256",
        "source_actor_sha256",
    }
    if set(bundle.integrity) != expected_integrity:
        raise DistributedMigrationError("clean QR-SAC integrity fields do not match schema")
    for value in bundle.integrity.values():
        _sha256(value, "clean QR-SAC integrity digest")
    actual = {
        "migrated_payload_sha256": migrated,
        "random_actor_sha256": learner["actor"],
        "random_critic_sha256": learner["critic"],
        "empty_replay_sha256": replay,
        "empty_protected_sha256": protected,
    }
    for name, value in actual.items():
        if bundle.integrity[name] != state_digest(value):
            raise DistributedMigrationError(f"clean QR-SAC {name} digest mismatch")
    if bundle.integrity["source_actor_sha256"] == bundle.integrity["random_actor_sha256"]:
        raise DistributedMigrationError("clean QR-SAC actor was not reset")


def create_qrsac_nstep5_clean_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    _branch_kind: str = QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
    _forward_exploration_prior: bool = False,
    _allow_clean_target_changes: bool = False,
) -> DistributedMigrationBundle:
    """Create a random-policy, empty-replay QR-SAC branch at the approved chain boundary."""

    base = create_qrsac_nstep5_branch_migration(
        source_checkpoint,
        expected_source_sha256=expected_source_sha256,
        target_config=target_config,
        _allow_clean_target_changes=_allow_clean_target_changes,
    )
    migrated = copy.deepcopy(base.migrated_checkpoint)
    source_learner = migrated["learner"]
    observation_dim = _integer(
        source_learner.get("observation_dim"), "clean QR-SAC observation dimension", minimum=1
    )
    learner = SACLearner(
        observation_dim,
        dataclasses.replace(target_config.algorithm, device="cpu"),
        action_dim=3,
        seed=target_config.experiment.seed,
        policy_guard=target_config.policy_guard,
    )
    if _forward_exploration_prior:
        actor_state = learner.actor_state_cpu()
        actor_state["steering_head.weight"].zero_()
        actor_state["steering_head.bias"].copy_(
            learner.torch.tensor([0.0, -0.5], dtype=learner.torch.float32)
        )
        actor_state["pedal_logits.weight"].zero_()
        actor_state["pedal_logits.bias"].copy_(
            learner.torch.tensor([0.0, 2.0, -2.0, -2.0], dtype=learner.torch.float32)
        )
        learner.actor.load_state_dict(actor_state, strict=True)
    learner.updates = QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES
    learner.configure_reference_policy(
        learner.actor_state_cpu(),
        anchor_start_updates=QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
    )
    learner_state = learner.state_dict()
    # The learner is constructed on CPU so migration creation is portable, but the
    # serialized configuration must describe the requested production runtime.
    # This mirrors migrate_sac_actor_to_qrsac() and keeps strict load-time config
    # validation effective when the target device is cuda:0.
    learner_state["config"] = dataclasses.asdict(target_config.algorithm)
    learner_state["torch_random_state"] = base.learner_gpu_rng.reference_cpu_state.clone()
    learner_state["numpy_random_state"] = np.random.RandomState(
        base.learner_gpu_rng.seed & 0xFFFFFFFF
    ).get_state()
    learner_state["python_random_state"] = random.Random(base.learner_gpu_rng.seed).getstate()
    main = ReplayBuffer(
        target_config.replay.capacity,
        observation_dim,
        storage_dtype=target_config.replay.storage_dtype,
        seed=target_config.experiment.seed,
    )
    main.total_inserted = QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS
    main_state = main.state_dict(include_data=True)
    assert target_config.protected_replay is not None
    protected_buffer = ReplayBuffer(
        target_config.protected_replay.capacity,
        observation_dim,
        storage_dtype=target_config.replay.storage_dtype,
        seed=target_config.experiment.seed,
    )
    protected_state = {
        "schema_version": 1,
        "kind": "protected_success_replay",
        "capacity": target_config.protected_replay.capacity,
        "samples_per_batch": target_config.protected_replay.samples_per_batch,
        "successful_episodes_archived": 0,
        "successful_transitions_archived": 0,
        "retained_episode_lengths": [],
        "replay": protected_buffer.state_dict(include_data=True),
    }
    migrated["learner"] = learner_state
    migrated["replay"] = main_state
    migrated["protected_success_replay"] = protected_state
    migrated["counters"] = {
        "environment_steps": QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS,
        "training_updates": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
        "episodes_started": 0,
        "episodes_completed": 0,
        "automatic_resets": 0,
        "finishes": 0,
    }
    migrated["achievements"] = {"best_progress_m": 0.0, "best_finish_time_ms": None}
    migrated["status"] = {"stopped_reason": "clean_reset_bootstrap", "interrupted": False}
    branch = {
        "schema_version": 1,
        "kind": _branch_kind,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "source_transition_sha256": QRSAC_NSTEP5_SOURCE_TRANSITION_SHA256,
        "source_environment_steps": QRSAC_NSTEP5_SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": QRSAC_NSTEP5_SOURCE_TRAINING_UPDATES,
        "target_continuation_identity_sha256": base.distributed_continuation_identity["sha256"],
        "reset": {
            "actor": (
                "fresh_forward_exploration_prior_v1"
                if _forward_exploration_prior
                else "fresh_random_initialization"
            ),
            "critics": "fresh_random_initialization",
            "optimizers": "fresh_empty_state",
            "entropy_temperature": "fresh_alpha_0.1",
            "main_replay": "empty_physical_buffer_chain_counter_preserved",
            "protected_replay": "empty",
            "episode_statistics": "zero",
            "achievements": "zero",
        },
    }
    if _forward_exploration_prior:
        branch["reset"]["exploration_prior"] = {
            "steering_mean": 0.0,
            "steering_log_std": -0.5,
            "pedal_logits": [0.0, 2.0, -2.0, -2.0],
            "learned_policy_or_replay_reused": False,
        }
    provenance = copy.deepcopy(base.provenance)
    provenance["branch"] = branch
    clean = DistributedMigrationBundle(
        provenance=provenance,
        source_continuation_identity=copy.deepcopy(base.source_continuation_identity),
        distributed_continuation_identity=copy.deepcopy(base.distributed_continuation_identity),
        migrated_checkpoint=migrated,
        integrity={
            "migrated_payload_sha256": state_digest(migrated),
            "random_actor_sha256": state_digest(learner_state["actor"]),
            "random_critic_sha256": state_digest(learner_state["critic"]),
            "empty_replay_sha256": state_digest(main_state),
            "empty_protected_sha256": state_digest(protected_state),
            "source_actor_sha256": base.integrity["source_actor_sha256"],
        },
        learner_gpu_rng=base.learner_gpu_rng,
        collector_action_rng=base.collector_action_rng,
        kind=_branch_kind,
    )
    validate_migration_bundle(clean)
    return clean


def create_qrsac_nstep5_clean_v2_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
) -> DistributedMigrationBundle:
    """Create the corrected-entropy, forward-exploration clean QR-SAC v2 branch."""

    return create_qrsac_nstep5_clean_branch_migration(
        source_checkpoint,
        expected_source_sha256=expected_source_sha256,
        target_config=target_config,
        _branch_kind=QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
        _forward_exploration_prior=True,
        _allow_clean_target_changes=True,
    )


def _validate_physically_empty_replay(
    replay: Mapping[str, Any],
    *,
    context: str,
    total_inserted: int,
    capacity: int,
    observation_dim: int,
    storage_dtype: str,
    seed: int,
) -> None:
    expected_fields = {
        "schema_version",
        "capacity",
        "observation_dim",
        "action_dim",
        "storage_dtype",
        "component_names",
        "position",
        "size",
        "total_inserted",
        "rng_state",
        "data",
    }
    component_names = replay.get("component_names")
    if isinstance(component_names, list):
        component_names = tuple(component_names)
    if (
        set(replay) != expected_fields
        or replay.get("schema_version") != 2
        or replay.get("capacity") != capacity
        or replay.get("observation_dim") != observation_dim
        or replay.get("action_dim") != 3
        or replay.get("storage_dtype") != storage_dtype
        or component_names != REWARD_COMPONENTS
        or replay.get("size") != 0
        or replay.get("position") != 0
        or replay.get("total_inserted") != total_inserted
    ):
        raise DistributedMigrationError(f"{context} replay is not an empty chain boundary")
    expected_rng = np.random.default_rng(seed).bit_generator.state
    if state_digest(replay.get("rng_state")) != state_digest(expected_rng):
        raise DistributedMigrationError(f"{context} replay RNG is not freshly seeded")
    data = replay.get("data")
    expected_arrays = {
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "terminated",
        "truncated",
        "n_steps",
        "reward_components",
    }
    if not isinstance(data, Mapping) or set(data) != expected_arrays:
        raise DistributedMigrationError(f"{context} replay arrays do not match schema")
    expected_arrays_and_shapes = {
        "observations": ((0, observation_dim), np.dtype(storage_dtype)),
        "next_observations": ((0, observation_dim), np.dtype(storage_dtype)),
        "actions": ((0, 3), np.dtype(np.float32)),
        "rewards": ((0,), np.dtype(np.float32)),
        "terminated": ((0,), np.dtype(np.bool_)),
        "truncated": ((0,), np.dtype(np.bool_)),
        "n_steps": ((0,), np.dtype(np.uint8)),
        "reward_components": ((0, len(REWARD_COMPONENTS)), np.dtype(np.float32)),
    }
    for name, (shape, dtype) in expected_arrays_and_shapes.items():
        value = data[name]
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            raise DistributedMigrationError(f"{context} replay array {name} is not fresh")


def _validate_fresh_adam_optimizer(
    optimizer: Any,
    *,
    context: str,
    learning_rate: float,
    parameter_count: int,
) -> None:
    if not isinstance(optimizer, Mapping) or set(optimizer) != {"state", "param_groups"}:
        raise DistributedMigrationError(f"speed-vNext {context} schema is invalid")
    groups = optimizer.get("param_groups")
    if optimizer.get("state") != {} or not isinstance(groups, list) or len(groups) != 1:
        raise DistributedMigrationError(f"speed-vNext {context} is not freshly initialized")
    group = groups[0]
    expected_group = {
        "lr": learning_rate,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0,
        "amsgrad": False,
        "maximize": False,
        "foreach": None,
        "capturable": False,
        "differentiable": False,
        "fused": None,
        "decoupled_weight_decay": False,
        "params": list(range(parameter_count)),
    }
    if not isinstance(group, Mapping) or dict(group) != expected_group:
        raise DistributedMigrationError(f"speed-vNext {context} parameters are not fresh")


def _validate_qrsac_speed_vnext_branch_bundle(bundle: DistributedMigrationBundle) -> None:
    provenance = bundle.provenance
    expected_provenance = {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "target_config_path",
        "target_config_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
    }
    if set(provenance) != expected_provenance:
        raise DistributedMigrationError("speed-vNext provenance fields do not match schema")
    if (
        _sha256(provenance["parent_checkpoint_sha256"], "speed-vNext parent checkpoint")
        != QRSAC_SPEED_VNEXT_SOURCE_CHECKPOINT_SHA256
        or provenance["parent_checkpoint_schema_version"] != 2
        or provenance["source_device"] != "cuda:0"
        or provenance["target_device"] != "cuda:0"
        or provenance["rng_derivation"] != RNG_DERIVATION
        or provenance["bitwise_equivalent_to_synchronous_stream"] is not False
        or provenance["equivalence_note"] != EQUIVALENCE_NOTE
        or _sha256(provenance["target_config_sha256"], "speed-vNext target config")
        != QRSAC_SPEED_VNEXT_TARGET_CONFIG_SHA256
    ):
        raise DistributedMigrationError("speed-vNext source/provenance anchor is invalid")
    _sha256(provenance["parent_torch_rng_sha256"], "speed-vNext parent torch RNG")

    source_identity = _validate_identity(
        bundle.source_continuation_identity,
        "speed-vNext source identity",
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity,
        "speed-vNext target identity",
    )
    if source_identity["sha256"] != QRSAC_SPEED_VNEXT_SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("speed-vNext source identity is not approved stable")
    if target_identity["sha256"] != QRSAC_SPEED_VNEXT_TARGET_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("speed-vNext target identity is not approved")
    for field in (
        "centerline_sha256",
        "observation_dim",
        "action_dim",
        "learner_schema_version",
        "replay_schema_version",
        "normalization",
    ):
        if source_identity.get(field) != target_identity.get(field):
            raise DistributedMigrationError(f"speed-vNext changed protected identity field {field}")
    source_config = source_identity.get("config")
    target_config = target_identity.get("config")
    if not isinstance(source_config, Mapping) or not isinstance(target_config, Mapping):
        raise DistributedMigrationError("speed-vNext continuation configs are missing")
    source_algorithm = source_config.get("algorithm")
    target_algorithm = target_config.get("algorithm")
    if not isinstance(source_algorithm, Mapping) or not isinstance(target_algorithm, Mapping):
        raise DistributedMigrationError("speed-vNext algorithm metadata is missing")
    normalized_source_algorithm = normalized_algorithm_config(source_algorithm)
    normalized_target_algorithm = normalized_algorithm_config(target_algorithm)
    if (
        normalized_source_algorithm.get("name") != "qrsac"
        or normalized_source_algorithm.get("pedal_modes") != 4
        or normalized_target_algorithm.get("name") != "qrsac"
        or normalized_target_algorithm.get("pedal_modes") != 3
        or normalized_target_algorithm.get("critic_type") != "quantile"
        or normalized_target_algorithm.get("num_quantiles") != 32
        or normalized_target_algorithm.get("num_critics") != 2
        or normalized_target_algorithm.get("drop_top_quantiles") != 0
        or normalized_target_algorithm.get("n_step") != 5
        or normalized_source_algorithm.get("hidden_sizes")
        != normalized_target_algorithm.get("hidden_sizes")
    ):
        raise DistributedMigrationError("speed-vNext algorithm conversion is not approved")
    source_replay_config = source_config.get("replay")
    target_replay_config = target_config.get("replay")
    if (
        not isinstance(source_replay_config, Mapping)
        or source_replay_config.get("action_semantics", "legacy_path_v1") != "legacy_path_v1"
        or not isinstance(target_replay_config, Mapping)
        or target_replay_config.get("action_semantics") != "requested_command_v2"
    ):
        raise DistributedMigrationError("speed-vNext replay action-semantics boundary is invalid")
    expected_target_config = copy.deepcopy(dict(source_config))
    expected_experiment = expected_target_config.get("experiment")
    expected_algorithm = expected_target_config.get("algorithm")
    expected_replay = expected_target_config.get("replay")
    expected_checkpoint = expected_target_config.get("checkpoint")
    if not all(
        isinstance(value, dict)
        for value in (
            expected_experiment,
            expected_algorithm,
            expected_replay,
            expected_checkpoint,
        )
    ):
        raise DistributedMigrationError("speed-vNext source config cannot form target identity")
    assert isinstance(expected_experiment, dict)
    assert isinstance(expected_algorithm, dict)
    assert isinstance(expected_replay, dict)
    assert isinstance(expected_checkpoint, dict)
    expected_experiment["seed"] = QRSAC_SPEED_VNEXT_TARGET_SEED
    expected_algorithm["pedal_modes"] = 3
    expected_algorithm["max_actor_step_kl"] = QRSAC_SPEED_VNEXT_TARGET_MAX_ACTOR_STEP_KL
    expected_replay["action_semantics"] = "requested_command_v2"
    expected_checkpoint["save_every_env_steps"] = QRSAC_SPEED_VNEXT_TARGET_SAVE_EVERY_ENV_STEPS
    if target_identity.get("config") != expected_target_config:
        raise DistributedMigrationError(
            "speed-vNext target changes more than the pinned seed, pedal schema, "
            "step-KL limit, replay semantics, and checkpoint cadence"
        )

    branch = provenance.get("branch")
    expected_branch_fields = {
        "schema_version",
        "kind",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "target_continuation_identity_sha256",
        "actor_migration",
        "reset",
        "policy_guard_bootstrap",
        "rng_split",
        "state_preservation",
    }
    if not isinstance(branch, Mapping) or set(branch) != expected_branch_fields:
        raise DistributedMigrationError("speed-vNext branch fields do not match schema")
    if (
        branch["schema_version"] != 1
        or branch["kind"] != QRSAC_SPEED_VNEXT_BRANCH_KIND
        or branch["pure_rl"] is not True
        or branch["manual_or_demonstration_data"] is not False
        or branch["source_kind"] != "distributed_final"
        or branch["source_environment_steps"] != QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS
        or branch["source_training_updates"] != QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES
        or branch["source_transition_sha256"] != QRSAC_SPEED_VNEXT_SOURCE_TRANSITION_SHA256
        or branch["source_continuation_identity_sha256"] != source_identity["sha256"]
        or branch["target_continuation_identity_sha256"] != target_identity["sha256"]
    ):
        raise DistributedMigrationError("speed-vNext branch source/target anchor mismatch")
    if branch["actor_migration"] != {
        "source_physical_modes": 4,
        "target_physical_modes": 3,
        "tensor_state": "exact_four_row_copy",
        "physical_projection": "merged_coast_p0_plus_p3_v1",
        "joint_pedal_emission": False,
    }:
        raise DistributedMigrationError("speed-vNext actor migration declaration mismatch")
    if branch["reset"] != {
        "critics": "fresh_seeded_quantile_initialization",
        "target_critics": "exact_initial_hard_copy",
        "actor_optimizer": "fresh_empty_state",
        "critic_optimizer": "fresh_empty_state",
        "alpha_optimizer": "fresh_empty_state",
        "log_alpha": "exact_source_value",
        "main_replay": "physically_empty_requested_command_v2",
        "protected_replay": "physically_empty",
        "n_step_accumulator": "fresh_empty",
        "episode_statistics": "zero",
        "achievements": "zero",
        "lineage": "new_root_at_stable_checkpoint",
    }:
        raise DistributedMigrationError("speed-vNext reset declaration mismatch")
    target_guard = target_config.get("policy_guard")
    if not isinstance(target_guard, Mapping):
        raise DistributedMigrationError("speed-vNext policy guard config is missing")
    expected_guard = {
        "reference_actor": "exact_migrated_actor_snapshot",
        "anchor_start_updates": QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES,
        "unfreeze_update": QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES
        + _integer(target_guard.get("actor_freeze_updates"), "speed-vNext actor freeze updates"),
        "config": dict(target_guard),
    }
    if branch["policy_guard_bootstrap"] != expected_guard:
        raise DistributedMigrationError("speed-vNext policy guard declaration mismatch")
    expected_preservation = {
        "actor_tensors": True,
        "physical_actor_distribution": True,
        "log_alpha": True,
        "source_replay_rows": False,
        "source_protected_replay_rows": False,
        "source_critics": False,
        "source_optimizers": False,
        "source_rng_streams": False,
        "source_episode_statistics": False,
        "source_achievements": False,
        "source_lineage": False,
    }
    if branch["state_preservation"] != expected_preservation:
        raise DistributedMigrationError("speed-vNext state-preservation declaration mismatch")

    migrated = bundle.migrated_checkpoint
    if (
        migrated.get("schema_version") != 2
        or migrated.get("kind") != "distributed_branch_bootstrap"
        or migrated.get("training_source") != "continued_pure_rl_policy"
        or migrated.get("effective_device") != "cuda:0"
        or migrated.get("continuation_identity") != target_identity
    ):
        raise DistributedMigrationError("speed-vNext migrated checkpoint metadata is invalid")
    migrated_config = migrated.get("config")
    if (
        not isinstance(migrated_config, dict)
        or _normalized_continuation_config(migrated_config) != target_identity["config"]
    ):
        raise DistributedMigrationError("speed-vNext migrated config snapshot is invalid")
    learner = migrated.get("learner")
    replay = migrated.get("replay")
    protected = migrated.get("protected_success_replay")
    counters = migrated.get("counters")
    achievements = migrated.get("achievements")
    lineage = migrated.get("lineage")
    runtime = migrated.get("distributed_runtime")
    if not all(
        isinstance(value, Mapping)
        for value in (learner, replay, protected, counters, achievements, lineage, runtime)
    ):
        raise DistributedMigrationError("speed-vNext migrated state is incomplete")
    assert isinstance(learner, Mapping) and isinstance(replay, Mapping)
    assert isinstance(protected, Mapping) and isinstance(counters, Mapping)
    assert isinstance(achievements, Mapping) and isinstance(lineage, Mapping)
    assert isinstance(runtime, Mapping)
    if (
        learner.get("algorithm") != "qrsac"
        or learner.get("updates") != QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES
        or normalized_algorithm_config(cast(Mapping[str, Any], learner.get("config", {})))
        != normalized_target_algorithm
    ):
        raise DistributedMigrationError("speed-vNext learner metadata is invalid")
    actor = learner.get("actor")
    critic = learner.get("critic")
    target_critic = learner.get("target_critic")
    if not isinstance(actor, Mapping) or not isinstance(critic, Mapping):
        raise DistributedMigrationError("speed-vNext learner tensors are missing")
    pedal_weight = actor.get("pedal_logits.weight")
    pedal_bias = actor.get("pedal_logits.bias")
    torch = _torch()
    if (
        pedal_weight is None
        or pedal_bias is None
        or not torch.is_tensor(pedal_weight)
        or not torch.is_tensor(pedal_bias)
        or pedal_weight.ndim != 2
        or pedal_weight.shape[0] != 4
        or pedal_bias.shape != (4,)
    ):
        raise DistributedMigrationError("speed-vNext actor did not retain its four-row head")
    guard = learner.get("policy_guard")
    if (
        not isinstance(guard, Mapping)
        or guard.get("config") != dict(target_guard)
        or guard.get("anchor_start_updates") != QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES
        or guard.get("unfreeze_update") != expected_guard["unfreeze_update"]
        or guard.get("last_kl") != 0.0
        or state_digest(guard.get("reference_actor")) != state_digest(actor)
    ):
        raise DistributedMigrationError("speed-vNext policy guard state is invalid")
    if state_digest(critic) != state_digest(target_critic):
        raise DistributedMigrationError("speed-vNext target critics are not an initial hard copy")
    _validate_fresh_adam_optimizer(
        learner.get("actor_optimizer"),
        context="actor optimizer",
        learning_rate=float(normalized_target_algorithm["actor_lr"]),
        parameter_count=len(actor),
    )
    _validate_fresh_adam_optimizer(
        learner.get("critic_optimizer"),
        context="critic optimizer",
        learning_rate=float(normalized_target_algorithm["critic_lr"]),
        parameter_count=len(critic),
    )
    _validate_fresh_adam_optimizer(
        learner.get("alpha_optimizer"),
        context="alpha optimizer",
        learning_rate=float(normalized_target_algorithm["entropy_lr"]),
        parameter_count=1,
    )

    if counters != {
        "environment_steps": QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS,
        "training_updates": QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES,
        "episodes_started": 0,
        "episodes_completed": 0,
        "automatic_resets": 0,
        "finishes": 0,
    } or achievements != {"best_progress_m": 0.0, "best_finish_time_ms": None}:
        raise DistributedMigrationError("speed-vNext counters/achievements were not reset")
    _validate_physically_empty_replay(
        replay,
        context="speed-vNext main",
        total_inserted=QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS,
        capacity=_integer(target_replay_config.get("capacity"), "speed-vNext replay capacity"),
        observation_dim=_integer(target_identity.get("observation_dim"), "speed-vNext obs dim"),
        storage_dtype=str(target_replay_config.get("storage_dtype")),
        seed=QRSAC_SPEED_VNEXT_TARGET_SEED,
    )
    target_protected_config = target_config.get("protected_replay")
    if not isinstance(target_protected_config, Mapping):
        raise DistributedMigrationError("speed-vNext protected replay config is missing")
    protected_replay = protected.get("replay")
    if (
        protected.get("successful_episodes_archived") != 0
        or protected.get("successful_transitions_archived") != 0
        or protected.get("retained_episode_lengths") != []
        or not isinstance(protected_replay, Mapping)
    ):
        raise DistributedMigrationError("speed-vNext protected replay metadata is not empty")
    _validate_physically_empty_replay(
        protected_replay,
        context="speed-vNext protected",
        total_inserted=0,
        capacity=_integer(
            target_protected_config.get("capacity"),
            "speed-vNext protected replay capacity",
        ),
        observation_dim=_integer(target_identity.get("observation_dim"), "speed-vNext obs dim"),
        storage_dtype=str(target_replay_config.get("storage_dtype")),
        seed=QRSAC_SPEED_VNEXT_TARGET_SEED,
    )
    n_step_state = migrated.get("n_step_accumulator")
    expected_n_step_fields = {
        "schema_version",
        "n_step",
        "gamma",
        "observation_dim",
        "action_dim",
        "component_names",
        "active_sequence",
        "closed_sequence",
        "pending",
    }
    n_step_components = (
        None if not isinstance(n_step_state, Mapping) else n_step_state.get("component_names")
    )
    if isinstance(n_step_components, list):
        n_step_components = tuple(n_step_components)
    if (
        not isinstance(n_step_state, Mapping)
        or set(n_step_state) != expected_n_step_fields
        or n_step_state.get("schema_version") != NStepAccumulator.SCHEMA_VERSION
        or n_step_state.get("n_step") != normalized_target_algorithm["n_step"]
        or n_step_state.get("gamma") != normalized_target_algorithm["gamma"]
        or n_step_state.get("observation_dim") != target_identity["observation_dim"]
        or n_step_state.get("action_dim") != 3
        or n_step_components != REWARD_COMPONENTS
        or n_step_state.get("active_sequence") is not None
        or n_step_state.get("closed_sequence") is not None
        or n_step_state.get("pending") != []
    ):
        raise DistributedMigrationError("speed-vNext n-step accumulator is not fresh and empty")
    if lineage != {
        "generation": 0,
        "root_checkpoint_sha256": QRSAC_SPEED_VNEXT_SOURCE_CHECKPOINT_SHA256,
        "pure_rl": True,
    }:
        raise DistributedMigrationError("speed-vNext did not create a new pure-RL lineage")
    if (
        runtime.get("transition_id") != QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS
        or runtime.get("transition_sha256") != QRSAC_SPEED_VNEXT_SOURCE_TRANSITION_SHA256
        or runtime.get("resume_eligible") is not True
    ):
        raise DistributedMigrationError("speed-vNext source runtime boundary is invalid")

    rng = branch["rng_split"]
    if not isinstance(rng, Mapping) or rng != {
        "method": RNG_DERIVATION,
        "source_distributed_streams_reused": False,
        "learner_derivation_sha256": bundle.learner_gpu_rng.derivation_sha256,
        "collector_derivation_sha256": bundle.collector_action_rng.derivation_sha256,
        "learner_seed": bundle.learner_gpu_rng.seed,
        "collector_seed": bundle.collector_action_rng.seed,
    }:
        raise DistributedMigrationError("speed-vNext RNG split declaration is invalid")
    if (
        bundle.learner_gpu_rng.domain != "learner_gpu"
        or bundle.collector_action_rng.domain != "collector_action"
        or bundle.learner_gpu_rng.seed == bundle.collector_action_rng.seed
    ):
        raise DistributedMigrationError("speed-vNext RNG streams are invalid")
    expected_rng_semantics = {
        "learner_gpu": "manual_seed_on_cuda_0_then_checkpoint_backend_native_state",
        "collector_action": "exact_reference_cpu_torch_generator_state",
    }
    for stream in (bundle.learner_gpu_rng, bundle.collector_action_rng):
        if hashlib.sha256(_torch_rng_bytes(stream.reference_cpu_state)).hexdigest() != (
            stream.reference_cpu_state_sha256
        ):
            raise DistributedMigrationError("speed-vNext RNG state digest mismatch")
        if stream.target_state_semantics != expected_rng_semantics[stream.domain]:
            raise DistributedMigrationError("speed-vNext RNG target-state semantics mismatch")
        expected_generator = torch.Generator(device="cpu")
        expected_generator.manual_seed(stream.seed)
        if not torch.equal(stream.reference_cpu_state, expected_generator.get_state()):
            raise DistributedMigrationError("speed-vNext RNG state does not match its fresh seed")
    if bundle.learner_gpu_rng.derivation_sha256 == bundle.collector_action_rng.derivation_sha256:
        raise DistributedMigrationError("speed-vNext RNG derivation domains collided")

    integrity = bundle.integrity
    expected_integrity = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "source_actor_sha256",
        "converted_actor_sha256",
        "migrated_actor_sha256",
        "migrated_reference_actor_sha256",
        "source_critic_sha256",
        "migrated_critic_sha256",
        "migrated_target_critic_sha256",
        "source_log_alpha_sha256",
        "migrated_log_alpha_sha256",
        "source_replay_sha256",
        "empty_replay_sha256",
        "source_protected_sha256",
        "empty_protected_sha256",
        "source_lineage_sha256",
        "new_lineage_sha256",
    }
    if set(integrity) != expected_integrity:
        raise DistributedMigrationError("speed-vNext integrity fields do not match schema")
    for name, value in integrity.items():
        _sha256(value, f"speed-vNext integrity {name}")
    actual = {
        "migrated_payload_sha256": migrated,
        "migrated_actor_sha256": actor,
        "migrated_reference_actor_sha256": guard["reference_actor"],
        "migrated_critic_sha256": critic,
        "migrated_target_critic_sha256": target_critic,
        "migrated_log_alpha_sha256": learner["log_alpha"],
        "empty_replay_sha256": replay,
        "empty_protected_sha256": protected,
        "new_lineage_sha256": lineage,
    }
    for name, value in actual.items():
        if integrity[name] != state_digest(value):
            raise DistributedMigrationError(f"speed-vNext {name} digest mismatch")
    if not (
        integrity["source_actor_sha256"]
        == integrity["converted_actor_sha256"]
        == integrity["migrated_actor_sha256"]
        == integrity["migrated_reference_actor_sha256"]
    ):
        raise DistributedMigrationError("speed-vNext actor tensors were not preserved exactly")
    if integrity["source_log_alpha_sha256"] != integrity["migrated_log_alpha_sha256"]:
        raise DistributedMigrationError("speed-vNext log-alpha was not preserved exactly")
    if integrity["source_critic_sha256"] == integrity["migrated_critic_sha256"]:
        raise DistributedMigrationError("speed-vNext source critic was incorrectly reused")
    if integrity["source_replay_sha256"] == integrity["empty_replay_sha256"]:
        raise DistributedMigrationError("speed-vNext source main replay was incorrectly reused")
    if integrity["source_protected_sha256"] == integrity["empty_protected_sha256"]:
        raise DistributedMigrationError(
            "speed-vNext source protected replay was incorrectly reused"
        )
    if integrity["source_lineage_sha256"] == integrity["new_lineage_sha256"]:
        raise DistributedMigrationError("speed-vNext source lineage was incorrectly reused")


def create_qrsac_speed_vnext_branch_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    trust_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Create the exact stable QR-SAC -> three-mode speed-vNext actor branch.

    Loading a full distributed checkpoint requires PyTorch pickle compatibility because its
    RNG state contains NumPy objects rejected by ``weights_only=True``. Callers must therefore
    explicitly attest that the exact SHA-pinned checkpoint is trusted. The migrated branch
    carries only the actor tensors and log-alpha value forward; critics, targets, optimizers,
    RNG streams, replay buffers, episode statistics, achievements, and lineage are fresh.
    """

    if trust_source_checkpoint is not True:
        raise DistributedMigrationError(
            "speed-vNext source loading requires explicit exact-SHA trusted-checkpoint approval"
        )
    expected_source = _sha256(
        expected_source_sha256,
        "expected speed-vNext source checkpoint",
    )
    if expected_source != QRSAC_SPEED_VNEXT_SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("speed-vNext source is not the approved stable checkpoint")
    if (
        target_config.algorithm.device != "cuda:0"
        or target_config.algorithm.name != "qrsac"
        or target_config.algorithm.pedal_modes != 3
        or target_config.algorithm.critic_type != "quantile"
        or target_config.algorithm.num_quantiles != 32
        or target_config.algorithm.num_critics != 2
        or target_config.algorithm.drop_top_quantiles != 0
        or target_config.algorithm.n_step != 5
        or target_config.algorithm.max_actor_step_kl != QRSAC_SPEED_VNEXT_TARGET_MAX_ACTOR_STEP_KL
        or target_config.experiment.seed != QRSAC_SPEED_VNEXT_TARGET_SEED
        or target_config.checkpoint.save_every_env_steps
        != QRSAC_SPEED_VNEXT_TARGET_SAVE_EVERY_ENV_STEPS
        or target_config.replay.action_semantics != "requested_command_v2"
        or target_config.policy_guard is None
        or target_config.protected_replay is None
    ):
        raise DistributedMigrationError("speed-vNext target configuration is not approved")
    target_config_path = target_config.source_path.expanduser().resolve()
    target_config_sha = _file_sha256(target_config_path)
    if target_config_sha != QRSAC_SPEED_VNEXT_TARGET_CONFIG_SHA256:
        raise DistributedMigrationError("speed-vNext target TOML SHA-256 mismatch")

    source_path = Path(source_checkpoint).expanduser().resolve()
    source_sha = _file_sha256(source_path)
    if not hmac.compare_digest(source_sha, expected_source):
        raise DistributedMigrationError("speed-vNext source checkpoint SHA-256 mismatch")
    torch = _torch()
    python_rng_before = copy.deepcopy(random.getstate())
    numpy_rng_before = copy.deepcopy(np.random.get_state())
    torch_rng_before = torch.random.get_rng_state().clone()
    try:
        try:
            raw_source = torch.load(source_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise DistributedMigrationError(f"could not load speed-vNext source: {exc}") from exc
        if _file_sha256(source_path) != source_sha:
            raise DistributedMigrationError("speed-vNext source changed while loading")
        if not isinstance(raw_source, dict):
            raise DistributedMigrationError("speed-vNext source root must be an object")
        source = copy.deepcopy(raw_source)
        if (
            source.get("schema_version") != 2
            or source.get("kind") != "distributed_final"
            or source.get("training_source") != "continued_pure_rl_policy"
            or source.get("effective_device") != "cuda:0"
        ):
            raise DistributedMigrationError("speed-vNext source is not a distributed pure-RL final")
        source_identity = _validate_identity(
            source.get("continuation_identity"),
            "speed-vNext source continuation identity",
        )
        if source_identity["sha256"] != QRSAC_SPEED_VNEXT_SOURCE_CONTINUATION_IDENTITY_SHA256:
            raise DistributedMigrationError(
                "speed-vNext source continuation identity is not approved"
            )
        source_config_snapshot = source.get("config")
        if not isinstance(source_config_snapshot, dict) or _normalized_continuation_config(
            source_config_snapshot
        ) != source_identity.get("config"):
            raise DistributedMigrationError("speed-vNext source config/identity is inconsistent")

        source_learner = source.get("learner")
        source_replay = source.get("replay")
        source_protected = source.get("protected_success_replay")
        source_counters = source.get("counters")
        source_achievements = source.get("achievements")
        source_runtime = source.get("distributed_runtime")
        source_lineage = source.get("lineage")
        if not all(
            isinstance(value, dict)
            for value in (
                source_learner,
                source_replay,
                source_protected,
                source_counters,
                source_achievements,
                source_runtime,
                source_lineage,
            )
        ):
            raise DistributedMigrationError("speed-vNext source state is incomplete")
        assert isinstance(source_learner, dict) and isinstance(source_replay, dict)
        assert isinstance(source_protected, dict) and isinstance(source_counters, dict)
        assert isinstance(source_achievements, dict) and isinstance(source_runtime, dict)
        assert isinstance(source_lineage, dict)
        if (
            source_counters.get("environment_steps") != QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS
            or source_counters.get("training_updates") != QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES
            or source_learner.get("updates") != QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES
            or source_replay.get("total_inserted") != QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS
        ):
            raise DistributedMigrationError("speed-vNext source counters are not stable")
        if (
            source_runtime.get("schema_version") != 2
            or source_runtime.get("transition_id") != QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS
            or source_runtime.get("transition_sha256") != QRSAC_SPEED_VNEXT_SOURCE_TRANSITION_SHA256
            or source_runtime.get("resume_eligible") is not True
        ):
            raise DistributedMigrationError(
                "speed-vNext source runtime is not the resumable boundary"
            )
        if source_learner.get("algorithm") != "qrsac":
            raise DistributedMigrationError("speed-vNext source learner is not QR-SAC")
        source_algorithm = source_identity.get("config", {}).get("algorithm")
        if (
            not isinstance(source_algorithm, Mapping)
            or normalized_algorithm_config(source_algorithm).get("pedal_modes") != 4
            or normalized_algorithm_config(
                cast(Mapping[str, Any], source_learner.get("config", {}))
            )
            != normalized_algorithm_config(source_algorithm)
        ):
            raise DistributedMigrationError("speed-vNext source learner/config metadata mismatch")

        observation_dim = _integer(
            source_learner.get("observation_dim"),
            "speed-vNext observation dimension",
            minimum=1,
        )
        target_identity = _continuation_identity(
            target_config,
            observation_dim=observation_dim,
        )
        expected_target_config = copy.deepcopy(dict(source_identity["config"]))
        expected_experiment = expected_target_config.get("experiment")
        expected_algorithm = expected_target_config.get("algorithm")
        expected_replay = expected_target_config.get("replay")
        expected_checkpoint = expected_target_config.get("checkpoint")
        if not all(
            isinstance(value, dict)
            for value in (
                expected_experiment,
                expected_algorithm,
                expected_replay,
                expected_checkpoint,
            )
        ):
            raise DistributedMigrationError("speed-vNext source config is incomplete")
        assert isinstance(expected_experiment, dict)
        assert isinstance(expected_algorithm, dict)
        assert isinstance(expected_replay, dict)
        assert isinstance(expected_checkpoint, dict)
        expected_experiment["seed"] = QRSAC_SPEED_VNEXT_TARGET_SEED
        expected_algorithm["pedal_modes"] = 3
        expected_algorithm["max_actor_step_kl"] = QRSAC_SPEED_VNEXT_TARGET_MAX_ACTOR_STEP_KL
        expected_replay["action_semantics"] = "requested_command_v2"
        expected_checkpoint["save_every_env_steps"] = QRSAC_SPEED_VNEXT_TARGET_SAVE_EVERY_ENV_STEPS
        if target_identity.get("config") != expected_target_config:
            raise DistributedMigrationError(
                "speed-vNext target changes more than the approved branch boundary"
            )

        source_actor = source_learner.get("actor")
        if not isinstance(source_actor, Mapping):
            raise DistributedMigrationError("speed-vNext source actor is missing")
        converted_actor = migrate_four_mode_actor_head_to_three(source_actor)
        migrated_learner = migrate_sac_actor_to_qrsac(
            source_learner,
            target_config=target_config.algorithm,
            target_policy_guard=target_config.policy_guard,
            reference_actor_state=source_actor,
            anchor_start_updates=QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES,
            initialization_seed=target_config.experiment.seed,
        )
        if state_digest(migrated_learner["actor"]) != state_digest(converted_actor):
            raise DistributedMigrationError("speed-vNext actor conversion was not exact")
        parent_torch_rng_sha, learner_rng, collector_rng = _derive_rng_split(
            source_sha,
            source_learner["torch_random_state"],
        )
        migrated_learner["torch_random_state"] = (
            learner_rng.reference_cpu_state.detach().cpu().clone()
        )
        migrated_learner["numpy_random_state"] = np.random.RandomState(
            learner_rng.seed & 0xFFFFFFFF
        ).get_state()
        migrated_learner["python_random_state"] = random.Random(learner_rng.seed).getstate()

        main = ReplayBuffer(
            target_config.replay.capacity,
            observation_dim,
            storage_dtype=target_config.replay.storage_dtype,
            seed=target_config.experiment.seed,
        )
        main.total_inserted = QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS
        main_state = main.state_dict(include_data=True)
        n_step_state = NStepAccumulator(
            n_step=target_config.algorithm.n_step,
            gamma=target_config.algorithm.gamma,
            observation_dim=observation_dim,
            action_dim=main.action_dim,
            component_names=tuple(main.component_names),
        ).state_dict()
        protected_buffer = ReplayBuffer(
            target_config.protected_replay.capacity,
            observation_dim,
            storage_dtype=target_config.replay.storage_dtype,
            seed=target_config.experiment.seed,
        )
        protected_state = {
            "schema_version": 1,
            "kind": "protected_success_replay",
            "capacity": target_config.protected_replay.capacity,
            "samples_per_batch": target_config.protected_replay.samples_per_batch,
            "successful_episodes_archived": 0,
            "successful_transitions_archived": 0,
            "retained_episode_lengths": [],
            "replay": protected_buffer.state_dict(include_data=True),
        }
        new_lineage = {
            "generation": 0,
            "root_checkpoint_sha256": source_sha,
            "pure_rl": True,
        }
        migrated = copy.deepcopy(source)
        migrated["kind"] = "distributed_branch_bootstrap"
        migrated["config"] = config_summary(target_config)
        migrated["continuation_identity"] = copy.deepcopy(target_identity)
        migrated["learner"] = migrated_learner
        migrated["replay"] = main_state
        migrated["n_step_accumulator"] = n_step_state
        migrated["protected_success_replay"] = protected_state
        migrated["counters"] = {
            "environment_steps": QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS,
            "training_updates": QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES,
            "episodes_started": 0,
            "episodes_completed": 0,
            "automatic_resets": 0,
            "finishes": 0,
        }
        migrated["achievements"] = {"best_progress_m": 0.0, "best_finish_time_ms": None}
        migrated["lineage"] = new_lineage
        migrated["status"] = {
            "stopped_reason": "speed_vnext_actor_bootstrap",
            "interrupted": False,
        }
        migrated["parameter_change"] = {
            "schema_version": 1,
            "kind": QRSAC_SPEED_VNEXT_BRANCH_KIND,
            "source_checkpoint_sha256": source_sha,
            "actor": "exact_four_row_copy_with_merged_physical_coast",
            "replay": "empty_requested_command_v2",
        }

        target_guard = dataclasses.asdict(target_config.policy_guard)
        state_preservation = {
            "actor_tensors": True,
            "physical_actor_distribution": True,
            "log_alpha": True,
            "source_replay_rows": False,
            "source_protected_replay_rows": False,
            "source_critics": False,
            "source_optimizers": False,
            "source_rng_streams": False,
            "source_episode_statistics": False,
            "source_achievements": False,
            "source_lineage": False,
        }
        bundle = DistributedMigrationBundle(
            provenance={
                "parent_checkpoint_path": str(source_path),
                "parent_checkpoint_sha256": source_sha,
                "parent_checkpoint_schema_version": 2,
                "source_device": "cuda:0",
                "target_device": "cuda:0",
                "rng_derivation": RNG_DERIVATION,
                "parent_torch_rng_sha256": parent_torch_rng_sha,
                "target_config_path": str(target_config_path),
                "target_config_sha256": target_config_sha,
                "bitwise_equivalent_to_synchronous_stream": False,
                "equivalence_note": EQUIVALENCE_NOTE,
                "branch": {
                    "schema_version": 1,
                    "kind": QRSAC_SPEED_VNEXT_BRANCH_KIND,
                    "pure_rl": True,
                    "manual_or_demonstration_data": False,
                    "source_kind": source["kind"],
                    "source_environment_steps": QRSAC_SPEED_VNEXT_SOURCE_ENVIRONMENT_STEPS,
                    "source_training_updates": QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES,
                    "source_transition_sha256": QRSAC_SPEED_VNEXT_SOURCE_TRANSITION_SHA256,
                    "source_continuation_identity_sha256": source_identity["sha256"],
                    "target_continuation_identity_sha256": target_identity["sha256"],
                    "actor_migration": {
                        "source_physical_modes": 4,
                        "target_physical_modes": 3,
                        "tensor_state": "exact_four_row_copy",
                        "physical_projection": "merged_coast_p0_plus_p3_v1",
                        "joint_pedal_emission": False,
                    },
                    "reset": {
                        "critics": "fresh_seeded_quantile_initialization",
                        "target_critics": "exact_initial_hard_copy",
                        "actor_optimizer": "fresh_empty_state",
                        "critic_optimizer": "fresh_empty_state",
                        "alpha_optimizer": "fresh_empty_state",
                        "log_alpha": "exact_source_value",
                        "main_replay": "physically_empty_requested_command_v2",
                        "protected_replay": "physically_empty",
                        "n_step_accumulator": "fresh_empty",
                        "episode_statistics": "zero",
                        "achievements": "zero",
                        "lineage": "new_root_at_stable_checkpoint",
                    },
                    "policy_guard_bootstrap": {
                        "reference_actor": "exact_migrated_actor_snapshot",
                        "anchor_start_updates": QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES,
                        "unfreeze_update": QRSAC_SPEED_VNEXT_SOURCE_TRAINING_UPDATES
                        + target_config.policy_guard.actor_freeze_updates,
                        "config": target_guard,
                    },
                    "rng_split": {
                        "method": RNG_DERIVATION,
                        "source_distributed_streams_reused": False,
                        "learner_derivation_sha256": learner_rng.derivation_sha256,
                        "collector_derivation_sha256": collector_rng.derivation_sha256,
                        "learner_seed": learner_rng.seed,
                        "collector_seed": collector_rng.seed,
                    },
                    "state_preservation": state_preservation,
                },
            },
            source_continuation_identity=copy.deepcopy(source_identity),
            distributed_continuation_identity=copy.deepcopy(target_identity),
            migrated_checkpoint=migrated,
            integrity={
                "source_payload_sha256": state_digest(source),
                "migrated_payload_sha256": state_digest(migrated),
                "source_actor_sha256": state_digest(source_actor),
                "converted_actor_sha256": state_digest(converted_actor),
                "migrated_actor_sha256": state_digest(migrated_learner["actor"]),
                "migrated_reference_actor_sha256": state_digest(
                    migrated_learner["policy_guard"]["reference_actor"]
                ),
                "source_critic_sha256": state_digest(source_learner["critic"]),
                "migrated_critic_sha256": state_digest(migrated_learner["critic"]),
                "migrated_target_critic_sha256": state_digest(migrated_learner["target_critic"]),
                "source_log_alpha_sha256": state_digest(source_learner["log_alpha"]),
                "migrated_log_alpha_sha256": state_digest(migrated_learner["log_alpha"]),
                "source_replay_sha256": state_digest(source_replay),
                "empty_replay_sha256": state_digest(main_state),
                "source_protected_sha256": state_digest(source_protected),
                "empty_protected_sha256": state_digest(protected_state),
                "source_lineage_sha256": state_digest(source_lineage),
                "new_lineage_sha256": state_digest(new_lineage),
            },
            learner_gpu_rng=learner_rng,
            collector_action_rng=collector_rng,
            kind=QRSAC_SPEED_VNEXT_BRANCH_KIND,
        )
        validate_migration_bundle(bundle)
        if _file_sha256(source_path) != source_sha:
            raise DistributedMigrationError("speed-vNext source changed during migration")
        return bundle
    finally:
        random.setstate(python_rng_before)
        np.random.set_state(numpy_rng_before)
        torch.random.set_rng_state(torch_rng_before)


def create_distributed_migration(
    parent_checkpoint: str | Path,
    *,
    source_config: ProjectConfig,
    distributed_config: ProjectConfig,
    observation_dim: int,
) -> DistributedMigrationBundle:
    """Validate an authoritative CPU v2 parent and create an exact distributed bundle."""

    if observation_dim <= 0:
        raise ValueError("observation_dim must be positive")
    if source_config.algorithm.device != "cpu":
        raise DistributedMigrationError("source algorithm.device must be exactly cpu")
    if distributed_config.algorithm.device != "cuda:0":
        raise DistributedMigrationError("distributed algorithm.device must be exactly cuda:0")
    source_identity = _continuation_identity(source_config, observation_dim=observation_dim)
    target_identity = _continuation_identity(distributed_config, observation_dim=observation_dim)
    expected_target_identity = _expected_distributed_identity(source_identity)
    if target_identity != expected_target_identity:
        raise DistributedMigrationError(
            "distributed config/map/schema identity differs by more than device cpu -> cuda:0"
        )

    torch = _torch()
    python_rng_before = copy.deepcopy(random.getstate())
    numpy_rng_before = copy.deepcopy(np.random.get_state())
    torch_rng_before = torch.random.get_rng_state().clone()
    try:
        resume = _load_resume_state(
            parent_checkpoint,
            expected_identity=source_identity,
        )
        parent = resume.payload
        parent_digest = state_digest(parent)
        critical_source = _critical_digests(parent)
        parent_torch_state = parent["learner"]["torch_random_state"]
        parent_torch_state_before = _torch_rng_bytes(parent_torch_state)
        # Exercise the same complete learner and replay validators used by an actual resume.
        probe_learner = SACLearner(
            observation_dim,
            source_config.algorithm,
            seed=source_config.experiment.seed,
        )
        probe_replay = ReplayBuffer(
            source_config.replay.capacity,
            observation_dim,
            storage_dtype=source_config.replay.storage_dtype,
            seed=source_config.experiment.seed,
        )
        probe_learner.load_state_dict(parent["learner"])
        probe_replay.load_state_dict(parent["replay"])
        if state_digest(parent) != parent_digest or _critical_digests(parent) != critical_source:
            raise DistributedMigrationError(
                "authoritative validation mutated the parent checkpoint payload"
            )
        if _torch_rng_bytes(parent_torch_state) != parent_torch_state_before:
            raise DistributedMigrationError(
                "authoritative validation mutated the parent torch RNG state"
            )
        parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
            resume.source_sha256, parent_torch_state
        )
        if _torch_rng_bytes(parent_torch_state) != parent_torch_state_before:
            raise DistributedMigrationError("RNG derivation mutated the parent torch RNG state")

        migrated = copy.deepcopy(parent)
        migrated["effective_device"] = "cuda:0"
        migrated["config"]["algorithm"]["device"] = "cuda:0"
        migrated["continuation_identity"] = copy.deepcopy(target_identity)
        migrated["learner"]["config"]["device"] = "cuda:0"
        if state_digest(_source_projection(migrated, source_identity)) != parent_digest:
            raise DistributedMigrationError(
                "migration changed checkpoint state beyond allowed device metadata"
            )
        critical_migrated = _critical_digests(migrated)
        if critical_migrated != critical_source:
            raise DistributedMigrationError(
                "migration changed protected learner/replay/checkpoint values"
            )

        bundle = DistributedMigrationBundle(
            provenance={
                "parent_checkpoint_path": str(resume.source_path),
                "parent_checkpoint_sha256": resume.source_sha256,
                "parent_checkpoint_schema_version": 2,
                "source_device": "cpu",
                "target_device": "cuda:0",
                "rng_derivation": RNG_DERIVATION,
                "parent_torch_rng_sha256": parent_rng_sha,
                "bitwise_equivalent_to_synchronous_stream": False,
                "equivalence_note": EQUIVALENCE_NOTE,
            },
            source_continuation_identity=copy.deepcopy(source_identity),
            distributed_continuation_identity=copy.deepcopy(target_identity),
            migrated_checkpoint=migrated,
            integrity={
                "source_payload_sha256": parent_digest,
                "migrated_payload_sha256": state_digest(migrated),
                "critical_source_sha256": critical_source,
                "critical_migrated_sha256": critical_migrated,
            },
            learner_gpu_rng=learner_rng,
            collector_action_rng=collector_rng,
        )
        validate_migration_bundle(bundle)
        return bundle
    finally:
        random.setstate(python_rng_before)
        np.random.set_state(numpy_rng_before)
        torch.random.set_rng_state(torch_rng_before)


def _atomic_torch_save(value: Any, path: Path) -> None:
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(value, temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_migration_bundle(bundle: DistributedMigrationBundle, path: str | Path) -> Path:
    validate_migration_bundle(bundle)
    target = Path(path)
    _atomic_torch_save(bundle.to_state_dict(), target)
    return target


def load_migration_bundle(
    path: str | Path,
    *,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
) -> DistributedMigrationBundle:
    torch = _torch()
    source = Path(path)
    try:
        raw = torch.load(source, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(f"could not load migration bundle: {exc}") from exc
    if not isinstance(raw, dict):
        raise DistributedMigrationError("migration bundle root must be an object")
    bundle = DistributedMigrationBundle.from_state_dict(raw)
    validate_migration_bundle(bundle)
    expected_parent = _sha256(expected_parent_sha256, "expected parent checkpoint")
    if bundle.provenance["parent_checkpoint_sha256"] != expected_parent:
        raise DistributedMigrationError("migration parent checkpoint SHA-256 mismatch")
    expected_identity = _sha256(
        expected_distributed_identity_sha256,
        "expected distributed continuation identity",
    )
    if bundle.distributed_continuation_identity["sha256"] != expected_identity:
        raise DistributedMigrationError("migration distributed identity SHA-256 mismatch")
    return bundle


def apply_migrated_learner_and_replay(
    bundle: DistributedMigrationBundle,
    *,
    learner: StateDictLoader,
    replay: StateDictLoader,
) -> None:
    """Load exact copied state into fresh targets after validating the complete bundle."""

    validate_migration_bundle(bundle)
    learner.load_state_dict(copy.deepcopy(bundle.migrated_checkpoint["learner"]))
    replay.load_state_dict(copy.deepcopy(bundle.migrated_checkpoint["replay"]))


def collector_actor_state(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    validate_migration_bundle(bundle)
    actor = bundle.migrated_checkpoint["learner"]["actor"]
    if not isinstance(actor, dict):
        raise DistributedMigrationError("migrated actor state must be an object")
    return copy.deepcopy(actor)


def apply_collector_action_rng(bundle: DistributedMigrationBundle, generator: Any) -> None:
    """Apply the exact derived CPU action-sampling state to a supplied torch Generator."""

    validate_migration_bundle(bundle)
    try:
        generator.set_state(bundle.collector_action_rng.reference_cpu_state.clone())
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError("could not apply collector action RNG state") from exc


def seed_learner_gpu_rng(bundle: DistributedMigrationBundle, generator: Any) -> None:
    """Initialize a caller-created cuda:0/ROCm learner generator.

    Initial substrate migrations use their domain-separated seed. A config-only branch from
    an already-running distributed learner instead restores the exact advanced backend state.
    """

    validate_migration_bundle(bundle)
    try:
        if bundle.learner_gpu_rng.target_state_semantics == LEARNER_GPU_EXACT_STATE_SEMANTICS:
            generator.set_state(bundle.learner_gpu_rng.reference_cpu_state.clone())
        else:
            generator.manual_seed(bundle.learner_gpu_rng.seed)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError("could not initialize learner GPU RNG generator") from exc
