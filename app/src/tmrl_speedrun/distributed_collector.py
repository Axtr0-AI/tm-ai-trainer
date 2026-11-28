"""CPU policy and durable coordinator for the future Windows collector process.

This module has no Trackmania, controller, environment, training-runner, CLI, socket-server,
or GPU integration.  It consumes the portable actor payload emitted by
``DistributedLearnerCore`` and wraps the already-tested ``CollectorCoordinator`` for offline
thread/socket tests.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import hmac
import io
import json
import math
import os
import random
import struct
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Self, cast

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.async_durability import (
    _begin_diagnostics,
    _finish_diagnostics,
    diagnostic_phase,
)
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, TransitionAck, TransitionRecord
from tmrl_speedrun.async_transport import (
    CollectorCoordinator,
    RetryableTransportError,
    TransportBackpressure,
)
from tmrl_speedrun.checkpoint import atomic_json
from tmrl_speedrun.config import ProjectConfig, config_summary
from tmrl_speedrun.distributed_migration import (
    CRITIC_LR_BRANCH_KIND,
    CROSSQ_BRANCH_KIND,
    EQUIVALENCE_NOTE,
    MIGRATION_KIND,
    MIGRATION_SCHEMA_VERSION,
    QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND,
    REFERENCE_PENALTY_BRANCH_KIND,
    SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND,
    TARGET_ENTROPY_BRANCH_KIND,
    TARGET_TRUNCATION_BRANCH_KIND,
    DistributedMigrationBundle,
    apply_collector_action_rng,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.rng_reservations import AsyncRNGReservations, RNGReservation

if TYPE_CHECKING:
    from tmrl_speedrun.grouped_rng_store import GroupedCommitReceipt

COLLECTOR_RNG_SCHEMA_VERSION: Final = 1
COLLECTOR_RNG_KIND: Final = "tmrl_distributed_collector_action_rng"
PORTABLE_ACTOR_PAYLOAD_SCHEMA_VERSION: Final = 1
COLLECTOR_RNG_MANIFEST: Final = "collector-rng-latest.json"
COLLECTOR_RNG_FILENAME_PREFIX: Final = "collector-rng-"
COLLECTOR_RNG_JOURNAL: Final = "collector-rng-v2.bin"
COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION: Final = 2
ACTION_DIM: Final = 3
GROUPED_RNG_PERSISTENCE_MODE: Final = "grouped_rng_v2"
GROUPED_WAL_PERSISTENCE_MODE: Final = "background_grouped_wal_v2"
_GROUPED_COALESCE_NS: Final = 100_000_000
_ZERO_SHA256: Final = "0" * 64
_GLOBAL_RNG_LOCK = threading.RLock()

_RNG_JOURNAL_HEADER_BYTES: Final = 4096
_RNG_JOURNAL_SLOT_BYTES: Final = 64 * 1024
_RNG_JOURNAL_SLOT_COUNT: Final = 2
_RNG_JOURNAL_BYTES: Final = (
    _RNG_JOURNAL_HEADER_BYTES + _RNG_JOURNAL_SLOT_COUNT * _RNG_JOURNAL_SLOT_BYTES
)
_RNG_HEADER_MAGIC: Final = b"TMRLRNGJOURNAL2".ljust(16, b"\0")
_RNG_SLOT_MAGIC: Final = b"TMRLRNGSLOTV2".ljust(16, b"\0")
_RNG_COMMIT_MAGIC: Final = b"TMRLRNGCOMMIT2".ljust(16, b"\0")
_RNG_HEADER_PREFIX: Final = struct.Struct("<16sII32s")
_RNG_SLOT_PREFIX: Final = struct.Struct("<16sIQII32s")
_RNG_SLOT_FOOTER: Final = struct.Struct("<16sQ32s")

SafetyPoll = Callable[[], None]


class DistributedCollectorError(RuntimeError):
    """Raised when collector policy, RNG, lineage, or worker state fails closed."""


class CollectorNotReady(DistributedCollectorError):
    """No validated actor is available for action sampling."""


class CollectorWorkerError(DistributedCollectorError):
    """The background transport worker failed or could not stop cleanly."""


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise DistributedCollectorError("PyTorch is required for the CPU collector policy") from exc
    return torch


def _exact_keys(value: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    observed = frozenset(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        details: list[str] = []
        if missing:
            details.append(f"missing={','.join(missing)}")
        if unknown:
            details.append(f"unknown={','.join(unknown)}")
        raise DistributedCollectorError(
            f"{context} fields do not match schema ({'; '.join(details)})"
        )


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DistributedCollectorError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _positive_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DistributedCollectorError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise DistributedCollectorError(f"{context} must be finite and positive")
    return result


def _sha256(value: Any, context: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise DistributedCollectorError(f"{context} must be a SHA-256 hex digest")
    return value.lower()


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
    except OSError as exc:
        raise DistributedCollectorError(f"could not hash {path}: {exc}") from exc
    return digest.hexdigest(), size


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _normalized_continuation_config(summary: dict[str, Any]) -> dict[str, Any]:
    normalized = json.loads(json.dumps(summary, allow_nan=False))
    if not isinstance(normalized, dict):
        raise DistributedCollectorError("collector configuration summary is not an object")
    normalized.pop("source_path", None)
    experiment = normalized.get("experiment")
    checkpoint = normalized.get("checkpoint")
    metrics = normalized.get("metrics")
    if (
        not isinstance(experiment, dict)
        or not isinstance(checkpoint, dict)
        or not isinstance(metrics, dict)
    ):
        raise DistributedCollectorError("collector configuration has incomplete sections")
    mode = experiment.pop("mode", None)
    if mode not in {"fresh", "continue"}:
        raise DistributedCollectorError("collector config is outside the pure-RL mode family")
    experiment.pop("name", None)
    experiment.pop("run_root", None)
    checkpoint.pop("root", None)
    metrics.pop("root", None)
    return normalized


def _continuation_identity(config: ProjectConfig, *, observation_dim: int) -> dict[str, Any]:
    centerline = Path(config.progress.centerline_path)
    if not centerline.is_file():
        raise DistributedCollectorError(
            f"collector identity centerline does not exist: {centerline}"
        )
    centerline_sha, _ = _sha256_file(centerline)
    core = {
        "schema_version": 1,
        "config": _normalized_continuation_config(config_summary(config)),
        "centerline_sha256": centerline_sha,
        "observation_dim": observation_dim,
        "action_dim": ACTION_DIM,
        "learner_schema_version": 2 if config.algorithm.name == "hybrid_crossq_v1" else 1,
        "replay_schema_version": 2,
        "normalization": "fixed_config_v1",
    }
    encoded = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**core, "sha256": hashlib.sha256(encoded.encode()).hexdigest()}


@contextmanager
def _preserve_process_rng(torch: Any) -> Iterator[None]:
    """Serialize local construction/load and restore all CPU process RNGs on every exit."""

    with _GLOBAL_RNG_LOCK:
        python_state = random.getstate()
        numpy_state = copy.deepcopy(np.random.get_state())
        torch_state = torch.random.get_rng_state().clone()
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)


def _validate_geometry_preview_actor_layout(
    layout: object,
    *,
    observation_dim: int,
    hidden_sizes: Sequence[int],
    algorithm_name: str,
    pedal_modes: int,
    hybrid_mode_distribution: str,
) -> dict[str, Any]:
    """Admit only the explicit new split layout, never a guessed tensor width."""
    from tmrl_speedrun.geometry_preview_models import model_layout

    expected = model_layout()

    def exactly_same(left: object, right: object) -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(
                exactly_same(left[key], right[key]) for key in left
            )
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(
                exactly_same(a, b) for a, b in zip(left, right, strict=True)
            )
        return bool(left == right)

    if not exactly_same(expected, layout):
        raise DistributedCollectorError("geometry preview model layout mismatch")
    if (
        type(observation_dim) is not int or observation_dim != 112
        or tuple(hidden_sizes) != (64, 64)
        or any(type(width) is not int for width in hidden_sizes)
        or type(algorithm_name) is not str or algorithm_name != "qrsac"
        or type(pedal_modes) is not int or pedal_modes != 4
        or type(hybrid_mode_distribution) is not str
        or hybrid_mode_distribution != "joint_residual_v1"
    ):
        raise DistributedCollectorError("geometry preview actor architecture mismatch")
    return expected


def _geometry_preview_actor_layout(
    config: ProjectConfig, *, observation_dim: int,
) -> dict[str, Any] | None:
    selector = config.observation.geometry_preview
    if type(selector) is not str:
        raise DistributedCollectorError("geometry preview observation selector is invalid")
    if selector == "disabled":
        return None
    if selector not in {
        "zero_control_v1", "geometry_treatment_v1",
    }:
        raise DistributedCollectorError("geometry preview observation selector is invalid")
    if (
        config.algorithm.critic_type != "quantile" or config.algorithm.num_quantiles != 32
        or type(config.algorithm.num_quantiles) is not int
        or config.algorithm.num_critics != 2 or config.algorithm.n_step != 5
        or type(config.algorithm.num_critics) is not int
        or type(config.algorithm.n_step) is not int
    ):
        raise DistributedCollectorError("geometry preview requires the declared QR-SAC layout")
    from tmrl_speedrun.geometry_preview_models import model_layout

    return _validate_geometry_preview_actor_layout(
        model_layout(), observation_dim=observation_dim,
        hidden_sizes=config.algorithm.hidden_sizes,
        algorithm_name=config.algorithm.name,
        pedal_modes=config.algorithm.pedal_modes,
        hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
    )


def _build_actor(
    torch: Any,
    *,
    observation_dim: int,
    hidden_sizes: Sequence[int],
    algorithm_name: str,
    pedal_modes: int = 4,
    hybrid_mode_distribution: str = "legacy_categorical_v1",
    model_layout: Mapping[str, Any] | None = None,
) -> Any:
    nn = torch.nn
    if model_layout is not None:
        _validate_geometry_preview_actor_layout(
            model_layout,
            observation_dim=observation_dim,
            hidden_sizes=hidden_sizes,
            algorithm_name=algorithm_name,
            pedal_modes=pedal_modes,
            hybrid_mode_distribution=hybrid_mode_distribution,
        )
    if (
        isinstance(pedal_modes, bool)
        or not isinstance(pedal_modes, int)
        or pedal_modes not in {3, 4}
    ):
        raise DistributedCollectorError("portable actor pedal_modes must be 3 or 4")
    if hybrid_mode_distribution not in {"legacy_categorical_v1", "joint_residual_v1"}:
        raise DistributedCollectorError("portable actor hybrid mode distribution is unknown")
    joint_residual = hybrid_mode_distribution == "joint_residual_v1"
    if joint_residual and (
        algorithm_name not in {"hybrid_sac", "qrsac", "hybrid_crossq_v1"} or pedal_modes != 4
    ):
        raise DistributedCollectorError("portable joint residual requires four hybrid modes")

    if algorithm_name == "sac":

        class PortableActor(nn.Module):  # type: ignore[name-defined, misc]
            def __init__(self) -> None:
                super().__init__()
                layers: list[Any] = []
                previous = observation_dim
                for width in hidden_sizes:
                    layers.extend((nn.Linear(previous, int(width)), nn.ReLU()))
                    previous = int(width)
                layers.append(nn.Linear(previous, 2 * ACTION_DIM))
                self.network = nn.Sequential(*layers)
                self.register_buffer("action_scale", torch.tensor([1.0, 0.5, 0.5]))
                self.register_buffer("action_bias", torch.tensor([0.0, 0.5, 0.5]))

            def sample(
                self, observation: Any, *, generator: Any, deterministic: bool = False,
            ) -> Any:
                mean, log_std = self.network(observation).chunk(2, dim=-1)
                std = log_std.clamp(-20.0, 2.0).exp()
                raw = mean
                if not deterministic:
                    noise = torch.randn(
                        mean.shape,
                        dtype=mean.dtype,
                        device=mean.device,
                        generator=generator,
                    )
                    raw = mean + std * noise
                squashed = torch.tanh(raw)
                return squashed * self.action_scale + self.action_bias

        return PortableActor().cpu().eval()

    if algorithm_name not in {"hybrid_sac", "qrsac", "hybrid_crossq_v1"}:
        raise DistributedCollectorError(f"unsupported portable actor algorithm: {algorithm_name}")
    actor_pedal_logits = 4 if pedal_modes == 3 else pedal_modes

    class PortableHybridActor(nn.Module):  # type: ignore[name-defined, misc]
        def __init__(self) -> None:
            super().__init__()
            layers: list[Any] = []
            previous = observation_dim
            for width in hidden_sizes:
                layers.extend((nn.Linear(previous, int(width)), nn.ReLU()))
                previous = int(width)
            self.trunk = nn.Sequential(*layers)
            self.steering_head = nn.Linear(previous, 2)
            self.pedal_logits = nn.Linear(previous, actor_pedal_logits)
            if joint_residual:
                self.joint_head = nn.Linear(previous, 1)
                nn.init.zeros_(self.joint_head.weight)
                nn.init.constant_(self.joint_head.bias, math.log(0.05 / 0.95))
            if model_layout is not None:
                from tmrl_speedrun.geometry_preview_models import SplitPrefixAffine

                self.trunk[0] = SplitPrefixAffine.from_linear(
                    self.trunk[0], role="actor", schema_version=1,
                )

        def sample(
            self, observation: Any, *, generator: Any, deterministic: bool = False,
        ) -> Any:
            hidden = self.trunk(observation)
            steering_mean, steering_log_std = self.steering_head(hidden).chunk(2, dim=-1)
            steering_std = steering_log_std.clamp(-20.0, 2.0).exp()
            raw = steering_mean
            if not deterministic:
                noise = torch.randn(
                    steering_mean.shape,
                    dtype=steering_mean.dtype,
                    device=steering_mean.device,
                    generator=generator,
                )
                raw = steering_mean + steering_std * noise
            steering = torch.tanh(raw)
            pedal_logits = self.pedal_logits(hidden)
            if pedal_modes == 3 or joint_residual:
                pedal_logits = torch.stack(
                    (
                        torch.logaddexp(pedal_logits[:, 0], pedal_logits[:, 3]),
                        pedal_logits[:, 1],
                        pedal_logits[:, 2],
                    ),
                    dim=1,
                )
            if joint_residual:
                # Match the learner/frozen policy exactly: the fourth historical
                # logit still contributes to coast; only the separate residual
                # head allocates true gas+brake probability.
                joint_logit = torch.logsumexp(pedal_logits, dim=1, keepdim=True)
                joint_logit = joint_logit + self.joint_head(hidden)
                pedal_logits = torch.cat((pedal_logits, joint_logit), dim=1)
            if deterministic:
                pedal_index = pedal_logits.argmax(dim=-1, keepdim=True)
            else:
                pedal_probs = (
                    torch.nn.functional.log_softmax(pedal_logits, dim=-1).exp()
                    if joint_residual
                    else torch.softmax(pedal_logits, dim=-1)
                )
                pedal_index = torch.multinomial(
                    pedal_probs,
                    num_samples=1,
                    replacement=True,
                    generator=generator,
                )
            throttle = pedal_index == 1
            brake = pedal_index == 2
            if pedal_modes == 4:
                throttle = throttle | (pedal_index == 3)
                brake = brake | (pedal_index == 3)
            throttle = throttle.to(steering.dtype)
            brake = brake.to(steering.dtype)
            return torch.cat((steering, throttle, brake), dim=-1)

    return PortableHybridActor().cpu().eval()


@dataclass(frozen=True, slots=True)
class ActorBufferMetrics:
    ready: bool
    actor_revision: int | None
    source_transition_id: int | None
    source_training_updates: int | None
    payload_sha256: str | None
    applied_unix_ns: int | None
    apply_latency_ms: float | None


class DoubleBufferedCPUActor:
    """Load into the inactive CPU slot, then swap only outside an action sample."""

    def __init__(
        self,
        *,
        config: ProjectConfig,
        observation_dim: int,
        continuation_identity_sha256: str,
    ) -> None:
        if config.algorithm.device != "cuda:0":
            raise DistributedCollectorError(
                "portable collector actor requires the distributed cuda:0 config identity"
            )
        self.config = config
        self.observation_dim = _integer(observation_dim, "observation_dim", minimum=1)
        self.identity_sha256 = _sha256(continuation_identity_sha256, "continuation identity")
        self._model_layout = _geometry_preview_actor_layout(
            config, observation_dim=self.observation_dim,
        )
        self.torch = _torch()
        with _preserve_process_rng(self.torch):
            self._slots = (
                _build_actor(
                    self.torch,
                    observation_dim=self.observation_dim,
                    hidden_sizes=config.algorithm.hidden_sizes,
                    algorithm_name=config.algorithm.name,
                    pedal_modes=config.algorithm.pedal_modes,
                    hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
                    model_layout=self._model_layout,
                ),
                _build_actor(
                    self.torch,
                    observation_dim=self.observation_dim,
                    hidden_sizes=config.algorithm.hidden_sizes,
                    algorithm_name=config.algorithm.name,
                    pedal_modes=config.algorithm.pedal_modes,
                    hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
                    model_layout=self._model_layout,
                ),
            )
        self._active_index: int | None = None
        self._metadata: ActorSnapshotMetadata | None = None
        self._swap_lock = threading.RLock()
        self._update_lock = threading.Lock()
        self._applied_unix_ns: int | None = None
        self._apply_latency_ms: float | None = None

    def metrics(self) -> ActorBufferMetrics:
        with self._swap_lock:
            metadata = self._metadata
            return ActorBufferMetrics(
                ready=metadata is not None,
                actor_revision=None if metadata is None else metadata.actor_revision,
                source_transition_id=(None if metadata is None else metadata.source_transition_id),
                source_training_updates=(
                    None if metadata is None else metadata.source_training_updates
                ),
                payload_sha256=None if metadata is None else metadata.payload_sha256,
                applied_unix_ns=self._applied_unix_ns,
                apply_latency_ms=self._apply_latency_ms,
            )

    def _decode_payload(self, metadata: ActorSnapshotMetadata, payload: bytes) -> Mapping[str, Any]:
        if not isinstance(payload, bytes) or len(payload) != metadata.payload_bytes:
            raise DistributedCollectorError("actor payload byte length mismatch")
        if len(payload) == 0:
            raise DistributedCollectorError("actor payload cannot be empty")
        observed_sha = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(observed_sha, metadata.payload_sha256):
            raise DistributedCollectorError("actor payload SHA-256 mismatch")
        if metadata.continuation_identity_sha256 != self.identity_sha256:
            raise DistributedCollectorError("actor metadata continuation identity mismatch")
        try:
            with _preserve_process_rng(self.torch):
                decoded = self.torch.load(
                    io.BytesIO(payload),
                    map_location="cpu",
                    weights_only=True,
                )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise DistributedCollectorError(
                f"could not decode portable actor payload: {exc}"
            ) from exc
        if not isinstance(decoded, dict):
            raise DistributedCollectorError("portable actor payload root must be an object")
        _exact_keys(
            decoded,
            frozenset(
                {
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
            ) | (frozenset({"model_layout"}) if self._model_layout is not None else frozenset()),
            "portable actor payload",
        )
        expected_kind = {
            "sac": "tmrl_sac_actor",
            "hybrid_sac": "tmrl_hybrid_sac_actor",
            "qrsac": "tmrl_qrsac_actor",
            "hybrid_crossq_v1": "tmrl_hybrid_crossq_v1_actor",
        }[self.config.algorithm.name]
        expected_schema = PORTABLE_ACTOR_PAYLOAD_SCHEMA_VERSION
        if self._model_layout is not None:
            expected_schema = 2
            expected_kind = "tmrl_qrsac_geometry_preview_actor_v1"
        if (
            decoded["schema_version"] != expected_schema
            or decoded["kind"] != expected_kind
            or (self._model_layout is not None and type(decoded["schema_version"]) is not int)
        ):
            raise DistributedCollectorError("portable actor schema/kind mismatch")
        if self._model_layout is not None:
            _validate_geometry_preview_actor_layout(
                decoded["model_layout"], observation_dim=self.observation_dim,
                hidden_sizes=self.config.algorithm.hidden_sizes,
                algorithm_name=self.config.algorithm.name,
                pedal_modes=self.config.algorithm.pedal_modes,
                hybrid_mode_distribution=self.config.algorithm.hybrid_mode_distribution,
            )
        if decoded["continuation_identity_sha256"] != self.identity_sha256:
            raise DistributedCollectorError("actor payload continuation identity mismatch")
        if (
            decoded["observation_dim"] != self.observation_dim
            or decoded["action_dim"] != ACTION_DIM
        ):
            raise DistributedCollectorError("portable actor dimensions mismatch")
        expected_algorithm = dataclasses.asdict(self.config.algorithm)
        payload_algorithm = decoded["algorithm"]
        # This new opt-in discriminator was absent from historical legacy payloads.
        # Decode those bytes unchanged, but never infer residual architecture from
        # an omitted field or ignore any other unexpected algorithm/state keys.
        if (
            isinstance(payload_algorithm, dict)
            and "hybrid_mode_distribution" not in payload_algorithm
            and self.config.algorithm.hybrid_mode_distribution == "legacy_categorical_v1"
        ):
            expected_algorithm.pop("hybrid_mode_distribution")
        if payload_algorithm != expected_algorithm:
            raise DistributedCollectorError("portable actor algorithm config mismatch")
        if (
            decoded["actor_revision"] != metadata.actor_revision
            or decoded["source_transition_id"] != metadata.source_transition_id
            or decoded["source_training_updates"] != metadata.source_training_updates
        ):
            raise DistributedCollectorError("actor payload metadata fields mismatch")
        actor = decoded["actor"]
        if not isinstance(actor, Mapping):
            raise DistributedCollectorError("portable actor state must be an object")
        return cast(Mapping[str, Any], actor)

    def _load_slot(self, slot: Any, state: Mapping[str, Any]) -> None:
        expected = slot.state_dict()
        if set(state) != set(expected):
            raise DistributedCollectorError("portable actor state keys mismatch")
        for name, expected_value in expected.items():
            observed = state[name]
            if not self.torch.is_tensor(observed):
                raise DistributedCollectorError(f"actor state {name} is not a tensor")
            if observed.device.type != "cpu":
                raise DistributedCollectorError(f"actor state {name} is not portable CPU state")
            if observed.shape != expected_value.shape or observed.dtype != expected_value.dtype:
                raise DistributedCollectorError(f"actor state {name} shape/dtype mismatch")
            if (observed.is_floating_point() or observed.is_complex()) and not bool(
                self.torch.isfinite(observed).all().item()
            ):
                raise DistributedCollectorError(f"actor state {name} contains non-finite values")
        try:
            with _preserve_process_rng(self.torch):
                slot.load_state_dict(dict(state), strict=True)
                slot.eval()
        except (RuntimeError, TypeError, ValueError) as exc:
            raise DistributedCollectorError(f"could not load portable actor state: {exc}") from exc

    def apply(self, metadata: ActorSnapshotMetadata, payload: bytes) -> bool:
        """Return true only when a fully validated newer revision becomes active."""

        with self._update_lock:
            if not isinstance(payload, bytes) or len(payload) != metadata.payload_bytes:
                raise DistributedCollectorError("actor payload byte length mismatch")
            if not hmac.compare_digest(
                hashlib.sha256(payload).hexdigest(), metadata.payload_sha256
            ):
                raise DistributedCollectorError("actor payload SHA-256 mismatch")
            if metadata.continuation_identity_sha256 != self.identity_sha256:
                raise DistributedCollectorError("actor metadata continuation identity mismatch")
            with self._swap_lock:
                current = self._metadata
                if current is not None:
                    if metadata.actor_revision < current.actor_revision:
                        raise DistributedCollectorError("actor revision regressed")
                    if metadata.actor_revision == current.actor_revision:
                        if metadata != current:
                            raise DistributedCollectorError(
                                "same actor revision has different payload or metadata"
                            )
                        return False
                inactive = 0 if self._active_index is None else 1 - self._active_index
            state = self._decode_payload(metadata, payload)
            self._load_slot(self._slots[inactive], state)
            applied_unix_ns = time.time_ns()
            with self._swap_lock:
                self._active_index = inactive
                self._metadata = metadata
                self._applied_unix_ns = applied_unix_ns
                self._apply_latency_ms = max(
                    0.0, (applied_unix_ns - metadata.created_unix_ns) / 1_000_000.0
                )
            return True

    def sample(
        self,
        observation: Sequence[float] | NDArray[np.floating[Any]],
        *,
        generator: Any,
        deterministic: bool = False,
        timing_ms: dict[str, float] | None = None,
    ) -> tuple[tuple[float, float, float], ActorSnapshotMetadata]:
        array = np.asarray(observation, dtype=np.float32)
        if array.shape != (self.observation_dim,) or not bool(np.isfinite(array).all()):
            raise DistributedCollectorError("collector observation shape/values are invalid")
        lock_started_ns = time.perf_counter_ns()
        with self._swap_lock:
            lock_acquired_ns = time.perf_counter_ns()
            if self._active_index is None or self._metadata is None:
                raise CollectorNotReady("no validated distributed actor is active")
            actor = self._slots[self._active_index]
            metadata = self._metadata
            inference_started_ns = time.perf_counter_ns()
            with self.torch.inference_mode():
                tensor = self.torch.as_tensor(array, dtype=self.torch.float32).unsqueeze(0)
                action_tensor = actor.sample(
                    tensor, generator=generator, deterministic=deterministic,
                )
                action_array = action_tensor.squeeze(0).numpy().astype(np.float32, copy=False)
            action = tuple(float(value) for value in action_array)
            inference_finished_ns = time.perf_counter_ns()
        if timing_ms is not None:
            timing_ms["actor_buffer_lock_wait_ms"] = (
                lock_acquired_ns - lock_started_ns
            ) / 1_000_000.0
            timing_ms["actor_inference_ms"] = (
                inference_finished_ns - inference_started_ns
            ) / 1_000_000.0
        if len(action) != ACTION_DIM or not all(math.isfinite(value) for value in action):
            raise DistributedCollectorError("portable actor returned an invalid action")
        if not (-1.0 <= action[0] <= 1.0 and 0.0 <= action[1] <= 1.0 and 0.0 <= action[2] <= 1.0):
            raise DistributedCollectorError("portable actor action is outside environment bounds")
        return action, metadata


@dataclass(frozen=True, slots=True)
class CollectorRNGRestore:
    sample_counter: int
    applied_actor: ActorSnapshotMetadata
    sample_monotonic_ns: int
    persisted_unix_ns: int
    state_file_sha256: str


@dataclass(frozen=True, slots=True)
class _RNGJournalHeader:
    encoded: bytes
    payload_sha256: str
    provenance_sha256: str


@dataclass(frozen=True, slots=True)
class _RNGJournalRecord:
    slot_index: int
    sample_counter: int
    sample_monotonic_ns: int
    persisted_unix_ns: int
    applied_actor: ActorSnapshotMetadata
    generator_state: Any
    previous_record_sha256: str
    record_sha256: str
    record_origin: str


@dataclass(frozen=True, slots=True)
class _RNGSlotInspection:
    slot_index: int
    status: str
    attempted_counter: int | None
    committed_counter: int | None
    record: _RNGJournalRecord | None
    error: str | None


@dataclass(frozen=True, slots=True)
class _LegacyRNGState:
    sample_counter: int
    sample_monotonic_ns: int
    persisted_unix_ns: int
    applied_actor: ActorSnapshotMetadata
    generator_state: Any
    previous_state_file_sha256: str | None
    state_file_sha256: str


def _canonical_json_bytes(value: Any, context: str) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DistributedCollectorError(f"could not encode {context}: {exc}") from exc


class CollectorRNGStateStore:
    """Durable two-slot RNG journal, with read-and-migrate support for v1 generations."""

    def __init__(
        self,
        root: str | Path,
        *,
        bundle_sha256: str,
        identity_sha256: str,
        parent_checkpoint_sha256: str,
        rng_derivation_sha256: str,
        rng_reference_state_sha256: str,
        rng_target_state_semantics: str,
        migration_kind: str = MIGRATION_KIND,
        read_only: bool = False,
    ) -> None:
        self.root = Path(root)
        self.manifest_path = self.root / COLLECTOR_RNG_MANIFEST
        self.journal_path = self.root / COLLECTOR_RNG_JOURNAL
        self.bundle_sha256 = _sha256(bundle_sha256, "migration bundle")
        self.identity_sha256 = _sha256(identity_sha256, "distributed identity")
        self.parent_sha256 = _sha256(parent_checkpoint_sha256, "parent checkpoint")
        self.derivation_sha256 = _sha256(rng_derivation_sha256, "collector RNG derivation")
        self.reference_state_sha256 = _sha256(
            rng_reference_state_sha256, "collector RNG reference state"
        )
        if not isinstance(rng_target_state_semantics, str) or not rng_target_state_semantics:
            raise DistributedCollectorError("collector RNG target-state semantics are invalid")
        self.target_state_semantics = rng_target_state_semantics
        if not isinstance(migration_kind, str) or not migration_kind:
            raise DistributedCollectorError("collector migration kind is invalid")
        self.migration_kind = migration_kind
        self.read_only = bool(read_only)
        if self.read_only:
            if not self.root.is_dir():
                raise DistributedCollectorError("read-only collector RNG directory does not exist")
        else:
            self.root.mkdir(parents=True, exist_ok=True)
        temporary_prefix = f".{COLLECTOR_RNG_JOURNAL}."
        for path in self.root.iterdir():
            if (
                path.is_file()
                and path.name.startswith(temporary_prefix)
                and path.name.endswith(".tmp")
            ):
                if self.read_only:
                    raise DistributedCollectorError(
                        "read-only collector RNG directory contains an uncommitted temporary"
                    )
                try:
                    path.unlink()
                except OSError as exc:
                    raise DistributedCollectorError(
                        f"could not remove uncommitted RNG journal temporary: {exc}"
                    ) from exc
        unknown = [
            path
            for path in self.root.iterdir()
            if path.name not in {COLLECTOR_RNG_MANIFEST, COLLECTOR_RNG_JOURNAL}
            and not (
                path.is_file()
                and path.name.startswith(COLLECTOR_RNG_FILENAME_PREFIX)
                and path.suffix == ".pt"
            )
        ]
        if unknown:
            raise DistributedCollectorError("collector RNG directory contains unknown artifacts")
        self._current_counter = 0
        self._current_record_sha256: str | None = None
        self._journal_header_sha256: str | None = None
        self._journal_handle: Any | None = None
        self._lock = threading.RLock()

    def _close_journal_handle(self) -> None:
        handle = self._journal_handle
        self._journal_handle = None
        if handle is not None:
            handle.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self._close_journal_handle()

    @staticmethod
    def _generator_state_sha256(torch: Any, state: Any) -> str:
        if (
            not torch.is_tensor(state)
            or state.device.type != "cpu"
            or state.dtype != torch.uint8
            or state.ndim != 1
            or state.numel() == 0
        ):
            raise DistributedCollectorError("collector generator state is not CPU uint8 state")
        return hashlib.sha256(state.detach().contiguous().numpy().tobytes()).hexdigest()

    def _provenance(self) -> dict[str, Any]:
        return {
            "migration_schema_version": MIGRATION_SCHEMA_VERSION,
            "migration_kind": self.migration_kind,
            "migration_bundle_sha256": self.bundle_sha256,
            "distributed_continuation_identity_sha256": self.identity_sha256,
            "parent_checkpoint_sha256": self.parent_sha256,
            "collector_rng_derivation_sha256": self.derivation_sha256,
            "collector_rng_reference_state_sha256": self.reference_state_sha256,
            "collector_rng_target_state_semantics": self.target_state_semantics,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
        }

    def _encode_header(self) -> _RNGJournalHeader:
        provenance = self._provenance()
        provenance_bytes = _canonical_json_bytes(provenance, "collector RNG provenance")
        provenance_sha = hashlib.sha256(provenance_bytes).hexdigest()
        payload = {
            "schema_version": COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION,
            "kind": COLLECTOR_RNG_KIND,
            "header_bytes": _RNG_JOURNAL_HEADER_BYTES,
            "slot_bytes": _RNG_JOURNAL_SLOT_BYTES,
            "slot_count": _RNG_JOURNAL_SLOT_COUNT,
            "record_hash": "sha256-v2-domain-separated",
            "provenance": provenance,
            "provenance_sha256": provenance_sha,
        }
        encoded_payload = _canonical_json_bytes(payload, "collector RNG journal header")
        maximum = _RNG_JOURNAL_HEADER_BYTES - _RNG_HEADER_PREFIX.size
        if len(encoded_payload) > maximum:
            raise DistributedCollectorError("collector RNG journal header exceeds allocation")
        payload_digest = hashlib.sha256(encoded_payload).digest()
        prefix = _RNG_HEADER_PREFIX.pack(
            _RNG_HEADER_MAGIC,
            COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION,
            len(encoded_payload),
            payload_digest,
        )
        encoded = (prefix + encoded_payload).ljust(_RNG_JOURNAL_HEADER_BYTES, b"\0")
        return _RNGJournalHeader(
            encoded=encoded,
            payload_sha256=payload_digest.hex(),
            provenance_sha256=provenance_sha,
        )

    def _decode_header(self, encoded: bytes) -> _RNGJournalHeader:
        if len(encoded) != _RNG_JOURNAL_HEADER_BYTES:
            raise DistributedCollectorError("collector RNG journal header is truncated")
        try:
            magic, version, payload_bytes, expected_digest = _RNG_HEADER_PREFIX.unpack_from(encoded)
        except struct.error as exc:
            raise DistributedCollectorError("collector RNG journal header is malformed") from exc
        if magic != _RNG_HEADER_MAGIC or version != COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION:
            raise DistributedCollectorError("collector RNG journal header schema/magic mismatch")
        maximum = _RNG_JOURNAL_HEADER_BYTES - _RNG_HEADER_PREFIX.size
        if payload_bytes <= 0 or payload_bytes > maximum:
            raise DistributedCollectorError("collector RNG journal header length is invalid")
        start = _RNG_HEADER_PREFIX.size
        stop = start + payload_bytes
        payload_bytes_value = encoded[start:stop]
        if hashlib.sha256(payload_bytes_value).digest() != expected_digest:
            raise DistributedCollectorError("collector RNG journal header digest mismatch")
        if any(encoded[stop:]):
            raise DistributedCollectorError("collector RNG journal header padding is corrupt")
        try:
            payload = json.loads(payload_bytes_value.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DistributedCollectorError("collector RNG journal header JSON is invalid") from exc
        if not isinstance(payload, dict):
            raise DistributedCollectorError("collector RNG journal header must be an object")
        _exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "kind",
                    "header_bytes",
                    "slot_bytes",
                    "slot_count",
                    "record_hash",
                    "provenance",
                    "provenance_sha256",
                }
            ),
            "collector RNG journal header",
        )
        if (
            payload["schema_version"] != COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION
            or payload["kind"] != COLLECTOR_RNG_KIND
            or payload["header_bytes"] != _RNG_JOURNAL_HEADER_BYTES
            or payload["slot_bytes"] != _RNG_JOURNAL_SLOT_BYTES
            or payload["slot_count"] != _RNG_JOURNAL_SLOT_COUNT
            or payload["record_hash"] != "sha256-v2-domain-separated"
            or payload["provenance"] != self._provenance()
        ):
            raise DistributedCollectorError("collector RNG journal header lineage mismatch")
        provenance_sha = _sha256(payload["provenance_sha256"], "collector RNG journal provenance")
        observed_provenance_sha = hashlib.sha256(
            _canonical_json_bytes(payload["provenance"], "collector RNG provenance")
        ).hexdigest()
        if provenance_sha != observed_provenance_sha:
            raise DistributedCollectorError("collector RNG journal provenance digest mismatch")
        return _RNGJournalHeader(
            encoded=encoded,
            payload_sha256=expected_digest.hex(),
            provenance_sha256=provenance_sha,
        )

    @staticmethod
    def _write_all(handle: Any, offset: int, value: bytes | bytearray) -> None:
        handle.seek(offset)
        remaining = memoryview(value)
        while remaining:
            written = handle.write(remaining)
            if not isinstance(written, int) or written <= 0:
                raise OSError("short write while persisting collector RNG journal")
            remaining = remaining[written:]

    def _read_header(self, handle: Any) -> _RNGJournalHeader:
        try:
            if os.fstat(handle.fileno()).st_size != _RNG_JOURNAL_BYTES:
                raise DistributedCollectorError("collector RNG journal size is invalid")
            handle.seek(0)
            encoded = handle.read(_RNG_JOURNAL_HEADER_BYTES)
        except OSError as exc:
            raise DistributedCollectorError(f"could not read collector RNG journal: {exc}") from exc
        return self._decode_header(encoded)

    @staticmethod
    def _record_digest(
        *,
        header_sha256: str,
        sample_counter: int,
        metadata: bytes,
        generator_state: bytes,
    ) -> bytes:
        digest = hashlib.sha256()
        digest.update(b"tmrl.collector.action-rng.record.v2\0")
        digest.update(bytes.fromhex(header_sha256))
        digest.update(struct.pack("<QII", sample_counter, len(metadata), len(generator_state)))
        digest.update(metadata)
        digest.update(generator_state)
        return digest.digest()

    def _encode_record(
        self,
        *,
        header: _RNGJournalHeader,
        generator_state: Any,
        sample_counter: int,
        sample_monotonic_ns: int,
        persisted_unix_ns: int,
        applied_actor: ActorSnapshotMetadata,
        previous_record_sha256: str,
        record_origin: str,
        legacy_source_state_file_sha256: str | None,
    ) -> tuple[bytes, _RNGJournalRecord]:
        torch = _torch()
        state_sha = self._generator_state_sha256(torch, generator_state)
        state_bytes = generator_state.detach().contiguous().numpy().tobytes()
        actor_payload = applied_actor.to_payload()
        actor_sha = hashlib.sha256(
            _canonical_json_bytes(actor_payload, "collector RNG actor metadata")
        ).hexdigest()
        slot_index = (sample_counter - 1) % _RNG_JOURNAL_SLOT_COUNT
        metadata_value = {
            "schema_version": COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION,
            "kind": COLLECTOR_RNG_KIND,
            "slot_index": slot_index,
            "sample_counter": sample_counter,
            "sample_monotonic_ns": sample_monotonic_ns,
            "persisted_unix_ns": persisted_unix_ns,
            "applied_actor": actor_payload,
            "actor_metadata_sha256": actor_sha,
            "generator_state_sha256": state_sha,
            "previous_record_sha256": previous_record_sha256,
            "provenance_sha256": header.provenance_sha256,
            "record_origin": record_origin,
            "legacy_source_state_file_sha256": legacy_source_state_file_sha256,
        }
        metadata = _canonical_json_bytes(metadata_value, "collector RNG journal record")
        digest = self._record_digest(
            header_sha256=header.payload_sha256,
            sample_counter=sample_counter,
            metadata=metadata,
            generator_state=state_bytes,
        )
        body_bytes = _RNG_SLOT_PREFIX.size + len(metadata) + len(state_bytes)
        if body_bytes > _RNG_JOURNAL_SLOT_BYTES - _RNG_SLOT_FOOTER.size:
            raise DistributedCollectorError("collector RNG state exceeds journal slot allocation")
        slot = bytearray(_RNG_JOURNAL_SLOT_BYTES)
        prefix = _RNG_SLOT_PREFIX.pack(
            _RNG_SLOT_MAGIC,
            COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION,
            sample_counter,
            len(metadata),
            len(state_bytes),
            digest,
        )
        slot[: _RNG_SLOT_PREFIX.size] = prefix
        metadata_stop = _RNG_SLOT_PREFIX.size + len(metadata)
        slot[_RNG_SLOT_PREFIX.size : metadata_stop] = metadata
        state_stop = metadata_stop + len(state_bytes)
        slot[metadata_stop:state_stop] = state_bytes
        slot[-_RNG_SLOT_FOOTER.size :] = _RNG_SLOT_FOOTER.pack(
            _RNG_COMMIT_MAGIC,
            sample_counter,
            digest,
        )
        return bytes(slot), _RNGJournalRecord(
            slot_index=slot_index,
            sample_counter=sample_counter,
            sample_monotonic_ns=sample_monotonic_ns,
            persisted_unix_ns=persisted_unix_ns,
            applied_actor=applied_actor,
            generator_state=generator_state.detach().cpu().clone(),
            previous_record_sha256=previous_record_sha256,
            record_sha256=digest.hex(),
            record_origin=record_origin,
        )

    def _decode_committed_record(
        self,
        *,
        header: _RNGJournalHeader,
        slot_index: int,
        encoded: bytes,
        committed_counter: int,
        committed_digest: bytes,
    ) -> _RNGJournalRecord:
        try:
            magic, version, counter, metadata_size, state_size, prefix_digest = (
                _RNG_SLOT_PREFIX.unpack_from(encoded)
            )
        except struct.error as exc:
            raise DistributedCollectorError("collector RNG slot prefix is malformed") from exc
        if magic != _RNG_SLOT_MAGIC or version != COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION:
            raise DistributedCollectorError("collector RNG committed slot schema/magic mismatch")
        if counter != committed_counter or prefix_digest != committed_digest:
            raise DistributedCollectorError("collector RNG committed slot footer/prefix mismatch")
        counter = _integer(counter, "collector RNG slot counter", minimum=1)
        maximum_body = _RNG_JOURNAL_SLOT_BYTES - _RNG_SLOT_FOOTER.size
        metadata_start = _RNG_SLOT_PREFIX.size
        metadata_stop = metadata_start + metadata_size
        state_stop = metadata_stop + state_size
        if metadata_size <= 0 or state_size <= 0 or state_stop > maximum_body:
            raise DistributedCollectorError("collector RNG committed slot lengths are invalid")
        metadata_bytes = encoded[metadata_start:metadata_stop]
        state_bytes = encoded[metadata_stop:state_stop]
        if any(encoded[state_stop:maximum_body]):
            raise DistributedCollectorError("collector RNG committed slot padding is corrupt")
        observed_digest = self._record_digest(
            header_sha256=header.payload_sha256,
            sample_counter=counter,
            metadata=metadata_bytes,
            generator_state=state_bytes,
        )
        if observed_digest != committed_digest:
            raise DistributedCollectorError("collector RNG committed record digest mismatch")
        try:
            metadata = json.loads(metadata_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DistributedCollectorError("collector RNG record metadata is invalid") from exc
        if not isinstance(metadata, dict):
            raise DistributedCollectorError("collector RNG record metadata must be an object")
        _exact_keys(
            metadata,
            frozenset(
                {
                    "schema_version",
                    "kind",
                    "slot_index",
                    "sample_counter",
                    "sample_monotonic_ns",
                    "persisted_unix_ns",
                    "applied_actor",
                    "actor_metadata_sha256",
                    "generator_state_sha256",
                    "previous_record_sha256",
                    "provenance_sha256",
                    "record_origin",
                    "legacy_source_state_file_sha256",
                }
            ),
            "collector RNG journal record",
        )
        if (
            metadata["schema_version"] != COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION
            or metadata["kind"] != COLLECTOR_RNG_KIND
            or metadata["sample_counter"] != counter
            or metadata["slot_index"] != slot_index
            or slot_index != (counter - 1) % _RNG_JOURNAL_SLOT_COUNT
            or metadata["provenance_sha256"] != header.provenance_sha256
        ):
            raise DistributedCollectorError("collector RNG committed record lineage mismatch")
        sample_monotonic_ns = _integer(
            metadata["sample_monotonic_ns"], "sample_monotonic_ns", minimum=1
        )
        persisted_unix_ns = _integer(metadata["persisted_unix_ns"], "persisted_unix_ns", minimum=1)
        actor_payload = metadata["applied_actor"]
        if not isinstance(actor_payload, dict):
            raise DistributedCollectorError("collector RNG actor metadata must be an object")
        actor_sha = hashlib.sha256(
            _canonical_json_bytes(actor_payload, "collector RNG actor metadata")
        ).hexdigest()
        if actor_sha != _sha256(metadata["actor_metadata_sha256"], "collector RNG actor metadata"):
            raise DistributedCollectorError("collector RNG actor metadata digest mismatch")
        try:
            actor = ActorSnapshotMetadata.from_payload(actor_payload)
        except Exception as exc:
            raise DistributedCollectorError("collector RNG actor metadata is invalid") from exc
        if actor.continuation_identity_sha256 != self.identity_sha256:
            raise DistributedCollectorError("collector RNG actor identity mismatch")
        generator_sha = hashlib.sha256(state_bytes).hexdigest()
        if generator_sha != _sha256(
            metadata["generator_state_sha256"], "collector generator state"
        ):
            raise DistributedCollectorError("collector generator state SHA-256 mismatch")
        previous_sha = _sha256(metadata["previous_record_sha256"], "previous collector RNG record")
        record_origin = metadata["record_origin"]
        legacy_source = metadata["legacy_source_state_file_sha256"]
        if record_origin == "journal_v2":
            if legacy_source is not None:
                raise DistributedCollectorError("journal RNG record has a legacy source")
        elif record_origin == "legacy_v1":
            _sha256(legacy_source, "legacy collector RNG source")
        elif record_origin == "branch_rebind_v1":
            # The previous-record field binds the last source-branch record, while this
            # existing source-evidence field binds the complete immutable source journal.
            _sha256(legacy_source, "source branch collector RNG journal")
        else:
            raise DistributedCollectorError("collector RNG record origin is invalid")
        if (counter == 1) != (previous_sha == _ZERO_SHA256):
            raise DistributedCollectorError("collector RNG record chain origin is inconsistent")
        torch = _torch()
        try:
            state = torch.frombuffer(bytearray(state_bytes), dtype=torch.uint8).clone()
            if self._generator_state_sha256(torch, state) != generator_sha:
                raise DistributedCollectorError("collector generator state decode mismatch")
            probe = torch.Generator(device="cpu")
            probe.set_state(state.clone())
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise DistributedCollectorError("collector generator state is invalid") from exc
        return _RNGJournalRecord(
            slot_index=slot_index,
            sample_counter=counter,
            sample_monotonic_ns=sample_monotonic_ns,
            persisted_unix_ns=persisted_unix_ns,
            applied_actor=actor,
            generator_state=state,
            previous_record_sha256=previous_sha,
            record_sha256=committed_digest.hex(),
            record_origin=record_origin,
        )

    def _inspect_slot(
        self,
        *,
        header: _RNGJournalHeader,
        slot_index: int,
        encoded: bytes,
    ) -> _RNGSlotInspection:
        if len(encoded) != _RNG_JOURNAL_SLOT_BYTES:
            raise DistributedCollectorError("collector RNG journal slot is truncated")
        if not any(encoded):
            return _RNGSlotInspection(slot_index, "empty", None, None, None, None)
        attempted_counter: int | None = None
        try:
            prefix = _RNG_SLOT_PREFIX.unpack_from(encoded)
            if (
                prefix[0] == _RNG_SLOT_MAGIC
                and prefix[1] == COLLECTOR_RNG_JOURNAL_SCHEMA_VERSION
                and prefix[2] >= 1
            ):
                attempted_counter = int(prefix[2])
        except struct.error:
            pass
        try:
            footer_magic, footer_counter, footer_digest = _RNG_SLOT_FOOTER.unpack_from(
                encoded, _RNG_JOURNAL_SLOT_BYTES - _RNG_SLOT_FOOTER.size
            )
        except struct.error as exc:
            raise DistributedCollectorError("collector RNG slot footer is malformed") from exc
        if footer_magic != _RNG_COMMIT_MAGIC:
            return _RNGSlotInspection(
                slot_index,
                "uncommitted",
                attempted_counter,
                None,
                None,
                "commit footer is absent or torn",
            )
        committed_counter = int(footer_counter)
        try:
            record = self._decode_committed_record(
                header=header,
                slot_index=slot_index,
                encoded=encoded,
                committed_counter=committed_counter,
                committed_digest=footer_digest,
            )
        except DistributedCollectorError as exc:
            return _RNGSlotInspection(
                slot_index,
                "committed_corrupt",
                attempted_counter,
                committed_counter,
                None,
                str(exc),
            )
        return _RNGSlotInspection(
            slot_index,
            "committed",
            attempted_counter,
            committed_counter,
            record,
            None,
        )

    @staticmethod
    def _torn_inactive_slot(
        inspection: _RNGSlotInspection,
        current: _RNGJournalRecord,
    ) -> bool:
        expected_counter = current.sample_counter + 1
        expected_slot = (expected_counter - 1) % _RNG_JOURNAL_SLOT_COUNT
        if inspection.slot_index != expected_slot:
            return False
        if inspection.attempted_counter not in {None, expected_counter}:
            return False
        if inspection.status == "uncommitted":
            return True
        return (
            inspection.status == "committed_corrupt"
            and inspection.committed_counter is not None
            and inspection.committed_counter < current.sample_counter
            and inspection.attempted_counter == expected_counter
        )

    def _select_current_record(
        self, inspections: Sequence[_RNGSlotInspection]
    ) -> _RNGJournalRecord | None:
        valid = sorted(
            (
                inspection.record
                for inspection in inspections
                if inspection.status == "committed" and inspection.record is not None
            ),
            key=lambda record: record.sample_counter,
        )
        if not valid:
            if all(inspection.status == "empty" for inspection in inspections):
                return None
            raise DistributedCollectorError("collector RNG journal has no valid committed record")
        current = valid[-1]
        for inspection in inspections:
            if inspection.record is current or inspection.status == "empty":
                continue
            if inspection.status == "committed" and inspection.record is not None:
                continue
            if not self._torn_inactive_slot(inspection, current):
                detail = "" if inspection.error is None else f": {inspection.error}"
                raise DistributedCollectorError(
                    f"collector RNG committed/latest slot is corrupt{detail}"
                )
        if len(valid) == 2:
            previous, current = valid
            if (
                current.sample_counter != previous.sample_counter + 1
                or current.previous_record_sha256 != previous.record_sha256
            ):
                raise DistributedCollectorError("collector RNG journal record chain is broken")
        elif current.record_origin == "journal_v2" and current.sample_counter > 1:
            other = next(
                inspection
                for inspection in inspections
                if inspection.slot_index != current.slot_index
            )
            if other.status == "empty":
                raise DistributedCollectorError(
                    "collector RNG journal predecessor is unexpectedly absent"
                )
        return current

    def _load_journal(self) -> tuple[_RNGJournalHeader, _RNGJournalRecord | None]:
        try:
            with self.journal_path.open("rb", buffering=0) as handle:
                header = self._read_header(handle)
                inspections: list[_RNGSlotInspection] = []
                for slot_index in range(_RNG_JOURNAL_SLOT_COUNT):
                    offset = _RNG_JOURNAL_HEADER_BYTES + slot_index * _RNG_JOURNAL_SLOT_BYTES
                    handle.seek(offset)
                    inspections.append(
                        self._inspect_slot(
                            header=header,
                            slot_index=slot_index,
                            encoded=handle.read(_RNG_JOURNAL_SLOT_BYTES),
                        )
                    )
        except OSError as exc:
            raise DistributedCollectorError(f"could not load collector RNG journal: {exc}") from exc
        return header, self._select_current_record(inspections)

    def _create_journal(
        self,
        *,
        initial: _LegacyRNGState | None,
    ) -> tuple[_RNGJournalHeader, _RNGJournalRecord | None]:
        header = self._encode_header()
        image = bytearray(_RNG_JOURNAL_BYTES)
        image[:_RNG_JOURNAL_HEADER_BYTES] = header.encoded
        record: _RNGJournalRecord | None = None
        if initial is not None:
            previous_sha = initial.previous_state_file_sha256 or _ZERO_SHA256
            slot, record = self._encode_record(
                header=header,
                generator_state=initial.generator_state,
                sample_counter=initial.sample_counter,
                sample_monotonic_ns=initial.sample_monotonic_ns,
                persisted_unix_ns=initial.persisted_unix_ns,
                applied_actor=initial.applied_actor,
                previous_record_sha256=previous_sha,
                record_origin="legacy_v1",
                legacy_source_state_file_sha256=initial.state_file_sha256,
            )
            offset = _RNG_JOURNAL_HEADER_BYTES + record.slot_index * _RNG_JOURNAL_SLOT_BYTES
            image[offset : offset + _RNG_JOURNAL_SLOT_BYTES] = slot
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{COLLECTOR_RNG_JOURNAL}.", suffix=".tmp", dir=self.root
        )
        temporary = Path(temporary_name)
        try:
            file_handle = os.fdopen(descriptor, "r+b", buffering=0)
        except BaseException:
            os.close(descriptor)
            temporary.unlink(missing_ok=True)
            raise
        try:
            with file_handle as handle:
                self._write_all(handle, 0, image)
                os.fsync(handle.fileno())
            os.replace(temporary, self.journal_path)
            _fsync_directory(self.root)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return header, record

    def bootstrap_branch_rebind(
        self,
        *,
        generator_state: Any,
        sample_counter: int,
        applied_actor: ActorSnapshotMetadata,
        source_record_sha256: str,
        source_journal_sha256: str,
    ) -> CollectorRNGRestore:
        """Commit an exact, non-action-producing RNG handoff into a fresh branch journal.

        The record continues the source sample counter and generator state, chains to the
        source journal's final committed record, and deliberately rebinds actor provenance to
        the first actor snapshot in the new continuation identity. No random draw occurs.
        """

        if self.migration_kind in {
            QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND, QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
            CROSSQ_BRANCH_KIND,
        }:
            raise DistributedCollectorError("soft-return pair collector RNG rebind is unsupported")
        with self._lock:
            if self.read_only:
                raise DistributedCollectorError("read-only collector RNG store cannot rebind")
            if (
                self.journal_path.exists()
                or self.manifest_path.exists()
                or any(self.root.glob(f"{COLLECTOR_RNG_FILENAME_PREFIX}*.pt"))
            ):
                raise DistributedCollectorError(
                    "collector RNG branch rebind requires a fresh state directory"
                )
            counter = _integer(sample_counter, "branch RNG sample counter", minimum=1)
            previous_sha = _sha256(source_record_sha256, "source collector RNG record")
            source_journal_sha = _sha256(source_journal_sha256, "source collector RNG journal")
            if previous_sha == _ZERO_SHA256 or source_journal_sha == _ZERO_SHA256:
                raise DistributedCollectorError("source collector RNG evidence cannot be zero")
            if applied_actor.continuation_identity_sha256 != self.identity_sha256:
                raise DistributedCollectorError("branch RNG actor identity mismatch")
            torch = _torch()
            try:
                state = generator_state.detach().cpu().contiguous().clone()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                raise DistributedCollectorError("branch RNG state cannot be cloned") from exc
            state_sha = self._generator_state_sha256(torch, state)
            if state_sha != self.reference_state_sha256:
                raise DistributedCollectorError(
                    "branch RNG state differs from the migration reference state"
                )
            if self.migration_kind == REFERENCE_PENALTY_BRANCH_KIND:
                from tmrl_speedrun.qrsac_reference_penalty_migration import (
                    SOURCE_COLLECTOR_SAMPLES,
                    SOURCE_JOURNAL_SHA256,
                    SOURCE_RECORD_SHA256,
                )

                if (counter != SOURCE_COLLECTOR_SAMPLES or previous_sha != SOURCE_RECORD_SHA256
                        or source_journal_sha != SOURCE_JOURNAL_SHA256
                        or applied_actor.actor_revision != 0
                        or applied_actor.source_transition_id != 1280477
                        or applied_actor.source_training_updates != 1280445):
                    raise DistributedCollectorError("reference-penalty donor handoff pins drifted")
                _verify_reference_penalty_donor_state(state)
            if self.migration_kind == TARGET_TRUNCATION_BRANCH_KIND:
                from tmrl_speedrun.qrsac_target_truncation_migration import (
                    SOURCE_COLLECTOR_SAMPLES,
                    SOURCE_JOURNAL_SHA256,
                    SOURCE_RECORD_SHA256,
                )

                if (counter != SOURCE_COLLECTOR_SAMPLES or previous_sha != SOURCE_RECORD_SHA256
                        or source_journal_sha != SOURCE_JOURNAL_SHA256
                        or applied_actor.actor_revision != 0
                        or applied_actor.source_transition_id != 1280477
                        or applied_actor.source_training_updates != 1280445):
                    raise DistributedCollectorError("target-truncation donor handoff pins drifted")
                _verify_target_truncation_donor_state(state)
            if self.migration_kind == TARGET_ENTROPY_BRANCH_KIND:
                from tmrl_speedrun.qrsac_target_entropy_migration import (
                    SOURCE_COLLECTOR_SAMPLES,
                    SOURCE_ENVIRONMENT_STEPS,
                    SOURCE_JOURNAL_SHA256,
                    SOURCE_RECORD_SHA256,
                    SOURCE_TRAINING_UPDATES,
                )

                if (counter != SOURCE_COLLECTOR_SAMPLES or previous_sha != SOURCE_RECORD_SHA256
                        or source_journal_sha != SOURCE_JOURNAL_SHA256
                        or applied_actor.actor_revision != 0
                        or applied_actor.source_transition_id != SOURCE_ENVIRONMENT_STEPS
                        or applied_actor.source_training_updates != SOURCE_TRAINING_UPDATES):
                    raise DistributedCollectorError("target-entropy donor handoff pins drifted")
                _verify_target_entropy_donor_state(state)
            if self.migration_kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
                from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
                    SOURCE_COLLECTOR_SAMPLES,
                    SOURCE_ENVIRONMENT_STEPS,
                    SOURCE_JOURNAL_SHA256,
                    SOURCE_RECORD_SHA256,
                    SOURCE_TRAINING_UPDATES,
                )

                if (counter != SOURCE_COLLECTOR_SAMPLES or previous_sha != SOURCE_RECORD_SHA256
                        or source_journal_sha != SOURCE_JOURNAL_SHA256
                        or applied_actor.actor_revision != 0
                        or applied_actor.source_transition_id != SOURCE_ENVIRONMENT_STEPS
                        or applied_actor.source_training_updates != SOURCE_TRAINING_UPDATES):
                    raise DistributedCollectorError("FULL fixed-temperature donor pins drifted")
                _verify_full_state_fixed_source_temperature_donor_state(state)

            if self.migration_kind == CRITIC_LR_BRANCH_KIND:
                from tmrl_speedrun.qrsac_critic_lr_migration import (
                    SOURCE_COLLECTOR_SAMPLES,
                    SOURCE_ENVIRONMENT_STEPS,
                    SOURCE_JOURNAL_SHA256,
                    SOURCE_RECORD_SHA256,
                    SOURCE_TRAINING_UPDATES,
                )

                if (counter != SOURCE_COLLECTOR_SAMPLES or previous_sha != SOURCE_RECORD_SHA256
                        or source_journal_sha != SOURCE_JOURNAL_SHA256
                        or applied_actor.actor_revision != 0
                        or applied_actor.source_transition_id != SOURCE_ENVIRONMENT_STEPS
                        or applied_actor.source_training_updates != SOURCE_TRAINING_UPDATES):
                    raise DistributedCollectorError("critic-LR donor pins drifted")
                _verify_critic_lr_donor_state(state)

            header = self._encode_header()
            monotonic_ns = time.monotonic_ns()
            persisted_unix_ns = time.time_ns()
            slot, record = self._encode_record(
                header=header,
                generator_state=state,
                sample_counter=counter,
                sample_monotonic_ns=monotonic_ns,
                persisted_unix_ns=persisted_unix_ns,
                applied_actor=applied_actor,
                previous_record_sha256=previous_sha,
                record_origin="branch_rebind_v1",
                legacy_source_state_file_sha256=source_journal_sha,
            )
            image = bytearray(_RNG_JOURNAL_BYTES)
            image[:_RNG_JOURNAL_HEADER_BYTES] = header.encoded
            offset = _RNG_JOURNAL_HEADER_BYTES + record.slot_index * _RNG_JOURNAL_SLOT_BYTES
            image[offset : offset + _RNG_JOURNAL_SLOT_BYTES] = slot
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{COLLECTOR_RNG_JOURNAL}.", suffix=".tmp", dir=self.root
            )
            temporary = Path(temporary_name)
            try:
                file_handle = os.fdopen(descriptor, "r+b", buffering=0)
            except BaseException:
                os.close(descriptor)
                temporary.unlink(missing_ok=True)
                raise
            try:
                with file_handle as handle:
                    self._write_all(handle, 0, image)
                    os.fsync(handle.fileno())
                os.replace(temporary, self.journal_path)
                _fsync_directory(self.root)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            self._journal_header_sha256 = header.payload_sha256
            self._current_counter = counter
            self._current_record_sha256 = record.record_sha256
            return CollectorRNGRestore(
                sample_counter=counter,
                applied_actor=applied_actor,
                sample_monotonic_ns=monotonic_ns,
                persisted_unix_ns=persisted_unix_ns,
                state_file_sha256=record.record_sha256,
            )

    def _restore_legacy(self) -> _LegacyRNGState:
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DistributedCollectorError(
                f"could not read collector RNG manifest: {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise DistributedCollectorError("collector RNG manifest must be an object")
        _exact_keys(
            manifest,
            frozenset(
                {
                    "schema_version",
                    "kind",
                    "filename",
                    "file_sha256",
                    "file_bytes",
                    "sample_counter",
                    "state_value_sha256",
                    "migration_bundle_sha256",
                    "distributed_continuation_identity_sha256",
                    "parent_checkpoint_sha256",
                }
            ),
            "collector RNG manifest",
        )
        if (
            manifest["schema_version"] != COLLECTOR_RNG_SCHEMA_VERSION
            or manifest["kind"] != COLLECTOR_RNG_KIND
        ):
            raise DistributedCollectorError("collector RNG manifest schema/kind mismatch")
        counter = _integer(manifest["sample_counter"], "RNG sample counter", minimum=1)
        filename = manifest["filename"]
        expected_filename = f"{COLLECTOR_RNG_FILENAME_PREFIX}{counter:012d}.pt"
        if not isinstance(filename, str) or filename != expected_filename:
            raise DistributedCollectorError("collector RNG filename/counter mismatch")
        expected_file_sha = _sha256(manifest["file_sha256"], "collector RNG file")
        expected_bytes = _integer(manifest["file_bytes"], "collector RNG file bytes", minimum=1)
        expected_value_sha = _sha256(manifest["state_value_sha256"], "collector RNG value")
        for key, expected in (
            ("migration_bundle_sha256", self.bundle_sha256),
            ("distributed_continuation_identity_sha256", self.identity_sha256),
            ("parent_checkpoint_sha256", self.parent_sha256),
        ):
            if _sha256(manifest[key], key) != expected:
                raise DistributedCollectorError(f"collector RNG manifest {key} mismatch")
        state_path = self.root / filename
        observed_file_sha, observed_bytes = _sha256_file(state_path)
        if observed_file_sha != expected_file_sha or observed_bytes != expected_bytes:
            raise DistributedCollectorError("collector RNG generation file hash/size mismatch")
        torch = _torch()
        try:
            payload = torch.load(state_path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise DistributedCollectorError(
                f"could not load collector RNG generation: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise DistributedCollectorError("collector RNG generation root must be an object")
        _exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "kind",
                    "sample_counter",
                    "sample_monotonic_ns",
                    "persisted_unix_ns",
                    "applied_actor",
                    "generator_state",
                    "generator_state_sha256",
                    "previous_state_file_sha256",
                    "provenance",
                    "state_value_sha256",
                }
            ),
            "collector RNG generation",
        )
        value_sha = _sha256(payload["state_value_sha256"], "collector RNG value")
        value_core = {key: value for key, value in payload.items() if key != "state_value_sha256"}
        if value_sha != state_digest(value_core) or value_sha != expected_value_sha:
            raise DistributedCollectorError("collector RNG value digest mismatch")
        if (
            payload["schema_version"] != COLLECTOR_RNG_SCHEMA_VERSION
            or payload["kind"] != COLLECTOR_RNG_KIND
            or payload["sample_counter"] != counter
            or payload["provenance"] != self._provenance()
        ):
            raise DistributedCollectorError("collector RNG generation lineage mismatch")
        sample_monotonic_ns = _integer(
            payload["sample_monotonic_ns"], "sample_monotonic_ns", minimum=1
        )
        persisted_unix_ns = _integer(payload["persisted_unix_ns"], "persisted_unix_ns", minimum=1)
        actor_payload = payload["applied_actor"]
        if not isinstance(actor_payload, dict):
            raise DistributedCollectorError("collector RNG actor metadata must be an object")
        actor = ActorSnapshotMetadata.from_payload(actor_payload)
        if actor.continuation_identity_sha256 != self.identity_sha256:
            raise DistributedCollectorError("collector RNG actor identity mismatch")
        state = payload["generator_state"]
        observed_state_sha = self._generator_state_sha256(torch, state)
        if observed_state_sha != _sha256(
            payload["generator_state_sha256"], "collector generator state"
        ):
            raise DistributedCollectorError("collector generator state SHA-256 mismatch")
        previous = payload["previous_state_file_sha256"]
        if previous is not None:
            previous = _sha256(previous, "previous collector RNG generation")
        if (counter == 1) != (previous is None):
            raise DistributedCollectorError(
                "collector RNG previous-generation lineage is inconsistent"
            )
        try:
            probe = torch.Generator(device="cpu")
            probe.set_state(state.clone())
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise DistributedCollectorError("could not validate collector generator state") from exc
        return _LegacyRNGState(
            sample_counter=counter,
            sample_monotonic_ns=sample_monotonic_ns,
            persisted_unix_ns=persisted_unix_ns,
            applied_actor=actor,
            generator_state=state.clone(),
            previous_state_file_sha256=previous,
            state_file_sha256=expected_file_sha,
        )

    def restore_into(self, generator: Any) -> CollectorRNGRestore | None:
        with self._lock:
            if self.journal_path.exists():
                header, current = self._load_journal()
                if current is None and (
                    self.manifest_path.exists()
                    or any(self.root.glob(f"{COLLECTOR_RNG_FILENAME_PREFIX}*.pt"))
                ):
                    raise DistributedCollectorError(
                        "empty v2 RNG journal cannot fall back to legacy state"
                    )
            elif self.manifest_path.exists():
                if self.read_only:
                    raise DistributedCollectorError(
                        "read-only collector RNG inspection requires a v2 journal"
                    )
                legacy = self._restore_legacy()
                header, current = self._create_journal(initial=legacy)
                assert current is not None
            else:
                if any(self.root.glob(f"{COLLECTOR_RNG_FILENAME_PREFIX}*.pt")):
                    raise DistributedCollectorError(
                        "collector RNG generations exist without a committed manifest"
                    )
                self._journal_header_sha256 = None
                return None
            self._journal_header_sha256 = header.payload_sha256
            if current is None:
                self._current_counter = 0
                self._current_record_sha256 = None
                return None
            try:
                torch = _torch()
                probe = torch.Generator(device="cpu")
                probe.set_state(current.generator_state.clone())
                generator.set_state(current.generator_state.clone())
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                raise DistributedCollectorError(
                    "could not restore collector generator state"
                ) from exc
            self._current_counter = current.sample_counter
            self._current_record_sha256 = current.record_sha256
            return CollectorRNGRestore(
                sample_counter=current.sample_counter,
                applied_actor=current.applied_actor,
                sample_monotonic_ns=current.sample_monotonic_ns,
                persisted_unix_ns=current.persisted_unix_ns,
                state_file_sha256=current.record_sha256,
            )

    def _commit_slot(self, slot_index: int, encoded: bytes) -> None:
        offset = _RNG_JOURNAL_HEADER_BYTES + slot_index * _RNG_JOURNAL_SLOT_BYTES
        try:
            if self._journal_handle is None or self._journal_handle.closed:
                self._journal_handle = self.journal_path.open("r+b", buffering=0)
            handle = self._journal_handle
            header = self._read_header(handle)
            if header.payload_sha256 != self._journal_header_sha256:
                raise DistributedCollectorError("collector RNG journal header changed while open")
            self._write_all(handle, offset, encoded)
            os.fsync(handle.fileno())
        except OSError as exc:
            raise DistributedCollectorError(
                f"could not commit collector RNG journal: {exc}"
            ) from exc

    def persist(
        self,
        *,
        generator: Any,
        sample_counter: int,
        sample_monotonic_ns: int,
        applied_actor: ActorSnapshotMetadata,
    ) -> float:
        with self._lock:
            if self.read_only:
                raise DistributedCollectorError("read-only collector RNG store cannot persist")
            counter = _integer(sample_counter, "sample_counter", minimum=1)
            if counter != self._current_counter + 1:
                raise DistributedCollectorError("collector RNG sample counter is not exactly next")
            if applied_actor.continuation_identity_sha256 != self.identity_sha256:
                raise DistributedCollectorError("collector RNG actor identity mismatch")
            monotonic_ns = _integer(sample_monotonic_ns, "sample_monotonic_ns", minimum=1)
            torch = _torch()
            try:
                generator_state = generator.get_state().detach().cpu().clone()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                raise DistributedCollectorError(
                    "could not capture collector generator state"
                ) from exc
            self._generator_state_sha256(torch, generator_state)
            persisted_unix_ns = time.time_ns()
            if not self.journal_path.exists():
                if counter != 1 or self._current_record_sha256 is not None:
                    raise DistributedCollectorError("collector RNG journal disappeared")
                header, initial = self._create_journal(initial=None)
                assert initial is None
                self._journal_header_sha256 = header.payload_sha256
            elif self._journal_header_sha256 is None:
                raise DistributedCollectorError(
                    "existing collector RNG journal must be restored before sampling"
                )
            else:
                header = self._encode_header()
                if header.payload_sha256 != self._journal_header_sha256:
                    raise DistributedCollectorError("collector RNG journal provenance changed")
            previous_sha = self._current_record_sha256 or _ZERO_SHA256
            encoded, record = self._encode_record(
                header=header,
                generator_state=generator_state,
                sample_counter=counter,
                sample_monotonic_ns=monotonic_ns,
                persisted_unix_ns=persisted_unix_ns,
                applied_actor=applied_actor,
                previous_record_sha256=previous_sha,
                record_origin="journal_v2",
                legacy_source_state_file_sha256=None,
            )
            started = time.perf_counter_ns()
            self._commit_slot(record.slot_index, encoded)
            self._current_counter = counter
            self._current_record_sha256 = record.record_sha256
            return (time.perf_counter_ns() - started) / 1_000_000.0


@dataclass(frozen=True, slots=True)
class CollectorPolicySample:
    action: tuple[float, float, float]
    applied_actor: ActorSnapshotMetadata
    sample_index: int
    rng_fsync_latency_ms: float
    sample_monotonic_ns: int
    timing_ms: dict[str, float] = field(default_factory=dict)
    rng_reservation: RNGReservation | None = None
    rng_persistence_mode: str = "journal_v2"


@dataclass(frozen=True, slots=True)
class _ReservedSampleEvidence:
    reservation: RNGReservation
    sample_monotonic_ns: int
    applied_actor: ActorSnapshotMetadata
    observation: tuple[float, ...]
    action: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class _GroupedPolicyCommit:
    """Worker-owned receipt; its volatile sample prefix remains capacity-counted."""

    receipt: GroupedCommitReceipt
    evidence: tuple[_ReservedSampleEvidence, ...]


@dataclass(frozen=True, slots=True)
class DistributedCollectorPolicyMetrics:
    ready: bool
    healthy: bool
    failure_type: str | None
    sample_count: int
    actor_revision: int | None
    actor_source_transition_id: int | None
    actor_source_training_updates: int | None
    actor_apply_latency_ms: float | None
    last_rng_fsync_latency_ms: float | None
    required_actor_revision: int | None
    rng_persistence_mode: str = "journal_v2"
    rng_evidence_pending: int = 0
    rng_reservations_ready: int = 0


def _verify_reference_penalty_donor_state(state: Any) -> None:
    """New-kind-only canonical donor custody; no draw or provenance rewriting."""
    from tmrl_speedrun.qrsac_reference_penalty_migration import verify_source_collector_rng

    donor = verify_source_collector_rng()
    torch = _torch()
    if (not torch.is_tensor(state) or state.dtype != torch.uint8 or state.ndim != 1
            or not torch.equal(state.detach().cpu(), donor)):
        raise DistributedCollectorError("reference-penalty generator differs from committed donor")


def _verify_target_truncation_donor_state(state: Any) -> None:
    """Check the exact original committed donor without drawing or resealing it."""
    from tmrl_speedrun.qrsac_target_truncation_migration import verify_source_collector_rng

    donor = verify_source_collector_rng()
    torch = _torch()
    if (not torch.is_tensor(state) or state.dtype != torch.uint8 or state.ndim != 1
            or not torch.equal(state.detach().cpu(), donor)):
        raise DistributedCollectorError("target-truncation generator differs from committed donor")


def _verify_target_entropy_donor_state(state: Any) -> None:
    """Keep the advanced grouped c78 cursor, including its authenticated unlinked tail."""
    from tmrl_speedrun.qrsac_target_entropy_migration import verify_source_collector_rng

    donor = verify_source_collector_rng()
    torch = _torch()
    if (not torch.is_tensor(state) or state.dtype != torch.uint8 or state.ndim != 1
            or not torch.equal(state.detach().cpu(), donor)):
        raise DistributedCollectorError("target-entropy generator differs from committed donor")


def _verify_full_state_fixed_source_temperature_donor_state(state: Any) -> None:
    """Authenticate the advanced C78 cursor under the distinct FULL-fixed contract."""
    from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
        verify_source_collector_rng,
    )

    donor = verify_source_collector_rng()
    torch = _torch()
    if (not torch.is_tensor(state) or state.dtype != torch.uint8 or state.ndim != 1
            or not torch.equal(state.detach().cpu(), donor)):
        raise DistributedCollectorError(
            "FULL fixed-temperature generator differs from committed donor"
        )


def _verify_critic_lr_donor_state(state: Any) -> None:
    """Authenticate the advanced 397b cursor under the distinct critic-LR contract."""
    from tmrl_speedrun.qrsac_critic_lr_migration import (
        verify_source_collector_rng,
    )

    donor = verify_source_collector_rng()
    torch = _torch()
    if (not torch.is_tensor(state) or state.dtype != torch.uint8 or state.ndim != 1
            or not torch.equal(state.detach().cpu(), donor)):
        raise DistributedCollectorError(
            "critic-LR generator differs from committed donor"
        )


class DistributedCollectorPolicy:
    """Own the CPU actors and independently checkpointed collector action RNG."""

    RNG_CUSTODY_PROVENANCE_HOOK_VERSION: Final = 1

    def __init__(
        self,
        *,
        config: ProjectConfig,
        bundle: DistributedMigrationBundle,
        bundle_sha256: str,
        observation_dim: int,
        rng_root: str | Path,
        read_only_rng: bool = False,
    ) -> None:
        from tmrl_speedrun.distributed_learner import (
            _require_temperature_control_branch,
            require_crossq_fresh_start,
        )

        _require_temperature_control_branch(config, bundle)
        require_crossq_fresh_start(config, bundle)
        if bundle.kind in {
            QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND, QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        }:
            from tmrl_speedrun.distributed_learner import require_soft_return_pair_fresh_start

            require_soft_return_pair_fresh_start(bundle)
        self.config = config
        self.bundle = bundle
        self.bundle_sha256 = _sha256(bundle_sha256, "migration bundle")
        self.observation_dim = _integer(observation_dim, "observation_dim", minimum=1)
        self.identity_sha256 = _sha256(
            bundle.distributed_continuation_identity["sha256"], "distributed identity"
        )
        self.parent_sha256 = _sha256(
            bundle.provenance["parent_checkpoint_sha256"], "parent checkpoint"
        )
        self.torch = _torch()
        self.actors = DoubleBufferedCPUActor(
            config=config,
            observation_dim=self.observation_dim,
            continuation_identity_sha256=self.identity_sha256,
        )
        self.generator = self.torch.Generator(device="cpu")
        apply_collector_action_rng(bundle, self.generator)
        stream = bundle.collector_action_rng
        self.rng_store = CollectorRNGStateStore(
            rng_root,
            bundle_sha256=self.bundle_sha256,
            identity_sha256=self.identity_sha256,
            parent_checkpoint_sha256=self.parent_sha256,
            rng_derivation_sha256=stream.derivation_sha256,
            rng_reference_state_sha256=stream.reference_cpu_state_sha256,
            rng_target_state_semantics=stream.target_state_semantics,
            migration_kind=bundle.kind,
            read_only=read_only_rng,
        )
        restored = self.rng_store.restore_into(self.generator)
        if bundle.kind in {
            QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND, QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        } and restored is not None:
            raise DistributedCollectorError("soft-return pair collector RNG resume is unsupported")
        if bundle.kind == CROSSQ_BRANCH_KIND and restored is not None:
            raise DistributedCollectorError("CrossQ pilot collector RNG resume is unsupported")
        if (bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND
                and restored is not None):
            raise DistributedCollectorError(
                "FULL fixed-temperature needs a fresh transport namespace"
            )
        if bundle.kind == CRITIC_LR_BRANCH_KIND and restored is not None:
            raise DistributedCollectorError("critic-LR needs a fresh transport namespace")
        self._restored_rng = restored
        self._branch_rebind: dict[str, Any] | None = None
        if restored is None and bundle.kind in {
            SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND, REFERENCE_PENALTY_BRANCH_KIND,
            CRITIC_LR_BRANCH_KIND,
            TARGET_TRUNCATION_BRANCH_KIND,
            TARGET_ENTROPY_BRANCH_KIND,
            QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        }:
            branch = bundle.provenance.get("branch")
            rng_preservation = (
                None if not isinstance(branch, dict) else branch.get("rng_preservation")
            )
            if not isinstance(rng_preservation, dict):
                raise DistributedCollectorError("guard-tuning RNG preservation is missing")
            self._sample_counter = _integer(
                rng_preservation.get("source_collector_rng_sample_count"),
                "source collector RNG sample count",
                minimum=1,
            )
            self._branch_rebind = copy.deepcopy(rng_preservation)
            if bundle.kind == REFERENCE_PENALTY_BRANCH_KIND:
                _verify_reference_penalty_donor_state(self.generator.get_state())
            if bundle.kind == CRITIC_LR_BRANCH_KIND:
                _verify_critic_lr_donor_state(self.generator.get_state())
            if bundle.kind == TARGET_TRUNCATION_BRANCH_KIND:
                _verify_target_truncation_donor_state(self.generator.get_state())
            if bundle.kind == TARGET_ENTROPY_BRANCH_KIND:
                _verify_target_entropy_donor_state(self.generator.get_state())
            if bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
                _verify_full_state_fixed_source_temperature_donor_state(self.generator.get_state())
        else:
            self._sample_counter = 0 if restored is None else restored.sample_counter
        self._required_actor = None if restored is None else restored.applied_actor
        self._last_rng_fsync_ms: float | None = None
        self._fatal_error: BaseException | None = None
        self._lock = threading.RLock()

        self._reserved_store: Any = None
        self._reservations: AsyncRNGReservations | None = None
        self._rng_evidence: deque[_ReservedSampleEvidence] = deque()
        self._rng_evidence_lock = threading.Lock()
        self._rng_evidence_capacity = 0
        self._rng_writer_error: BaseException | None = None
        self._rng_final: dict[str, Any] | None = None
        self._rng_closed = False
        self._rng_persistence_mode = "journal_v2"
        self._rng_group_inflight: _GroupedPolicyCommit | None = None
        self._soft_return_pair_custody_declaration: dict[str, Any] | None = None
        self._soft_return_pair_custody_max_bytes: int | None = None
        self._full_state_fixed_temperature_custody_declaration: dict[str, Any] | None = None
        self._full_state_fixed_temperature_custody_max_bytes: int | None = None
        self._critic_lr_custody_declaration: dict[str, Any] | None = None
        self._critic_lr_custody_max_bytes: int | None = None
        self._crossq_custody_declaration: dict[str, Any] | None = None
        self._crossq_custody_max_bytes: int | None = None

    @property
    def reserved_rng_enabled(self) -> bool:
        return self._reservations is not None

    def enable_reserved_rng(
        self, root: str | Path, *, initial_transition_id: int,
        initial_transition_sha256: str, block_size: int = 16, capacity: int = 128,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        """Startup-only switch; historical journals are not reinterpreted as reservations."""
        if self.bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
            raise DistributedCollectorError("FULL fixed-temperature requires typed grouped custody")
        if self.bundle.kind == CRITIC_LR_BRANCH_KIND:
            raise DistributedCollectorError("critic-LR requires typed grouped custody")
        if self.bundle.kind == CROSSQ_BRANCH_KIND:
            raise DistributedCollectorError("CrossQ requires typed grouped custody")
        self._enable_rng_reservations(
            root, initial_transition_id=initial_transition_id,
            initial_transition_sha256=initial_transition_sha256,
            block_size=block_size, capacity=capacity, max_bytes=max_bytes, grouped=False,
        )

    def enable_grouped_rng(
        self, root: str | Path, *, initial_transition_id: int,
        initial_transition_sha256: str, block_size: int = 16, capacity: int = 128,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        """Explicit fresh physical-v2 storage; never reopen or reinterpret v1 custody."""
        if self.bundle.kind == CROSSQ_BRANCH_KIND:
            if (self._crossq_custody_declaration is None or self._crossq_custody_max_bytes is None
                    or type(max_bytes) is not int or max_bytes != 512 * 1024 * 1024
                    or type(initial_transition_id) is not int or initial_transition_id != 0
                    or initial_transition_sha256 != _ZERO_SHA256):
                raise DistributedCollectorError("CrossQ needs typed fresh ZERO grouped custody")
            max_bytes = self._crossq_custody_max_bytes
        if self.bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
            from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
                SOURCE_ENVIRONMENT_STEPS,
                SOURCE_TRANSITION_SHA256,
            )

            if (self._full_state_fixed_temperature_custody_declaration is None
                    or self._full_state_fixed_temperature_custody_max_bytes is None):
                raise DistributedCollectorError(
                    "FULL fixed-temperature custody needs its typed dose"
                )
            if type(max_bytes) is not int or max_bytes != 512 * 1024 * 1024:
                raise DistributedCollectorError(
                    "FULL fixed-temperature cannot override its typed cap"
                )
            if (type(initial_transition_id) is not int
                    or initial_transition_id != SOURCE_ENVIRONMENT_STEPS
                    or initial_transition_sha256 != SOURCE_TRANSITION_SHA256):
                raise DistributedCollectorError(
                    "FULL fixed-temperature source chain boundary drifted"
                )
            max_bytes = self._full_state_fixed_temperature_custody_max_bytes

        if self.bundle.kind == CRITIC_LR_BRANCH_KIND:
            from tmrl_speedrun.qrsac_critic_lr_migration import (
                SOURCE_ENVIRONMENT_STEPS,
                SOURCE_TRANSITION_SHA256,
            )

            if (self._critic_lr_custody_declaration is None
                    or self._critic_lr_custody_max_bytes is None):
                raise DistributedCollectorError(
                    "critic-LR custody needs its typed dose"
                )
            if type(max_bytes) is not int or max_bytes != 512 * 1024 * 1024:
                raise DistributedCollectorError(
                    "critic-LR cannot override its typed cap"
                )
            if (type(initial_transition_id) is not int
                    or initial_transition_id != SOURCE_ENVIRONMENT_STEPS
                    or initial_transition_sha256 != SOURCE_TRANSITION_SHA256):
                raise DistributedCollectorError(
                    "critic-LR source chain boundary drifted"
                )
            max_bytes = self._critic_lr_custody_max_bytes
        if self.bundle.kind in {
            QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND, QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        }:
            if (self._soft_return_pair_custody_declaration is None
                    or self._soft_return_pair_custody_max_bytes is None):
                raise DistributedCollectorError(
                    "soft-return grouped custody requires its typed dose"
                )
            if type(max_bytes) is not int or max_bytes != 512 * 1024 * 1024:
                raise DistributedCollectorError("soft-return custody cannot override its typed cap")
            max_bytes = self._soft_return_pair_custody_max_bytes
        if type(capacity) is not int or not 1 <= capacity <= 128:
            raise DistributedCollectorError("grouped RNG capacity must be between 1 and 128")
        self._enable_rng_reservations(
            root, initial_transition_id=initial_transition_id,
            initial_transition_sha256=initial_transition_sha256,
            block_size=block_size, capacity=capacity, max_bytes=max_bytes, grouped=True,
        )

    def configure_soft_return_pair_custody(
        self, *, steps: int, declaration: dict[str, Any],
    ) -> None:
        """Bind a fresh typed dose once, before reservations or action draws exist."""

        if self.bundle.kind != QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND:
            raise DistributedCollectorError("typed soft-return custody cannot alter an old branch")
        self._configure_fresh_objective_custody(steps=steps, declaration=declaration)


    def configure_crossq_custody(self, *, steps: int, declaration: dict[str, Any]) -> None:
        """Admit only a fresh CrossQ dose before reservations, actions or donor rebinding."""
        from tmrl_speedrun.crossq_validation import crossq_declaration, grouped_custody_max_bytes

        if self.bundle.kind != CROSSQ_BRANCH_KIND:
            raise DistributedCollectorError("CrossQ custody requires its distinct migration")
        expected = crossq_declaration(self.config, steps=steps)
        with self._lock:
            if (type(declaration) is not dict or declaration != expected
                    or self._crossq_custody_declaration is not None
                    or self._sample_counter != 0 or self._restored_rng is not None
                    or self._branch_rebind is not None or self._reservations is not None
                    or self._reserved_store is not None or self._rng_closed):
                raise DistributedCollectorError("CrossQ needs its exact fresh typed declaration")
            self._crossq_custody_declaration = copy.deepcopy(expected)
            self._crossq_custody_max_bytes = grouped_custody_max_bytes(steps)

    def configure_fixed_source_temperature_custody(
        self, *, steps: int, declaration: dict[str, Any],
    ) -> None:
        """Bind the fixed-temperature pilot before any RNG reservation or action draw."""
        if self.bundle.kind != QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
            raise DistributedCollectorError("typed fixed-temperature custody requires its branch")
        self._configure_fresh_objective_custody(steps=steps, declaration=declaration)

    def configure_full_state_fixed_source_temperature_custody(
        self, *, steps: int, declaration: dict[str, Any],
    ) -> None:
        """Bind one typed dose without resetting the inherited sampled RNG cursor."""
        if self.bundle.kind != QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
            raise DistributedCollectorError(
                "FULL fixed-temperature custody requires its exact branch"
            )
        from tmrl_speedrun.full_state_fixed_source_temperature_validation import (
            full_state_fixed_source_temperature_declaration,
            grouped_custody_max_bytes,
        )
        from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
            SOURCE_COLLECTOR_SAMPLES,
            SOURCE_JOURNAL_SHA256,
            SOURCE_RECORD_SHA256,
        )

        expected = full_state_fixed_source_temperature_declaration(self.config, steps=steps)
        maximum = grouped_custody_max_bytes(steps)
        with self._lock:
            rebind = self._branch_rebind
            if (type(declaration) is not dict or declaration != expected
                    or self._full_state_fixed_temperature_custody_declaration is not None
                    or self._sample_counter != SOURCE_COLLECTOR_SAMPLES
                    or self._restored_rng is not None or not isinstance(rebind, dict)
                    or rebind.get("source_collector_rng_sample_count") != SOURCE_COLLECTOR_SAMPLES
                    or rebind.get("source_collector_rng_record_sha256") != SOURCE_RECORD_SHA256
                    or rebind.get("source_collector_rng_journal_sha256") != SOURCE_JOURNAL_SHA256
                    or self._reservations is not None or self._reserved_store is not None
                    or self._rng_closed):
                raise DistributedCollectorError(
                    "FULL fixed-temperature needs its exact donor declaration"
                )
            _verify_full_state_fixed_source_temperature_donor_state(self.generator.get_state())
            self._full_state_fixed_temperature_custody_declaration = copy.deepcopy(expected)
            self._full_state_fixed_temperature_custody_max_bytes = maximum


    def configure_critic_lr_custody(
        self, *, steps: int, declaration: dict[str, Any],
    ) -> None:
        """Bind one typed dose without resetting the inherited sampled RNG cursor."""
        if self.bundle.kind != CRITIC_LR_BRANCH_KIND:
            raise DistributedCollectorError(
                "critic-LR custody requires its exact branch"
            )
        from tmrl_speedrun.critic_lr_validation import (
            critic_lr_declaration,
            grouped_custody_max_bytes,
        )
        from tmrl_speedrun.qrsac_critic_lr_migration import (
            SOURCE_COLLECTOR_SAMPLES,
            SOURCE_JOURNAL_SHA256,
            SOURCE_RECORD_SHA256,
        )

        expected = critic_lr_declaration(self.config, steps=steps)
        maximum = grouped_custody_max_bytes(steps)
        with self._lock:
            rebind = self._branch_rebind
            if (type(declaration) is not dict or declaration != expected
                    or self._critic_lr_custody_declaration is not None
                    or self._sample_counter != SOURCE_COLLECTOR_SAMPLES
                    or self._restored_rng is not None or not isinstance(rebind, dict)
                    or rebind.get("source_collector_rng_sample_count") != SOURCE_COLLECTOR_SAMPLES
                    or rebind.get("source_collector_rng_record_sha256") != SOURCE_RECORD_SHA256
                    or rebind.get("source_collector_rng_journal_sha256") != SOURCE_JOURNAL_SHA256
                    or self._reservations is not None or self._reserved_store is not None
                    or self._rng_closed):
                raise DistributedCollectorError(
                    "critic-LR needs its exact donor declaration"
                )
            _verify_critic_lr_donor_state(self.generator.get_state())
            self._critic_lr_custody_declaration = copy.deepcopy(expected)
            self._critic_lr_custody_max_bytes = maximum

    def _configure_fresh_objective_custody(
        self, *, steps: int, declaration: dict[str, Any],
    ) -> None:
        if self.bundle.kind == QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
            from tmrl_speedrun.fixed_source_temperature_validation import (
                fixed_source_temperature_declaration,
                grouped_custody_max_bytes,
            )
            expected = fixed_source_temperature_declaration(self.config, steps=steps)
            maximum = grouped_custody_max_bytes(steps)
        elif self.bundle.kind == QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND:
            from tmrl_speedrun.soft_return_pair_validation import (
                grouped_custody_max_bytes,
                soft_return_pair_declaration,
            )
            expected = soft_return_pair_declaration(self.config, steps=steps)
            maximum = grouped_custody_max_bytes(steps)
        else:
            raise DistributedCollectorError("fresh custody cannot alter another branch")
        with self._lock:
            if (type(declaration) is not dict or declaration != expected
                    or self._soft_return_pair_custody_declaration is not None
                    or self._sample_counter != 0 or self._restored_rng is not None
                    or self._branch_rebind is not None or self._reservations is not None
                    or self._reserved_store is not None or self._rng_closed):
                raise DistributedCollectorError(
                    "soft-return custody needs its exact fresh declaration"
                )
            self._soft_return_pair_custody_declaration = copy.deepcopy(expected)
            self._soft_return_pair_custody_max_bytes = maximum

    def _rng_custody_provenance(self) -> dict[str, Any]:
        """Historical default content; only a separately admitted subclass overrides it."""
        result: dict[str, Any] = {
            "bundle_sha256": self.bundle_sha256,
            "parent_checkpoint_sha256": self.parent_sha256,
            "torch_version": str(self.torch.__version__),
            "sampler": "portable_qrsac_joint_residual_v1_batch1_float32_cpu",
            "observation_dim": self.observation_dim,
            "legacy_bootstrap_only": True,
        }
        if self.bundle.kind == CROSSQ_BRANCH_KIND:
            declaration = self._crossq_custody_declaration
            if declaration is None:
                raise DistributedCollectorError("CrossQ custody declaration is absent")
            result["sampler"] = "portable_hybrid_crossq_joint_residual_v1_batch1_float32_cpu"
            result["legacy_bootstrap_only"] = False
            result["crossq_validation"] = copy.deepcopy(declaration)
        if self.bundle.kind in {
            QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND, QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        }:
            declaration = self._soft_return_pair_custody_declaration
            if declaration is None:
                raise DistributedCollectorError("soft-return custody declaration is absent")
            result["legacy_bootstrap_only"] = False
            key = ("fixed_source_temperature_validation" if self.bundle.kind
                   == QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND else "soft_return_pair_validation")
            result[key] = copy.deepcopy(declaration)
        if self.bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
            full_declaration = self._full_state_fixed_temperature_custody_declaration
            if full_declaration is None:
                raise DistributedCollectorError(
                    "FULL fixed-temperature custody declaration is absent"
                )
            result["legacy_bootstrap_only"] = False
            result["full_state_fixed_source_temperature_validation"] = copy.deepcopy(
                full_declaration
            )

        if self.bundle.kind == CRITIC_LR_BRANCH_KIND:
            full_declaration = self._critic_lr_custody_declaration
            if full_declaration is None:
                raise DistributedCollectorError(
                    "critic-LR custody declaration is absent"
                )
            result["legacy_bootstrap_only"] = False
            result["critic_lr_validation"] = copy.deepcopy(
                full_declaration
            )
        return result

    def _enable_rng_reservations(
        self, root: str | Path, *, initial_transition_id: int,
        initial_transition_sha256: str, block_size: int, capacity: int,
        max_bytes: int, grouped: bool,
    ) -> None:
        from tmrl_speedrun.rng_reservation_store import ReservedRNGStore

        with self._lock:
            self.ensure_ready()
            if self._reservations is not None or self._reserved_store is not None:
                raise DistributedCollectorError("reserved RNG is already configured")
            algorithm = self.config.algorithm
            if (self.rng_store.read_only or self.observation_dim != 106
                    or algorithm.name not in {"qrsac", "hybrid_crossq_v1"}
                    or ((algorithm.name == "hybrid_crossq_v1")
                        != (self.bundle.kind == CROSSQ_BRANCH_KIND))
                    or algorithm.hidden_sizes != (64, 64)
                    or algorithm.pedal_modes != 4
                    or algorithm.hybrid_mode_distribution != "joint_residual_v1"
                    or algorithm.actor_log_probability_semantics != "stable_pretanh_v2"
                    or str(self.torch.__version__) != "2.9.1+cpu"):
                raise DistributedCollectorError("reserved RNG sampler contract is not verified")
            self._rng_evidence_capacity = _integer(capacity, "RNG capacity", minimum=1)
            _integer(block_size, "RNG block size", minimum=1)
            if block_size > capacity:
                raise DistributedCollectorError("RNG block size exceeds capacity")
            with self.actors._swap_lock:
                assert self.actors._active_index is not None
                # Private immutable dummy actor; updates to the live actor cannot race
                # with reservation generation. Use the exact production sampler calls.
                dummy = copy.deepcopy(self.actors._slots[self.actors._active_index]).eval()
            if any(p.dtype != self.torch.float32 or p.device.type != "cpu"
                   for p in dummy.parameters()):
                raise DistributedCollectorError("reserved RNG requires float32 CPU actor")
            initial_state = self._generator_bytes()
            store_type: Any = ReservedRNGStore
            mode = "reserved_rng_v1"
            marker = "reserved-rng-v1-active.json"
            if grouped:
                from tmrl_speedrun.grouped_rng_store import GroupedRNGStore

                store_type = GroupedRNGStore
                mode = GROUPED_RNG_PERSISTENCE_MODE
                marker = "grouped-rng-v2-active.json"
            store = store_type.create(
                root, identity_sha256=self.identity_sha256, initial_state=initial_state,
                initial_sample_counter=self._sample_counter,
                initial_transition_id=initial_transition_id,
                initial_transition_sha256=initial_transition_sha256,
                provenance=self._rng_custody_provenance(), max_bytes=max_bytes,
            )
            # Unknown-artifact rejection in the old RNG reader prevents it from
            # treating the unchanged v2 bootstrap as the final state of this run.
            atomic_json(self.rng_store.root / marker, {
                "schema_version": 2 if grouped else 1, "kind": mode,
                "identity_sha256": self.identity_sha256,
                "custody_root": str(Path(root).resolve()),
                "legacy_v2_is_final_state": False,
            })
            self._reserved_store = store
            self._rng_persistence_mode = mode
            observation = self.torch.zeros((1, self.observation_dim), dtype=self.torch.float32)

            def advance(encoded: bytes) -> bytes:
                generator = self.torch.Generator(device="cpu")
                generator.set_state(self.torch.from_numpy(
                    np.frombuffer(encoded, dtype=np.uint8).copy(),
                ))
                with self.torch.inference_mode():
                    dummy.sample(observation, generator=generator, deterministic=False)
                return bytes(generator.get_state().numpy().tobytes())

            self._reservations = AsyncRNGReservations(
                identity_sha256=self.identity_sha256, initial_state=initial_state,
                next_reservation_index=self._sample_counter + 1,
                advance=advance, commit=store.commit_block,
                block_size=block_size, capacity=capacity,
            )

    def _generator_bytes(self) -> bytes:
        return bytes(self.generator.get_state().cpu().numpy().tobytes())

    def wait_rng_ready(self, timeout_s: float) -> bool:
        if self._reservations is not None:
            self._reservations.wait_ready(timeout=timeout_s)
        self.ensure_healthy()
        return True

    def flush_rng_samples(self) -> None:
        """Single WAL-worker only. Never hold a policy/control lock during disk I/O."""
        if self._reserved_store is None:
            return
        if self._rng_persistence_mode == GROUPED_RNG_PERSISTENCE_MODE:
            commit = self.commit_grouped_rng(())
            if commit is not None:
                self.acknowledge_grouped_rng(commit)
            return
        try:
            # Drain a bounded snapshot, not an indefinitely advancing producer tail.
            with self._rng_evidence_lock:
                pending = len(self._rng_evidence)
            for _ in range(pending):
                with self._rng_evidence_lock:
                    if not self._rng_evidence:
                        return
                    evidence = self._rng_evidence[0]
                self._reserved_store.append_sample(
                    reservation=evidence.reservation,
                    sample_monotonic_ns=evidence.sample_monotonic_ns,
                    applied_actor=evidence.applied_actor,
                    observation=evidence.observation, action=evidence.action,
                )
                with self._rng_evidence_lock:
                    self._rng_evidence.popleft()
        except BaseException as exc:
            self._rng_writer_error = exc
            raise

    def bind_rng_transition(
        self, sample: CollectorPolicySample, transition: TransitionRecord,
    ) -> None:
        if self._reserved_store is None:
            raise DistributedCollectorError("no reserved RNG store for transition binding")
        if self._rng_persistence_mode == GROUPED_RNG_PERSISTENCE_MODE:
            raise DistributedCollectorError("grouped RNG requires the grouped WAL barrier")
        try:
            if sample.rng_reservation is None:
                raise DistributedCollectorError("reserved RNG transition has no reservation")
            self.flush_rng_samples()
            self._reserved_store.bind_transition(sample.sample_index, transition)
        except BaseException as exc:
            self._rng_writer_error = exc
            raise

    def commit_grouped_rng(
        self, bindings: Sequence[tuple[CollectorPolicySample, TransitionRecord]],
    ) -> _GroupedPolicyCommit | None:
        """Worker-only custody barrier, before WAL; keep the sample prefix in flight."""
        from tmrl_speedrun.grouped_rng_store import GroupedBindingInput, GroupedSampleInput

        try:
            self.ensure_healthy()
            if self._rng_persistence_mode != GROUPED_RNG_PERSISTENCE_MODE:
                raise DistributedCollectorError("grouped RNG is not configured")
            if self._rng_group_inflight is not None:
                raise DistributedCollectorError("grouped RNG commit is already in flight")
            if len(bindings) > 8:
                raise DistributedCollectorError("grouped RNG binding limit exceeded")
            with self._rng_evidence_lock:
                evidence = tuple(self._rng_evidence)
            if len(evidence) > 128:
                raise DistributedCollectorError("grouped RNG sample limit exceeded")
            if not evidence and not bindings:
                return None
            for sample, _ in bindings:
                if (sample.rng_reservation is None
                        or sample.rng_persistence_mode != GROUPED_RNG_PERSISTENCE_MODE):
                    raise DistributedCollectorError("grouped binding requires its exact sample")
            receipt = self._reserved_store.commit_group(
                tuple(GroupedSampleInput(
                    reservation=item.reservation, sample_monotonic_ns=item.sample_monotonic_ns,
                    applied_actor=item.applied_actor, observation=item.observation,
                    action=item.action,
                ) for item in evidence),
                tuple(GroupedBindingInput(sample.sample_index, transition)
                      for sample, transition in bindings),
            )
            commit = _GroupedPolicyCommit(receipt=receipt, evidence=evidence)
            self._rng_group_inflight = commit
            return commit
        except BaseException as exc:
            self._rng_writer_error = exc
            raise

    def acknowledge_grouped_rng(self, commit: _GroupedPolicyCommit) -> None:
        """Release capacity only after all barriers required by this group succeeded."""
        try:
            self.ensure_healthy()
            if self._rng_group_inflight is not commit:
                raise DistributedCollectorError("grouped RNG receipt is not the in-flight commit")
            with self._rng_evidence_lock:
                for evidence in commit.evidence:
                    if not self._rng_evidence or self._rng_evidence[0] is not evidence:
                        raise DistributedCollectorError("grouped RNG evidence prefix changed")
                    self._rng_evidence.popleft()
            self._rng_group_inflight = None
        except BaseException as exc:
            self._rng_writer_error = exc
            raise

    def grouped_samples_due(self, *, now_ns: int) -> bool:
        """Memory-only coalescing check. It never acknowledges or persists a draw."""
        with self._rng_evidence_lock:
            return bool(self._rng_evidence) and (
                len(self._rng_evidence) >= 128
                or now_ns - self._rng_evidence[0].sample_monotonic_ns >= _GROUPED_COALESCE_NS
            )

    def close_reserved_rng(
        self, *, transition_id: int, transition_sha256: str, timeout_s: float,
    ) -> dict[str, Any] | None:
        if self._reservations is None:
            return None
        deadline = time.monotonic() + _positive_float(timeout_s, "RNG close timeout")
        try:
            self.ensure_healthy()
            self._rng_closed = True
            self._reservations.close(timeout=timeout_s)
            self.flush_rng_samples()
            self.ensure_healthy()
            if time.monotonic() >= deadline:
                raise DistributedCollectorError("RNG custody flush exceeded close deadline")
            final = self._reserved_store.finalize(
                sample_counter=self._sample_counter, generator_state=self._generator_bytes(),
                transition_id=transition_id, transition_sha256=transition_sha256,
            )
            if time.monotonic() >= deadline:
                # The store alone proves sample custody, not a timely clean training
                # shutdown. Never publish a clean runtime result after this deadline.
                raise DistributedCollectorError("RNG final custody exceeded close deadline")
            self._rng_final = {
                key: (value.to_payload() if isinstance(value, ActorSnapshotMetadata) else value)
                for key, value in final.items() if key != "generator_state"
            }
            return self._rng_final
        except BaseException as exc:
            self._rng_writer_error = exc
            raise

    def reserved_rng_final(self) -> dict[str, Any] | None:
        """Memory-only runtime publication; no stale v2 final-state claim."""
        return copy.deepcopy(self._rng_final)

    def abort_reserved_rng(self, timeout_s: float) -> None:
        """Neutral/failure cleanup never seals failed custody as a clean final."""
        self._rng_closed = True
        if self._reservations is not None:
            try:
                self._reservations.close(timeout=timeout_s)
            except BaseException as exc:
                self._rng_writer_error = exc
                raise

    @classmethod
    def from_migration(
        cls,
        *,
        config: ProjectConfig,
        migration_bundle_path: str | Path,
        expected_parent_sha256: str,
        expected_distributed_identity_sha256: str,
        observation_dim: int,
        rng_root: str | Path,
        read_only_rng: bool = False,
    ) -> Self:
        if config.algorithm.device != "cuda:0":
            raise DistributedCollectorError("distributed collector config device must be cuda:0")
        source = Path(migration_bundle_path).expanduser().resolve()
        before_sha, _ = _sha256_file(source)
        bundle = load_migration_bundle(
            source,
            expected_parent_sha256=expected_parent_sha256,
            expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        )
        after_sha, _ = _sha256_file(source)
        if before_sha != after_sha:
            raise DistributedCollectorError("migration bundle changed while loading")
        identity = _continuation_identity(config, observation_dim=observation_dim)
        if identity != bundle.distributed_continuation_identity:
            raise DistributedCollectorError(
                "collector runtime config/map/schema identity differs from migration"
            )
        if bundle.distributed_continuation_identity.get("action_dim") != ACTION_DIM:
            raise DistributedCollectorError("collector migration action dimension mismatch")
        return cls(
            config=config,
            bundle=bundle,
            bundle_sha256=after_sha,
            observation_dim=observation_dim,
            rng_root=rng_root,
            read_only_rng=read_only_rng,
        )

    @property
    def restored_rng(self) -> CollectorRNGRestore | None:
        """Return immutable metadata for the committed state restored at construction."""

        return self._restored_rng

    def ensure_healthy(self) -> None:
        with self._lock:
            error = self._fatal_error
        error = error or self._rng_writer_error
        if self._reservations is not None:
            reservation_error = self._reservations.snapshot().failure
            if reservation_error is not None and error is None:
                error = DistributedCollectorError(reservation_error)
        if error is not None:
            raise DistributedCollectorError(
                f"collector policy is unhealthy after {type(error).__name__}"
            ) from error

    def ensure_ready(self) -> None:
        self.ensure_healthy()
        if self._branch_rebind is not None:
            raise CollectorNotReady("collector RNG branch rebind awaits the new actor")
        metrics = self.actors.metrics()
        if not metrics.ready:
            raise CollectorNotReady("collector has not received a validated actor snapshot")
        required = self._required_actor
        if required is not None:
            assert metrics.actor_revision is not None
            if metrics.actor_revision < required.actor_revision:
                raise CollectorNotReady("collector actor is older than restored RNG provenance")

    def apply_actor(self, metadata: ActorSnapshotMetadata, payload: bytes) -> bool:
        with self._lock:
            self.ensure_healthy()
            required = self._required_actor
            if required is not None:
                if metadata.actor_revision < required.actor_revision:
                    raise DistributedCollectorError(
                        "received actor predates restored RNG provenance"
                    )
                if metadata.actor_revision == required.actor_revision and metadata != required:
                    raise DistributedCollectorError(
                        "restored actor revision has different payload or metadata"
                    )
            rebind = self._branch_rebind
            if rebind is not None and self.bundle.kind == REFERENCE_PENALTY_BRANCH_KIND:
                if (metadata.actor_revision != 0
                        or metadata.source_transition_id != 1280477
                        or metadata.source_training_updates != 1280445):
                    raise DistributedCollectorError(
                        "reference-penalty handoff requires the first new actor0 at FULL397b"
                    )
                _verify_reference_penalty_donor_state(self.generator.get_state())
            if rebind is not None and self.bundle.kind == TARGET_TRUNCATION_BRANCH_KIND:
                if (metadata.actor_revision != 0
                        or metadata.source_transition_id != 1280477
                        or metadata.source_training_updates != 1280445):
                    raise DistributedCollectorError(
                        "target-truncation handoff requires the first new actor0 at FULL397b"
                    )
                _verify_target_truncation_donor_state(self.generator.get_state())
            if rebind is not None and self.bundle.kind == TARGET_ENTROPY_BRANCH_KIND:
                from tmrl_speedrun.qrsac_target_entropy_migration import (
                    SOURCE_ENVIRONMENT_STEPS,
                    SOURCE_TRAINING_UPDATES,
                )

                if (metadata.actor_revision != 0
                        or metadata.source_transition_id != SOURCE_ENVIRONMENT_STEPS
                        or metadata.source_training_updates != SOURCE_TRAINING_UPDATES):
                    raise DistributedCollectorError(
                        "target-entropy handoff requires the first new actor0 at FULLc78"
                    )
                _verify_target_entropy_donor_state(self.generator.get_state())
            if (rebind is not None
                    and self.bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND):
                from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
                    SOURCE_ENVIRONMENT_STEPS,
                    SOURCE_TRAINING_UPDATES,
                )

                if (metadata.actor_revision != 0
                        or metadata.source_transition_id != SOURCE_ENVIRONMENT_STEPS
                        or metadata.source_training_updates != SOURCE_TRAINING_UPDATES):
                    raise DistributedCollectorError(
                        "FULL fixed-temperature handoff requires the first new actor0 at FULLc78"
                    )
                _verify_full_state_fixed_source_temperature_donor_state(self.generator.get_state())

            if (rebind is not None
                    and self.bundle.kind == CRITIC_LR_BRANCH_KIND):
                from tmrl_speedrun.qrsac_critic_lr_migration import (
                    SOURCE_ENVIRONMENT_STEPS,
                    SOURCE_TRAINING_UPDATES,
                )

                if (metadata.actor_revision != 0
                        or metadata.source_transition_id != SOURCE_ENVIRONMENT_STEPS
                        or metadata.source_training_updates != SOURCE_TRAINING_UPDATES):
                    raise DistributedCollectorError(
                        "critic-LR handoff requires the first new actor0 at FULL397b"
                    )
                _verify_critic_lr_donor_state(self.generator.get_state())
            applied = self.actors.apply(metadata, payload)
            if rebind is not None:
                if not applied:
                    raise DistributedCollectorError(
                        "first guard-tuning actor did not initialize the collector"
                    )
                restored = self.rng_store.bootstrap_branch_rebind(
                    generator_state=self.generator.get_state(),
                    sample_counter=self._sample_counter,
                    applied_actor=metadata,
                    source_record_sha256=rebind["source_collector_rng_record_sha256"],
                    source_journal_sha256=rebind["source_collector_rng_journal_sha256"],
                )
                self._restored_rng = restored
                self._required_actor = metadata
                self._branch_rebind = None
            return applied

    def sample(
        self, observation: Sequence[float] | NDArray[np.floating[Any]]
    ) -> CollectorPolicySample:
        sample_started_ns = time.perf_counter_ns()
        with self._lock:
            sample_lock_acquired_ns = time.perf_counter_ns()
            self.ensure_ready()
            ready_finished_ns = time.perf_counter_ns()
            next_counter = self._sample_counter + 1
            timing_ms: dict[str, float] = {
                "policy_lock_wait_ms": (
                    sample_lock_acquired_ns - sample_started_ns
                ) / 1_000_000.0,
                "readiness_check_ms": (
                    ready_finished_ns - sample_lock_acquired_ns
                ) / 1_000_000.0,
            }
            try:
                reservation: RNGReservation | None = None
                sampled_observation: tuple[float, ...] | None = None
                if self._reservations is not None:
                    if self._rng_closed:
                        raise DistributedCollectorError("reserved RNG sampler is closed")
                    with self._rng_evidence_lock:
                        if len(self._rng_evidence) >= self._rng_evidence_capacity:
                            raise DistributedCollectorError("reserved RNG evidence queue exhausted")
                    sampled_observation = tuple(float(value) for value in observation)
                    reservation = self._reservations.take()
                    if (reservation.index != next_counter
                            or reservation.before_state != self._generator_bytes()):
                        raise DistributedCollectorError("reserved RNG pre-state/index mismatch")
                actor_started_ns = time.perf_counter_ns()
                action, metadata = self.actors.sample(
                    observation if sampled_observation is None else sampled_observation,
                    generator=self.generator,
                    timing_ms=timing_ms,
                )
                actor_finished_ns = time.perf_counter_ns()
                sample_monotonic_ns = time.monotonic_ns()
                persist_started_ns = time.perf_counter_ns()
                if reservation is None:
                    fsync_ms = self.rng_store.persist(
                        generator=self.generator,
                        sample_counter=next_counter,
                        sample_monotonic_ns=sample_monotonic_ns,
                        applied_actor=metadata,
                    )
                else:
                    reservation.verify_after_state(self._generator_bytes())
                    assert sampled_observation is not None
                    with self._rng_evidence_lock:
                        self._rng_evidence.append(_ReservedSampleEvidence(
                            reservation=reservation, sample_monotonic_ns=sample_monotonic_ns,
                            applied_actor=metadata, observation=sampled_observation, action=action,
                        ))
                    fsync_ms = 0.0  # Actual caller fsync time; reservation commit was earlier.
                persist_finished_ns = time.perf_counter_ns()
            except BaseException as exc:
                self._fatal_error = exc
                raise
            self._sample_counter = next_counter
            self._last_rng_fsync_ms = fsync_ms
            timing_ms.update({
                "actor_sample_total_ms": (actor_finished_ns - actor_started_ns) / 1_000_000.0,
                "rng_persist_total_ms": (persist_finished_ns - persist_started_ns) / 1_000_000.0,
                "sample_total_ms": (persist_finished_ns - sample_started_ns) / 1_000_000.0,
            })
            return CollectorPolicySample(
                action=action,
                applied_actor=metadata,
                sample_index=next_counter,
                rng_fsync_latency_ms=fsync_ms,
                sample_monotonic_ns=sample_monotonic_ns,
                timing_ms=timing_ms,
                rng_reservation=reservation,
                rng_persistence_mode=self._rng_persistence_mode,
            )

    def metrics(self) -> DistributedCollectorPolicyMetrics:
        actor = self.actors.metrics()
        reservations = None if self._reservations is None else self._reservations.snapshot()
        with self._rng_evidence_lock:
            pending_evidence = len(self._rng_evidence)
        with self._lock:
            error = self._fatal_error or self._rng_writer_error
            if reservations is not None and reservations.failure and error is None:
                error = DistributedCollectorError(reservations.failure)
            required = self._required_actor
            return DistributedCollectorPolicyMetrics(
                ready=actor.ready
                and self._branch_rebind is None
                and (
                    required is None or cast(int, actor.actor_revision) >= required.actor_revision
                ),
                healthy=error is None,
                failure_type=None if error is None else type(error).__name__,
                sample_count=self._sample_counter,
                actor_revision=actor.actor_revision,
                actor_source_transition_id=actor.source_transition_id,
                actor_source_training_updates=actor.source_training_updates,
                actor_apply_latency_ms=actor.apply_latency_ms,
                last_rng_fsync_latency_ms=self._last_rng_fsync_ms,
                required_actor_revision=None if required is None else required.actor_revision,
                rng_persistence_mode=self._rng_persistence_mode,
                rng_evidence_pending=pending_evidence,
                rng_reservations_ready=0 if reservations is None else reservations.ready_count,
            )


@dataclass(frozen=True, slots=True)
class CollectorEnqueueResult:
    transition_id: int
    durable_ack: TransitionAck | None
    queue_depth: int
    soft_queue_limit: int
    hard_queue_limit: int
    soft_backpressure: bool
    enqueued_monotonic_ns: int
    diagnostics: dict[str, Any] = field(default_factory=dict)
    durability_state: str = "durable"


@dataclass(frozen=True, slots=True)
class BackgroundCollectorMetrics:
    observed_monotonic_ns: int
    healthy: bool
    connected: bool
    cleanly_stopped: bool
    worker_failure_type: str | None
    queue_depth: int
    soft_queue_limit: int
    hard_queue_limit: int
    soft_backpressure: bool
    spool_accepted_through: int
    spool_checkpointed_through: int
    transport_accepted_lag: int
    transport_checkpoint_lag: int
    inflight: int
    max_inflight_observed: int
    reconnects: int
    transitions_sent: int
    acknowledgements: int
    send_rate_per_s: float
    acknowledgement_rate_per_s: float
    actor_revision: int | None
    actor_source_transition_id: int | None
    actor_source_training_updates: int | None
    actor_apply_latency_ms: float | None
    policy_source_transition_lag: int | None
    policy_samples: int
    last_rng_fsync_latency_ms: float | None
    persistence_mode: str = "synchronous_v1"
    submitted_through: int = 0
    volatile_pending: int = 0
    learner_accepted_through: int = 0
    wal_last_transition_id: int | None = None
    wal_last_persist_latency_ms: float | None = None
    wal_max_persist_latency_ms: float | None = None
    rng_persistence_mode: str = "journal_v2"
    rng_evidence_pending: int = 0
    rng_reservations_ready: int = 0


class BackgroundCollector:
    """Network owner, optionally also the only WAL writer.

    ``background_wal_v1`` receipts acknowledge *volatile submission*, not durability.
    Only the worker's successful fsync exposes records to the network. A process crash
    may lose that volatile tail; this mode cannot reopen its collector session. A new
    session must instead start from a separately validated learner checkpoint/fresh race.
    RNG persistence is independent unless a fresh reserved_rng_root is supplied.
    ``background_grouped_wal_v2`` is separately opt-in: up to eight authenticated
    bindings share custody/WAL barriers, with at most 100 ms of coalescing delay.
    """

    def __init__(
        self,
        *,
        coordinator: CollectorCoordinator,
        policy: DistributedCollectorPolicy,
        soft_queue_limit: int,
        flush_batch_size: int = 64,
        poll_interval_s: float = 0.05,
        reconnect_attempts: int = 3,
        persistence_mode: str = "synchronous_v1",
        reserved_rng_root: str | Path | None = None,
    ) -> None:
        if coordinator.connected:
            raise CollectorWorkerError("background coordinator must start disconnected")
        self.coordinator = coordinator
        self.policy = policy
        self.soft_queue_limit = _integer(soft_queue_limit, "soft_queue_limit", minimum=1)
        self.hard_queue_limit = coordinator.config.max_spool_records
        if self.soft_queue_limit >= self.hard_queue_limit:
            raise CollectorWorkerError("soft queue limit must be below the hard limit")
        self.flush_batch_size = _integer(flush_batch_size, "flush_batch_size", minimum=1)
        self.poll_interval_s = _positive_float(poll_interval_s, "poll_interval_s")
        self.reconnect_attempts = _integer(reconnect_attempts, "reconnect_attempts")
        if persistence_mode not in {
            "synchronous_v1", "background_wal_v1", GROUPED_WAL_PERSISTENCE_MODE,
        }:
            raise CollectorWorkerError("unsupported collector persistence mode")
        self.persistence_mode = persistence_mode
        self._background_persistence = persistence_mode != "synchronous_v1"
        self._grouped_persistence = persistence_mode == GROUPED_WAL_PERSISTENCE_MODE
        if reserved_rng_root is not None and not self._background_persistence:
            raise CollectorWorkerError("reserved RNG requires background WAL")
        if self._grouped_persistence and reserved_rng_root is None:
            raise CollectorWorkerError("grouped WAL requires fresh grouped RNG custody")
        self._reserved_rng_root = reserved_rng_root
        self._reserved_rng_ready = False
        old_marker = coordinator.spool.root / "background-wal-v1-session.json"
        grouped_marker = coordinator.spool.root / "background-grouped-wal-v2-session.json"
        marker = grouped_marker if self._grouped_persistence else old_marker
        if old_marker.exists() or grouped_marker.exists():
            raise CollectorWorkerError(
                "background WAL session cannot be reopened; validate a checkpoint "
                "and start a new collector session with a fresh race"
            )
        if self._background_persistence:
            if (coordinator.spool.pending_count or coordinator.spool.manifest.generation != 0
                    or coordinator.spool.accepted_through
                    != coordinator.spool.manifest.hello.next_transition_id - 1):
                raise CollectorWorkerError("background WAL requires a fresh collector spool")
            atomic_json(marker, {
                "schema_version": 2 if self._grouped_persistence else 1,
                "kind": persistence_mode,
                "run_id": coordinator.spool.manifest.hello.run_id,
                "lineage_id": coordinator.spool.manifest.hello.lineage_id,
                "volatile_submission_is_durable": False,
                "same_collector_session_resume_allowed": False,
            })
        self.coordinator.actor_sink = self._actor_sink
        self._wake = threading.Event()
        self._done = threading.Event()
        self._condition = threading.Condition(threading.RLock())
        self._thread: threading.Thread | None = None
        self._worker_error: BaseException | None = None
        self._stop_requested = False
        self._stop_reason = "collector_shutdown"
        self._stop_deadline_ns: int | None = None
        self._cleanly_stopped = False
        self._started_monotonic_ns: int | None = None
        self._last_enqueue_diagnostics: dict[str, Any] | None = None
        self._submissions: deque[tuple[TransitionRecord, CollectorPolicySample | None]] = deque()
        self._submission_owner: int | None = None
        self._submitted_through = coordinator.spool.accepted_through
        self._submitted_chain = coordinator.spool.chain_sha256
        self._cached_transport = coordinator.metrics()
        self._cached_connected: bool = coordinator.connected
        self._cached_durable = coordinator.spool.accepted_through
        self._cached_checkpointed = coordinator.spool.checkpointed_through
        self._last_wal_diagnostics: dict[str, Any] | None = None
        self._wal_last_transition_id: int | None = None
        self._wal_last_latency_ms: float | None = None
        self._wal_max_latency_ms: float | None = None

    def _publish_transport_snapshot(self) -> None:
        # Worker-only in background mode. Never hold the admission lock across a
        # spool/network call, even if a future implementation acquires an I/O lock.
        snapshot = self.coordinator.metrics()
        connected = self.coordinator.connected
        durable = self.coordinator.spool.accepted_through
        checkpointed = self.coordinator.spool.checkpointed_through
        with self._condition:
            self._cached_transport = snapshot
            self._cached_connected = connected
            self._cached_durable = durable
            self._cached_checkpointed = checkpointed
            self._condition.notify_all()

    def _submission_depth(self) -> int:
        with self._condition:
            return self._submitted_through - self._cached_checkpointed

    def ensure_submission_capacity(self) -> None:
        """Check before sampling/applying an action, without touching the disk.

        One control-thread producer plus conservative checkpoint snapshots guarantees
        that capacity cannot shrink between this check and that thread's submission.
        Network/WAL workers can only free capacity, never consume a producer slot.
        """
        if self.persistence_mode == "synchronous_v1":
            return
        self.ensure_healthy()
        with self._condition:
            owner = threading.get_ident()
            if self._submission_owner is None:
                self._submission_owner = owner
            if self._submission_owner != owner:
                raise CollectorWorkerError("background WAL requires one control-thread producer")
            if self._stop_requested:
                raise CollectorWorkerError("cannot submit after collector stop request")
            if self._submitted_through - self._cached_checkpointed >= self.hard_queue_limit:
                raise TransportBackpressure("background WAL submission capacity exhausted")

    def _submit(
        self, transition: TransitionRecord, sample: CollectorPolicySample | None = None,
    ) -> CollectorEnqueueResult:
        self.ensure_submission_capacity()
        if self._reserved_rng_root is not None and (
            sample is None or sample.rng_reservation is None or not self._reserved_rng_ready
        ):
            raise CollectorWorkerError("reserved RNG requires the exact ready policy sample")
        if self._grouped_persistence and (
            sample is None or sample.rng_persistence_mode != GROUPED_RNG_PERSISTENCE_MODE
        ):
            raise CollectorWorkerError("grouped WAL requires the exact grouped policy sample")
        hello = self.coordinator.spool.manifest.hello
        # Frozen dataclasses can still contain mutable component dictionaries. Decode
        # an independent authenticated copy before admission, never retain caller data.
        snapshot = TransitionRecord.from_payload(
            copy.deepcopy(transition.to_payload()), observation_dim=hello.observation_dim,
            action_dim=hello.action_dim, component_names=hello.reward_components,
        )
        with self._condition:
            if self._stop_requested or self._worker_error is not None:
                raise CollectorWorkerError("collector stopped during submission")
            if snapshot.transition_id != self._submitted_through + 1:
                raise CollectorWorkerError(
                    "background WAL submission is duplicated or out of order"
                )
            if snapshot.previous_transition_sha256 != self._submitted_chain:
                raise CollectorWorkerError("background WAL submission predecessor mismatch")
            self._submissions.append((snapshot, sample))
            self._submitted_through = snapshot.transition_id
            self._submitted_chain = snapshot.content_sha256
            depth = self._submitted_through - self._cached_checkpointed
        self._wake.set()
        return CollectorEnqueueResult(
            transition_id=snapshot.transition_id, durable_ack=None, queue_depth=depth,
            soft_queue_limit=self.soft_queue_limit, hard_queue_limit=self.hard_queue_limit,
            soft_backpressure=depth >= self.soft_queue_limit,
            enqueued_monotonic_ns=time.monotonic_ns(), durability_state="volatile_submitted",
        )

    def _persist_submissions(self) -> None:
        for _ in range(self.flush_batch_size):
            with self._condition:
                if not self._submissions:
                    return
                # Keep in-flight work counted until fsync and snapshot publication.
                transition, sample = self._submissions[0]
            diagnostics: dict[str, Any] = {}
            started = time.perf_counter_ns()
            try:
                if self._reserved_rng_root is not None:
                    assert sample is not None
                    # Worker-only custody first; an unbound sample must never enter WAL.
                    self.policy.bind_rng_transition(sample, transition)
                self.coordinator.enqueue(transition, diagnostics=diagnostics)
            finally:
                latency = (time.perf_counter_ns() - started) / 1_000_000.0
                with self._condition:
                    self._last_wal_diagnostics = copy.deepcopy(diagnostics)
                    self._wal_last_transition_id = transition.transition_id
                    self._wal_last_latency_ms = latency
                    self._wal_max_latency_ms = max(self._wal_max_latency_ms or 0.0, latency)
            self._publish_transport_snapshot()
            with self._condition:
                self._submissions.popleft()
            if self._stop_deadline_expired():
                raise CollectorWorkerError("background WAL drain exceeded stop deadline")

    def _persist_grouped_submissions(self) -> None:
        """Worker-only: custody -> WAL -> evidence/submission capacity and watermark."""
        remaining = self.flush_batch_size
        while remaining:
            with self._condition:
                if not self._submissions:
                    break
                first_sample = self._submissions[0][1]
                assert first_sample is not None
                # A small tail is intentionally coalesced only for 100 ms. Stops,
                # older rows and full groups never wait for additional submissions.
                if (not self._stop_requested and len(self._submissions) < 8
                        and time.monotonic_ns() - first_sample.sample_monotonic_ns
                        < _GROUPED_COALESCE_NS
                        and not self.policy.grouped_samples_due(now_ns=time.monotonic_ns())):
                    break
            # Capacity covers both the queue and the immutable retained-generation
            # boundary. Poll checkpoint/ACK before custody if no full prefix fits.
            capacity = self.coordinator.batch_capacity(max_count=min(8, remaining))
            if capacity == 0:
                break
            with self._condition:
                batch = tuple(islice(self._submissions, capacity))
            bindings: list[tuple[CollectorPolicySample, TransitionRecord]] = []
            for transition, sample in batch:
                assert sample is not None
                bindings.append((sample, transition))
            last = batch[-1][0]
            diagnostics: dict[str, Any] = {}
            _begin_diagnostics(
                diagnostics, operation="background_grouped_persist",
                transition_id=last.transition_id,
            )
            started = time.perf_counter_ns()
            try:
                with diagnostic_phase(diagnostics, "grouped_rng_custody"):
                    commit = self.policy.commit_grouped_rng(bindings)
                assert commit is not None
                diagnostics["rng_custody_receipt"] = dataclasses.asdict(commit.receipt)
                coordinator_diagnostics: dict[str, Any] = {}
                diagnostics["coordinator"] = coordinator_diagnostics
                with diagnostic_phase(diagnostics, "grouped_wal"):
                    self.coordinator.enqueue_batch(
                        tuple(item[0] for item in batch), diagnostics=coordinator_diagnostics,
                    )
                # A timed-out stop poisons the attempt even if its blocked I/O later
                # returns successfully. Do not release in-flight capacity or complete
                # a successful runtime group after the deadline or worker error.
                with self._condition:
                    if self._worker_error is not None or self._stop_deadline_expired():
                        raise CollectorWorkerError("grouped WAL drain exceeded stop deadline")
                self.policy.acknowledge_grouped_rng(commit)
                self._publish_transport_snapshot()
                with self._condition:
                    for expected in batch:
                        if not self._submissions or self._submissions[0] is not expected:
                            raise CollectorWorkerError("grouped WAL submission prefix changed")
                        self._submissions.popleft()
                diagnostics["completed"] = True
            finally:
                _finish_diagnostics(diagnostics)
                latency = (time.perf_counter_ns() - started) / 1_000_000.0
                with self._condition:
                    self._last_wal_diagnostics = copy.deepcopy(diagnostics)
                    self._wal_last_transition_id = last.transition_id
                    self._wal_last_latency_ms = latency
                    self._wal_max_latency_ms = max(self._wal_max_latency_ms or 0.0, latency)
            remaining -= len(batch)
        with self._condition:
            sample_only = not self._submissions and (
                self._stop_requested
                or self.policy.grouped_samples_due(now_ns=time.monotonic_ns())
            )
        if sample_only:
            # Includes rejected draws and zero-transition shutdowns. A subsequent
            # transition may bind an already committed sample using the disk cursor.
            self.policy.flush_rng_samples()

    def _actor_sink(self, metadata: ActorSnapshotMetadata, payload: bytes) -> None:
        self.policy.apply_actor(metadata, payload)
        with self._condition:
            self._condition.notify_all()

    def start(self) -> None:
        with self._condition:
            if self._thread is not None:
                raise CollectorWorkerError("background collector is already started")
            self._started_monotonic_ns = time.monotonic_ns()
            self._thread = threading.Thread(
                target=self._run,
                name="tmrl-distributed-collector",
                daemon=True,
            )
            self._thread.start()

    def ensure_healthy(self) -> None:
        self.policy.ensure_healthy()
        with self._condition:
            error = self._worker_error
            thread = self._thread
            cleanly_stopped = self._cleanly_stopped
        if error is not None:
            raise CollectorWorkerError(
                f"background collector failed with {type(error).__name__}"
            ) from error
        if thread is not None and not thread.is_alive() and not cleanly_stopped:
            raise CollectorWorkerError("background collector exited without clean stop")

    def enqueue(self, transition: TransitionRecord) -> CollectorEnqueueResult:
        if self._background_persistence:
            return self._submit(transition)
        diagnostics: dict[str, Any] = {}
        _begin_diagnostics(
            diagnostics, operation="background_enqueue", transition_id=transition.transition_id,
        )
        try:
            with diagnostic_phase(diagnostics, "policy_health"):
                self.policy.ensure_healthy()
            with diagnostic_phase(diagnostics, "worker_health"):
                with self._condition:
                    error = self._worker_error
                    thread = self._thread
                    cleanly_stopped = self._cleanly_stopped
                if error is not None:
                    raise CollectorWorkerError(
                        f"background collector failed with {type(error).__name__}"
                    ) from error
                if thread is not None and not thread.is_alive() and not cleanly_stopped:
                    raise CollectorWorkerError("background collector exited without clean stop")
            with diagnostic_phase(diagnostics, "stop_check"), self._condition:
                if self._stop_requested:
                    raise CollectorWorkerError("cannot enqueue after collector stop request")
            try:
                coordinator_diagnostics: dict[str, Any] = {}
                diagnostics["coordinator"] = coordinator_diagnostics
                with diagnostic_phase(diagnostics, "coordinator_enqueue"):
                    ack = self.coordinator.enqueue(
                        transition, diagnostics=coordinator_diagnostics,
                    )
            except TransportBackpressure:
                self._wake.set()
                raise
            with diagnostic_phase(diagnostics, "result_metadata"):
                depth = self.coordinator.spool.pending_count
                result = CollectorEnqueueResult(
                    transition_id=transition.transition_id,
                    durable_ack=ack,
                    queue_depth=depth,
                    soft_queue_limit=self.soft_queue_limit,
                    hard_queue_limit=self.hard_queue_limit,
                    soft_backpressure=depth >= self.soft_queue_limit,
                    enqueued_monotonic_ns=time.monotonic_ns(),
                    diagnostics=diagnostics,
                )
            with diagnostic_phase(diagnostics, "worker_notify"):
                self._wake.set()
                with self._condition:
                    self._condition.notify_all()
            diagnostics["completed"] = True
            return result
        finally:
            _finish_diagnostics(diagnostics)
            self._last_enqueue_diagnostics = diagnostics

    def enqueue_sampled(
        self, transition: TransitionRecord, sample: CollectorPolicySample,
    ) -> CollectorEnqueueResult:
        if self._reserved_rng_root is not None:
            return self._submit(transition, sample)
        return self.enqueue(transition)

    def last_enqueue_diagnostics(self) -> dict[str, Any] | None:
        """Snapshot the latest completed/failed enqueue; never changes durable state."""

        return copy.deepcopy(self._last_enqueue_diagnostics)

    def last_wal_diagnostics(self) -> dict[str, Any] | None:
        """Worker-side WAL timing, explicitly separate from volatile submission time."""
        with self._condition:
            return copy.deepcopy(self._last_wal_diagnostics)

    def wait_until_ready(self, timeout_s: float) -> bool:
        timeout = _positive_float(timeout_s, "timeout_s")
        deadline = time.monotonic() + timeout
        while True:
            self.ensure_healthy()
            connected = (self._cached_connected if self._background_persistence
                         else self.coordinator.connected)
            if (self.policy.metrics().ready and connected
                    and (self._reserved_rng_root is None or self._reserved_rng_ready)):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            with self._condition:
                self._condition.wait(min(self.poll_interval_s, remaining))

    def wait_until_below_soft_limit(
        self,
        timeout_s: float,
        safety_poll: SafetyPoll | None = None,
    ) -> bool:
        timeout = _positive_float(timeout_s, "timeout_s")
        deadline = time.monotonic() + timeout
        while True:
            self.ensure_healthy()
            depth = (self._submission_depth() if self._background_persistence
                     else self.coordinator.spool.pending_count)
            if depth < self.soft_queue_limit:
                return True
            if safety_poll is not None:
                safety_poll()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            self._wake.set()
            with self._condition:
                self._condition.wait(min(self.poll_interval_s, remaining))

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    if self._worker_error is not None:
                        raise CollectorWorkerError("collector stop previously failed")
                if self._grouped_persistence:
                    if self._reserved_rng_ready:
                        self.policy.ensure_healthy()
                        self._persist_grouped_submissions()
                elif self.persistence_mode == "background_wal_v1":
                    if self._reserved_rng_root is not None and self._reserved_rng_ready:
                        self.policy.ensure_healthy()
                        # Even rejected/unbound draws must be recorded on zero-row stops.
                        self.policy.flush_rng_samples()
                    self._persist_submissions()
                try:
                    self.coordinator.flush_pending(
                        reconnect_attempts=self.reconnect_attempts,
                        max_records=self.flush_batch_size,
                    )
                    self.coordinator.poll_status()
                    if self._background_persistence:
                        self._publish_transport_snapshot()
                    if (self._reserved_rng_root is not None and not self._reserved_rng_ready
                            and self.policy.metrics().ready):
                        enable_rng = (self.policy.enable_grouped_rng if self._grouped_persistence
                                      else self.policy.enable_reserved_rng)
                        enable_rng(
                            self._reserved_rng_root,
                            initial_transition_id=self.coordinator.spool.accepted_through,
                            initial_transition_sha256=self.coordinator.spool.chain_sha256,
                        )
                        self.policy.wait_rng_ready(self.coordinator.config.io_timeout_s)
                        self._reserved_rng_ready = True
                except RetryableTransportError:
                    self.coordinator.close()
                    if self._background_persistence:
                        self._publish_transport_snapshot()
                    if self._stop_deadline_expired():
                        raise CollectorWorkerError(
                            "transport remained unavailable through clean-stop deadline"
                        ) from None
                    self._wake.wait(self.poll_interval_s)
                    self._wake.clear()
                    continue
                with self._condition:
                    self._condition.notify_all()
                    stop_requested = self._stop_requested
                if stop_requested:
                    # A stop request is the learner's barrier for forcing its final
                    # checkpoint.  Waiting for the checkpoint before sending the request
                    # deadlocks whenever the final accepted records fall between periodic
                    # checkpoints.  First require that every durable collector record has
                    # been accepted by the learner, then let the stop callback checkpoint
                    # that accepted tail and reconcile it through the stop ACK.
                    with self._condition:
                        submissions_drained = not self._submissions
                    if submissions_drained and self.coordinator.metrics().accepted_lag == 0:
                        self.coordinator.request_stop(reason=self._stop_reason)
                        if (
                            self.coordinator.spool.pending_count != 0
                            or self.coordinator.spool.checkpointed_through
                            != self.coordinator.spool.accepted_through
                            or self.coordinator.metrics().checkpoint_lag != 0
                            or (self._background_persistence
                                and self.coordinator.spool.checkpointed_through
                                != self._submitted_through)
                        ):
                            raise CollectorWorkerError(
                                "clean stop ACK did not cover the durable collector spool"
                            )
                        if self._reserved_rng_root is not None:
                            remaining = (
                                (self._stop_deadline_ns or time.monotonic_ns())
                                - time.monotonic_ns()
                            ) / 1_000_000_000.0
                            if remaining <= 0.0:
                                raise CollectorWorkerError("RNG final custody deadline expired")
                            self.policy.close_reserved_rng(
                                transition_id=self.coordinator.spool.accepted_through,
                                transition_sha256=self.coordinator.spool.chain_sha256,
                                timeout_s=remaining,
                            )
                        with self._condition:
                            if self._worker_error is not None or self._stop_deadline_expired():
                                raise CollectorWorkerError("collector stop deadline expired")
                            self._cleanly_stopped = True
                            self._condition.notify_all()
                        return
                    if self._stop_deadline_expired():
                        raise CollectorWorkerError(
                            "learner did not checkpoint the complete spool before stop deadline"
                        )
                self._wake.wait(self.poll_interval_s)
                self._wake.clear()
        except BaseException as exc:
            with self._condition:
                if self._worker_error is None:
                    self._worker_error = exc
                self._cleanly_stopped = False
                self._condition.notify_all()
        finally:
            try:
                if self._reserved_rng_root is not None and not self._cleanly_stopped:
                    self.policy.abort_reserved_rng(timeout_s=1.0)
            except BaseException as exc:
                with self._condition:
                    if self._worker_error is None:
                        self._worker_error = exc
                    self._cleanly_stopped = False
            try:
                self.coordinator.close()
                if self._background_persistence:
                    self._publish_transport_snapshot()
            except BaseException as exc:
                with self._condition:
                    if self._worker_error is None:
                        self._worker_error = exc
                    self._cleanly_stopped = False
            finally:
                self._done.set()
                with self._condition:
                    self._condition.notify_all()

    def _stop_deadline_expired(self) -> bool:
        with self._condition:
            deadline = self._stop_deadline_ns
        return deadline is not None and time.monotonic_ns() >= deadline

    def stop(self, *, reason: str = "collector_shutdown", timeout_s: float = 5.0) -> None:
        timeout = _positive_float(timeout_s, "timeout_s")
        with self._condition:
            if self._thread is None:
                raise CollectorWorkerError("background collector has not started")
            if self._cleanly_stopped:
                return
            self._stop_requested = True
            self._stop_reason = reason
            self._stop_deadline_ns = time.monotonic_ns() + int(timeout * 1_000_000_000)
            self._condition.notify_all()
        self._wake.set()
        if not self._done.wait(timeout + self.poll_interval_s * 2.0):
            with self._condition:
                self._worker_error = CollectorWorkerError("collector stop timed out")
                self._cleanly_stopped = False
            raise CollectorWorkerError("background collector did not stop within deadline")
        self.ensure_healthy()
        with self._condition:
            if not self._cleanly_stopped:
                raise CollectorWorkerError("background collector stop was not acknowledged")

    def metrics(self) -> BackgroundCollectorMetrics:
        background = self._background_persistence
        with self._condition:
            transport_metrics = self._cached_transport if background else None
            durable = self._cached_durable
            checkpointed = self._cached_checkpointed
            submitted = self._submitted_through
            connected = self._cached_connected
            wal_id = self._wal_last_transition_id
            wal_latency = self._wal_last_latency_ms
            wal_max_latency = self._wal_max_latency_ms
        if transport_metrics is None:
            transport_metrics = self.coordinator.metrics()
            durable = self.coordinator.spool.accepted_through
            checkpointed = self.coordinator.spool.checkpointed_through
            submitted = durable
            connected = self.coordinator.connected
        policy_metrics = self.policy.metrics()
        observed = time.monotonic_ns()
        with self._condition:
            error = self._worker_error
            started = self._started_monotonic_ns
            clean = self._cleanly_stopped
        elapsed_s = (
            max((observed - started) / 1_000_000_000.0, 1e-9) if started is not None else 0.0
        )
        send_rate = transport_metrics.transitions_sent / elapsed_s if elapsed_s else 0.0
        ack_rate = transport_metrics.acknowledgements / elapsed_s if elapsed_s else 0.0
        queue_depth = submitted - checkpointed
        return BackgroundCollectorMetrics(
            observed_monotonic_ns=observed,
            healthy=error is None and policy_metrics.healthy,
            connected=connected,
            cleanly_stopped=clean,
            worker_failure_type=None if error is None else type(error).__name__,
            queue_depth=queue_depth,
            soft_queue_limit=self.soft_queue_limit,
            hard_queue_limit=self.hard_queue_limit,
            soft_backpressure=queue_depth >= self.soft_queue_limit,
            spool_accepted_through=durable,
            spool_checkpointed_through=checkpointed,
            transport_accepted_lag=transport_metrics.accepted_lag,
            transport_checkpoint_lag=transport_metrics.checkpoint_lag,
            inflight=transport_metrics.inflight,
            max_inflight_observed=transport_metrics.max_inflight_observed,
            reconnects=transport_metrics.reconnects,
            transitions_sent=transport_metrics.transitions_sent,
            acknowledgements=transport_metrics.acknowledgements,
            send_rate_per_s=send_rate,
            acknowledgement_rate_per_s=ack_rate,
            actor_revision=policy_metrics.actor_revision,
            actor_source_transition_id=policy_metrics.actor_source_transition_id,
            actor_source_training_updates=policy_metrics.actor_source_training_updates,
            actor_apply_latency_ms=policy_metrics.actor_apply_latency_ms,
            policy_source_transition_lag=transport_metrics.policy_source_transition_lag,
            policy_samples=policy_metrics.sample_count,
            last_rng_fsync_latency_ms=policy_metrics.last_rng_fsync_latency_ms,
            persistence_mode=self.persistence_mode,
            submitted_through=submitted,
            volatile_pending=submitted - durable,
            learner_accepted_through=durable - transport_metrics.accepted_lag,
            wal_last_transition_id=wal_id,
            wal_last_persist_latency_ms=wal_latency,
            wal_max_persist_latency_ms=wal_max_latency,
            rng_persistence_mode=getattr(policy_metrics, "rng_persistence_mode", "journal_v2"),
            rng_evidence_pending=getattr(policy_metrics, "rng_evidence_pending", 0),
            rng_reservations_ready=getattr(policy_metrics, "rng_reservations_ready", 0),
        )
