"""Held-out deterministic evaluation for the frozen live SAC actor.

No replay buffer, optimizer, checkpoint writer, learner service or stochastic
policy is instantiated for evaluation. The separately quarantined actor-pilot
path imports its offline schema validator, but admits only actor tensors for
frozen CPU inference through the same validated live safety boundary.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import statistics
import struct
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.acceleration_timebase_experiment import AccelerationTimebaseExperiment
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.control_timebase_diagnostics import ControlTimebaseDiagnosticsAccumulator
from tmrl_speedrun.distributed_collector import (
    DistributedCollectorError,
    _geometry_preview_actor_layout,
    _validate_geometry_preview_actor_layout,
)
from tmrl_speedrun.distributed_learner import (
    DISTRIBUTED_RUNTIME_SCHEMA_VERSION,
    DistributedResumeState,
    load_distributed_evaluation_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.environment import EnvironmentStep, ResetResult
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.steering_limiter_diagnostics import (
    SteeringLimiterDiagnosticConfig,
    SteeringLimiterDiagnosticsAccumulator,
)
from tmrl_speedrun.steering_rate_experiment import SteeringRateExperiment
from tmrl_speedrun.training import (
    _continuation_identity,
    _finish_time_ms,
    _live_identity_change_reason,
    _reset_audit,
    _unsafe_live_boundary_reason,
)
from tmrl_speedrun.types import Action


class DeterministicEvaluationError(RuntimeError):
    """Raised when evaluation isolation or a live safety invariant would be weakened."""


class DeterministicEvaluationStopped(RuntimeError):
    """Raised after an authenticated play-only stop reaches a neutral decision boundary."""


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for deterministic actor evaluation") from exc
    return torch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_comparison_identity(
    config: ProjectConfig,
    *,
    reset_timeout_s: float,
    finish_results_confirmation_s: float,
    require_authenticated_sector_times: bool,
    steering_limiter_diagnostics: bool = False,
    steering_rate_experiment: SteeringRateExperiment | None = None,
    control_timebase_diagnostics: bool = False,
    acceleration_timebase_experiment: AccelerationTimebaseExperiment | None = None,
    reference_refresh_pilot_comparison: bool = False,
    signed_objective_pilot_comparison: bool = False,
) -> dict[str, Any]:
    """Bind comparable play conditions, deliberately excluding learner hyperparameters.

    A checkpoint may change the algorithm, architecture, RNG or replay without changing
    its evaluation task. Map geometry, control semantics, observations, rewards, resets
    and the implementation of the evaluator must match. This is not an attestation of
    an unobservable game/driver build; it records the environment we can actually bind.
    """

    if type(steering_limiter_diagnostics) is not bool:
        raise ValueError("steering_limiter_diagnostics identity flag must be boolean")
    if type(control_timebase_diagnostics) is not bool:
        raise ValueError("control_timebase_diagnostics identity flag must be boolean")
    if type(reference_refresh_pilot_comparison) is not bool:
        raise ValueError("reference_refresh_pilot_comparison identity flag must be boolean")
    if type(signed_objective_pilot_comparison) is not bool:
        raise ValueError("signed_objective_pilot_comparison identity flag must be boolean")
    if signed_objective_pilot_comparison and reference_refresh_pilot_comparison:
        raise ValueError("signed objective and reference refresh scopes are mutually exclusive")
    if acceleration_timebase_experiment is not None and (
        not isinstance(acceleration_timebase_experiment, AccelerationTimebaseExperiment)
        or config.observation != acceleration_timebase_experiment.effective_observation
        or steering_rate_experiment is not None
        or steering_limiter_diagnostics
        or not control_timebase_diagnostics
    ):
        raise ValueError("acceleration factor requires its isolated effective observation trace")
    if steering_rate_experiment is not None and (
        not isinstance(steering_rate_experiment, SteeringRateExperiment)
        or config.action != steering_rate_experiment.effective_action
    ):
        raise ValueError(
            "comparison configuration action must match steering-rate effective_action"
        )
    package = Path(__file__).resolve().parent
    progress = asdict(config.progress)
    centerline = Path(progress.pop("centerline_path"))
    observation = asdict(config.observation)
    if config.observation.geometry_preview == "disabled":
        observation.pop("geometry_preview", None)
    if config.observation.acceleration_timebase == "received_monotonic_v1":
        # Preserve legacy observation identity content; source hashes still bind
        # the verified current implementation rather than reauthorizing history.
        observation.pop("acceleration_timebase", None)
    if config.observation.race_inputs == "race_v1":
        observation.pop("race_inputs", None)  # as before lap-relative inputs existed
    content: dict[str, Any] = {
        "schema_version": 1,
        "kind": "tmrl_deterministic_comparison_identity",
        "map": {
            "uid_fingerprint": config.progress.expected_map_uid_fingerprint,
            "centerline_sha256": _sha256_file(centerline),
        },
        "action": asdict(config.action),
        "progress": progress,
        "observation": observation,
        "reward": asdict(config.reward),
        "episode": asdict(config.episode),
        "bridge": asdict(config.bridge),
        "evaluation": {
            "deterministic_actor_mean_only": True,
            "reset_timeout_s": reset_timeout_s,
            "finish_results_confirmation_s": finish_results_confirmation_s,
            "require_authenticated_sector_times": require_authenticated_sector_times,
            "reset_after_final_attempt": True,
            "control_interruption_threshold_s": config.action.hold_watchdog_timeout_s,
        },
        "runtime_sources": {
            name: _sha256_file(
                (package.parent.parent if name.startswith("tools/") else package) / name
            )
            for name in (
                "evaluation.py", "environment.py", "progress.py", "observation.py",
                "reward.py", "episode.py", "reset_coordinator.py", "control/windows.py",
                "control/base.py", "config.py", "types.py", "bridge/pump.py", "bridge/client.py",
                "tools/run_windows_deterministic_eval.py", "offline_actor_pilot.py",
                "actor_pilot_loss.py", "own_fast_lap_teacher.py", "offline_critic_swap_pilot.py",
                "offline_critic_dose_pilot.py", "steering_limiter_diagnostics.py",
                "steering_rate_experiment.py",
                "acceleration_timebase_experiment.py",
                "evaluation_startup_diagnostics.py",
            )
        },
    }
    if config.observation.geometry_preview != "disabled":
        # The factor changes executing observation/model code, not just a selector.
        # Bind that code for prospective comparisons without reinterpreting any
        # historical identity or adding geometry fields to the legacy task.
        content["runtime_sources"].update({
            name: _sha256_file(package / name)
            for name in (
                "geometry_preview.py", "geometry_preview_models.py",
                "geometry_preview_observation.py", "observation_factory.py",
                "geometry_preview_learner_runtime.py", "qrsac_geometry_preview_migration.py",
            )
        })
    if reference_refresh_pilot_comparison:
        # Every arm, including the untouched strict checkpoint baseline, must
        # use this explicit prospective comparison scope. Legacy callers retain
        # their existing identity content without importing the new validator.
        content["runtime_sources"]["offline_reference_refresh_pilot.py"] = _sha256_file(
            package / "offline_reference_refresh_pilot.py"
        )
    if signed_objective_pilot_comparison:
        # Bind the same new validator in source and both signed arms; do not
        # reinterpret historical comparison identities or capsule families.
        content["runtime_sources"]["offline_signed_actor_probe.py"] = _sha256_file(
            package / "offline_signed_actor_probe.py"
        )
    if control_timebase_diagnostics:
        content["evaluation"]["control_timebase_diagnostics"] = {
            "schema_version": 1, "passive_only": True, "max_steps": 30000,
            "includes_terminal_steps": True, "persist_only_after_neutral_shutdown": True,
            "observer_overhead_measured": True,
        }
        content["runtime_sources"]["control_timebase_diagnostics.py"] = _sha256_file(
            package / "control_timebase_diagnostics.py"
        )
    if steering_limiter_diagnostics:
        content["evaluation"]["steering_limiter_diagnostics"] = (
            SteeringLimiterDiagnosticConfig(
                steering_rate_per_s=config.action.steering_rate_limit_per_s,
                nominal_period_s=1.0 / config.action.frequency_hz,
            ).to_payload()
        )
    if steering_rate_experiment is not None:
        content["evaluation"]["steering_rate_experiment"] = steering_rate_experiment.to_payload()
    if acceleration_timebase_experiment is not None:
        content["evaluation"]["acceleration_timebase_experiment"] = (
            acceleration_timebase_experiment.to_payload()
        )
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"content": content, "sha256": hashlib.sha256(encoded.encode()).hexdigest()}


@dataclass(frozen=True, slots=True)
class ImmutableFileStamp:
    path: str
    size_bytes: int
    mtime_ns: int
    sha256: str


def immutable_file_stamp(path: str | Path) -> ImmutableFileStamp:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DeterministicEvaluationError(f"protected file does not exist: {source}")
    before = source.stat()
    digest = _sha256_file(source)
    after = source.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise DeterministicEvaluationError(f"protected file changed while hashing: {source}")
    return ImmutableFileStamp(
        path=str(source),
        size_bytes=after.st_size,
        mtime_ns=after.st_mtime_ns,
        sha256=digest,
    )


def require_immutable_file_unchanged(before: ImmutableFileStamp) -> ImmutableFileStamp:
    after = immutable_file_stamp(before.path)
    if after != before:
        raise DeterministicEvaluationError(
            f"protected file changed during deterministic evaluation: {before.path}"
        )
    return after


class FrozenDeterministicSACPolicy:
    """CPU-only SAC mean actor with frozen tensors and no sampling or optimizer surface."""

    def __init__(
        self,
        *,
        observation_dim: int,
        hidden_sizes: Sequence[int],
        actor_state: Mapping[str, Any],
        source_checkpoint_sha256: str,
        algorithm_name: str = "sac",
        pedal_modes: int = 4,
        hybrid_mode_distribution: str = "legacy_categorical_v1",
        model_layout: Mapping[str, Any] | None = None,
    ) -> None:
        if observation_dim <= 0:
            raise DeterministicEvaluationError("frozen actor observation dimension is invalid")
        if not hidden_sizes or any(
            isinstance(width, bool) or not isinstance(width, int) or width <= 0
            for width in hidden_sizes
        ):
            raise DeterministicEvaluationError("frozen actor hidden sizes are invalid")
        self.torch = _torch()
        self.observation_dim = observation_dim
        self.action_dim = 3
        if algorithm_name not in {"sac", "hybrid_sac", "qrsac", "hybrid_crossq_v1"}:
            raise DeterministicEvaluationError("unsupported frozen actor algorithm")
        if (
            isinstance(pedal_modes, bool)
            or not isinstance(pedal_modes, int)
            or pedal_modes not in {3, 4}
        ):
            raise DeterministicEvaluationError("frozen actor pedal_modes must be 3 or 4")
        self.algorithm_name = algorithm_name
        self.pedal_modes = pedal_modes
        if hybrid_mode_distribution not in {"legacy_categorical_v1", "joint_residual_v1"}:
            raise DeterministicEvaluationError("unsupported frozen actor mode-distribution schema")
        if hybrid_mode_distribution == "joint_residual_v1" and (
            algorithm_name not in {"hybrid_sac", "qrsac", "hybrid_crossq_v1"} or pedal_modes != 4
        ):
            raise DeterministicEvaluationError(
                "joint-residual frozen actor requires four hybrid modes"
            )
        self.hybrid_mode_distribution = hybrid_mode_distribution
        self._geometry_preview_enabled = model_layout is not None
        self.model_layout: dict[str, Any] | None = None
        if model_layout is not None:
            try:
                self.model_layout = _validate_geometry_preview_actor_layout(
                    model_layout, observation_dim=observation_dim,
                    hidden_sizes=hidden_sizes, algorithm_name=algorithm_name,
                    pedal_modes=pedal_modes,
                    hybrid_mode_distribution=hybrid_mode_distribution,
                )
            except DistributedCollectorError as exc:
                raise DeterministicEvaluationError(
                    "frozen geometry preview model layout admission failed"
                ) from exc
        self.source_checkpoint_sha256 = source_checkpoint_sha256.lower()
        torch_state = self.torch.random.get_rng_state().clone()
        try:
            self.actor = self._build_actor(tuple(hidden_sizes))
            self._load_actor_state(actor_state)
        finally:
            self.torch.random.set_rng_state(torch_state)
        self.actor.eval()
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)
            if parameter.grad is not None:
                parameter.grad = None
        self.initial_parameter_digest = self.parameter_digest()

    def _build_actor(self, hidden_sizes: tuple[int, ...]) -> Any:
        torch = self.torch
        nn = torch.nn
        observation_dim = self.observation_dim
        pedal_modes = self.pedal_modes
        mode_distribution = self.hybrid_mode_distribution
        preview_layout = self.model_layout

        if self.algorithm_name == "sac":

            class FrozenActor(nn.Module):  # type: ignore[name-defined, misc]
                def __init__(self) -> None:
                    super().__init__()
                    layers: list[Any] = []
                    previous = observation_dim
                    for width in hidden_sizes:
                        layers.extend((nn.Linear(previous, width), nn.ReLU()))
                        previous = width
                    layers.append(nn.Linear(previous, 6))
                    self.network = nn.Sequential(*layers)
                    self.register_buffer("action_scale", torch.tensor([1.0, 0.5, 0.5]))
                    self.register_buffer("action_bias", torch.tensor([0.0, 0.5, 0.5]))

                def deterministic(self, observation: Any) -> Any:
                    mean, _log_std = self.network(observation).chunk(2, dim=-1)
                    return torch.tanh(mean) * self.action_scale + self.action_bias

            return FrozenActor().cpu()

        class FrozenHybridActor(nn.Module):  # type: ignore[name-defined, misc]
            def __init__(self) -> None:
                super().__init__()
                layers: list[Any] = []
                previous = observation_dim
                for width in hidden_sizes:
                    layers.extend((nn.Linear(previous, width), nn.ReLU()))
                    previous = width
                self.trunk = nn.Sequential(*layers)
                self.steering_head = nn.Linear(previous, 2)
                actor_pedal_logits = 4 if pedal_modes == 3 else pedal_modes
                self.pedal_logits = nn.Linear(previous, actor_pedal_logits)
                if mode_distribution == "joint_residual_v1":
                    self.joint_head = nn.Linear(previous, 1)
                if preview_layout is not None:
                    from tmrl_speedrun.geometry_preview_models import SplitPrefixAffine

                    self.trunk[0] = SplitPrefixAffine.from_linear(
                        self.trunk[0], role="actor", schema_version=1,
                    )

            def deterministic(self, observation: Any) -> Any:
                hidden = self.trunk(observation)
                steering_mean, _steering_log_std = self.steering_head(hidden).chunk(2, dim=-1)
                steering = torch.tanh(steering_mean)
                pedal_logits = self.pedal_logits(hidden)
                if pedal_modes == 3 or mode_distribution == "joint_residual_v1":
                    pedal_logits = torch.stack(
                        (
                            torch.logaddexp(pedal_logits[:, 0], pedal_logits[:, 3]),
                            pedal_logits[:, 1],
                            pedal_logits[:, 2],
                        ),
                        dim=1,
                    )
                    if mode_distribution == "joint_residual_v1":
                        joint = torch.logsumexp(pedal_logits, dim=1, keepdim=True)
                        pedal_logits = torch.cat(
                            (pedal_logits, joint + self.joint_head(hidden)), dim=1,
                        )
                pedal_index = pedal_logits.argmax(dim=-1, keepdim=True)
                throttle = pedal_index == 1
                brake = pedal_index == 2
                if pedal_modes == 4:
                    throttle = throttle | (pedal_index == 3)
                    brake = brake | (pedal_index == 3)
                throttle = throttle.to(steering.dtype)
                brake = brake.to(steering.dtype)
                return torch.cat((steering, throttle, brake), dim=-1)

        return FrozenHybridActor().cpu()

    def _load_actor_state(self, actor_state: Mapping[str, Any]) -> None:
        expected = self.actor.state_dict()
        if set(actor_state) != set(expected):
            raise DeterministicEvaluationError("frozen actor state keys do not match SAC actor")
        copied: dict[str, Any] = {}
        for name, expected_value in expected.items():
            observed = actor_state[name]
            if not self.torch.is_tensor(observed):
                raise DeterministicEvaluationError(f"actor state {name} is not a tensor")
            tensor = observed.detach().cpu()
            if tensor.shape != expected_value.shape or tensor.dtype != expected_value.dtype:
                raise DeterministicEvaluationError(
                    f"actor state {name} shape or dtype does not match"
                )
            if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
                self.torch.isfinite(tensor).all().item()
            ):
                raise DeterministicEvaluationError(f"actor state {name} is non-finite")
            copied[name] = tensor.clone()
        try:
            self.actor.load_state_dict(copied, strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise DeterministicEvaluationError(f"could not load frozen actor: {exc}") from exc

    @property
    def parameters_frozen(self) -> bool:
        return all(not parameter.requires_grad for parameter in self.actor.parameters())

    def parameter_digest(self) -> str:
        state = {
            name: tensor.detach().cpu().clone() for name, tensor in self.actor.state_dict().items()
        }
        return state_digest(state)

    def require_unchanged(self) -> str:
        if not self._geometry_preview_enabled and self.model_layout is not None:
            raise DeterministicEvaluationError("legacy frozen actor acquired preview metadata")
        if self._geometry_preview_enabled:
            try:
                _validate_geometry_preview_actor_layout(
                    self.model_layout, observation_dim=self.observation_dim,
                    hidden_sizes=(64, 64), algorithm_name=self.algorithm_name,
                    pedal_modes=self.pedal_modes,
                    hybrid_mode_distribution=self.hybrid_mode_distribution,
                )
                from tmrl_speedrun.geometry_preview_models import SplitPrefixAffine

                first = self.actor.trunk[0]
                if (
                    type(first) is not SplitPrefixAffine
                    or type(first.role) is not str or first.role != "actor"
                    or type(first.schema_version) is not int or first.schema_version != 1
                    or type(first.in_features) is not int or first.in_features != 112
                    or type(first.out_features) is not int or first.out_features != 64
                    or tuple(first.weight.shape) != (64, 112)
                    or tuple(first.bias.shape) != (64,)
                    or set(first._parameters) != {"weight", "bias"}
                    or first._buffers or first._modules
                ):
                    raise DeterministicEvaluationError("frozen split-prefix architecture changed")
            except (DistributedCollectorError, AttributeError, IndexError, TypeError) as exc:
                raise DeterministicEvaluationError(
                    "frozen geometry preview model layout changed"
                ) from exc
        observed = self.parameter_digest()
        if observed != self.initial_parameter_digest:
            raise DeterministicEvaluationError("frozen actor parameters changed during evaluation")
        if not self.parameters_frozen:
            raise DeterministicEvaluationError("frozen actor acquired trainable parameters")
        if any(parameter.grad is not None for parameter in self.actor.parameters()):
            raise DeterministicEvaluationError("frozen actor accumulated gradients")
        return observed

    def act(self, observation: Sequence[float] | NDArray[np.floating[Any]]) -> Action:
        array = np.asarray(observation, dtype=np.float32)
        if array.shape != (self.observation_dim,) or not np.isfinite(array).all():
            raise DeterministicEvaluationError("frozen actor observation is invalid")
        rng_before = self.torch.random.get_rng_state().clone()
        with self.torch.inference_mode():
            tensor = self.torch.as_tensor(array, dtype=self.torch.float32).unsqueeze(0)
            action = self.actor.deterministic(tensor).squeeze(0)
        if not self.torch.equal(rng_before, self.torch.random.get_rng_state()):
            raise DeterministicEvaluationError("deterministic actor unexpectedly consumed RNG")
        values = action.cpu().numpy().astype(np.float32, copy=False)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise DeterministicEvaluationError("deterministic actor produced an invalid action")
        return Action(float(values[0]), float(values[1]), float(values[2]))


@dataclass(frozen=True, slots=True)
class FrozenPolicySource:
    checkpoint: ImmutableFileStamp
    parameter_digest: str
    core_state_sha256: str
    observation_dim: int
    actor_revision: int
    actor_source_transition_id: int
    actor_source_training_updates: int
    environment_steps: int
    training_updates: int
    best_progress_m: float
    best_finish_time_ms: int | None
    checkpoint_kind: str | None = None
    resume_eligible: bool | None = None
    clean_stop_reason: str | None = None


@dataclass(frozen=True, slots=True)
class FrozenActorPilotSource:
    """Diagnostic actor provenance, never a fabricated production checkpoint state."""

    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    parameter_digest: str
    role: str
    ledger: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FrozenCriticSwapSource:
    """Quarantined critic-swap actor provenance, not a trainable checkpoint."""

    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    donor_checkpoint: ImmutableFileStamp
    parameter_digest: str
    role: str
    ledger: dict[str, Any]
    source_pins: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FrozenCriticDoseSource:
    """Frozen dose diagnostic with an authenticated, immutable old50 midpoint."""

    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    donor_checkpoint: ImmutableFileStamp
    midpoint_capsule: ImmutableFileStamp
    parameter_digest: str
    role: str
    dose_attempts: int
    ledger: dict[str, Any]
    source_pins: dict[str, Any]
    midpoint_verification: dict[str, Any]


def _load_resume_state(
    *,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
) -> tuple[DistributedMigrationBundle, DistributedResumeState, ImmutableFileStamp]:
    source_stamp = immutable_file_stamp(checkpoint_path)
    if source_stamp.sha256.lower() != expected_checkpoint_sha256.lower():
        raise DeterministicEvaluationError("evaluation checkpoint SHA-256 mismatch")
    bundle = load_migration_bundle(
        migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
    )
    resume = load_distributed_evaluation_checkpoint(
        checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        config=config,
        bundle=bundle,
        bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
    )
    require_immutable_file_unchanged(source_stamp)
    return bundle, resume, source_stamp


def _validated_checkpoint_capability(
    resume: DistributedResumeState,
) -> tuple[str, bool, str | None]:
    """Project loader-verified authority, not synthetic gate markers or filenames."""

    kind = resume.payload.get("kind")
    runtime = resume.payload.get("distributed_runtime")
    runtime_schema = resume.source_runtime_schema_version
    if not isinstance(runtime, Mapping):
        raise DeterministicEvaluationError("validated checkpoint runtime capability is missing")
    if type(runtime_schema) is not int:
        raise DeterministicEvaluationError("validated checkpoint capability schema is invalid")
    if runtime_schema == DISTRIBUTED_RUNTIME_SCHEMA_VERSION:
        eligible = runtime.get("resume_eligible")
        reason = runtime.get("clean_stop_reason")
        if kind == "distributed_evaluation_gate":
            if (
                eligible is not False or reason is not None
                or resume.clean_stop_reason != "evaluation_gate_snapshot"
            ):
                raise DeterministicEvaluationError(
                    "validated evaluation-gate capability is invalid"
                )
            return kind, False, None
        if (
            kind == "distributed_final" and eligible is True
            and isinstance(reason, str) and bool(reason.strip())
            and reason != "evaluation_gate_snapshot" and reason == resume.clean_stop_reason
        ):
            return kind, True, reason
    elif runtime_schema == 1:
        # An attested legacy final has no authoritative runtime flag. Only the
        # strict loader's explicit three-artifact attestation proves clean resume.
        proof = resume.legacy_v1_attestation_provenance
        if (
            kind == "distributed_final"
            and resume.clean_stop_reason == "legacy_v1_attested_clean_stop"
            and isinstance(proof, Mapping) and type(proof.get("schema_version")) is int
            and proof.get("schema_version") == 1
            and proof.get("kind") == "legacy_runtime_v1_three_artifact_clean_stop_attestation"
        ):
            return kind, True, resume.clean_stop_reason
    raise DeterministicEvaluationError("validated checkpoint capability is inconsistent")


def load_frozen_final_policy(
    *,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
) -> tuple[FrozenDeterministicSACPolicy, FrozenPolicySource]:
    """Strictly load a final/gate checkpoint and expose only its frozen mean actor."""

    if (
        config.algorithm.name not in {"sac", "hybrid_sac", "qrsac", "hybrid_crossq_v1"}
        or config.algorithm.device != "cuda:0"
    ):
        raise DeterministicEvaluationError(
            "evaluation identity config must describe the distributed cuda:0 SAC lineage"
        )
    _bundle, resume, source_stamp = _load_resume_state(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
    )
    checkpoint_kind, resume_eligible, clean_stop_reason = _validated_checkpoint_capability(resume)
    learner = resume.payload.get("learner")
    if not isinstance(learner, Mapping):
        raise DeterministicEvaluationError("evaluation checkpoint learner state is missing")
    actor_state = learner.get("actor")
    if not isinstance(actor_state, Mapping):
        raise DeterministicEvaluationError("evaluation checkpoint actor state is missing")
    observation_dim = learner.get("observation_dim")
    if isinstance(observation_dim, bool) or not isinstance(observation_dim, int):
        raise DeterministicEvaluationError("evaluation observation dimension is invalid")
    policy = FrozenDeterministicSACPolicy(
        observation_dim=observation_dim,
        hidden_sizes=config.algorithm.hidden_sizes,
        algorithm_name=config.algorithm.name,
        pedal_modes=config.algorithm.pedal_modes,
        hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
        actor_state=actor_state,
        source_checkpoint_sha256=source_stamp.sha256,
        model_layout=_geometry_preview_actor_layout(config, observation_dim=observation_dim),
    )
    return policy, FrozenPolicySource(
        checkpoint=source_stamp,
        parameter_digest=policy.parameter_digest(),
        core_state_sha256=resume.core_state_sha256,
        observation_dim=observation_dim,
        actor_revision=resume.actor_revision,
        actor_source_transition_id=resume.actor_source_transition_id,
        actor_source_training_updates=resume.actor_source_training_updates,
        environment_steps=resume.environment_steps,
        training_updates=resume.training_updates,
        best_progress_m=resume.best_progress_m,
        best_finish_time_ms=resume.best_finish_time_ms,
        checkpoint_kind=checkpoint_kind,
        resume_eligible=resume_eligible,
        clean_stop_reason=clean_stop_reason,
    )


def verify_frozen_final_policy_unchanged(
    *,
    before: FrozenPolicySource,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
) -> FrozenPolicySource:
    policy, after = load_frozen_final_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
    )
    policy.require_unchanged()
    if after != before:
        raise DeterministicEvaluationError(
            "strict checkpoint or actor parameters changed during deterministic evaluation"
        )
    return after


def load_frozen_actor_pilot_policy(
    *,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    actor_pilot_path: str | Path,
    expected_actor_pilot_sha256: str,
    reference_refresh_pilot_comparison: bool = False,
    signed_objective_pilot_comparison: bool = False,
) -> tuple[FrozenDeterministicSACPolicy, FrozenActorPilotSource]:
    """Load an actor-only diagnostic capsule after strictly authenticating its parent.

    This separate admission path does not extend migration, production, or checkpoint
    schemas. The capsule is decoded with the tensor-only safe loader, and exposes only
    frozen CPU inference plus diagnostic provenance, not learner/replay/optimizer state.
    """

    if type(reference_refresh_pilot_comparison) is not bool:
        raise DeterministicEvaluationError("reference refresh comparison flag must be boolean")
    if type(signed_objective_pilot_comparison) is not bool:
        raise DeterministicEvaluationError("signed objective comparison flag must be boolean")
    if signed_objective_pilot_comparison and reference_refresh_pilot_comparison:
        raise DeterministicEvaluationError("actor pilot comparison scopes are mutually exclusive")
    pilot_stamp = immutable_file_stamp(actor_pilot_path)
    if pilot_stamp.sha256 != expected_actor_pilot_sha256:
        raise DeterministicEvaluationError("actor pilot capsule SHA-256 mismatch")
    parent_policy, parent = load_frozen_final_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
    )
    config_identity = _continuation_identity(config, observation_dim=parent.observation_dim)
    if config_identity["sha256"] != expected_distributed_identity_sha256:
        raise DeterministicEvaluationError("actor pilot runtime config identity mismatch")
    try:
        capsule = _torch().load(pilot_stamp.path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise DeterministicEvaluationError("actor pilot capsule safe decoding failed") from exc
    require_immutable_file_unchanged(pilot_stamp)
    if not isinstance(capsule, dict):
        raise DeterministicEvaluationError("actor pilot capsule must be an object")
    try:
        kind = capsule.get("kind")
        if type(kind) is not str:
            raise ValueError("unknown actor pilot capsule kind")
        if signed_objective_pilot_comparison:
            signed = importlib.import_module("tmrl_speedrun.offline_signed_actor_probe")
            if kind != signed.CAPSULE_KIND:
                raise ValueError("signed objective comparison requires its new capsule kind")
            validate_actor_capsule = signed.validate_actor_capsule
        else:
            legacy = importlib.import_module("tmrl_speedrun.offline_actor_pilot")
            if kind == legacy.CAPSULE_KIND:
                if reference_refresh_pilot_comparison:
                    raise ValueError("reference refresh comparison requires its new capsule kind")
                validate_actor_capsule = legacy.validate_actor_capsule
            else:
                reference = importlib.import_module("tmrl_speedrun.offline_reference_refresh_pilot")
                if kind != reference.CAPSULE_KIND:
                    raise ValueError("unknown actor pilot capsule kind")
                if not reference_refresh_pilot_comparison:
                    raise ValueError(
                        "reference refresh capsule requires its explicit comparison flag"
                    )
                validate_actor_capsule = reference.validate_actor_capsule
        validate_actor_capsule(
            capsule,
            expected_parent_sha256=parent.checkpoint.sha256,
            expected_parent_actor_sha256=parent.parameter_digest,
            expected_config_identity_sha256=config_identity["sha256"],
        )
    except Exception as exc:
        raise DeterministicEvaluationError(f"actor pilot capsule validation failed: {exc}") from exc
    architecture = {
        "observation_dim": parent.observation_dim,
        "hidden_sizes": list(config.algorithm.hidden_sizes),
        "algorithm_name": config.algorithm.name,
        "pedal_modes": config.algorithm.pedal_modes,
        "hybrid_mode_distribution": config.algorithm.hybrid_mode_distribution,
    }
    if capsule.get("architecture") != architecture:
        raise DeterministicEvaluationError("actor pilot architecture differs from strict parent")
    actor_state = capsule.get("actor")
    ledger = capsule.get("ledger")
    role = capsule.get("role")
    if (
        not isinstance(actor_state, dict)
        or not isinstance(ledger, dict)
        or not isinstance(role, str)
        or role not in (
            {"descent", "ascent"} if signed_objective_pilot_comparison else {"control", "treatment"}
        )
    ):
        raise DeterministicEvaluationError("actor pilot actor/role/ledger fields are invalid")
    policy = FrozenDeterministicSACPolicy(
        observation_dim=parent.observation_dim,
        hidden_sizes=config.algorithm.hidden_sizes,
        actor_state=actor_state,
        source_checkpoint_sha256=pilot_stamp.sha256,
        algorithm_name=config.algorithm.name,
        pedal_modes=config.algorithm.pedal_modes,
        hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
        model_layout=_geometry_preview_actor_layout(
            config, observation_dim=parent.observation_dim,
        ),
    )
    if parent_policy.require_unchanged() != parent.parameter_digest:
        raise DeterministicEvaluationError("actor pilot strict parent actor digest mismatch")
    require_immutable_file_unchanged(parent.checkpoint)
    require_immutable_file_unchanged(pilot_stamp)
    return policy, FrozenActorPilotSource(
        parent=parent,
        pilot=pilot_stamp,
        parameter_digest=policy.require_unchanged(),
        role=role,
        ledger=copy.deepcopy(ledger),
    )


def verify_frozen_actor_pilot_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenActorPilotSource,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    actor_pilot_path: str | Path,
    expected_actor_pilot_sha256: str,
    reference_refresh_pilot_comparison: bool = False,
    signed_objective_pilot_comparison: bool = False,
) -> FrozenActorPilotSource:
    """Prove the active diagnostic actor, parent, and capsule survived evaluation intact."""

    if policy.require_unchanged() != before.parameter_digest:
        raise DeterministicEvaluationError("active actor pilot differs from its admitted source")
    require_immutable_file_unchanged(before.parent.checkpoint)
    require_immutable_file_unchanged(before.pilot)
    reloaded_policy, after = load_frozen_actor_pilot_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
        actor_pilot_path=actor_pilot_path,
        expected_actor_pilot_sha256=expected_actor_pilot_sha256,
        reference_refresh_pilot_comparison=reference_refresh_pilot_comparison,
        signed_objective_pilot_comparison=signed_objective_pilot_comparison,
    )
    reloaded_policy.require_unchanged()
    if after != before:
        raise DeterministicEvaluationError("strict actor pilot or parent changed during evaluation")
    return after


def load_frozen_critic_swap_policy(
    *,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    critic_swap_path: str | Path,
    expected_critic_swap_sha256: str,
    critic_swap_donor_checkpoint_path: str | Path,
) -> tuple[FrozenDeterministicSACPolicy, FrozenCriticSwapSource]:
    """Admit only frozen actor tensors from an authenticated diagnostic composition.

    The parent remains the genuine, nonresumable initial evaluation gate. Its
    migration bundle is verified separately from the bundle's original parent pin;
    the capsule cannot replace either artifact or introduce a production role.
    """

    from tmrl_speedrun.offline_critic_swap_pilot import (
        BASE_ACTOR_SHA256,
        BASE_BUNDLE_SHA256,
        PARENT_CHECKPOINT_SHA256,
        POST_CHECKPOINT_SHA256,
        TARGET_IDENTITY_SHA256,
        validate_critic_swap_capsule,
    )

    pilot_stamp = immutable_file_stamp(critic_swap_path)
    if pilot_stamp.sha256 != expected_critic_swap_sha256:
        raise DeterministicEvaluationError("critic swap capsule SHA-256 mismatch")
    bundle_stamp = immutable_file_stamp(migration_bundle_path)
    if bundle_stamp.sha256 != BASE_BUNDLE_SHA256:
        raise DeterministicEvaluationError("critic swap migration bundle SHA-256 mismatch")
    donor_stamp = immutable_file_stamp(critic_swap_donor_checkpoint_path)
    if donor_stamp.sha256 != POST_CHECKPOINT_SHA256:
        raise DeterministicEvaluationError("critic swap donor checkpoint SHA-256 mismatch")
    if expected_checkpoint_sha256 != PARENT_CHECKPOINT_SHA256:
        raise DeterministicEvaluationError("critic swap requires its genuine initial gate parent")
    parent_policy, parent = load_frozen_final_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
    )
    if (
        parent.checkpoint.sha256 != PARENT_CHECKPOINT_SHA256
        or parent.parameter_digest != BASE_ACTOR_SHA256
        or parent.checkpoint_kind != "distributed_evaluation_gate"
        or parent.resume_eligible is not False
        or parent.clean_stop_reason is not None
    ):
        raise DeterministicEvaluationError("critic swap parent is not the verified initial gate")
    config_identity = _continuation_identity(config, observation_dim=parent.observation_dim)
    if (
        config_identity["sha256"] != expected_distributed_identity_sha256
        or config_identity["sha256"] != TARGET_IDENTITY_SHA256
    ):
        raise DeterministicEvaluationError("critic swap runtime config identity mismatch")
    try:
        capsule = _torch().load(pilot_stamp.path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise DeterministicEvaluationError("critic swap capsule safe decoding failed") from exc
    require_immutable_file_unchanged(pilot_stamp)
    if not isinstance(capsule, dict):
        raise DeterministicEvaluationError("critic swap capsule must be an object")
    try:
        validate_critic_swap_capsule(
            capsule,
            expected_parent_sha256=parent.checkpoint.sha256,
            expected_parent_actor_sha256=parent.parameter_digest,
            expected_config_identity_sha256=config_identity["sha256"],
        )
    except Exception as exc:
        raise DeterministicEvaluationError(f"critic swap capsule validation failed: {exc}") from exc
    architecture = {
        "observation_dim": parent.observation_dim,
        "hidden_sizes": list(config.algorithm.hidden_sizes),
        "algorithm_name": config.algorithm.name,
        "pedal_modes": config.algorithm.pedal_modes,
        "hybrid_mode_distribution": config.algorithm.hybrid_mode_distribution,
    }
    if capsule.get("architecture") != architecture:
        raise DeterministicEvaluationError("critic swap architecture differs from strict parent")
    actor_state = capsule.get("actor")
    ledger = capsule.get("ledger")
    source_pins = capsule.get("source_pins")
    role = capsule.get("role")
    if (
        not isinstance(actor_state, dict) or not isinstance(ledger, dict)
        or not isinstance(source_pins, dict) or not isinstance(role, str)
        or role not in {"control", "treatment"}
        or capsule.get("diagnostic_only") is not True
        or capsule.get("resume_eligible") is not False
        or capsule.get("promotable") is not False
    ):
        raise DeterministicEvaluationError("critic swap actor/provenance/quarantine is invalid")
    policy = FrozenDeterministicSACPolicy(
        observation_dim=parent.observation_dim,
        hidden_sizes=config.algorithm.hidden_sizes,
        actor_state=actor_state,
        source_checkpoint_sha256=pilot_stamp.sha256,
        algorithm_name=config.algorithm.name,
        pedal_modes=config.algorithm.pedal_modes,
        hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
        model_layout=_geometry_preview_actor_layout(
            config, observation_dim=parent.observation_dim,
        ),
    )
    if parent_policy.require_unchanged() != parent.parameter_digest:
        raise DeterministicEvaluationError("critic swap strict parent actor digest mismatch")
    for stamp in (parent.checkpoint, pilot_stamp, bundle_stamp, donor_stamp):
        require_immutable_file_unchanged(stamp)
    return policy, FrozenCriticSwapSource(
        parent=parent, pilot=pilot_stamp, migration_bundle=bundle_stamp,
        donor_checkpoint=donor_stamp,
        parameter_digest=policy.require_unchanged(), role=role,
        ledger=copy.deepcopy(ledger), source_pins=copy.deepcopy(source_pins),
    )


def verify_frozen_critic_swap_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenCriticSwapSource,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    critic_swap_path: str | Path,
    expected_critic_swap_sha256: str,
    critic_swap_donor_checkpoint_path: str | Path,
) -> FrozenCriticSwapSource:
    """Strictly reload the diagnostic capsule and genuine gate after frozen play."""

    if policy.require_unchanged() != before.parameter_digest:
        raise DeterministicEvaluationError("active critic swap actor differs from admitted source")
    for stamp in (
        before.parent.checkpoint, before.pilot, before.migration_bundle, before.donor_checkpoint,
    ):
        require_immutable_file_unchanged(stamp)
    reloaded_policy, after = load_frozen_critic_swap_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id, lineage_id=lineage_id,
        critic_swap_path=critic_swap_path,
        expected_critic_swap_sha256=expected_critic_swap_sha256,
        critic_swap_donor_checkpoint_path=critic_swap_donor_checkpoint_path,
    )
    reloaded_policy.require_unchanged()
    if after != before:
        raise DeterministicEvaluationError("strict critic swap or parent changed during evaluation")
    return after


def load_frozen_critic_dose_policy(
    *,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    critic_dose_path: str | Path,
    expected_critic_dose_sha256: str,
    critic_dose_donor_checkpoint_path: str | Path,
    critic_dose_midpoint_capsule_path: str | Path,
) -> tuple[FrozenDeterministicSACPolicy, FrozenCriticDoseSource]:
    """Admit only a CPU-frozen diagnostic actor, never the capsule's Adam state.

    Both the dose protocol and historical midpoint protocol remain strict and
    distinct. File pins authenticate the real initial gate, original migration,
    donor, old50 capsule, and new capsule without reinterpreting any historical hash.
    """

    from tmrl_speedrun.offline_critic_dose_pilot import (
        BASE_ACTOR_SHA256,
        BASE_BUNDLE_SHA256,
        MIDPOINT_CAPSULE_SHA256,
        PARENT_CHECKPOINT_SHA256,
        POST_CHECKPOINT_SHA256,
        TARGET_IDENTITY_SHA256,
        validate_critic_dose_capsule,
    )
    from tmrl_speedrun.offline_critic_swap_pilot import load_critic_swap_capsule

    pilot_stamp = immutable_file_stamp(critic_dose_path)
    if pilot_stamp.sha256 != expected_critic_dose_sha256:
        raise DeterministicEvaluationError("critic dose capsule SHA-256 mismatch")
    bundle_stamp = immutable_file_stamp(migration_bundle_path)
    if bundle_stamp.sha256 != BASE_BUNDLE_SHA256:
        raise DeterministicEvaluationError("critic dose migration bundle SHA-256 mismatch")
    donor_stamp = immutable_file_stamp(critic_dose_donor_checkpoint_path)
    if donor_stamp.sha256 != POST_CHECKPOINT_SHA256:
        raise DeterministicEvaluationError("critic dose donor checkpoint SHA-256 mismatch")
    midpoint_stamp = immutable_file_stamp(critic_dose_midpoint_capsule_path)
    if midpoint_stamp.sha256 != MIDPOINT_CAPSULE_SHA256:
        raise DeterministicEvaluationError("critic dose midpoint capsule SHA-256 mismatch")
    if expected_checkpoint_sha256 != PARENT_CHECKPOINT_SHA256:
        raise DeterministicEvaluationError("critic dose requires its genuine initial gate parent")
    parent_policy, parent = load_frozen_final_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id, lineage_id=lineage_id,
    )
    if (
        parent.checkpoint.sha256 != PARENT_CHECKPOINT_SHA256
        or parent.parameter_digest != BASE_ACTOR_SHA256
        or parent.checkpoint_kind != "distributed_evaluation_gate"
        or parent.resume_eligible is not False or parent.clean_stop_reason is not None
    ):
        raise DeterministicEvaluationError("critic dose parent is not the verified initial gate")
    config_identity = _continuation_identity(config, observation_dim=parent.observation_dim)
    if (
        config_identity["sha256"] != expected_distributed_identity_sha256
        or config_identity["sha256"] != TARGET_IDENTITY_SHA256
    ):
        raise DeterministicEvaluationError("critic dose runtime config identity mismatch")
    try:
        load_critic_swap_capsule(
            Path(midpoint_stamp.path), expected_sha256=MIDPOINT_CAPSULE_SHA256,
            expected_role="treatment",
        )
    except Exception as exc:
        raise DeterministicEvaluationError(
            f"critic dose midpoint validation failed: {exc}"
        ) from exc
    require_immutable_file_unchanged(midpoint_stamp)
    try:
        capsule = _torch().load(pilot_stamp.path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise DeterministicEvaluationError("critic dose capsule safe decoding failed") from exc
    require_immutable_file_unchanged(pilot_stamp)
    if not isinstance(capsule, dict):
        raise DeterministicEvaluationError("critic dose capsule must be an object")
    try:
        validate_critic_dose_capsule(
            capsule,
            expected_parent_sha256=parent.checkpoint.sha256,
            expected_parent_actor_sha256=parent.parameter_digest,
            expected_config_identity_sha256=config_identity["sha256"],
        )
    except Exception as exc:
        raise DeterministicEvaluationError(f"critic dose capsule validation failed: {exc}") from exc
    architecture = {
        "observation_dim": parent.observation_dim,
        "hidden_sizes": list(config.algorithm.hidden_sizes),
        "algorithm_name": config.algorithm.name,
        "pedal_modes": config.algorithm.pedal_modes,
        "hybrid_mode_distribution": config.algorithm.hybrid_mode_distribution,
    }
    if capsule.get("architecture") != architecture:
        raise DeterministicEvaluationError("critic dose architecture differs from strict parent")
    actor_state = capsule.get("actor")
    ledger = capsule.get("ledger")
    source_pins = capsule.get("source_pins")
    role = capsule.get("role")
    dose_attempts = capsule.get("dose_attempts")
    midpoint_verification = capsule.get("midpoint_verification")
    if (
        not isinstance(actor_state, dict) or not isinstance(ledger, dict)
        or not isinstance(source_pins, dict) or not isinstance(midpoint_verification, dict)
        or role != "treatment"
        or type(dose_attempts) is not int or dose_attempts not in {25, 100}
        or type(ledger.get("attempted")) is not int or ledger["attempted"] != dose_attempts
        or capsule.get("diagnostic_only") is not True
        or capsule.get("resume_eligible") is not False or capsule.get("promotable") is not False
    ):
        raise DeterministicEvaluationError("critic dose actor/provenance/quarantine is invalid")
    policy = FrozenDeterministicSACPolicy(
        observation_dim=parent.observation_dim, hidden_sizes=config.algorithm.hidden_sizes,
        actor_state=actor_state, source_checkpoint_sha256=pilot_stamp.sha256,
        algorithm_name=config.algorithm.name, pedal_modes=config.algorithm.pedal_modes,
        hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
        model_layout=_geometry_preview_actor_layout(
            config, observation_dim=parent.observation_dim,
        ),
    )
    if parent_policy.require_unchanged() != parent.parameter_digest:
        raise DeterministicEvaluationError("critic dose strict parent actor digest mismatch")
    for stamp in (parent.checkpoint, pilot_stamp, bundle_stamp, donor_stamp, midpoint_stamp):
        require_immutable_file_unchanged(stamp)
    return policy, FrozenCriticDoseSource(
        parent=parent, pilot=pilot_stamp, migration_bundle=bundle_stamp,
        donor_checkpoint=donor_stamp, midpoint_capsule=midpoint_stamp,
        parameter_digest=policy.require_unchanged(), role=role, dose_attempts=dose_attempts,
        ledger=copy.deepcopy(ledger), source_pins=copy.deepcopy(source_pins),
        midpoint_verification=copy.deepcopy(midpoint_verification),
    )


def verify_frozen_critic_dose_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenCriticDoseSource,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    critic_dose_path: str | Path,
    expected_critic_dose_sha256: str,
    critic_dose_donor_checkpoint_path: str | Path,
    critic_dose_midpoint_capsule_path: str | Path,
) -> FrozenCriticDoseSource:
    """Reload the dose and old50 protocols and prove all sources stayed immutable."""

    if policy.require_unchanged() != before.parameter_digest:
        raise DeterministicEvaluationError("active critic dose actor differs from admitted source")
    for stamp in (
        before.parent.checkpoint, before.pilot, before.migration_bundle,
        before.donor_checkpoint, before.midpoint_capsule,
    ):
        require_immutable_file_unchanged(stamp)
    reloaded_policy, after = load_frozen_critic_dose_policy(
        config=config, migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path, expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id, lineage_id=lineage_id,
        critic_dose_path=critic_dose_path, expected_critic_dose_sha256=expected_critic_dose_sha256,
        critic_dose_donor_checkpoint_path=critic_dose_donor_checkpoint_path,
        critic_dose_midpoint_capsule_path=critic_dose_midpoint_capsule_path,
    )
    reloaded_policy.require_unchanged()
    if after != before:
        raise DeterministicEvaluationError("strict critic dose or parent changed during evaluation")
    return after


class EvaluationEnvironment(Protocol):
    @property
    def observation_dim(self) -> int: ...

    def start(self) -> None: ...

    def reset(
        self,
        *,
        perform_restart: bool,
        timeout_s: float,
        restart_intent: str | None = None,
    ) -> ResetResult: ...

    def step(self, requested: Action) -> EnvironmentStep: ...

    def neutral(self) -> None: ...

    def close(self) -> None: ...


class EvaluationPolicy(Protocol):
    def act(self, observation: Sequence[float] | NDArray[np.floating[Any]]) -> Action: ...

    def require_unchanged(self) -> str: ...


@dataclass(frozen=True, slots=True)
class EvaluationAttempt:
    attempt: int
    steps: int
    duration_s: float
    reason: str
    terminated: bool
    truncated: bool
    finish_time_ms: int | None
    max_progress_m: float
    final_progress_m: float
    reached_1000m: bool
    reached_2000m: bool
    progress_crossing_times_ms: dict[str, int]
    progress_crossing_sequences: dict[str, int]
    sector_750_1000_time_ms: int | None
    sector_1500_2000_time_ms: int | None
    reward: float
    reward_components: dict[str, float]
    start_sequence: int
    end_sequence: int
    start_time_ms: int
    end_race_time_ms: int
    reset_trigger_reason: str
    reset_evidence: tuple[str, ...]
    action_stream_sha256: str
    mean_steering: float
    mean_abs_steering: float
    steering_std: float
    max_abs_steering: float
    throttle_fraction: float
    brake_fraction: float
    neutral_fraction: float
    control_health_samples: int = 0
    control_interruptions: int = 0
    max_control_interval_s: float = 0.0
    steering_limiter_diagnostics: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class DeterministicEvaluationSummary:
    attempts_requested: int
    attempts_completed: int
    finish_count: int
    finish_rate: float
    finish_times_ms: tuple[int, ...]
    best_finish_time_ms: int | None
    median_finish_time_ms: float | None
    mean_finish_time_ms: float | None
    median_progress_m: float
    mean_progress_m: float
    worst_progress_m: float
    best_progress_m: float
    reached_1000m_count: int
    reached_2000m_count: int
    sector_750_1000_times_ms: tuple[int, ...]
    median_sector_750_1000_time_ms: float | None
    sector_1500_2000_times_ms: tuple[int, ...]
    median_sector_1500_2000_time_ms: float | None
    terminal_reason_counts: dict[str, int]
    failure_reason_counts: dict[str, int]
    reset_trigger_counts: dict[str, int]
    initial_fresh_restart_confirmed: bool
    between_attempt_restarts_confirmed: int
    total_environment_steps: int
    elapsed_s: float
    attempts: tuple[EvaluationAttempt, ...]
    parameter_digest_before: str
    parameter_digest_after: str
    environment_closed_monotonic_ns: int
    control_interruption_threshold_s: float | None = None
    control_health_samples: int = 0
    control_interruptions: int = 0
    max_control_interval_s: float = 0.0


AttemptSink = Callable[[EvaluationAttempt], None]
StepSink = Callable[[int, int, Action, EnvironmentStep], None]


def _summary(
    *,
    requested: int,
    attempts: list[EvaluationAttempt],
    parameter_before: str,
    parameter_after: str,
    elapsed_s: float,
    environment_closed_monotonic_ns: int,
    control_interruption_threshold_s: float | None = None,
) -> DeterministicEvaluationSummary:
    progresses = [attempt.max_progress_m for attempt in attempts]
    finish_times = [
        attempt.finish_time_ms for attempt in attempts if attempt.finish_time_ms is not None
    ]
    first_sector_times = [
        attempt.sector_750_1000_time_ms
        for attempt in attempts
        if attempt.sector_750_1000_time_ms is not None
    ]
    second_sector_times = [
        attempt.sector_1500_2000_time_ms
        for attempt in attempts
        if attempt.sector_1500_2000_time_ms is not None
    ]
    reasons = Counter(attempt.reason for attempt in attempts)
    failures = Counter(attempt.reason for attempt in attempts if attempt.reason != "finish")
    resets = Counter(attempt.reset_trigger_reason for attempt in attempts)
    return DeterministicEvaluationSummary(
        attempts_requested=requested,
        attempts_completed=len(attempts),
        finish_count=len(finish_times),
        finish_rate=len(finish_times) / len(attempts),
        finish_times_ms=tuple(finish_times),
        best_finish_time_ms=min(finish_times) if finish_times else None,
        median_finish_time_ms=(float(statistics.median(finish_times)) if finish_times else None),
        mean_finish_time_ms=float(statistics.fmean(finish_times)) if finish_times else None,
        median_progress_m=float(statistics.median(progresses)),
        mean_progress_m=float(statistics.fmean(progresses)),
        worst_progress_m=min(progresses),
        best_progress_m=max(progresses),
        reached_1000m_count=sum(value >= 1000.0 for value in progresses),
        reached_2000m_count=sum(value >= 2000.0 for value in progresses),
        sector_750_1000_times_ms=tuple(first_sector_times),
        median_sector_750_1000_time_ms=(
            float(statistics.median(first_sector_times)) if first_sector_times else None
        ),
        sector_1500_2000_times_ms=tuple(second_sector_times),
        median_sector_1500_2000_time_ms=(
            float(statistics.median(second_sector_times)) if second_sector_times else None
        ),
        terminal_reason_counts=dict(sorted(reasons.items())),
        failure_reason_counts=dict(sorted(failures.items())),
        reset_trigger_counts=dict(sorted(resets.items())),
        initial_fresh_restart_confirmed=True,
        between_attempt_restarts_confirmed=max(0, len(attempts) - 1),
        total_environment_steps=sum(attempt.steps for attempt in attempts),
        elapsed_s=elapsed_s,
        attempts=tuple(attempts),
        parameter_digest_before=parameter_before,
        parameter_digest_after=parameter_after,
        environment_closed_monotonic_ns=environment_closed_monotonic_ns,
        control_interruption_threshold_s=control_interruption_threshold_s,
        control_health_samples=sum(attempt.control_health_samples for attempt in attempts),
        control_interruptions=sum(attempt.control_interruptions for attempt in attempts),
        max_control_interval_s=max(attempt.max_control_interval_s for attempt in attempts),
    )


def run_live_deterministic_evaluation(
    *,
    environment: EvaluationEnvironment,
    policy: EvaluationPolicy,
    attempts: int,
    reset_timeout_s: float,
    attempt_sink: AttemptSink | None = None,
    step_sink: StepSink | None = None,
    stop_requested: Callable[[], bool] | None = None,
    initial_baseline: ResetResult | None = None,
    reset_after_final_attempt: bool = False,
    stop_after_first_finish: bool = False,
    require_authenticated_sector_times: bool = False,
    control_interruption_threshold_s: float | None = None,
    steering_limiter_diagnostics: SteeringLimiterDiagnosticConfig | None = None,
    control_timebase_diagnostics: ControlTimebaseDiagnosticsAccumulator | None = None,
) -> DeterministicEvaluationSummary:
    """Run fixed-policy episodes without creating replay, updates, or training artifacts."""

    if attempts <= 0:
        raise ValueError("deterministic evaluation attempts must be positive")
    if reset_timeout_s <= 0:
        raise ValueError("deterministic evaluation reset timeout must be positive")
    if control_interruption_threshold_s is not None and (
        not math.isfinite(control_interruption_threshold_s)
        or control_interruption_threshold_s <= 0
    ):
        raise ValueError("control interruption threshold must be finite and positive")
    # The caller has already transferred environment ownership to this runner.
    # Even admission failures must therefore reach its neutralizing cleanup.
    parameter_before = ""
    completed: list[EvaluationAttempt] = []
    started_at = time.perf_counter()
    environment_closed_monotonic_ns = 0
    failure: BaseException | None = None
    result_summary: DeterministicEvaluationSummary | None = None
    try:
        parameter_before = policy.require_unchanged()
        environment.start()
        baseline = (
            initial_baseline
            if initial_baseline is not None
            else environment.reset(perform_restart=False, timeout_s=reset_timeout_s)
        )
        expected_session_id = baseline.frame.session_id
        expected_map_uid_fingerprint = baseline.frame.map_uid_fingerprint
        reset = environment.reset(
            perform_restart=True,
            timeout_s=reset_timeout_s,
            restart_intent="evaluation_start",
        )
        identity_change = _live_identity_change_reason(
            reset.frame,
            expected_session_id=expected_session_id,
            expected_map_uid_fingerprint=expected_map_uid_fingerprint,
        )
        if identity_change is not None:
            raise DeterministicEvaluationError(
                "initial deterministic evaluation restart changed identity: " + identity_change
            )
        reset_trigger = "evaluation_start"
        if control_timebase_diagnostics is not None:
            control_timebase_diagnostics.on_reset(
                reset, reason=reset_trigger, clock_ns=time.monotonic_ns(),
            )
        reset_evidence = tuple(_reset_audit(environment)["evidence"])
        total_steps = 0

        for attempt_number in range(1, attempts + 1):
            observation = reset.observation
            policy_input_frame = reset.frame
            maximum_progress = reset.projection.max_arc_length_m
            total_reward = 0.0
            component_totals = {name: 0.0 for name in REWARD_COMPONENTS}
            steps = 0
            action_digest = hashlib.sha256()
            steering_sum = 0.0
            steering_square_sum = 0.0
            absolute_steering_sum = 0.0
            maximum_absolute_steering = 0.0
            throttle_steps = 0
            brake_steps = 0
            neutral_steps = 0
            crossing_times_ms: dict[str, int] = {}
            crossing_sequences: dict[str, int] = {}
            attempt_started = time.perf_counter()
            previous_control_boundary = attempt_started
            control_health_samples = 0
            control_interruptions = 0
            max_control_interval_s = 0.0
            limiter_diagnostics = (
                SteeringLimiterDiagnosticsAccumulator(steering_limiter_diagnostics)
                if steering_limiter_diagnostics is not None
                else None
            )
            terminal: EnvironmentStep | None = None
            while terminal is None:
                if stop_requested is not None and stop_requested():
                    # Accept an authenticated play stop only at a policy decision boundary,
                    # and release the controller before any observer or artifact work.
                    environment.neutral()
                    raise DeterministicEvaluationStopped(
                        "authenticated deterministic-play stop requested"
                    )
                if control_timebase_diagnostics is not None:
                    control_timebase_diagnostics.before_policy(
                        observation, input_frame=policy_input_frame,
                        clock_ns=time.monotonic_ns(),
                    )
                requested = policy.act(observation)
                if control_timebase_diagnostics is not None:
                    control_timebase_diagnostics.after_policy(
                        requested, clock_ns=time.monotonic_ns(),
                    )
                result = environment.step(requested)
                if control_timebase_diagnostics is not None:
                    control_timebase_diagnostics.after_step(
                        result, clock_ns=time.monotonic_ns(),
                    )
                policy_input_frame = result.frame
                control_boundary = time.perf_counter()
                if control_interruption_threshold_s is not None:
                    interval = max(0.0, control_boundary - previous_control_boundary)
                    control_health_samples += 1
                    max_control_interval_s = max(max_control_interval_s, interval)
                    watchdog = result.info.get("watchdog_status")
                    watchdog_failed = isinstance(watchdog, Mapping) and bool(
                        watchdog.get("failure_type")
                    )
                    control_interruptions += int(
                        interval > control_interruption_threshold_s or watchdog_failed
                    )
                previous_control_boundary = control_boundary
                unsafe_reason = _unsafe_live_boundary_reason(
                    result,
                    expected_session_id=expected_session_id,
                    expected_map_uid_fingerprint=expected_map_uid_fingerprint,
                )
                if unsafe_reason is not None:
                    raise DeterministicEvaluationError(
                        "unsafe deterministic evaluation boundary: " + unsafe_reason
                    )
                steps += 1
                total_steps += 1
                observation = result.observation
                maximum_progress = max(maximum_progress, result.projection.max_arc_length_m)
                for threshold_m in (750, 1000, 1500, 2000):
                    key = str(threshold_m)
                    if key in crossing_times_ms or maximum_progress < threshold_m:
                        continue
                    race_time_ms = int(result.frame.race_time_ms)
                    if race_time_ms <= 0:
                        raise DeterministicEvaluationError(
                            f"progress crossed {threshold_m} m without a positive race time"
                        )
                    if crossing_times_ms and race_time_ms < max(crossing_times_ms.values()):
                        raise DeterministicEvaluationError(
                            "race time regressed across authenticated progress crossings"
                        )
                    crossing_times_ms[key] = race_time_ms
                    crossing_sequences[key] = int(result.frame.sequence)
                total_reward += result.reward
                for name, value in result.reward_components.items():
                    component_totals[name] += value
                action_digest.update(struct.pack(">Q", steps))
                action_digest.update(struct.pack(">ddd", *result.executed_action.as_tuple()))
                executed = result.executed_action
                if limiter_diagnostics is not None:
                    limiter_diagnostics.observe(
                        requested=requested,
                        executed=executed,
                        race_time_ms=result.frame.race_time_ms,
                        progress_m=result.projection.arc_length_m,
                        terminal=result.terminated or result.truncated,
                    )
                steering_sum += executed.steering
                steering_square_sum += executed.steering * executed.steering
                absolute_steering_sum += abs(executed.steering)
                maximum_absolute_steering = max(maximum_absolute_steering, abs(executed.steering))
                throttle_steps += int(executed.throttle > 0.5)
                brake_steps += int(executed.brake > 0.5)
                neutral_steps += int(
                    abs(executed.steering) <= 0.001
                    and executed.throttle <= 0.001
                    and executed.brake <= 0.001
                )
                if result.terminated or result.truncated:
                    terminal = result
                elif step_sink is not None:
                    step_sink(attempt_number, total_steps, requested, result)

            reason = terminal.reason
            if reason is None:
                raise DeterministicEvaluationError("evaluation terminal has no reason")
            finish_time = _finish_time_ms(terminal.frame) if reason == "finish" else None
            if reason == "finish" and (finish_time is None or finish_time <= 0):
                raise DeterministicEvaluationError("evaluation finish has no valid finish time")
            first_sector_time = (
                crossing_times_ms["1000"] - crossing_times_ms["750"]
                if "750" in crossing_times_ms and "1000" in crossing_times_ms
                else None
            )
            second_sector_time = (
                crossing_times_ms["2000"] - crossing_times_ms["1500"]
                if "1500" in crossing_times_ms and "2000" in crossing_times_ms
                else None
            )
            sector_error: str | None = None
            if reason == "finish" and require_authenticated_sector_times:
                if first_sector_time is None or first_sector_time <= 0:
                    sector_error = "finish has no valid authenticated 750-1000 m sector time"
                elif second_sector_time is None or second_sector_time <= 0:
                    sector_error = "finish has no valid authenticated 1500-2000 m sector time"
            should_reset = attempt_number < attempts or reset_after_final_attempt
            next_reset: ResetResult | None = None
            next_reset_evidence: tuple[str, ...] = ()
            if should_reset:
                # The environment returned the terminal neutral and sealed. Complete the
                # results/new-race lifecycle before attempt sinks, checkpoint hashing, or any
                # other potentially blocking observer work.
                next_reset = environment.reset(
                    perform_restart=True,
                    timeout_s=reset_timeout_s,
                    restart_intent=reason,
                )
                identity_change = _live_identity_change_reason(
                    next_reset.frame,
                    expected_session_id=expected_session_id,
                    expected_map_uid_fingerprint=expected_map_uid_fingerprint,
                )
                if identity_change is not None:
                    raise DeterministicEvaluationError(
                        "automatic deterministic play restart changed identity: " + identity_change
                    )
                next_reset_evidence = tuple(_reset_audit(environment)["evidence"])
                if control_timebase_diagnostics is not None:
                    control_timebase_diagnostics.on_reset(
                        next_reset, reason=reason, clock_ns=time.monotonic_ns(),
                    )
            if sector_error is not None:
                raise DeterministicEvaluationError(sector_error)
            # The terminal action was already neutralized by the live environment. When a
            # restart is requested, it has also completed before aggregate-only work begins.
            limiter_diagnostic_payload = (
                limiter_diagnostics.finalize(expected_steps=steps)
                if limiter_diagnostics is not None
                else None
            )
            if step_sink is not None:
                # Terminal reset completion deliberately precedes dashboard/status I/O.
                terminal_for_sink = terminal
                if should_reset:
                    reset_audit = _reset_audit(environment)
                    terminal_for_sink = replace(
                        terminal,
                        info={
                            **terminal.info,
                            "reset_status": reset_audit.get("reset_status"),
                            "watchdog_status": reset_audit.get("watchdog_status"),
                        },
                    )
                step_sink(attempt_number, total_steps, requested, terminal_for_sink)
            attempt = EvaluationAttempt(
                attempt=attempt_number,
                steps=steps,
                duration_s=time.perf_counter() - attempt_started,
                reason=reason,
                terminated=terminal.terminated,
                truncated=terminal.truncated,
                finish_time_ms=finish_time,
                max_progress_m=maximum_progress,
                final_progress_m=terminal.projection.arc_length_m,
                reached_1000m=maximum_progress >= 1000.0,
                reached_2000m=maximum_progress >= 2000.0,
                progress_crossing_times_ms=dict(crossing_times_ms),
                progress_crossing_sequences=dict(crossing_sequences),
                sector_750_1000_time_ms=first_sector_time,
                sector_1500_2000_time_ms=second_sector_time,
                reward=total_reward,
                reward_components=component_totals,
                start_sequence=reset.frame.sequence,
                end_sequence=terminal.frame.sequence,
                start_time_ms=reset.frame.start_time_ms,
                end_race_time_ms=terminal.frame.race_time_ms,
                reset_trigger_reason=reset_trigger,
                reset_evidence=reset_evidence,
                action_stream_sha256=action_digest.hexdigest(),
                mean_steering=steering_sum / steps,
                mean_abs_steering=absolute_steering_sum / steps,
                steering_std=max(
                    0.0,
                    steering_square_sum / steps - (steering_sum / steps) ** 2,
                )
                ** 0.5,
                max_abs_steering=maximum_absolute_steering,
                throttle_fraction=throttle_steps / steps,
                brake_fraction=brake_steps / steps,
                neutral_fraction=neutral_steps / steps,
                control_health_samples=control_health_samples,
                control_interruptions=control_interruptions,
                max_control_interval_s=max_control_interval_s,
                steering_limiter_diagnostics=limiter_diagnostic_payload,
            )
            completed.append(attempt)
            if attempt_sink is not None:
                attempt_sink(attempt)
            policy.require_unchanged()

            if attempt_number == attempts:
                if reset_after_final_attempt:
                    if next_reset is None:
                        raise DeterministicEvaluationError(
                            "final deterministic play cleanup did not recover a fresh race"
                        )
                    policy.require_unchanged()
                break
            if stop_after_first_finish and finish_time is not None:
                if next_reset is None:
                    raise DeterministicEvaluationError(
                        "one-lap play did not recover a fresh race after its valid finish"
                    )
                policy.require_unchanged()
                break
            reset_trigger = reason
            if next_reset is None:
                raise DeterministicEvaluationError(
                    "deterministic evaluation did not recover before the next attempt"
                )
            reset = next_reset
            reset_evidence = next_reset_evidence

        parameter_after = policy.require_unchanged()
    except BaseException as exc:
        failure = exc
        parameter_after = parameter_before
    finally:
        try:
            environment.close()
        except BaseException as exc:
            if failure is None or isinstance(failure, DeterministicEvaluationStopped):
                failure = exc
        environment_closed_monotonic_ns = time.monotonic_ns()

    if failure is not None:
        raise failure
    finished_early = stop_after_first_finish and any(
        attempt.finish_time_ms is not None for attempt in completed
    )
    if stop_after_first_finish and not finished_early:
        raise DeterministicEvaluationError(
            f"one-lap play reached its {attempts}-attempt safety cap without a valid finish"
        )
    if len(completed) != attempts and not finished_early:
        raise DeterministicEvaluationError("deterministic evaluation ended before all attempts")
    result_summary = _summary(
        requested=attempts,
        attempts=completed,
        parameter_before=parameter_before,
        parameter_after=parameter_after,
        elapsed_s=time.perf_counter() - started_at,
        environment_closed_monotonic_ns=environment_closed_monotonic_ns,
        control_interruption_threshold_s=control_interruption_threshold_s,
    )
    if result_summary.parameter_digest_before != result_summary.parameter_digest_after:
        raise DeterministicEvaluationError("evaluation changed frozen actor parameters")
    return result_summary


def evaluation_attempt_payload(attempt: EvaluationAttempt) -> dict[str, Any]:
    """Return the non-training aggregate record written for one held-out attempt."""

    attempt_payload = asdict(attempt)
    diagnostics = attempt_payload.pop("steering_limiter_diagnostics")
    return {
        "schema_version": 4 if diagnostics is not None else 3,
        "kind": "tmrl_deterministic_evaluation_attempt",
        "training_data": False,
        "replay_write": False,
        "gradient_update": False,
        "stochastic_sampling": False,
        **attempt_payload,
        **({"steering_limiter_diagnostics": diagnostics} if diagnostics is not None else {}),
    }
