"""A bounded signed probe of the frozen C78 QR-SAC actor objective.

The probe computes one full-actor direction from fifty fixed private replay
minibatches and publishes two actor-only diagnostic states on opposite sides of
the exact same source actor.  It never steps Adam, changes a critic, advances a
production RNG, writes replay, or grants training/resume/promotion authority.

The source used legacy flat protected-row sampling.  This probe deliberately
uses a common episode-uniform-then-row-uniform protected sampler for both signs;
that prespecified sampling change is recorded rather than described as a
faithful reproduction of the source learner's draw distribution.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.actor_pilot_loss import actor_objective
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
from tmrl_speedrun.distributed_migration import (
    _torch,
    load_migration_bundle,
    state_digest,
)

CASE = "signed_actor_objective_probe_v1"
CAPSULE_KIND = "tmrl_qrsac_signed_actor_objective_probe_v1"
REPORT_KIND = "tmrl_qrsac_signed_actor_objective_probe_report_v1"
ROLES = ("descent", "ascent")

SOURCE_CHECKPOINT_SHA256 = "c78b1ea99599a5ed79cb669627eed820b2d210adc218617adc89ed27a183817a"
SOURCE_CONFIG_SHA256 = "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890"
SOURCE_BUNDLE_SHA256 = "58a0d82b08f251b083323d947d9c726d19f2162b6667c719ffc24b45f89e61b9"
SOURCE_PARENT_SHA256 = "3444c3318a86c0d9e876e34e0d2bfbf11c9b8839295b8d5d50a94c577ea27a69"
SOURCE_IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_ACTOR_SHA256 = "ca28223e3795d8550e47e106b955f046ab3dca1bd6071a7739d30dd3da4dac63"
SOURCE_CORE_SHA256 = "5aef94ecd956f68010c1fd3fb3ef5f9560693aa5bd5ea41a8af4c34c9b354121"
SOURCE_PAYLOAD_SHA256 = "085a56f9b3a3c7465935cb5c1a716e1218e6ea6ebba3154d687c0b9d1b4994eb"
SOURCE_LEARNER_SHA256 = "343e48563ac3738b1ca94a1ab49ce990fc8e5e5eeea4b8c9693c8cff0740a244"
SOURCE_ACTOR_OPTIMIZER_SHA256 = "a4f34b18597c0e3a188a5154792d88fa750cfdf126d6042e17c9aabc60aeb7cc"
SOURCE_RUN_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-pb-goal-pedals01-20261009"
SOURCE_LINEAGE_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-lineage-v1"
SOURCE_ENVIRONMENT_STEPS = 1_323_991
SOURCE_TRAINING_UPDATES = 1_323_959

OBSERVATION_DIM = 106
BATCHES = 50
MAIN_ROWS = 28
PROTECTED_ROWS = 4
BATCH_SIZE = MAIN_ROWS + PROTECTED_ROWS
STEP_KL_LIMIT = 0.001
MAX_STEERING_DELTA = 0.02
INITIAL_L2_SCALE = 0.02
MAX_HALVINGS = 24
ANTIPODAL_ROUNDING_EPS_MULTIPLIER = 8.0
PRIVATE_MAIN_SEED = 2026101801
PRIVATE_PROTECTED_SEED = 2026101802
PRIVATE_TORCH_SEED = 2026101803

ARCHITECTURE: dict[str, Any] = {
    "observation_dim": OBSERVATION_DIM,
    "hidden_sizes": [64, 64],
    "algorithm_name": "qrsac",
    "pedal_modes": 4,
    "hybrid_mode_distribution": "joint_residual_v1",
}

SOURCE_PINS: dict[str, Any] = {
    "checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
    "config_sha256": SOURCE_CONFIG_SHA256,
    "bundle_sha256": SOURCE_BUNDLE_SHA256,
    "bundle_parent_sha256": SOURCE_PARENT_SHA256,
    "distributed_identity_sha256": SOURCE_IDENTITY_SHA256,
    "run_id": SOURCE_RUN_ID,
    "lineage_id": SOURCE_LINEAGE_ID,
    "whole_payload_sha256": SOURCE_PAYLOAD_SHA256,
    "learner_sha256": SOURCE_LEARNER_SHA256,
    "core_state_sha256": SOURCE_CORE_SHA256,
    "actor_sha256": SOURCE_ACTOR_SHA256,
    "actor_optimizer_sha256": SOURCE_ACTOR_OPTIMIZER_SHA256,
    "environment_steps": SOURCE_ENVIRONMENT_STEPS,
    "training_updates": SOURCE_TRAINING_UPDATES,
    "historical_outer_supervisor_failure_preserved": True,
    "source_admission_grants_no_resume_authority": True,
}

RECIPE: dict[str, Any] = {
    "schema_version": 1,
    "objective": "exact_actor_pilot_loss_combined_q_entropy_and_reference_kl",
    "gradient_batches": BATCHES,
    "batch_size": BATCH_SIZE,
    "main_rows_per_batch": MAIN_ROWS,
    "protected_rows_per_batch": PROTECTED_ROWS,
    "main_sampling": "uniform_physical_saved_replay_rows_with_replacement",
    "source_protected_sampling": "legacy_flat_saved_protected_rows_with_replacement",
    "probe_protected_sampling": "uniform_retained_episode_then_uniform_row_with_replacement",
    "probe_sampling_is_a_prespecified_common_change_from_source": True,
    "batch_order": "main_then_protected",
    "private_main_numpy_seed": PRIVATE_MAIN_SEED,
    "private_protected_numpy_seed": PRIVATE_PROTECTED_SEED,
    "private_torch_seed": PRIVATE_TORCH_SEED,
    "gradient_aggregation": "float64_arithmetic_mean_then_one_global_l2_normalization",
    "candidate_rule": {
        "descent": "source_minus_common_scale_times_normalized_loss_gradient",
        "ascent": "source_plus_common_scale_times_normalized_loss_gradient",
    },
    "uses_adam_or_gradient_clipping": False,
    "initial_common_l2_scale": INITIAL_L2_SCALE,
    "common_scale_rule": "halve_both_roles_jointly_until_both_bounds_pass",
    "max_halvings": MAX_HALVINGS,
    "antipodal_float32_rounding_epsilon_multiplier": ANTIPODAL_ROUNDING_EPS_MULTIPLIER,
    "max_source_to_candidate_policy_kl": STEP_KL_LIMIT,
    "max_guard_panel_requested_steering_delta": MAX_STEERING_DELTA,
    "guard_panel_order": "sampled_current_observations_then_corresponding_next_observations",
    "guard_panel_is_in_sample_not_held_out_or_global": True,
    "automatic_training_resume_or_promotion_authorized": False,
}

LEDGER: dict[str, Any] = {
    "gradient_batches": BATCHES,
    "main_samples": BATCHES * MAIN_ROWS,
    "protected_samples": BATCHES * PROTECTED_ROWS,
    "autograd_grad_calls": BATCHES,
    "candidate_actors": 2,
    "actor_optimizer_updates": 0,
    "critic_updates": 0,
    "target_updates": 0,
    "temperature_updates": 0,
    "replay_writes": 0,
    "normal_updates_advanced": 0,
    "production_rng_advanced": False,
    "live_evaluations_performed": 0,
}

_ACTOR_SHAPES = {
    "trunk.0.weight": (64, 106),
    "trunk.0.bias": (64,),
    "trunk.2.weight": (64, 64),
    "trunk.2.bias": (64,),
    "steering_head.weight": (2, 64),
    "steering_head.bias": (2,),
    "pedal_logits.weight": (4, 64),
    "pedal_logits.bias": (4,),
    "joint_head.weight": (1, 64),
    "joint_head.bias": (1,),
}

_CAPSULE_KEYS = {
    "schema_version",
    "kind",
    "case",
    "diagnostic_only",
    "resume_eligible",
    "promotable",
    "training_authorized",
    "role",
    "source_parent_sha256",
    "source_actor_sha256",
    "config_identity_sha256",
    "source_pins",
    "architecture",
    "recipe",
    "draw_plan_proof",
    "objective_proof",
    "calibration",
    "panel_proof",
    "preservation_proof",
    "paired_actor_sha256",
    "role_metrics",
    "ledger",
    "actor",
    "integrity_sha256",
}

_ROLE_METRIC_KEYS = {
    "actor_sha256",
    "source_to_candidate_policy_kl",
    "policy_kl_orientation",
    "max_absolute_requested_steering_delta",
    "mean_absolute_requested_steering_delta",
    "changed_steering_rows",
    "pedal_mode_changed_rows",
    "pedal_mode_changed_fraction",
    "source_actions_sha256",
    "candidate_actions_sha256",
    "actual_l2_parameter_displacement",
}

_OBJECTIVE_EVALUATION_KEYS = {
    "batches",
    "mean_combined_objective_loss",
    "mean_base_loss",
    "mean_reference_kl",
    "base_plus_reference_batches",
    "reference_only_emergency_batches",
    "objective_branch_sequence_sha256",
    "per_batch_combined_objective_loss_sha256",
    "private_torch_initial_state_sha256",
    "private_torch_final_state_sha256",
}


class SignedActorProbeError(ValueError):
    """The source, gradient, bounded pair, or diagnostic proof failed closed."""


@dataclass(frozen=True, slots=True)
class SignedActorProbeSources:
    config: ProjectConfig
    payload: dict[str, Any]
    checkpoint_path: Path
    config_path: Path
    bundle_path: Path
    source_file_pins: tuple[tuple[Path, str], ...]


@dataclass(frozen=True, slots=True)
class SignedActorProbeResult:
    descent: dict[str, Any]
    ascent: dict[str, Any]
    pair_diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _DrawPlan:
    rows: tuple[dict[str, np.ndarray[Any, Any]], ...]
    main_final_state: dict[str, Any]
    protected_final_state: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _GradientResult:
    direction: dict[str, Any]
    objective_proof: dict[str, Any]
    torch_final_state_sha256: str


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _verify_source_files(sources: SignedActorProbeSources) -> None:
    for path, expected in sources.source_file_pins:
        if not path.is_file() or path.is_symlink() or _file_sha256(path) != expected:
            raise SignedActorProbeError(f"immutable signed-probe source changed: {path}")


def _numpy_state_equal(left: Any, right: Any) -> bool:
    return all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        for a, b in zip(left, right, strict=True)
    )


@contextmanager
def _preserve_runtime_state() -> Iterator[None]:
    torch = _torch()
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    threads_before = torch.get_num_threads()
    grad_before = torch.is_grad_enabled()
    cuda_before = (
        tuple(value.clone() for value in torch.cuda.get_rng_state_all())
        if torch.cuda.is_initialized()
        else None
    )
    try:
        yield
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)
        torch.random.set_rng_state(torch_before)
        if cuda_before is not None:
            torch.cuda.set_rng_state_all(list(cuda_before))
        torch.set_num_threads(threads_before)
        torch.set_grad_enabled(grad_before)
        if (
            random.getstate() != python_before
            or not _numpy_state_equal(np.random.get_state(), numpy_before)
            or not torch.equal(torch.random.get_rng_state(), torch_before)
            or torch.get_num_threads() != threads_before
            or torch.is_grad_enabled() is not grad_before
            or (
                cuda_before is not None
                and any(
                    not torch.equal(actual, expected)
                    for actual, expected in zip(
                        torch.cuda.get_rng_state_all(), cuda_before, strict=True
                    )
                )
            )
        ):
            raise SignedActorProbeError(
                "signed probe failed to restore caller RNG, thread, or grad state"
            )


def _finite(value: Any, label: str = "signed probe") -> None:
    torch = _torch()
    if torch.is_tensor(value):
        if (value.is_floating_point() or value.is_complex()) and not bool(
            torch.isfinite(value).all().item()
        ):
            raise SignedActorProbeError(f"{label} contains a non-finite tensor")
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "fc" and not bool(np.isfinite(value).all()):
            raise SignedActorProbeError(f"{label} contains a non-finite array")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite(item, f"{label}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite(item, f"{label}[{index}]")
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise SignedActorProbeError(f"{label} contains a non-finite number")


def _same(actual: Any, expected: Any, label: str) -> None:
    try:
        equal = state_digest(actual) == state_digest(expected)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise SignedActorProbeError(f"{label} is not digestible") from exc
    if not equal:
        raise SignedActorProbeError(f"{label} mismatch")


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise SignedActorProbeError(f"{label} must be an integer >= {minimum}")
    return value


def _real_number(value: Any, label: str) -> float:
    if type(value) not in {int, float}:
        raise SignedActorProbeError(f"{label} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise SignedActorProbeError(f"{label} must be a finite real number")
    return result


def _validate_actor_state(actor: Any) -> dict[str, Any]:
    torch = _torch()
    if not isinstance(actor, dict) or set(actor) != set(_ACTOR_SHAPES):
        raise SignedActorProbeError("signed actor tensor keys changed")
    for name, shape in _ACTOR_SHAPES.items():
        value = actor[name]
        if (
            not torch.is_tensor(value)
            or tuple(value.shape) != shape
            or value.dtype != torch.float32
            or value.device.type != "cpu"
            or not bool(torch.isfinite(value).all().item())
        ):
            raise SignedActorProbeError(f"signed actor tensor is invalid: {name}")
    return actor


def _validate_replay_arrays(state: Mapping[str, Any], label: str) -> tuple[int, dict[str, Any]]:
    size = _integer(state.get("size"), f"{label} size", minimum=1)
    data = state.get("data")
    if not isinstance(data, dict):
        raise SignedActorProbeError(f"{label} data is missing")
    for name in ("observations", "next_observations"):
        values = data.get(name)
        if (
            not isinstance(values, np.ndarray)
            or values.shape != (size, OBSERVATION_DIM)
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
        ):
            raise SignedActorProbeError(f"{label} {name} is invalid")
    return size, data


def _validate_source_payload(payload: dict[str, Any]) -> None:
    if state_digest(payload) != SOURCE_PAYLOAD_SHA256:
        raise SignedActorProbeError("whole C78 source payload changed")
    learner = payload.get("learner")
    if not isinstance(learner, dict):
        raise SignedActorProbeError("C78 source learner is missing")
    if (
        state_digest(learner) != SOURCE_LEARNER_SHA256
        or state_digest(learner.get("actor")) != SOURCE_ACTOR_SHA256
        or state_digest(learner.get("actor_optimizer")) != SOURCE_ACTOR_OPTIMIZER_SHA256
    ):
        raise SignedActorProbeError("C78 source learner or actor changed")
    _validate_actor_state(learner["actor"])
    _validate_replay_arrays(payload.get("replay", {}), "main replay")
    protected = payload.get("protected_success_replay")
    if not isinstance(protected, dict):
        raise SignedActorProbeError("C78 protected replay is missing")
    if protected.get("schema_version") != 1 or protected.get("kind") != "protected_success_replay":
        raise SignedActorProbeError("C78 protected replay is not the legacy schema")
    protected_size, _ = _validate_replay_arrays(protected.get("replay", {}), "protected replay")
    lengths = protected.get("retained_episode_lengths")
    if (
        not isinstance(lengths, list)
        or not lengths
        or any(type(value) is not int or value <= 0 for value in lengths)
        or sum(lengths) != protected_size
        or protected["replay"].get("position") != protected_size
    ):
        raise SignedActorProbeError(
            "legacy protected replay cannot prove complete retained episode boundaries"
        )


def load_probe_sources(
    *,
    checkpoint_path: Path,
    config_path: Path,
    bundle_path: Path,
    expected_source_sha256: str,
    trust_exact_c78_source: bool,
) -> SignedActorProbeSources:
    """Strictly admit the exact C78 FULL payload without granting resume authority."""

    if trust_exact_c78_source is not True or expected_source_sha256 != SOURCE_CHECKPOINT_SHA256:
        raise SignedActorProbeError("explicit trust of the exact C78 checkpoint is required")
    paths = tuple(path.resolve() for path in (checkpoint_path, config_path, bundle_path))
    if len(set(paths)) != 3:
        raise SignedActorProbeError("signed-probe source paths must be distinct")
    pins = tuple(
        zip(
            paths,
            (SOURCE_CHECKPOINT_SHA256, SOURCE_CONFIG_SHA256, SOURCE_BUNDLE_SHA256),
            strict=True,
        )
    )
    provisional = SignedActorProbeSources(
        config=object(),  # type: ignore[arg-type]
        payload={},
        checkpoint_path=paths[0],
        config_path=paths[1],
        bundle_path=paths[2],
        source_file_pins=pins,
    )
    _verify_source_files(provisional)
    with _preserve_runtime_state():
        config = load_config(paths[1])
        if (
            config.algorithm.name != "qrsac"
            or config.algorithm.hidden_sizes != (64, 64)
            or config.algorithm.pedal_modes != 4
            or config.algorithm.hybrid_mode_distribution != "joint_residual_v1"
            or config.algorithm.max_actor_step_kl != STEP_KL_LIMIT
            or config.replay.batch_size != BATCH_SIZE
            or config.protected_replay is None
            or config.protected_replay.samples_per_batch != PROTECTED_ROWS
            or config.protected_replay.retention_policy != "legacy_fifo_success_v1"
        ):
            raise SignedActorProbeError("C78 source learning or replay contract changed")
        bundle = load_migration_bundle(
            paths[2],
            expected_parent_sha256=SOURCE_PARENT_SHA256,
            expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
        )
        state = load_distributed_resume_checkpoint(
            paths[0],
            expected_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
            config=config,
            bundle=bundle,
            bundle_path=paths[2],
            expected_parent_sha256=SOURCE_PARENT_SHA256,
            expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
            run_id=SOURCE_RUN_ID,
            lineage_id=SOURCE_LINEAGE_ID,
        )
        if (
            state.core_state_sha256 != SOURCE_CORE_SHA256
            or state.environment_steps != SOURCE_ENVIRONMENT_STEPS
            or state.training_updates != SOURCE_TRAINING_UPDATES
        ):
            raise SignedActorProbeError("C78 strict source boundary changed")
        payload = copy.deepcopy(state.payload)
        _validate_source_payload(payload)
        result = SignedActorProbeSources(
            config=config,
            payload=payload,
            checkpoint_path=paths[0],
            config_path=paths[1],
            bundle_path=paths[2],
            source_file_pins=pins,
        )
        _verify_source_files(result)
        return result


def _draw_plan(main_size: int, protected_lengths: tuple[int, ...]) -> _DrawPlan:
    if type(main_size) is not int or main_size < MAIN_ROWS:
        raise SignedActorProbeError("main replay is too small for the signed probe")
    if not protected_lengths or any(
        type(value) is not int or value <= 0 for value in protected_lengths
    ):
        raise SignedActorProbeError("protected episode boundaries are invalid")
    main_rng = np.random.default_rng(PRIVATE_MAIN_SEED)
    protected_rng = np.random.default_rng(PRIVATE_PROTECTED_SEED)
    offsets = np.cumsum(np.asarray((0, *protected_lengths), dtype=np.int64))
    rows = []
    for _ in range(BATCHES):
        main = main_rng.integers(0, main_size, size=MAIN_ROWS, dtype=np.int64)
        episodes = protected_rng.integers(
            0, len(protected_lengths), size=PROTECTED_ROWS, dtype=np.int64
        )
        protected = np.empty(PROTECTED_ROWS, dtype=np.int64)
        episode_rows = np.empty(PROTECTED_ROWS, dtype=np.int64)
        for index, episode_raw in enumerate(episodes):
            episode = int(episode_raw)
            row = int(protected_rng.integers(0, protected_lengths[episode]))
            episode_rows[index] = row
            protected[index] = int(offsets[episode]) + row
        rows.append(
            {
                "main": main,
                "protected_episodes": episodes,
                "protected_episode_rows": episode_rows,
                "protected": protected,
            }
        )
    return _DrawPlan(
        rows=tuple(rows),
        main_final_state=copy.deepcopy(dict(main_rng.bit_generator.state)),
        protected_final_state=copy.deepcopy(dict(protected_rng.bit_generator.state)),
    )


def _batches_and_panel(
    payload: dict[str, Any], plan: _DrawPlan
) -> tuple[tuple[np.ndarray[Any, Any], ...], Any, dict[str, Any]]:
    torch = _torch()
    main = payload["replay"]["data"]
    protected = payload["protected_success_replay"]["replay"]["data"]
    batches = []
    next_batches = []
    for row in plan.rows:
        current = np.concatenate(
            (main["observations"][row["main"]], protected["observations"][row["protected"]])
        ).astype(np.float32, copy=True)
        following = np.concatenate(
            (
                main["next_observations"][row["main"]],
                protected["next_observations"][row["protected"]],
            )
        ).astype(np.float32, copy=True)
        if (
            current.shape != (BATCH_SIZE, OBSERVATION_DIM)
            or following.shape != current.shape
            or not np.isfinite(current).all()
            or not np.isfinite(following).all()
        ):
            raise SignedActorProbeError("signed-probe sampled observation batch is invalid")
        batches.append(current)
        next_batches.append(following)
    current_panel = np.concatenate(batches)
    next_panel = np.concatenate(next_batches)
    panel = torch.from_numpy(np.concatenate((current_panel, next_panel)))
    proof = {
        "update_rows": BATCHES * BATCH_SIZE,
        "next_rows": BATCHES * BATCH_SIZE,
        "rows": 2 * BATCHES * BATCH_SIZE,
        "observation_dim": OBSERVATION_DIM,
        "dtype": "float32",
        "ordering": RECIPE["guard_panel_order"],
        "observations_sha256": state_digest(panel),
        "in_sample_replay_states_not_held_out": True,
        "bound_applies_only_to_this_fixed_panel_not_all_track_states": True,
    }
    return tuple(batches), panel, proof


def _learner(sources: SignedActorProbeSources) -> SACLearner:
    algorithm = replace(sources.config.algorithm, device="cpu")
    state = copy.deepcopy(sources.payload["learner"])
    source_config = copy.deepcopy(state["config"])
    state["config"] = asdict(algorithm)
    learner = SACLearner(
        OBSERVATION_DIM,
        algorithm,
        seed=int(state["seed"]),
        policy_guard=sources.config.policy_guard,
        temperature_control=sources.config.temperature_control,
    )
    learner.load_state_dict(state)
    for module in (learner.critic, learner.target_critic):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    restored = learner.state_dict()
    restored["config"] = source_config
    if state_digest(restored) != SOURCE_LEARNER_SHA256:
        raise SignedActorProbeError("CPU actor-objective clone differs from exact source learner")
    if state_digest(learner.actor_state_cpu()) != SOURCE_ACTOR_SHA256:
        raise SignedActorProbeError("CPU actor-objective clone changed the source actor")
    return learner


def _mean_loss_gradient(
    learner: SACLearner,
    batches: tuple[np.ndarray[Any, Any], ...],
) -> _GradientResult:
    torch = learner.torch
    guard = learner.policy_guard
    if guard is None:
        raise SignedActorProbeError("signed actor objective requires the C78 policy guard")
    named = tuple(learner.actor.named_parameters())
    if tuple(name for name, _ in named) != tuple(_ACTOR_SHAPES):
        raise SignedActorProbeError("actor parameter order or names changed")
    sums = {
        name: torch.zeros_like(parameter.detach(), dtype=torch.float64, device="cpu")
        for name, parameter in named
    }
    generator = torch.Generator(device="cpu").manual_seed(PRIVATE_TORCH_SEED)
    initial_generator_sha = state_digest(generator.get_state())
    metrics = []
    base_branches = 0
    emergency_branches = 0
    for index, batch in enumerate(batches, 1):
        before = state_digest(generator.get_state())
        terms = actor_objective(learner, torch.from_numpy(batch), generator=generator)
        gradients = torch.autograd.grad(
            terms.loss,
            tuple(parameter for _, parameter in named),
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )
        gradient_norm_sq = 0.0
        for (name, parameter), gradient in zip(named, gradients, strict=True):
            if (
                gradient is None
                or gradient.shape != parameter.shape
                or not bool(torch.isfinite(gradient).all().item())
            ):
                raise SignedActorProbeError("actor objective gradient is missing or non-finite")
            detached = gradient.detach().cpu().double()
            sums[name].add_(detached)
            gradient_norm_sq += float(detached.square().sum())
        gradient_norm = math.sqrt(gradient_norm_sq)
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise SignedActorProbeError("actor objective batch gradient is zero or non-finite")
        reference_kl = float(terms.reference_kl.detach().cpu())
        emergency = reference_kl >= guard.max_reference_kl
        base_branches += int(not emergency)
        emergency_branches += int(emergency)
        metrics.append(
            {
                "batch": index,
                "loss": float(terms.loss.detach().cpu()),
                "base_loss": float(terms.base_loss.detach().cpu()),
                "reference_kl": reference_kl,
                "weighted_reference_kl": float(terms.weighted_reference_kl.detach().cpu()),
                "policy_entropy": float(terms.policy_entropy.detach().cpu()),
                "conservative_policy_q_mean": float(terms.conservative_q_mean.detach().cpu()),
                "raw_gradient_norm": gradient_norm,
                "objective_branch": (
                    "reference_only_emergency" if emergency else "base_plus_reference"
                ),
                "private_torch_rng_before_sha256": before,
                "private_torch_rng_after_sha256": state_digest(generator.get_state()),
            }
        )
    means = {name: value / float(BATCHES) for name, value in sums.items()}
    norm = math.sqrt(sum(float(value.square().sum()) for value in means.values()))
    if not math.isfinite(norm) or norm <= torch.finfo(torch.float64).tiny:
        raise SignedActorProbeError("mean actor objective gradient is zero or non-finite")
    direction = {name: value / norm for name, value in means.items()}
    direction_norm = math.sqrt(sum(float(value.square().sum()) for value in direction.values()))
    if not math.isclose(direction_norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise SignedActorProbeError("normalized actor direction does not have unit L2 norm")
    per_parameter = []
    for name in _ACTOR_SHAPES:
        value = means[name]
        normalized = direction[name]
        if not bool(torch.isfinite(normalized).all().item()):
            raise SignedActorProbeError("normalized actor direction is non-finite")
        per_parameter.append(
            {
                "name": name,
                "shape": list(_ACTOR_SHAPES[name]),
                "mean_gradient_norm": float(value.norm()),
                "mean_gradient_sha256": state_digest(value),
                "normalized_direction_sha256": state_digest(normalized),
            }
        )
    proof = {
        "objective": RECIPE["objective"],
        "gradient_batches": BATCHES,
        "batch_metrics": metrics,
        "base_plus_reference_batches": base_branches,
        "reference_only_emergency_batches": emergency_branches,
        "raw_mean_gradient_global_norm": norm,
        "normalized_direction_global_norm": direction_norm,
        "normalized_direction_sha256": state_digest(direction),
        "per_parameter": per_parameter,
        "private_torch_initial_state_sha256": initial_generator_sha,
        "private_torch_final_state_sha256": state_digest(generator.get_state()),
        "raw_gradient_not_adam_preconditioned_or_clipped": True,
        "saved_online_critic_is_frozen_without_a_preceding_critic_update": True,
        "combined_objective_is_not_a_critic_only_direction": True,
        "local_off_policy_objective_gradient_not_whole_lap_return": True,
    }
    _finite(proof, "objective proof")
    return _GradientResult(
        direction=direction,
        objective_proof=proof,
        torch_final_state_sha256=state_digest(generator.get_state()),
    )


def _signed_states(
    source: dict[str, Any], direction: dict[str, Any], scale: float
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    torch = _torch()
    if not math.isfinite(scale) or scale <= 0.0:
        raise SignedActorProbeError("signed actor scale must be finite and positive")
    _validate_actor_state(source)
    if set(direction) != set(source):
        raise SignedActorProbeError("normalized actor direction keys changed")
    states: dict[str, dict[str, Any]] = {}
    changed: dict[str, int] = {}
    displacements: dict[str, float] = {}
    for role, sign in (("descent", -1.0), ("ascent", 1.0)):
        candidate = {}
        count = 0
        for name, source_value in source.items():
            vector = direction[name]
            if (
                not torch.is_tensor(vector)
                or tuple(vector.shape) != tuple(source_value.shape)
                or vector.dtype != torch.float64
                or vector.device.type != "cpu"
                or not bool(torch.isfinite(vector).all().item())
            ):
                raise SignedActorProbeError(f"invalid normalized direction tensor: {name}")
            updated = (source_value.detach().cpu().double() + sign * scale * vector).to(
                dtype=source_value.dtype
            )
            if not bool(torch.isfinite(updated).all().item()):
                raise SignedActorProbeError("signed actor proposal is non-finite")
            count += int(torch.count_nonzero(updated != source_value.detach().cpu()))
            candidate[name] = updated
        if count <= 0:
            raise SignedActorProbeError("signed actor proposal rounded to the source actor")
        _validate_actor_state(candidate)
        states[role] = candidate
        changed[role] = count
        displacements[role] = math.sqrt(
            sum(
                float(
                    (candidate[name].double() - source[name].detach().cpu().double()).square().sum()
                )
                for name in source
            )
        )
    residual = max(
        float(
            (
                states["descent"][name].double()
                + states["ascent"][name].double()
                - 2.0 * source[name].detach().cpu().double()
            )
            .abs()
            .max()
        )
        for name in source
    )
    source_max = max(float(value.detach().cpu().double().abs().max()) for value in source.values())
    rounding_tolerance = (
        ANTIPODAL_ROUNDING_EPS_MULTIPLIER
        * float(torch.finfo(torch.float32).eps)
        * max(1.0, source_max)
    )
    displacement_difference = abs(displacements["descent"] - displacements["ascent"])
    if (
        min(displacements.values()) <= 0.0
        or not all(math.isfinite(value) for value in displacements.values())
        or residual > rounding_tolerance
        or displacement_difference > rounding_tolerance
    ):
        raise SignedActorProbeError("signed actor pair is not antipodal within float32 rounding")
    return states, {
        "changed_parameter_elements": changed,
        "actual_l2_parameter_displacement": displacements,
        "actual_l2_parameter_displacement_difference": displacement_difference,
        "max_float32_antipodal_rounding_residual": residual,
        "max_allowed_float32_antipodal_rounding_residual": rounding_tolerance,
    }


def _objective_evaluation(
    learner: SACLearner,
    *,
    actor_state: dict[str, Any],
    batches: tuple[np.ndarray[Any, Any], ...],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    learner.actor.load_state_dict(actor_state, strict=True)
    generator = learner.torch.Generator(device="cpu").manual_seed(PRIVATE_TORCH_SEED)
    initial_generator_sha = state_digest(generator.get_state())
    losses: list[float] = []
    base_losses: list[float] = []
    reference_kls: list[float] = []
    branches: list[str] = []
    guard = learner.policy_guard
    if guard is None:
        raise SignedActorProbeError("signed actor objective requires the C78 policy guard")
    with learner.torch.no_grad():
        for batch in batches:
            terms = actor_objective(learner, learner.torch.from_numpy(batch), generator=generator)
            reference_kl = float(terms.reference_kl.detach().cpu())
            losses.append(float(terms.loss.detach().cpu()))
            base_losses.append(float(terms.base_loss.detach().cpu()))
            reference_kls.append(reference_kl)
            branches.append(
                "reference_only_emergency"
                if reference_kl >= guard.max_reference_kl
                else "base_plus_reference"
            )
    proof = {
        "batches": BATCHES,
        "mean_combined_objective_loss": math.fsum(losses) / float(BATCHES),
        "mean_base_loss": math.fsum(base_losses) / float(BATCHES),
        "mean_reference_kl": math.fsum(reference_kls) / float(BATCHES),
        "base_plus_reference_batches": branches.count("base_plus_reference"),
        "reference_only_emergency_batches": branches.count("reference_only_emergency"),
        "objective_branch_sequence_sha256": state_digest(branches),
        "per_batch_combined_objective_loss_sha256": state_digest(losses),
        "private_torch_initial_state_sha256": initial_generator_sha,
        "private_torch_final_state_sha256": state_digest(generator.get_state()),
    }
    _finite(proof, "signed actor objective evaluation")
    return proof, tuple(branches)


def _deterministic_actions(learner: SACLearner, panel: Any) -> Any:
    with learner.torch.inference_mode():
        actions, _ = learner.actor.sample(panel, deterministic=True)
    actions = actions.detach().cpu()
    if (
        tuple(actions.shape) != (int(panel.shape[0]), 3)
        or not bool(learner.torch.isfinite(actions).all().item())
        or bool(((actions[:, 0] < -1.0) | (actions[:, 0] > 1.0)).any().item())
        or not bool(((actions[:, 1:] == 0.0) | (actions[:, 1:] == 1.0)).all().item())
    ):
        raise SignedActorProbeError("signed actor produced invalid deterministic actions")
    return actions


def _candidate_metrics(
    learner: SACLearner,
    *,
    actor_state: dict[str, Any],
    source_distribution: tuple[Any, ...],
    source_actions: Any,
    panel: Any,
) -> dict[str, Any]:
    learner.actor.load_state_dict(actor_state, strict=True)
    kl = learner._actor_step_kl(source_distribution, panel)
    actions = _deterministic_actions(learner, panel)
    delta = actions[:, 0].double() - source_actions[:, 0].double()
    absolute = delta.abs()
    pedal_changed = (actions[:, 1:] != source_actions[:, 1:]).any(dim=1)
    if kl is None or not math.isfinite(kl):
        raise SignedActorProbeError("signed actor panel KL is non-finite")
    result = {
        "actor_sha256": state_digest(actor_state),
        "source_to_candidate_policy_kl": kl,
        "policy_kl_orientation": "source_policy_to_candidate_policy",
        "max_absolute_requested_steering_delta": float(absolute.max()),
        "mean_absolute_requested_steering_delta": float(absolute.mean()),
        "changed_steering_rows": int((absolute > 0).sum()),
        "pedal_mode_changed_rows": int(pedal_changed.sum()),
        "pedal_mode_changed_fraction": float(pedal_changed.float().mean()),
        "source_actions_sha256": state_digest(source_actions),
        "candidate_actions_sha256": state_digest(actions),
    }
    _finite(result, "signed actor role metrics")
    return result


def _calibrate(
    learner: SACLearner,
    *,
    source_actor: dict[str, Any],
    direction: dict[str, Any],
    batches: tuple[np.ndarray[Any, Any], ...],
    panel: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    learner.actor.load_state_dict(source_actor, strict=True)
    source_distribution = learner._actor_distribution_snapshot(panel)
    source_actions = _deterministic_actions(learner, panel)
    source_objective, source_branches = _objective_evaluation(
        learner, actor_state=source_actor, batches=batches
    )
    selected_states: dict[str, dict[str, Any]] | None = None
    selected_metrics: dict[str, Any] | None = None
    selected_symmetry: dict[str, Any] | None = None
    selected_objective: dict[str, Any] | None = None
    scale = INITIAL_L2_SCALE
    selected_halvings = -1
    try:
        for halvings in range(MAX_HALVINGS + 1):
            states, symmetry = _signed_states(source_actor, direction, scale)
            metrics = {
                role: _candidate_metrics(
                    learner,
                    actor_state=states[role],
                    source_distribution=source_distribution,
                    source_actions=source_actions,
                    panel=panel,
                )
                for role in ROLES
            }
            objective_evaluations: dict[str, Any] = {"source": copy.deepcopy(source_objective)}
            for role in ROLES:
                role_objective, role_branches = _objective_evaluation(
                    learner, actor_state=states[role], batches=batches
                )
                role_objective["objective_branch_switches_vs_source"] = sum(
                    actual != source
                    for actual, source in zip(role_branches, source_branches, strict=True)
                )
                objective_evaluations[role] = role_objective
            source_loss = source_objective["mean_combined_objective_loss"]
            descent_loss = objective_evaluations["descent"]["mean_combined_objective_loss"]
            ascent_loss = objective_evaluations["ascent"]["mean_combined_objective_loss"]
            objective_ordered = descent_loss < source_loss < ascent_loss
            passed = (
                all(
                    0.0
                    < metrics[role]["max_absolute_requested_steering_delta"]
                    <= MAX_STEERING_DELTA
                    and 0.0 <= metrics[role]["source_to_candidate_policy_kl"] <= STEP_KL_LIMIT
                    for role in ROLES
                )
                and objective_ordered
            )
            if passed:
                for role in ROLES:
                    metrics[role]["actual_l2_parameter_displacement"] = symmetry[
                        "actual_l2_parameter_displacement"
                    ][role]
                selected_states = states
                selected_metrics = metrics
                selected_symmetry = symmetry
                selected_objective = {
                    "same_fixed_batches_and_private_noise_for_all_roles": True,
                    "evaluated_without_gradients_or_optimizer_steps": True,
                    "descent_loss_less_than_source_less_than_ascent": True,
                    "roles": objective_evaluations,
                }
                selected_halvings = halvings
                break
            scale *= 0.5
    finally:
        learner.actor.load_state_dict(source_actor, strict=True)
    if (
        selected_states is None
        or selected_metrics is None
        or selected_symmetry is None
        or selected_objective is None
    ):
        raise SignedActorProbeError("common signed actor calibration exhausted its halving budget")
    if (
        selected_metrics["descent"]["actor_sha256"] == selected_metrics["ascent"]["actor_sha256"]
        or selected_metrics["descent"]["candidate_actions_sha256"]
        == selected_metrics["ascent"]["candidate_actions_sha256"]
    ):
        raise SignedActorProbeError("signed actor pair is not distinct")
    calibration = {
        "initial_common_l2_scale": INITIAL_L2_SCALE,
        "selected_common_l2_scale": scale,
        "halvings": selected_halvings,
        "max_halvings": MAX_HALVINGS,
        "source_to_candidate_policy_kl_limit": STEP_KL_LIMIT,
        "max_guard_panel_requested_steering_delta_limit": MAX_STEERING_DELTA,
        "same_scale_used_for_both_roles": True,
        "role_metrics": copy.deepcopy(selected_metrics),
        "same_batch_objective_ordering": selected_objective,
        **selected_symmetry,
    }
    return selected_states, calibration


def _draw_plan_proof(plan: _DrawPlan, torch_final_state_sha256: str) -> dict[str, Any]:
    return {
        "batches": BATCHES,
        "main_rows_per_batch": MAIN_ROWS,
        "protected_rows_per_batch": PROTECTED_ROWS,
        "main_samples": BATCHES * MAIN_ROWS,
        "protected_samples": BATCHES * PROTECTED_ROWS,
        "main_numpy_seed": PRIVATE_MAIN_SEED,
        "protected_numpy_seed": PRIVATE_PROTECTED_SEED,
        "torch_seed": PRIVATE_TORCH_SEED,
        "draw_rows_sha256": state_digest(plan.rows),
        "main_numpy_final_state_sha256": state_digest(plan.main_final_state),
        "protected_numpy_final_state_sha256": state_digest(plan.protected_final_state),
        "torch_final_state_sha256": torch_final_state_sha256,
        "both_roles_use_one_common_direction_and_draw_plan": True,
        "episode_uniform_protected_sampling_is_not_source_legacy_flat_sampling": True,
    }


def _preservation_proof(
    sources: SignedActorProbeSources,
    *,
    learner_initial: dict[str, Any],
    learner_final: dict[str, Any],
) -> dict[str, Any]:
    if set(learner_initial) != set(learner_final):
        raise SignedActorProbeError("CPU learner state fields changed")
    if state_digest(learner_initial) != state_digest(learner_final):
        raise SignedActorProbeError("signed probe changed its restored CPU learner")
    immutable_learner = {
        key: state_digest(learner_final[key]) for key in learner_final if key not in {"actor"}
    }
    proof = {
        "source_payload_sha256": state_digest(sources.payload),
        "source_learner_sha256": state_digest(sources.payload["learner"]),
        "source_actor_sha256": state_digest(sources.payload["learner"]["actor"]),
        "source_actor_optimizer_sha256": state_digest(
            sources.payload["learner"]["actor_optimizer"]
        ),
        "source_main_replay_sha256": state_digest(sources.payload["replay"]),
        "source_protected_replay_sha256": state_digest(sources.payload["protected_success_replay"]),
        "source_n_step_sha256": state_digest(sources.payload["n_step_accumulator"]),
        "source_counters_sha256": state_digest(sources.payload["counters"]),
        "cpu_learner_initial_sha256": state_digest(learner_initial),
        "cpu_learner_final_sha256": state_digest(learner_final),
        "immutable_learner_section_sha256": immutable_learner,
        "whole_source_payload_unchanged": True,
        "cpu_clone_restored_exactly": True,
        "actor_adam_unchanged_and_unused": True,
        "critic_target_alpha_reference_replay_nstep_counters_unchanged": True,
        "production_rng_and_update_counters_unchanged": True,
    }
    return proof


def create_signed_actor_probe(sources: SignedActorProbeSources) -> SignedActorProbeResult:
    """Create the bounded signed actor pair entirely in memory."""

    torch = _torch()
    with _preserve_runtime_state():
        _verify_source_files(sources)
        _validate_source_payload(sources.payload)
        payload_before = state_digest(sources.payload)
        torch.set_num_threads(1)
        torch.set_grad_enabled(True)
        protected = sources.payload["protected_success_replay"]
        main_size = _integer(sources.payload["replay"]["size"], "main replay size", minimum=1)
        lengths = tuple(protected["retained_episode_lengths"])
        plan = _draw_plan(main_size, lengths)
        batches, panel, panel_proof = _batches_and_panel(sources.payload, plan)
        learner = _learner(sources)
        learner_initial = copy.deepcopy(learner.state_dict())
        source_actor = learner.actor_state_cpu()
        gradient = _mean_loss_gradient(learner, batches)
        states, calibration = _calibrate(
            learner,
            source_actor=source_actor,
            direction=gradient.direction,
            batches=batches,
            panel=panel,
        )
        learner_final = copy.deepcopy(learner.state_dict())
        for module in (learner.critic, learner.target_critic):
            if any(parameter.grad is not None for parameter in module.parameters()):
                raise SignedActorProbeError("signed probe accumulated critic gradients")
        if any(parameter.grad is not None for parameter in learner.actor.parameters()):
            raise SignedActorProbeError("autograd probe populated persistent actor gradients")
        if state_digest(sources.payload) != payload_before:
            raise SignedActorProbeError("signed probe mutated its exact C78 source payload")
        _verify_source_files(sources)
        preservation = _preservation_proof(
            sources, learner_initial=learner_initial, learner_final=learner_final
        )
        draw_proof = _draw_plan_proof(plan, gradient.torch_final_state_sha256)
        paired = {role: state_digest(states[role]) for role in ROLES}
        capsules: dict[str, dict[str, Any]] = {}
        for role in ROLES:
            capsule = {
                "schema_version": 1,
                "kind": CAPSULE_KIND,
                "case": CASE,
                "diagnostic_only": True,
                "resume_eligible": False,
                "promotable": False,
                "training_authorized": False,
                "role": role,
                "source_parent_sha256": SOURCE_CHECKPOINT_SHA256,
                "source_actor_sha256": SOURCE_ACTOR_SHA256,
                "config_identity_sha256": SOURCE_IDENTITY_SHA256,
                "source_pins": copy.deepcopy(SOURCE_PINS),
                "architecture": copy.deepcopy(ARCHITECTURE),
                "recipe": copy.deepcopy(RECIPE),
                "draw_plan_proof": copy.deepcopy(draw_proof),
                "objective_proof": copy.deepcopy(gradient.objective_proof),
                "calibration": copy.deepcopy(calibration),
                "panel_proof": copy.deepcopy(panel_proof),
                "preservation_proof": copy.deepcopy(preservation),
                "paired_actor_sha256": copy.deepcopy(paired),
                "role_metrics": copy.deepcopy(calibration["role_metrics"][role]),
                "ledger": copy.deepcopy(LEDGER),
                "actor": copy.deepcopy(states[role]),
            }
            capsule["integrity_sha256"] = state_digest(capsule)
            validate_actor_capsule(
                capsule,
                expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                expected_parent_actor_sha256=SOURCE_ACTOR_SHA256,
                expected_config_identity_sha256=SOURCE_IDENTITY_SHA256,
            )
            capsules[role] = capsule
        diagnostics = {
            "schema_version": 1,
            "kind": REPORT_KIND,
            "case": CASE,
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
            "training_authorized": False,
            "source_pins": copy.deepcopy(SOURCE_PINS),
            "architecture": copy.deepcopy(ARCHITECTURE),
            "recipe": copy.deepcopy(RECIPE),
            "draw_plan_proof": copy.deepcopy(draw_proof),
            "objective_proof": copy.deepcopy(gradient.objective_proof),
            "calibration": copy.deepcopy(calibration),
            "panel_proof": copy.deepcopy(panel_proof),
            "preservation_proof": copy.deepcopy(preservation),
            "roles": copy.deepcopy(calibration["role_metrics"]),
            "paired_actor_sha256": copy.deepcopy(paired),
            "ledger_per_role": copy.deepcopy(LEDGER),
            "source_and_caller_global_state_preserved": True,
            "no_policy_performance_or_live_authorization_claim": True,
        }
        _finite(diagnostics, "signed actor pair diagnostics")
        if (
            capsules["descent"]["paired_actor_sha256"] != paired
            or capsules["ascent"]["paired_actor_sha256"] != paired
        ):
            raise SignedActorProbeError("signed actor capsules disagree on paired digests")
        return SignedActorProbeResult(
            descent=capsules["descent"],
            ascent=capsules["ascent"],
            pair_diagnostics=diagnostics,
        )


def validate_actor_capsule(
    capsule: dict[str, Any],
    *,
    expected_parent_sha256: str,
    expected_parent_actor_sha256: str,
    expected_config_identity_sha256: str,
) -> None:
    """Validate one new signed-probe actor capsule; old capsule kinds are rejected."""

    if (
        expected_parent_sha256 != SOURCE_CHECKPOINT_SHA256
        or expected_parent_actor_sha256 != SOURCE_ACTOR_SHA256
        or expected_config_identity_sha256 != SOURCE_IDENTITY_SHA256
    ):
        raise SignedActorProbeError("signed actor expected source pins are not the exact C78 pins")
    if type(capsule) is not dict or set(capsule) != _CAPSULE_KEYS:
        raise SignedActorProbeError("signed actor capsule fields changed")
    if (
        type(capsule["schema_version"]) is not int
        or capsule["schema_version"] != 1
        or capsule["kind"] != CAPSULE_KIND
        or capsule["case"] != CASE
        or capsule["diagnostic_only"] is not True
        or capsule["resume_eligible"] is not False
        or capsule["promotable"] is not False
        or capsule["training_authorized"] is not False
        or type(capsule["role"]) is not str
        or capsule["role"] not in ROLES
    ):
        raise SignedActorProbeError("signed actor capsule schema, role, or authority is invalid")
    for value, expected, label in (
        (capsule["source_parent_sha256"], expected_parent_sha256, "source parent"),
        (capsule["source_actor_sha256"], expected_parent_actor_sha256, "source actor"),
        (capsule["config_identity_sha256"], expected_config_identity_sha256, "identity"),
    ):
        if not _sha(value) or value != expected:
            raise SignedActorProbeError(f"signed actor capsule {label} mismatch")
    _same(capsule["source_pins"], SOURCE_PINS, "source pins")
    _same(capsule["architecture"], ARCHITECTURE, "architecture")
    _same(capsule["recipe"], RECIPE, "recipe")
    _same(capsule["ledger"], LEDGER, "ledger")
    actor = _validate_actor_state(capsule["actor"])
    role = capsule["role"]
    paired = capsule["paired_actor_sha256"]
    if (
        type(paired) is not dict
        or set(paired) != set(ROLES)
        or any(not _sha(value) for value in paired.values())
        or paired[role] != state_digest(actor)
        or paired["descent"] == paired["ascent"]
    ):
        raise SignedActorProbeError("signed actor pair digest proof is invalid")
    role_metrics = capsule["role_metrics"]
    if (
        type(role_metrics) is not dict
        or set(role_metrics) != _ROLE_METRIC_KEYS
        or role_metrics.get("actor_sha256") != paired[role]
    ):
        raise SignedActorProbeError("signed actor role metrics mismatch")
    kl = _real_number(
        role_metrics["source_to_candidate_policy_kl"],
        "signed actor role policy KL",
    )
    steering = _real_number(
        role_metrics["max_absolute_requested_steering_delta"],
        "signed actor role steering delta",
    )
    if not 0.0 <= kl <= STEP_KL_LIMIT or not 0.0 < steering <= MAX_STEERING_DELTA:
        raise SignedActorProbeError("signed actor role bounds are invalid")
    calibration = capsule["calibration"]
    calibration_keys = {
        "initial_common_l2_scale",
        "selected_common_l2_scale",
        "halvings",
        "max_halvings",
        "source_to_candidate_policy_kl_limit",
        "max_guard_panel_requested_steering_delta_limit",
        "same_scale_used_for_both_roles",
        "role_metrics",
        "same_batch_objective_ordering",
        "changed_parameter_elements",
        "actual_l2_parameter_displacement",
        "actual_l2_parameter_displacement_difference",
        "max_float32_antipodal_rounding_residual",
        "max_allowed_float32_antipodal_rounding_residual",
    }
    if (
        type(calibration) is not dict
        or set(calibration) != calibration_keys
        or calibration.get("same_scale_used_for_both_roles") is not True
        or type(calibration.get("max_halvings")) is not int
        or calibration["max_halvings"] != MAX_HALVINGS
        or calibration.get("source_to_candidate_policy_kl_limit") != STEP_KL_LIMIT
        or calibration.get("max_guard_panel_requested_steering_delta_limit") != MAX_STEERING_DELTA
    ):
        raise SignedActorProbeError("signed actor common calibration proof is invalid")
    halvings = _integer(calibration["halvings"], "signed actor calibration halvings")
    if halvings > MAX_HALVINGS:
        raise SignedActorProbeError("signed actor calibration halvings exceed the limit")
    initial_scale = _real_number(
        calibration["initial_common_l2_scale"],
        "signed actor initial common scale",
    )
    selected_scale = _real_number(
        calibration["selected_common_l2_scale"],
        "signed actor selected common scale",
    )
    if initial_scale != INITIAL_L2_SCALE or selected_scale != math.ldexp(
        INITIAL_L2_SCALE, -halvings
    ):
        raise SignedActorProbeError("signed actor calibrated common scale is inconsistent")
    all_metrics = calibration["role_metrics"]
    displacements = calibration["actual_l2_parameter_displacement"]
    changed = calibration["changed_parameter_elements"]
    if (
        type(all_metrics) is not dict
        or set(all_metrics) != set(ROLES)
        or type(displacements) is not dict
        or set(displacements) != set(ROLES)
        or type(changed) is not dict
        or set(changed) != set(ROLES)
        or all_metrics[role] != role_metrics
    ):
        raise SignedActorProbeError("signed actor paired calibration fields are invalid")
    for paired_role in ROLES:
        metrics = all_metrics[paired_role]
        if (
            type(metrics) is not dict
            or set(metrics) != _ROLE_METRIC_KEYS
            or metrics.get("actor_sha256") != paired[paired_role]
            or metrics.get("policy_kl_orientation") != "source_policy_to_candidate_policy"
            or not _sha(metrics.get("source_actions_sha256"))
            or not _sha(metrics.get("candidate_actions_sha256"))
            or _integer(
                metrics.get("changed_steering_rows"),
                f"{paired_role} changed steering rows",
            )
            > 2 * BATCHES * BATCH_SIZE
            or _integer(
                metrics.get("pedal_mode_changed_rows"),
                f"{paired_role} changed pedal rows",
            )
            > 2 * BATCHES * BATCH_SIZE
            or _integer(
                changed[paired_role], f"{paired_role} changed parameter elements", minimum=1
            )
            <= 0
        ):
            raise SignedActorProbeError("signed actor paired role metrics are invalid")
        paired_kl = _real_number(
            metrics["source_to_candidate_policy_kl"],
            f"{paired_role} policy KL",
        )
        paired_steering = _real_number(
            metrics["max_absolute_requested_steering_delta"],
            f"{paired_role} steering delta",
        )
        mean_steering = _real_number(
            metrics["mean_absolute_requested_steering_delta"],
            f"{paired_role} mean steering delta",
        )
        pedal_fraction = _real_number(
            metrics["pedal_mode_changed_fraction"],
            f"{paired_role} pedal fraction",
        )
        displacement = _real_number(
            metrics["actual_l2_parameter_displacement"],
            f"{paired_role} L2 displacement",
        )
        recorded_displacement = _real_number(
            displacements[paired_role],
            f"{paired_role} recorded L2 displacement",
        )
        if (
            not 0.0 <= paired_kl <= STEP_KL_LIMIT
            or not 0.0 < paired_steering <= MAX_STEERING_DELTA
            or not 0.0 <= mean_steering <= paired_steering
            or not 0.0 <= pedal_fraction <= 1.0
            or displacement <= 0.0
            or recorded_displacement != displacement
        ):
            raise SignedActorProbeError("signed actor paired role bounds are invalid")
    displacement_difference = _real_number(
        calibration["actual_l2_parameter_displacement_difference"],
        "signed actor displacement difference",
    )
    residual = _real_number(
        calibration["max_float32_antipodal_rounding_residual"],
        "signed actor antipodal residual",
    )
    rounding_tolerance = _real_number(
        calibration["max_allowed_float32_antipodal_rounding_residual"],
        "signed actor antipodal tolerance",
    )
    if (
        displacement_difference
        != abs(float(displacements["descent"]) - float(displacements["ascent"]))
        or residual < 0.0
        or rounding_tolerance <= 0.0
        or residual > rounding_tolerance
        or displacement_difference > rounding_tolerance
    ):
        raise SignedActorProbeError("signed actor antipodal calibration is invalid")
    objective_ordering = calibration["same_batch_objective_ordering"]
    if (
        type(objective_ordering) is not dict
        or set(objective_ordering)
        != {
            "same_fixed_batches_and_private_noise_for_all_roles",
            "evaluated_without_gradients_or_optimizer_steps",
            "descent_loss_less_than_source_less_than_ascent",
            "roles",
        }
        or objective_ordering["same_fixed_batches_and_private_noise_for_all_roles"] is not True
        or objective_ordering["evaluated_without_gradients_or_optimizer_steps"] is not True
        or objective_ordering["descent_loss_less_than_source_less_than_ascent"] is not True
        or type(objective_ordering["roles"]) is not dict
        or set(objective_ordering["roles"]) != {"source", *ROLES}
    ):
        raise SignedActorProbeError("signed actor objective-ordering proof is invalid")
    objective_roles = objective_ordering["roles"]
    objective_losses: dict[str, float] = {}
    for objective_role in ("source", *ROLES):
        evaluation = objective_roles[objective_role]
        expected_keys = set(_OBJECTIVE_EVALUATION_KEYS)
        if objective_role != "source":
            expected_keys.add("objective_branch_switches_vs_source")
        if (
            type(evaluation) is not dict
            or set(evaluation) != expected_keys
            or type(evaluation.get("batches")) is not int
            or evaluation["batches"] != BATCHES
            or not all(
                _sha(evaluation.get(key))
                for key in (
                    "objective_branch_sequence_sha256",
                    "per_batch_combined_objective_loss_sha256",
                    "private_torch_initial_state_sha256",
                    "private_torch_final_state_sha256",
                )
            )
        ):
            raise SignedActorProbeError("signed actor objective evaluation is invalid")
        base_batches = _integer(
            evaluation["base_plus_reference_batches"],
            f"{objective_role} base-objective batches",
        )
        emergency_batches = _integer(
            evaluation["reference_only_emergency_batches"],
            f"{objective_role} emergency-objective batches",
        )
        if base_batches + emergency_batches != BATCHES:
            raise SignedActorProbeError("signed actor objective branch counts are invalid")
        if objective_role != "source":
            switches = _integer(
                evaluation["objective_branch_switches_vs_source"],
                f"{objective_role} objective branch switches",
            )
            if switches > BATCHES:
                raise SignedActorProbeError("signed actor branch switches exceed batch count")
        objective_losses[objective_role] = _real_number(
            evaluation["mean_combined_objective_loss"],
            f"{objective_role} mean combined objective loss",
        )
        _real_number(evaluation["mean_base_loss"], f"{objective_role} mean base loss")
        reference_kl = _real_number(
            evaluation["mean_reference_kl"],
            f"{objective_role} mean reference KL",
        )
        if reference_kl < 0.0:
            raise SignedActorProbeError("signed actor mean reference KL is negative")
    for objective_role in ROLES:
        if (
            objective_roles[objective_role]["private_torch_initial_state_sha256"]
            != objective_roles["source"]["private_torch_initial_state_sha256"]
            or objective_roles[objective_role]["private_torch_final_state_sha256"]
            != objective_roles["source"]["private_torch_final_state_sha256"]
        ):
            raise SignedActorProbeError("signed actor objective noise plans differ")
    if not (objective_losses["descent"] < objective_losses["source"] < objective_losses["ascent"]):
        raise SignedActorProbeError("signed actor objective direction labels are invalid")
    draw = capsule["draw_plan_proof"]
    if (
        not isinstance(draw, dict)
        or draw.get("batches") != BATCHES
        or draw.get("main_samples") != BATCHES * MAIN_ROWS
        or draw.get("protected_samples") != BATCHES * PROTECTED_ROWS
        or draw.get("both_roles_use_one_common_direction_and_draw_plan") is not True
        or draw.get("episode_uniform_protected_sampling_is_not_source_legacy_flat_sampling")
        is not True
    ):
        raise SignedActorProbeError("signed actor draw-plan proof is invalid")
    objective = capsule["objective_proof"]
    if (
        type(objective) is not dict
        or objective.get("objective") != RECIPE["objective"]
        or type(objective.get("gradient_batches")) is not int
        or objective["gradient_batches"] != BATCHES
        or type(objective.get("batch_metrics")) is not list
        or len(objective["batch_metrics"]) != BATCHES
        or objective.get("raw_gradient_not_adam_preconditioned_or_clipped") is not True
    ):
        raise SignedActorProbeError("signed actor objective proof is invalid")
    base_branches = _integer(
        objective.get("base_plus_reference_batches"),
        "signed actor base-objective gradient batches",
    )
    emergency_branches = _integer(
        objective.get("reference_only_emergency_batches"),
        "signed actor emergency-objective gradient batches",
    )
    raw_gradient_norm = _real_number(
        objective.get("raw_mean_gradient_global_norm"),
        "signed actor raw mean gradient norm",
    )
    direction_norm = _real_number(
        objective.get("normalized_direction_global_norm"),
        "signed actor normalized direction norm",
    )
    if (
        base_branches + emergency_branches != BATCHES
        or raw_gradient_norm <= 0.0
        or not math.isclose(direction_norm, 1.0, rel_tol=1e-12, abs_tol=1e-12)
        or not _sha(objective.get("normalized_direction_sha256"))
    ):
        raise SignedActorProbeError("signed actor gradient direction proof is invalid")
    per_parameter = objective.get("per_parameter")
    if type(per_parameter) is not list or len(per_parameter) != len(_ACTOR_SHAPES):
        raise SignedActorProbeError("signed actor per-parameter gradient proof is invalid")
    for item, (expected_name, expected_shape) in zip(
        per_parameter, _ACTOR_SHAPES.items(), strict=True
    ):
        if (
            type(item) is not dict
            or set(item)
            != {
                "name",
                "shape",
                "mean_gradient_norm",
                "mean_gradient_sha256",
                "normalized_direction_sha256",
            }
            or item["name"] != expected_name
            or item["shape"] != list(expected_shape)
            or _real_number(
                item["mean_gradient_norm"],
                f"signed actor {expected_name} mean gradient norm",
            )
            < 0.0
            or not _sha(item["mean_gradient_sha256"])
            or not _sha(item["normalized_direction_sha256"])
        ):
            raise SignedActorProbeError("signed actor per-parameter gradient proof is invalid")
    for index, metric in enumerate(objective["batch_metrics"], 1):
        if (
            type(metric) is not dict
            or type(metric.get("batch")) is not int
            or metric["batch"] != index
            or _real_number(
                metric.get("raw_gradient_norm"),
                f"signed actor batch {index} raw gradient norm",
            )
            <= 0.0
            or not _sha(metric.get("private_torch_rng_before_sha256"))
            or not _sha(metric.get("private_torch_rng_after_sha256"))
        ):
            raise SignedActorProbeError("signed actor batch gradient proof is invalid")
    panel = capsule["panel_proof"]
    if (
        not isinstance(panel, dict)
        or panel.get("rows") != 2 * BATCHES * BATCH_SIZE
        or panel.get("update_rows") != BATCHES * BATCH_SIZE
        or panel.get("next_rows") != BATCHES * BATCH_SIZE
        or panel.get("in_sample_replay_states_not_held_out") is not True
        or panel.get("bound_applies_only_to_this_fixed_panel_not_all_track_states") is not True
    ):
        raise SignedActorProbeError("signed actor guard-panel proof is invalid")
    preservation = capsule["preservation_proof"]
    if (
        not isinstance(preservation, dict)
        or preservation.get("whole_source_payload_unchanged") is not True
        or preservation.get("cpu_clone_restored_exactly") is not True
        or preservation.get("actor_adam_unchanged_and_unused") is not True
        or preservation.get("production_rng_and_update_counters_unchanged") is not True
    ):
        raise SignedActorProbeError("signed actor preservation proof is invalid")
    integrity = capsule["integrity_sha256"]
    unsigned = dict(capsule)
    unsigned.pop("integrity_sha256")
    if not _sha(integrity) or state_digest(unsigned) != integrity:
        raise SignedActorProbeError("signed actor capsule integrity mismatch")
    _finite(capsule, "signed actor capsule")


def validate_signed_actor_probe_capsule(
    capsule: dict[str, Any],
    *,
    expected_parent_sha256: str,
    expected_parent_actor_sha256: str,
    expected_config_identity_sha256: str,
) -> None:
    """Descriptive alias retained for callers that prefer the experiment name."""

    validate_actor_capsule(
        capsule,
        expected_parent_sha256=expected_parent_sha256,
        expected_parent_actor_sha256=expected_parent_actor_sha256,
        expected_config_identity_sha256=expected_config_identity_sha256,
    )
