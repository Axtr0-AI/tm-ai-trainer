"""Quarantined actor-only attribution of pre-live versus post-live critic weights.

Both arms start from the exact actor-control migration state.  The treatment arm
replaces only the online critic with the critic from the bounded 5,000-transition
final checkpoint.  Target critics, optimizer states, entropy temperature, fixed
reference actor, replay, counters and every private draw remain the pre-live state.

The resulting capsules are diagnostics.  They are deliberately insufficient for
training resume and do not establish that a local critic preference predicts a
whole-policy lap return.
"""

from __future__ import annotations

import copy
import hashlib
import io
import math
import os
import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.actor_control_preparation import (
    _optimizer_state,
    _optimizer_step_proof,
)
from tmrl_speedrun.actor_pilot_loss import actor_objective
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import load_distributed_evaluation_checkpoint
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.offline_actor_pilot import (
    _ACTOR_SHAPES,
    _guarded_attempt,
)
from tmrl_speedrun.offline_critic_calibration import _finite, file_sha256
from tmrl_speedrun.own_fast_lap_teacher import (
    EXPECTED_TEACHER_PROOF_SHA256,
    TEACHER_ROWS,
    VerifiedOwnFastLapTeacher,
    load_teacher,
)
from tmrl_speedrun.qrsac_actor_control_migration import (
    SOURCE_BUNDLE_SHA256,
    TARGET_CONFIG_SHA256,
    TARGET_LINEAGE_ID,
    validate_qrsac_actor_control_bundle,
)
from tmrl_speedrun.qrsac_actor_control_migration import (
    TARGET_IDENTITY_SHA256 as TARGET_IDENTITY_SHA256,
)
from tmrl_speedrun.qrsac_actor_control_migration import (
    _source_projection as _actor_control_source_projection,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    _source_projection as _critic_calibrated_source_projection,
)

CAPSULE_KIND = "tmrl_qrsac_critic_swap_actor_pilot_v1"
ATTEMPTS_PER_ROLE = 50
STEP_KL_LIMIT = 0.001
OBSERVATION_DIM = 106
ACTOR_CONTROL_BUNDLE_SHA256 = (
    "1ebc6ec44ab08a3d3da732f16a9c84030c261d8c2e50287cff82624fff7e7596"
)
# Public compatibility name used by the evaluator admission path.  This is the
# actor-control migration file itself, not its 8f... provenance parent.
BASE_BUNDLE_SHA256 = ACTOR_CONTROL_BUNDLE_SHA256
BASE_PAYLOAD_SHA256 = "21b408fa4155ec1f1697d16721f9d0b1f358f57950cb59416bb7fca7b3aa4cad"
POST_CHECKPOINT_SHA256 = (
    "c06d1d2e23253d033ea56afcba69d857b6f33a37b7c78b30934aed72d0a38cc1"
)
PARENT_CHECKPOINT_SHA256 = (
    "e7dda21af6a83f9ad74568d8555d9580b1085e05def224022601abc60a6216f5"
)
RUN_ID = "tmrl-qrsac-speed-vnext-actor-control-v1-pb-goal-actor-control01-20261009"
BASE_ACTOR_SHA256 = "fda60ecc2221b73cdd5f1c650136f74890651cd49ba4eacb4ea65ee342ec9ddf"
BASE_ACTOR_OPTIMIZER_SHA256 = (
    "97af7dcda4cca197ff2ebb590a80be2b315aac1e3b0a2336e305cb88cbe931ed"
)
PRE_LIVE_CRITIC_SHA256 = "843cb0371e5156c8f061040229c0f6ab40ada20db87260ee2066a58387d4077f"
POST_LIVE_CRITIC_SHA256 = "c9d842c809c8eed6fa65295aba72e39ee7c8d8875c5e524ba8c6c809c6a4a302"
BASE_TARGET_CRITIC_SHA256 = (
    "174f3aeb5bc8778609f285e748686f847ea874202d11fe91e6543afd63bb48e3"
)
BASE_CRITIC_OPTIMIZER_SHA256 = (
    "62fdb628f6084a0726ba0a7e8d023fd62c351a10b861dcc2859f33136cf9ee96"
)
BASE_LOG_ALPHA_SHA256 = "f3f20a1879078d5dd17a4cb4fe0d23c0d4763d3ce8d8ab74f3305c957b28afef"
BASE_ALPHA_OPTIMIZER_SHA256 = (
    "f5211d12d532394ecf9f8cc7ce0f63d36e7616b9b3e8840199bbd27cdb1c7f93"
)
BASE_POLICY_GUARD_SHA256 = (
    "8762f26c15dbd45f96bffdc3011fd88437b35c783ee569db4239f4260226f3ce"
)
BASE_REFERENCE_ACTOR_SHA256 = (
    "04baf0bea23f24b98ee42dee3ad83642466da31b5dcfa8bddbe6eb6c3a7d5362"
)
BASE_REPLAY_SHA256 = "7f8cb1a6f4507f6b4ee3ea591d825c96316f84aece203a8c9517d3b504382462"
BASE_PROTECTED_REPLAY_SHA256 = (
    "1c156a07f8a6ca8671241c519d57087054ab98b1fc3a2672315f61c6a62c044b"
)
BASE_COUNTERS_SHA256 = "f446fd5e519141024346e8ae9bc499c8a119de5cadfb65f3566450fbf1771fcd"
EXPECTED_PRIVATE_DRAWS_SHA256 = (
    "03e6b20a449afbfaa20dbe66398e91961c1a81636d3a7eeb75f18f776271733b"
)

ARCHITECTURE = {
    "observation_dim": OBSERVATION_DIM,
    "hidden_sizes": [64, 64],
    "algorithm_name": "qrsac",
    "pedal_modes": 4,
    "hybrid_mode_distribution": "joint_residual_v1",
}
SOURCE_PINS = {
    "config_sha256": TARGET_CONFIG_SHA256,
    "bundle_sha256": ACTOR_CONTROL_BUNDLE_SHA256,
    "bundle_parent_sha256": SOURCE_BUNDLE_SHA256,
    "base_payload_sha256": BASE_PAYLOAD_SHA256,
    "post_checkpoint_sha256": POST_CHECKPOINT_SHA256,
    "parent_evaluation_gate_sha256": PARENT_CHECKPOINT_SHA256,
    "distributed_identity_sha256": TARGET_IDENTITY_SHA256,
    "run_id": RUN_ID,
    "lineage_id": TARGET_LINEAGE_ID,
    "base_actor_sha256": BASE_ACTOR_SHA256,
    "base_actor_optimizer_sha256": BASE_ACTOR_OPTIMIZER_SHA256,
    "pre_live_critic_sha256": PRE_LIVE_CRITIC_SHA256,
    "post_live_critic_sha256": POST_LIVE_CRITIC_SHA256,
    "base_reference_actor_sha256": BASE_REFERENCE_ACTOR_SHA256,
}
PILOT_SETTINGS: dict[str, Any] = {
    "attempts_per_role": ATTEMPTS_PER_ROLE,
    "actor_lr": 0.00001,
    "max_actor_step_kl": STEP_KL_LIMIT,
    "auxiliary_coefficient": 0.0,
    "main_batch": 28,
    "protected_batch": 4,
    "secondary_teacher_observation_batch": 32,
    "sampling": "legacy_row_uniform_28_main_4_raw1step_protected",
    "device": "cpu",
    "private_numpy_seed": 2026100901,
    "private_torch_seed": 2026100902,
    "private_gradient_torch_seed": 2026100902,
    "fixed_attempt_count_not_kl_matched": True,
    "production_schedule_advanced": False,
}
BASE_COMPONENT_DIGESTS = {
    "actor": BASE_ACTOR_SHA256,
    "actor_optimizer": BASE_ACTOR_OPTIMIZER_SHA256,
    "critic": PRE_LIVE_CRITIC_SHA256,
    "target_critic": BASE_TARGET_CRITIC_SHA256,
    "critic_optimizer": BASE_CRITIC_OPTIMIZER_SHA256,
    "log_alpha": BASE_LOG_ALPHA_SHA256,
    "alpha_optimizer": BASE_ALPHA_OPTIMIZER_SHA256,
    "policy_guard": BASE_POLICY_GUARD_SHA256,
    "replay": BASE_REPLAY_SHA256,
    "protected_success_replay": BASE_PROTECTED_REPLAY_SHA256,
    "counters": BASE_COUNTERS_SHA256,
}

_CAPSULE_KEYS = {
    "schema_version",
    "kind",
    "diagnostic_only",
    "resume_eligible",
    "promotable",
    "role",
    "source_pins",
    "architecture",
    "pilot_settings",
    "active_online_critic_sha256",
    "actor",
    "actor_optimizer",
    "optimizer_parameter_steps",
    "ledger",
    "metrics",
    "private_draws_sha256",
    "fixed_panels",
    "initial_gradient_diagnostics",
    "cumulative_policy_diagnostics",
    "preservation_proof",
    "integrity_sha256",
}
_METRIC_KEYS = {
    "attempt",
    "accepted",
    "rolled_back",
    "main_step_kl",
    "secondary_step_kl",
    "base_loss",
    "reference_kl",
    "own_lap_loss_diagnostic_only",
    "policy_entropy",
    "actor_policy_q_mean",
    "base_gradient_norm",
    "secondary_gradient_norm_diagnostic_only",
    "effective_aux_coefficient",
    "actor_gradient_norm",
}
_ROLES = {"control": PRE_LIVE_CRITIC_SHA256, "treatment": POST_LIVE_CRITIC_SHA256}
_LEARNER_STATE_KEYS = {
    "schema_version",
    "algorithm",
    "observation_dim",
    "action_dim",
    "seed",
    "updates",
    "config",
    "actor",
    "critic",
    "target_critic",
    "actor_optimizer",
    "critic_optimizer",
    "log_alpha",
    "alpha_optimizer",
    "numpy_random_state",
    "python_random_state",
    "torch_random_state",
    "policy_guard",
}
_PANEL_KEYS = {
    "update_rows",
    "secondary_rows",
    "update_observations_sha256",
    "secondary_observations_sha256",
    "panels_are_replayed_training_and_teacher_observations_not_held_out",
}
_GRADIENT_KEYS = {
    "scope",
    "rows",
    "matched_first_batch_control_gradient_norm",
    "matched_first_batch_treatment_gradient_norm",
    "matched_first_batch_cosine_similarity",
    "matched_first_batch_control_gradient_sha256",
    "matched_first_batch_treatment_gradient_sha256",
    "control_gradients_sha256",
    "treatment_gradients_sha256",
    "cosine_mean",
    "cosine_median",
    "cosine_min",
    "cosine_max",
    "matched_first_batch_uses_private_seed_and_exact_update_rows",
    "per_state_cosine_summary_is_not_the_batch_update_direction",
    "per_state_rows_do_not_reproduce_batched_noise_or_emergency_branching",
    "loss_gradient_is_not_the_adam_parameter_delta",
    "local_actor_loss_gradient_not_whole_policy_return",
    "observations_are_in_sample_not_held_out",
}
_GRADIENT_ROW_KEYS = {
    "row",
    "control_gradient_norm",
    "treatment_gradient_norm",
    "cosine_similarity",
}
_ACTION_DELTA_KEYS = {
    "rows",
    "mean_absolute_steering_delta",
    "max_absolute_steering_delta",
    "pedal_mode_changed_rows",
    "pedal_mode_changed_fraction",
    "before_actions_sha256",
    "after_actions_sha256",
}
_CUMULATIVE_KEYS = {
    "base_to_final_update_panel_kl",
    "base_to_final_secondary_panel_kl",
    "accepted_step_kl_count",
    "accepted_step_kl_sum_not_policy_kl",
    "accepted_step_kl_mean",
    "accepted_step_kl_max",
    "update_panel_deterministic_action_delta",
    "secondary_panel_deterministic_action_delta",
    "fixed_50_attempts_not_kl_matched",
}
_PRESERVATION_KEYS = {
    "source_payload_sha256",
    "initial_actor_optimizer_sha256",
    "final_actor_optimizer_sha256",
    "initial_actor_optimizer_param_groups_sha256",
    "final_actor_optimizer_param_groups_sha256",
    "actor_optimizer_param_groups_unchanged",
    "actor_optimizer_lr",
    "actor_optimizer_betas",
    "actor_optimizer_eps",
    "active_critic_initial_sha256",
    "active_critic_final_sha256",
    "target_critic_sha256",
    "critic_optimizer_sha256",
    "log_alpha_sha256",
    "alpha_optimizer_sha256",
    "policy_guard_sha256",
    "replay_sha256",
    "protected_success_replay_sha256",
    "counters_sha256",
    "immutable_learner_section_digests",
    "only_actor_and_actor_optimizer_mutated",
    "target_and_critic_optimizer_are_pre_live_and_unused_by_actor_loss",
}


class CriticSwapPilotError(ValueError):
    """Unverified critic source, mutable experiment, or unsafe diagnostic capsule."""


@dataclass(frozen=True, slots=True)
class CriticSwapSources:
    config: ProjectConfig
    base_payload: dict[str, Any]
    post_live_critic: dict[str, Any]
    teacher: VerifiedOwnFastLapTeacher
    config_path: Path
    bundle_path: Path
    post_checkpoint_path: Path
    source_file_pins: tuple[tuple[Path, str], ...] = ()


@dataclass(frozen=True, slots=True)
class CriticSwapPilotResult:
    control: dict[str, Any]
    treatment: dict[str, Any]
    pair_diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _DrawPlan:
    rows: tuple[dict[str, np.ndarray[Any, Any]], ...]
    numpy_final_state: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _ArmResult:
    capsule: dict[str, Any]
    initial_actions: dict[str, Any]
    final_actions: dict[str, Any]


def _require_hash(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise CriticSwapPilotError(f"immutable critic-swap input changed: {path}")


def _hash_string(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _verify_source_files(sources: CriticSwapSources) -> None:
    for path, expected in sources.source_file_pins:
        _require_hash(path, expected)


def _verify_teacher(teacher: VerifiedOwnFastLapTeacher) -> None:
    proof = teacher.proof
    if (
        not isinstance(proof, dict)
        or state_digest(proof) != EXPECTED_TEACHER_PROOF_SHA256
        or proof.get("observations_sha256") != state_digest(teacher.observations)
        or proof.get("requested_actions_sha256")
        != state_digest(teacher.requested_actions)
    ):
        raise CriticSwapPilotError("critic-swap teacher payload or proof changed")


def _state_excluding_online_critic_sha256(state: Mapping[str, Any]) -> str:
    if set(state) != _LEARNER_STATE_KEYS:
        raise CriticSwapPilotError("critic-swap initial learner state fields changed")
    return state_digest({key: value for key, value in state.items() if key != "critic"})


def _base_component_digests(payload: Mapping[str, Any]) -> dict[str, str]:
    learner = payload["learner"]
    policy_guard = learner["policy_guard"]
    return {
        "actor": state_digest(learner["actor"]),
        "actor_optimizer": state_digest(learner["actor_optimizer"]),
        "critic": state_digest(learner["critic"]),
        "target_critic": state_digest(learner["target_critic"]),
        "critic_optimizer": state_digest(learner["critic_optimizer"]),
        "log_alpha": state_digest(learner["log_alpha"]),
        "alpha_optimizer": state_digest(learner["alpha_optimizer"]),
        "policy_guard": state_digest(policy_guard),
        "replay": state_digest(payload["replay"]),
        "protected_success_replay": state_digest(payload["protected_success_replay"]),
        "counters": state_digest(payload["counters"]),
    }


def _teacher_source_payload(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    """Recover source03 through both authenticated migration envelopes."""

    calibrated_payload = _actor_control_source_projection(bundle)
    raw_envelope = bundle.provenance.get("source_bundle_envelope")
    if not isinstance(raw_envelope, Mapping):
        raise CriticSwapPilotError("actor-control source bundle envelope changed")
    calibrated_bundle = DistributedMigrationBundle.from_state_dict(
        {
            **copy.deepcopy(dict(raw_envelope)),
            "migrated_checkpoint": calibrated_payload,
        }
    )
    return _critic_calibrated_source_projection(calibrated_bundle)


def load_critic_swap_sources(
    *,
    repo_root: Path,
    config_path: Path,
    bundle_path: Path,
    post_checkpoint_path: Path,
) -> CriticSwapSources:
    """Strictly load the genuine pre-live state and extract only the post-live critic."""

    paths = (config_path, bundle_path, post_checkpoint_path)
    for path, expected in zip(
        paths,
        (TARGET_CONFIG_SHA256, ACTOR_CONTROL_BUNDLE_SHA256, POST_CHECKPOINT_SHA256),
        strict=True,
    ):
        _require_hash(path, expected)
    config = load_config(config_path)
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_BUNDLE_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    validate_qrsac_actor_control_bundle(bundle)
    base_payload = bundle.migrated_checkpoint
    if state_digest(base_payload) != BASE_PAYLOAD_SHA256:
        raise CriticSwapPilotError("actor-control pre-live payload changed")
    if _base_component_digests(base_payload) != BASE_COMPONENT_DIGESTS:
        raise CriticSwapPilotError("actor-control pre-live component changed")
    policy_guard = base_payload["learner"]["policy_guard"]
    if state_digest(policy_guard["reference_actor"]) != BASE_REFERENCE_ACTOR_SHA256:
        raise CriticSwapPilotError("fixed old04 reference actor changed")

    post = load_distributed_evaluation_checkpoint(
        post_checkpoint_path,
        expected_checkpoint_sha256=POST_CHECKPOINT_SHA256,
        config=config,
        bundle=bundle,
        bundle_path=bundle_path,
        expected_parent_sha256=SOURCE_BUNDLE_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
        run_id=RUN_ID,
        lineage_id=TARGET_LINEAGE_ID,
    )
    if (
        post.payload.get("kind") != "distributed_final"
        or post.payload.get("distributed_runtime", {}).get("resume_eligible") is not True
        or post.payload.get("distributed_runtime", {}).get("clean_stop_reason")
        != "max_environment_steps"
        or post.clean_stop_reason != "max_environment_steps"
        or (post.environment_steps, post.training_updates) != (1_270_477, 1_270_445)
    ):
        raise CriticSwapPilotError("post-live checkpoint boundary changed")
    post_critic = post.payload["learner"]["critic"]
    if state_digest(post_critic) != POST_LIVE_CRITIC_SHA256:
        raise CriticSwapPilotError("post-live online critic changed")
    teacher = load_teacher(repo_root=repo_root, source_payload=_teacher_source_payload(bundle))
    if state_digest(teacher.proof) != EXPECTED_TEACHER_PROOF_SHA256:
        raise CriticSwapPilotError("secondary own-gameplay observation proof changed")
    for path, expected in zip(
        paths,
        (TARGET_CONFIG_SHA256, ACTOR_CONTROL_BUNDLE_SHA256, POST_CHECKPOINT_SHA256),
        strict=True,
    ):
        _require_hash(path, expected)
    return CriticSwapSources(
        config=config,
        base_payload=base_payload,
        post_live_critic=copy.deepcopy(post_critic),
        teacher=teacher,
        config_path=config_path,
        bundle_path=bundle_path,
        post_checkpoint_path=post_checkpoint_path,
        source_file_pins=tuple(
            zip(
                paths,
                (TARGET_CONFIG_SHA256, ACTOR_CONTROL_BUNDLE_SHA256, POST_CHECKPOINT_SHA256),
                strict=True,
            )
        ),
    )


def _draw_plan(sources: CriticSwapSources) -> _DrawPlan:
    rng = np.random.default_rng(PILOT_SETTINGS["private_numpy_seed"])
    main = sources.base_payload["replay"]["data"]["observations"]
    protected = sources.base_payload["protected_success_replay"]["replay"]["data"][
        "observations"
    ]
    rows = []
    for _ in range(ATTEMPTS_PER_ROLE):
        rows.append(
            {
                "main": rng.integers(len(main), size=PILOT_SETTINGS["main_batch"]),
                "protected": rng.integers(
                    len(protected), size=PILOT_SETTINGS["protected_batch"]
                ),
                # Retain the original private draw cadence.  These rows provide the
                # secondary distribution-KL panel; their actions have coefficient zero.
                "teacher": rng.integers(
                    TEACHER_ROWS,
                    size=PILOT_SETTINGS["secondary_teacher_observation_batch"],
                ),
            }
        )
    return _DrawPlan(tuple(rows), copy.deepcopy(dict(rng.bit_generator.state)))


def _fixed_panels(
    sources: CriticSwapSources, plan: _DrawPlan,
) -> tuple[Any, Any, dict[str, Any]]:
    torch = _torch()
    main = sources.base_payload["replay"]["data"]["observations"]
    protected = sources.base_payload["protected_success_replay"]["replay"]["data"][
        "observations"
    ]
    update_arrays = [
        np.concatenate((main[item["main"]], protected[item["protected"]])).copy()
        for item in plan.rows
    ]
    secondary_arrays = [
        sources.teacher.observations[item["teacher"]].copy() for item in plan.rows
    ]
    update = torch.from_numpy(np.concatenate(update_arrays))
    secondary = torch.from_numpy(np.concatenate(secondary_arrays))
    proof = {
        "update_rows": int(update.shape[0]),
        "secondary_rows": int(secondary.shape[0]),
        "update_observations_sha256": state_digest(update),
        "secondary_observations_sha256": state_digest(secondary),
        "panels_are_replayed_training_and_teacher_observations_not_held_out": True,
    }
    return update, secondary, proof


def _learner(
    sources: CriticSwapSources, *, critic_state: Mapping[str, Any],
) -> SACLearner:
    cpu_config = replace(sources.config.algorithm, device="cpu")
    state = copy.deepcopy(sources.base_payload["learner"])
    state["config"] = asdict(cpu_config)
    state["critic"] = copy.deepcopy(dict(critic_state))
    learner = SACLearner(
        OBSERVATION_DIM,
        cpu_config,
        seed=int(state["seed"]),
        policy_guard=sources.config.policy_guard,
    )
    learner.load_state_dict(state)
    for module in (learner.critic, learner.target_critic):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    if (
        learner.config.actor_lr != PILOT_SETTINGS["actor_lr"]
        or learner.config.max_actor_step_kl != STEP_KL_LIMIT
        or not learner._policy_guard_actor_update_due()
    ):
        raise CriticSwapPilotError("critic-swap actor guard or learning rate changed")
    return learner


def _gradient_vector(learner: SACLearner, loss: Any) -> Any:
    gradients = learner.torch.autograd.grad(
        loss,
        tuple(learner.actor.parameters()),
        retain_graph=False,
        allow_unused=False,
    )
    vector = learner.torch.cat(tuple(gradient.detach().reshape(-1) for gradient in gradients))
    if not bool(learner.torch.isfinite(vector).all()) or float(vector.norm()) <= 1e-12:
        raise CriticSwapPilotError("initial actor gradient is non-finite or zero")
    return vector.cpu()


def _initial_gradient_diagnostics(
    control: SACLearner,
    treatment: SACLearner,
    first_observations: Any,
) -> dict[str, Any]:
    torch = _torch()
    control_batch_generator = torch.Generator(device="cpu").manual_seed(
        PILOT_SETTINGS["private_gradient_torch_seed"]
    )
    treatment_batch_generator = torch.Generator(device="cpu").manual_seed(
        PILOT_SETTINGS["private_gradient_torch_seed"]
    )
    control_batch_vector = _gradient_vector(
        control,
        actor_objective(
            control, first_observations, generator=control_batch_generator
        ).loss,
    )
    treatment_batch_vector = _gradient_vector(
        treatment,
        actor_objective(
            treatment, first_observations, generator=treatment_batch_generator
        ).loss,
    )
    control_batch_norm = float(control_batch_vector.double().norm())
    treatment_batch_norm = float(treatment_batch_vector.double().norm())
    batch_cosine = float(
        (control_batch_vector.double() @ treatment_batch_vector.double())
        / (control_batch_norm * treatment_batch_norm)
    )
    control_generator = torch.Generator(device="cpu").manual_seed(
        PILOT_SETTINGS["private_gradient_torch_seed"]
    )
    treatment_generator = torch.Generator(device="cpu").manual_seed(
        PILOT_SETTINGS["private_gradient_torch_seed"]
    )
    control_vectors = []
    treatment_vectors = []
    rows = []
    for index in range(int(first_observations.shape[0])):
        observations = first_observations[index : index + 1]
        control_vector = _gradient_vector(
            control,
            actor_objective(
                control, observations, generator=control_generator
            ).loss,
        )
        treatment_vector = _gradient_vector(
            treatment,
            actor_objective(
                treatment, observations, generator=treatment_generator
            ).loss,
        )
        control_vectors.append(control_vector)
        treatment_vectors.append(treatment_vector)
        control_norm = float(control_vector.double().norm())
        treatment_norm = float(treatment_vector.double().norm())
        cosine = float(
            (control_vector.double() @ treatment_vector.double())
            / (control_norm * treatment_norm)
        )
        rows.append(
            {
                "row": index,
                "control_gradient_norm": control_norm,
                "treatment_gradient_norm": treatment_norm,
                "cosine_similarity": max(-1.0, min(1.0, cosine)),
            }
        )
    cosines = [item["cosine_similarity"] for item in rows]
    diagnostics = {
        "scope": "initial_first_private_update_batch_per_state",
        "rows": rows,
        "matched_first_batch_control_gradient_norm": control_batch_norm,
        "matched_first_batch_treatment_gradient_norm": treatment_batch_norm,
        "matched_first_batch_cosine_similarity": max(-1.0, min(1.0, batch_cosine)),
        "matched_first_batch_control_gradient_sha256": state_digest(
            control_batch_vector
        ),
        "matched_first_batch_treatment_gradient_sha256": state_digest(
            treatment_batch_vector
        ),
        "control_gradients_sha256": state_digest(control_vectors),
        "treatment_gradients_sha256": state_digest(treatment_vectors),
        "cosine_mean": float(np.mean(cosines)),
        "cosine_median": float(np.median(cosines)),
        "cosine_min": float(np.min(cosines)),
        "cosine_max": float(np.max(cosines)),
        "matched_first_batch_uses_private_seed_and_exact_update_rows": True,
        "per_state_cosine_summary_is_not_the_batch_update_direction": True,
        "per_state_rows_do_not_reproduce_batched_noise_or_emergency_branching": True,
        "loss_gradient_is_not_the_adam_parameter_delta": True,
        "local_actor_loss_gradient_not_whole_policy_return": True,
        "observations_are_in_sample_not_held_out": True,
    }
    _finite(diagnostics)
    return diagnostics


def _deterministic_actions(learner: SACLearner, observations: Any) -> Any:
    with learner.torch.inference_mode():
        actions, _ = learner.actor.sample(
            observations.to(device=learner.device, dtype=learner.torch.float32),
            deterministic=True,
        )
    return actions.detach().cpu()


def _action_delta(before: Any, after: Any) -> dict[str, Any]:
    torch = _torch()
    if before.shape != after.shape or before.ndim != 2 or before.shape[1] != 3:
        raise CriticSwapPilotError("deterministic action panel shape changed")
    delta = after - before
    pedal_changed = (after[:, 1:] != before[:, 1:]).any(dim=1)
    result = {
        "rows": int(before.shape[0]),
        "mean_absolute_steering_delta": float(delta[:, 0].abs().mean()),
        "max_absolute_steering_delta": float(delta[:, 0].abs().max()),
        "pedal_mode_changed_rows": int(pedal_changed.sum()),
        "pedal_mode_changed_fraction": float(pedal_changed.float().mean()),
        "before_actions_sha256": state_digest(before),
        "after_actions_sha256": state_digest(after),
    }
    if not bool(torch.isfinite(delta).all()):
        raise CriticSwapPilotError("non-finite deterministic action delta")
    return result


def _preservation_proof(
    sources: CriticSwapSources,
    initial: Mapping[str, Any],
    final: Mapping[str, Any],
    *,
    active_critic_sha256: str,
) -> dict[str, Any]:
    if set(initial) != _LEARNER_STATE_KEYS or set(final) != _LEARNER_STATE_KEYS:
        raise CriticSwapPilotError("critic-swap learner state fields changed")
    immutable_keys = sorted(_LEARNER_STATE_KEYS - {"actor", "actor_optimizer"})
    immutable_digests = {key: state_digest(final[key]) for key in immutable_keys}
    initial_optimizer = initial["actor_optimizer"]
    final_optimizer = final["actor_optimizer"]
    initial_groups_sha256 = state_digest(initial_optimizer["param_groups"])
    final_groups_sha256 = state_digest(final_optimizer["param_groups"])
    final_group = final_optimizer["param_groups"][0]
    proof = {
        "source_payload_sha256": state_digest(sources.base_payload),
        "initial_actor_optimizer_sha256": state_digest(initial_optimizer),
        "final_actor_optimizer_sha256": state_digest(final_optimizer),
        "initial_actor_optimizer_param_groups_sha256": initial_groups_sha256,
        "final_actor_optimizer_param_groups_sha256": final_groups_sha256,
        "actor_optimizer_param_groups_unchanged": initial_groups_sha256
        == final_groups_sha256,
        "actor_optimizer_lr": final_group.get("lr"),
        "actor_optimizer_betas": final_group.get("betas"),
        "actor_optimizer_eps": final_group.get("eps"),
        "active_critic_initial_sha256": state_digest(initial["critic"]),
        "active_critic_final_sha256": state_digest(final["critic"]),
        "target_critic_sha256": state_digest(final["target_critic"]),
        "critic_optimizer_sha256": state_digest(final["critic_optimizer"]),
        "log_alpha_sha256": state_digest(final["log_alpha"]),
        "alpha_optimizer_sha256": state_digest(final["alpha_optimizer"]),
        "policy_guard_sha256": state_digest(final["policy_guard"]),
        "replay_sha256": state_digest(sources.base_payload["replay"]),
        "protected_success_replay_sha256": state_digest(
            sources.base_payload["protected_success_replay"]
        ),
        "counters_sha256": state_digest(sources.base_payload["counters"]),
        "immutable_learner_section_digests": immutable_digests,
        "only_actor_and_actor_optimizer_mutated": all(
            state_digest(initial[key]) == state_digest(final[key]) for key in immutable_keys
        ),
        "target_and_critic_optimizer_are_pre_live_and_unused_by_actor_loss": True,
    }
    if (
        proof["source_payload_sha256"] != BASE_PAYLOAD_SHA256
        or proof["initial_actor_optimizer_sha256"] != BASE_ACTOR_OPTIMIZER_SHA256
        or proof["actor_optimizer_param_groups_unchanged"] is not True
        or proof["actor_optimizer_lr"] != PILOT_SETTINGS["actor_lr"]
        or proof["actor_optimizer_betas"] != (0.9, 0.999)
        or proof["actor_optimizer_eps"] != 1e-8
        or proof["active_critic_initial_sha256"] != active_critic_sha256
        or proof["active_critic_final_sha256"] != active_critic_sha256
        or proof["target_critic_sha256"] != BASE_TARGET_CRITIC_SHA256
        or proof["critic_optimizer_sha256"] != BASE_CRITIC_OPTIMIZER_SHA256
        or proof["log_alpha_sha256"] != BASE_LOG_ALPHA_SHA256
        or proof["alpha_optimizer_sha256"] != BASE_ALPHA_OPTIMIZER_SHA256
        or proof["policy_guard_sha256"] != BASE_POLICY_GUARD_SHA256
        or proof["replay_sha256"] != BASE_REPLAY_SHA256
        or proof["protected_success_replay_sha256"] != BASE_PROTECTED_REPLAY_SHA256
        or proof["counters_sha256"] != BASE_COUNTERS_SHA256
        or set(proof["immutable_learner_section_digests"]) != set(immutable_keys)
        or proof["only_actor_and_actor_optimizer_mutated"] is not True
    ):
        raise CriticSwapPilotError("critic-swap immutable component changed")
    return proof


def _run_arm(
    sources: CriticSwapSources,
    *,
    role: str,
    critic_state: Mapping[str, Any],
    plan: _DrawPlan,
    update_panel: Any,
    secondary_panel: Any,
    panel_proof: dict[str, Any],
    initial_gradient_diagnostics: dict[str, Any],
) -> _ArmResult:
    if role not in _ROLES:
        raise CriticSwapPilotError("critic-swap role must be control or treatment")
    torch = _torch()
    learner = _learner(sources, critic_state=critic_state)
    initial = copy.deepcopy(learner.state_dict())
    active_critic_sha256 = state_digest(initial["critic"])
    if active_critic_sha256 != _ROLES[role]:
        raise CriticSwapPilotError("critic-swap role received the wrong online critic")
    base_update_distribution = learner._actor_distribution_snapshot(update_panel)
    base_secondary_distribution = learner._actor_distribution_snapshot(secondary_panel)
    initial_actions = {
        "update": _deterministic_actions(learner, update_panel),
        "secondary": _deterministic_actions(learner, secondary_panel),
    }
    generator = torch.Generator(device="cpu").manual_seed(PILOT_SETTINGS["private_torch_seed"])
    main = sources.base_payload["replay"]["data"]["observations"]
    protected = sources.base_payload["protected_success_replay"]["replay"]["data"][
        "observations"
    ]
    draw_records = []
    metrics = []
    for attempt, rows in enumerate(plan.rows, 1):
        draw_records.append(
            {
                "main": rows["main"],
                "protected": rows["protected"],
                "teacher": rows["teacher"],
                "steering_rng_before": generator.get_state().clone(),
            }
        )
        observations = torch.from_numpy(
            np.concatenate((main[rows["main"]], protected[rows["protected"]]))
        )
        teacher_observations = torch.from_numpy(
            sources.teacher.observations[rows["teacher"]].copy()
        )
        teacher_actions = torch.from_numpy(
            sources.teacher.requested_actions[rows["teacher"]].copy()
        )
        raw = _guarded_attempt(
            learner,
            obs=observations,
            teacher_obs=teacher_observations,
            teacher_actions=teacher_actions,
            generator=generator,
            treatment=False,
        )
        if raw["effective_aux_coefficient"] != 0:
            raise CriticSwapPilotError("critic-swap pilot applied an auxiliary loss")
        metrics.append(
            {
                "attempt": attempt,
                "accepted": raw["accepted"],
                "rolled_back": raw["rolled_back"],
                "main_step_kl": raw["main_step_kl"],
                "secondary_step_kl": raw["teacher_step_kl"],
                "base_loss": raw["base_loss"],
                "reference_kl": raw["reference_kl"],
                "own_lap_loss_diagnostic_only": raw["own_lap_loss"],
                "policy_entropy": raw["policy_entropy"],
                "actor_policy_q_mean": raw["actor_policy_q_mean"],
                "base_gradient_norm": raw["base_gradient_norm"],
                "secondary_gradient_norm_diagnostic_only": raw["aux_gradient_norm"],
                "effective_aux_coefficient": raw["effective_aux_coefficient"],
                "actor_gradient_norm": raw["actor_gradient_norm"],
            }
        )
    final = learner.state_dict()
    accepted = sum(int(metric["accepted"]) for metric in metrics)
    private_draws_sha256 = state_digest(
        {
            "draws": draw_records,
            "numpy_final": plan.numpy_final_state,
            "torch_final": generator.get_state(),
        }
    )
    if private_draws_sha256 != EXPECTED_PRIVATE_DRAWS_SHA256:
        raise CriticSwapPilotError("critic-swap private draw schedule changed")
    final_actions = {
        "update": _deterministic_actions(learner, update_panel),
        "secondary": _deterministic_actions(learner, secondary_panel),
    }
    update_kl = learner._actor_step_kl(base_update_distribution, update_panel)
    secondary_kl = learner._actor_step_kl(base_secondary_distribution, secondary_panel)
    if update_kl is None or secondary_kl is None:
        raise CriticSwapPilotError("critic-swap base-to-final policy KL is ambiguous")
    accepted_kls = [
        float(metric["main_step_kl"])
        for metric in metrics
        if metric["accepted"] and metric["main_step_kl"] is not None
    ]
    cumulative = {
        "base_to_final_update_panel_kl": update_kl,
        "base_to_final_secondary_panel_kl": secondary_kl,
        "accepted_step_kl_count": len(accepted_kls),
        "accepted_step_kl_sum_not_policy_kl": float(sum(accepted_kls)),
        "accepted_step_kl_mean": float(np.mean(accepted_kls)) if accepted_kls else 0.0,
        "accepted_step_kl_max": max(accepted_kls, default=0.0),
        "update_panel_deterministic_action_delta": _action_delta(
            initial_actions["update"], final_actions["update"]
        ),
        "secondary_panel_deterministic_action_delta": _action_delta(
            initial_actions["secondary"], final_actions["secondary"]
        ),
        "fixed_50_attempts_not_kl_matched": True,
    }
    capsule = {
        "schema_version": 1,
        "kind": CAPSULE_KIND,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "role": role,
        "source_pins": copy.deepcopy(SOURCE_PINS),
        "architecture": copy.deepcopy(ARCHITECTURE),
        "pilot_settings": copy.deepcopy(PILOT_SETTINGS),
        "active_online_critic_sha256": active_critic_sha256,
        "actor": learner.actor_state_cpu(),
        "actor_optimizer": copy.deepcopy(final["actor_optimizer"]),
        "optimizer_parameter_steps": _optimizer_step_proof(
            initial["actor_optimizer"], final["actor_optimizer"], accepted=accepted
        ),
        "ledger": {
            "attempted": ATTEMPTS_PER_ROLE,
            "accepted": accepted,
            "rolled_back": ATTEMPTS_PER_ROLE - accepted,
            "main_samples": PILOT_SETTINGS["main_batch"] * ATTEMPTS_PER_ROLE,
            "protected_samples": PILOT_SETTINGS["protected_batch"] * ATTEMPTS_PER_ROLE,
            "secondary_samples": PILOT_SETTINGS["secondary_teacher_observation_batch"]
            * ATTEMPTS_PER_ROLE,
            "normal_updates_advanced": 0,
            "critic_updates": 0,
            "target_updates": 0,
            "alpha_updates": 0,
            "production_rng_advanced": False,
        },
        "metrics": metrics,
        "private_draws_sha256": private_draws_sha256,
        "fixed_panels": copy.deepcopy(panel_proof),
        "initial_gradient_diagnostics": copy.deepcopy(initial_gradient_diagnostics),
        "cumulative_policy_diagnostics": cumulative,
        "preservation_proof": _preservation_proof(
            sources, initial, final, active_critic_sha256=active_critic_sha256
        ),
    }
    capsule["integrity_sha256"] = state_digest(capsule)
    validate_critic_swap_capsule(
        capsule,
        expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
        expected_parent_actor_sha256=BASE_ACTOR_SHA256,
        expected_config_identity_sha256=TARGET_IDENTITY_SHA256,
        expected_role=role,
    )
    return _ArmResult(capsule, initial_actions, final_actions)


def _float(value: Any, label: str, *, minimum: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise CriticSwapPilotError(f"{label} must be finite")
    number = float(value)
    if minimum is not None and number < minimum:
        raise CriticSwapPilotError(f"{label} is below its minimum")
    return number


def _adam_step(value: Any, label: str) -> int:
    torch = _torch()
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != torch.Size([])
        or value.device.type != "cpu"
        or value.requires_grad
        or value.grad is not None
        or not bool(torch.isfinite(value))
    ):
        raise CriticSwapPilotError(f"{label} must be a finite CPU scalar")
    number = float(value)
    if number < 0 or not number.is_integer():
        raise CriticSwapPilotError(f"{label} must be a nonnegative integral Adam step")
    return int(number)


def _validate_action_delta(value: Any, *, rows: int, label: str) -> None:
    if not isinstance(value, dict) or set(value) != _ACTION_DELTA_KEYS:
        raise CriticSwapPilotError(f"{label} fields changed")
    changed = value["pedal_mode_changed_rows"]
    if (
        type(value["rows"]) is not int
        or value["rows"] != rows
        or type(changed) is not int
        or not 0 <= changed <= rows
        or not _hash_string(value["before_actions_sha256"])
        or not _hash_string(value["after_actions_sha256"])
    ):
        raise CriticSwapPilotError(f"{label} counts or hashes changed")
    _float(value["mean_absolute_steering_delta"], label, minimum=0.0)
    _float(value["max_absolute_steering_delta"], label, minimum=0.0)
    fraction = _float(value["pedal_mode_changed_fraction"], label, minimum=0.0)
    if fraction > 1.0 or not math.isclose(fraction, changed / rows, abs_tol=1e-7):
        raise CriticSwapPilotError(f"{label} pedal fraction changed")


def validate_critic_swap_capsule(
    capsule: dict[str, Any],
    *,
    expected_parent_sha256: str,
    expected_parent_actor_sha256: str,
    expected_config_identity_sha256: str,
    expected_role: str | None = None,
) -> None:
    """Validate the exact diagnostic schema; never authorize resume or promotion."""

    if not isinstance(capsule, dict) or set(capsule) != _CAPSULE_KEYS:
        raise CriticSwapPilotError("critic-swap capsule fields changed")
    role = capsule["role"]
    if (
        type(capsule["schema_version"]) is not int
        or capsule["schema_version"] != 1
        or capsule["kind"] != CAPSULE_KIND
        or capsule["diagnostic_only"] is not True
        or capsule["resume_eligible"] is not False
        or capsule["promotable"] is not False
        or role not in _ROLES
        or (expected_role is not None and role != expected_role)
    ):
        raise CriticSwapPilotError("critic-swap capsule is not quarantined or has wrong role")
    source_pins = capsule["source_pins"]
    if not isinstance(source_pins, dict):
        raise CriticSwapPilotError("critic-swap source pins must be an object")
    if (
        expected_parent_sha256 != PARENT_CHECKPOINT_SHA256
        or expected_parent_actor_sha256 != BASE_ACTOR_SHA256
        or expected_config_identity_sha256 != TARGET_IDENTITY_SHA256
        or source_pins.get("parent_evaluation_gate_sha256") != expected_parent_sha256
        or source_pins.get("base_actor_sha256") != expected_parent_actor_sha256
        or source_pins.get("distributed_identity_sha256")
        != expected_config_identity_sha256
        or source_pins != SOURCE_PINS
        or capsule["architecture"] != ARCHITECTURE
        or capsule["pilot_settings"] != PILOT_SETTINGS
        or capsule["active_online_critic_sha256"] != _ROLES[role]
        or capsule["private_draws_sha256"] != EXPECTED_PRIVATE_DRAWS_SHA256
    ):
        raise CriticSwapPilotError("critic-swap capsule source, settings or critic changed")
    torch = _torch()
    actor = capsule["actor"]
    if not isinstance(actor, dict) or set(actor) != set(_ACTOR_SHAPES):
        raise CriticSwapPilotError("critic-swap actor fields changed")
    for name, shape in _ACTOR_SHAPES.items():
        value = actor[name]
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype != torch.float32
            or value.device.type != "cpu"
            or value.requires_grad
            or value.grad is not None
            or not bool(torch.isfinite(value).all())
        ):
            raise CriticSwapPilotError(f"invalid critic-swap actor tensor: {name}")
    optimizer = capsule["actor_optimizer"]
    optimizer_state, parameter_ids = _optimizer_state(optimizer, "critic-swap final")
    group = optimizer["param_groups"][0]
    if (
        set(optimizer_state) != set(parameter_ids)
        or group.get("lr") != PILOT_SETTINGS["actor_lr"]
        or group.get("betas") != (0.9, 0.999)
        or group.get("eps") != 1e-8
    ):
        raise CriticSwapPilotError("critic-swap Adam settings or state coverage changed")
    ledger = capsule["ledger"]
    expected_ledger_keys = {
        "attempted",
        "accepted",
        "rolled_back",
        "main_samples",
        "protected_samples",
        "secondary_samples",
        "normal_updates_advanced",
        "critic_updates",
        "target_updates",
        "alpha_updates",
        "production_rng_advanced",
    }
    if not isinstance(ledger, dict) or set(ledger) != expected_ledger_keys:
        raise CriticSwapPilotError("critic-swap ledger fields changed")
    if (
        any(
            type(value) is not int or value < 0
            for key, value in ledger.items()
            if key != "production_rng_advanced"
        )
        or ledger["attempted"] != ATTEMPTS_PER_ROLE
        or ledger["accepted"] + ledger["rolled_back"] != ATTEMPTS_PER_ROLE
        or ledger["main_samples"] != PILOT_SETTINGS["main_batch"] * ATTEMPTS_PER_ROLE
        or ledger["protected_samples"]
        != PILOT_SETTINGS["protected_batch"] * ATTEMPTS_PER_ROLE
        or ledger["secondary_samples"]
        != PILOT_SETTINGS["secondary_teacher_observation_batch"] * ATTEMPTS_PER_ROLE
        or any(
            ledger[key] != 0
            for key in (
                "normal_updates_advanced",
                "critic_updates",
                "target_updates",
                "alpha_updates",
            )
        )
        or ledger["production_rng_advanced"] is not False
    ):
        raise CriticSwapPilotError("critic-swap ledger is unbounded or advanced production")
    metrics = capsule["metrics"]
    if not isinstance(metrics, list) or len(metrics) != ATTEMPTS_PER_ROLE:
        raise CriticSwapPilotError("critic-swap metrics are incomplete")
    accepted = 0
    for attempt, metric in enumerate(metrics, 1):
        if (
            not isinstance(metric, dict)
            or set(metric) != _METRIC_KEYS
            or type(metric["attempt"]) is not int
            or metric["attempt"] != attempt
            or type(metric["accepted"]) is not bool
            or type(metric["rolled_back"]) is not bool
            or metric["accepted"] == metric["rolled_back"]
            or metric["effective_aux_coefficient"] != 0
        ):
            raise CriticSwapPilotError("critic-swap metric schema or coefficient changed")
        for key in _METRIC_KEYS - {
            "attempt",
            "accepted",
            "rolled_back",
            "main_step_kl",
            "secondary_step_kl",
        }:
            _float(metric[key], f"critic-swap metric {key}")
        for key in ("main_step_kl", "secondary_step_kl"):
            value = metric[key]
            if value is None:
                if metric["accepted"]:
                    raise CriticSwapPilotError("accepted critic-swap step has ambiguous KL")
            elif (
                _float(value, f"critic-swap metric {key}", minimum=0.0) > STEP_KL_LIMIT
                and metric["accepted"]
            ):
                raise CriticSwapPilotError("accepted critic-swap step exceeded KL guard")
        accepted += int(metric["accepted"])
    if accepted != ledger["accepted"]:
        raise CriticSwapPilotError("critic-swap accepted count disagrees with metrics")
    proof = capsule["optimizer_parameter_steps"]
    if not isinstance(proof, list) or len(proof) != len(_ACTOR_SHAPES):
        raise CriticSwapPilotError("critic-swap Adam progression proof is incomplete")
    proof_keys = {
        "parameter_id",
        "name",
        "initial_state_present",
        "initial_step",
        "final_step",
    }
    for item, parameter_id, name in zip(
        proof, parameter_ids, _ACTOR_SHAPES, strict=True
    ):
        if (
            not isinstance(item, dict)
            or set(item) != proof_keys
            or type(item["parameter_id"]) is not int
            or item["parameter_id"] != parameter_id
            or item["name"] != name
            or item["initial_state_present"] is not True
            or type(item["initial_step"]) is not int
            or item["initial_step"] != 50
            or type(item["final_step"]) is not int
            or item["final_step"] != 50 + accepted
            or _adam_step(
                optimizer_state[parameter_id]["step"],
                f"critic-swap final Adam step for {name}",
            )
            != item["final_step"]
        ):
            raise CriticSwapPilotError("critic-swap Adam progression changed")
    panels = capsule["fixed_panels"]
    if (
        not isinstance(panels, dict)
        or set(panels) != _PANEL_KEYS
        or type(panels["update_rows"]) is not int
        or panels["update_rows"] != 32 * ATTEMPTS_PER_ROLE
        or type(panels["secondary_rows"]) is not int
        or panels["secondary_rows"] != 32 * ATTEMPTS_PER_ROLE
        or panels.get("panels_are_replayed_training_and_teacher_observations_not_held_out")
        is not True
        or not _hash_string(panels.get("update_observations_sha256"))
        or not _hash_string(panels.get("secondary_observations_sha256"))
    ):
        raise CriticSwapPilotError("critic-swap fixed panel proof changed")
    gradients = capsule["initial_gradient_diagnostics"]
    if (
        not isinstance(gradients, dict)
        or set(gradients) != _GRADIENT_KEYS
        or gradients.get("scope") != "initial_first_private_update_batch_per_state"
        or not isinstance(gradients.get("rows"), list)
        or len(gradients["rows"]) != 32
        or gradients.get("local_actor_loss_gradient_not_whole_policy_return") is not True
        or gradients.get("observations_are_in_sample_not_held_out") is not True
        or gradients.get("per_state_cosine_summary_is_not_the_batch_update_direction")
        is not True
        or gradients.get(
            "per_state_rows_do_not_reproduce_batched_noise_or_emergency_branching"
        )
        is not True
        or gradients.get("loss_gradient_is_not_the_adam_parameter_delta") is not True
        or gradients.get("matched_first_batch_uses_private_seed_and_exact_update_rows")
        is not True
    ):
        raise CriticSwapPilotError("critic-swap initial gradient proof changed")
    if any(
        not _hash_string(gradients[key])
        for key in (
            "control_gradients_sha256",
            "treatment_gradients_sha256",
            "matched_first_batch_control_gradient_sha256",
            "matched_first_batch_treatment_gradient_sha256",
        )
    ):
        raise CriticSwapPilotError("critic-swap initial gradient hashes changed")
    if (
        _float(
            gradients["matched_first_batch_control_gradient_norm"],
            "matched control batch gradient norm",
        )
        <= 0.0
        or _float(
            gradients["matched_first_batch_treatment_gradient_norm"],
            "matched treatment batch gradient norm",
        )
        <= 0.0
        or not -1.0
        <= _float(
            gradients["matched_first_batch_cosine_similarity"],
            "matched batch gradient cosine",
        )
        <= 1.0
    ):
        raise CriticSwapPilotError("critic-swap matched batch gradient proof changed")
    cosines = []
    for index, row in enumerate(gradients["rows"]):
        if (
            not isinstance(row, dict)
            or set(row) != _GRADIENT_ROW_KEYS
            or type(row["row"]) is not int
            or row["row"] != index
            or _float(row["control_gradient_norm"], "control gradient norm") <= 0.0
            or _float(row["treatment_gradient_norm"], "treatment gradient norm") <= 0.0
        ):
            raise CriticSwapPilotError("critic-swap initial gradient row changed")
        cosine = _float(row["cosine_similarity"], "gradient cosine")
        if not -1.0 <= cosine <= 1.0:
            raise CriticSwapPilotError("critic-swap initial gradient cosine changed")
        cosines.append(cosine)
    gradient_stats = {
        "cosine_mean": float(np.mean(cosines)),
        "cosine_median": float(np.median(cosines)),
        "cosine_min": float(np.min(cosines)),
        "cosine_max": float(np.max(cosines)),
    }
    if any(
        not math.isclose(
            _float(gradients[key], f"critic-swap {key}"),
            expected,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for key, expected in gradient_stats.items()
    ):
        raise CriticSwapPilotError("critic-swap initial gradient summary changed")
    cumulative = capsule["cumulative_policy_diagnostics"]
    if (
        not isinstance(cumulative, dict)
        or set(cumulative) != _CUMULATIVE_KEYS
        or cumulative.get("fixed_50_attempts_not_kl_matched") is not True
        or type(cumulative.get("accepted_step_kl_count")) is not int
        or cumulative["accepted_step_kl_count"] != accepted
    ):
        raise CriticSwapPilotError("critic-swap cumulative diagnostics changed")
    for key in (
        "base_to_final_update_panel_kl",
        "base_to_final_secondary_panel_kl",
        "accepted_step_kl_sum_not_policy_kl",
        "accepted_step_kl_mean",
        "accepted_step_kl_max",
    ):
        _float(cumulative.get(key), f"critic-swap cumulative {key}", minimum=0.0)
    _validate_action_delta(
        cumulative["update_panel_deterministic_action_delta"],
        rows=32 * ATTEMPTS_PER_ROLE,
        label="critic-swap update-panel action delta",
    )
    _validate_action_delta(
        cumulative["secondary_panel_deterministic_action_delta"],
        rows=32 * ATTEMPTS_PER_ROLE,
        label="critic-swap secondary-panel action delta",
    )
    preservation = capsule["preservation_proof"]
    if (
        not isinstance(preservation, dict)
        or set(preservation) != _PRESERVATION_KEYS
        or preservation.get("only_actor_and_actor_optimizer_mutated") is not True
        or preservation.get("source_payload_sha256") != BASE_PAYLOAD_SHA256
        or preservation.get("initial_actor_optimizer_sha256")
        != BASE_ACTOR_OPTIMIZER_SHA256
        or preservation.get("final_actor_optimizer_sha256") != state_digest(optimizer)
        or preservation.get("initial_actor_optimizer_param_groups_sha256")
        != state_digest(optimizer["param_groups"])
        or preservation.get("final_actor_optimizer_param_groups_sha256")
        != state_digest(optimizer["param_groups"])
        or preservation.get("actor_optimizer_param_groups_unchanged") is not True
        or preservation.get("actor_optimizer_lr") != PILOT_SETTINGS["actor_lr"]
        or preservation.get("actor_optimizer_betas") != (0.9, 0.999)
        or preservation.get("actor_optimizer_eps") != 1e-8
        or preservation.get("active_critic_initial_sha256") != _ROLES[role]
        or preservation.get("active_critic_final_sha256") != _ROLES[role]
        or preservation.get("target_critic_sha256") != BASE_TARGET_CRITIC_SHA256
        or preservation.get("critic_optimizer_sha256") != BASE_CRITIC_OPTIMIZER_SHA256
        or preservation.get("log_alpha_sha256") != BASE_LOG_ALPHA_SHA256
        or preservation.get("alpha_optimizer_sha256") != BASE_ALPHA_OPTIMIZER_SHA256
        or preservation.get("policy_guard_sha256") != BASE_POLICY_GUARD_SHA256
        or preservation.get("replay_sha256") != BASE_REPLAY_SHA256
        or preservation.get("protected_success_replay_sha256")
        != BASE_PROTECTED_REPLAY_SHA256
        or preservation.get("counters_sha256") != BASE_COUNTERS_SHA256
        or preservation.get(
            "target_and_critic_optimizer_are_pre_live_and_unused_by_actor_loss"
        )
        is not True
    ):
        raise CriticSwapPilotError("critic-swap preservation proof changed")
    immutable = preservation["immutable_learner_section_digests"]
    expected_immutable = _LEARNER_STATE_KEYS - {"actor", "actor_optimizer"}
    if (
        not isinstance(immutable, dict)
        or set(immutable) != expected_immutable
        or any(not _hash_string(value) for value in immutable.values())
        or immutable["critic"] != preservation["active_critic_final_sha256"]
        or immutable["target_critic"] != preservation["target_critic_sha256"]
        or immutable["critic_optimizer"] != preservation["critic_optimizer_sha256"]
        or immutable["log_alpha"] != preservation["log_alpha_sha256"]
        or immutable["alpha_optimizer"] != preservation["alpha_optimizer_sha256"]
        or immutable["policy_guard"] != preservation["policy_guard_sha256"]
    ):
        raise CriticSwapPilotError("critic-swap immutable learner proof changed")
    unsigned = dict(capsule)
    integrity = unsigned.pop("integrity_sha256")
    if not _hash_string(integrity) or state_digest(unsigned) != integrity:
        raise CriticSwapPilotError("critic-swap capsule integrity mismatch")
    _finite(capsule)


def create_critic_swap_pilots(sources: CriticSwapSources) -> CriticSwapPilotResult:
    """Run two fixed 50-attempt CPU arms whose only initial difference is the critic."""

    torch = _torch()
    if torch.cuda.is_initialized():
        raise CriticSwapPilotError("critic-swap pilot requires an uninitialized GPU runtime")
    _verify_source_files(sources)
    _verify_teacher(sources.teacher)
    python_before, numpy_before = random.getstate(), np.random.get_state()
    torch_before, threads_before = torch.random.get_rng_state().clone(), torch.get_num_threads()
    gradient_mode_before = torch.is_grad_enabled()
    source_before = state_digest(sources.base_payload)
    post_critic_before = state_digest(sources.post_live_critic)
    teacher_before = state_digest(
        (sources.teacher.observations, sources.teacher.requested_actions, sources.teacher.proof)
    )
    try:
        if source_before != BASE_PAYLOAD_SHA256 or post_critic_before != POST_LIVE_CRITIC_SHA256:
            raise CriticSwapPilotError("critic-swap source changed before execution")
        torch.set_num_threads(1)
        torch.set_grad_enabled(True)
        plan = _draw_plan(sources)
        update_panel, secondary_panel, panel_proof = _fixed_panels(sources, plan)
        control_probe = _learner(
            sources, critic_state=sources.base_payload["learner"]["critic"]
        )
        treatment_probe = _learner(sources, critic_state=sources.post_live_critic)
        control_initial = control_probe.state_dict()
        treatment_initial = treatment_probe.state_dict()
        control_initial_without_critic = _state_excluding_online_critic_sha256(
            control_initial
        )
        treatment_initial_without_critic = _state_excluding_online_critic_sha256(
            treatment_initial
        )
        initial_states_equal_except_critic = (
            control_initial_without_critic == treatment_initial_without_critic
            and state_digest(control_initial["critic"]) == PRE_LIVE_CRITIC_SHA256
            and state_digest(treatment_initial["critic"]) == POST_LIVE_CRITIC_SHA256
        )
        if not initial_states_equal_except_critic:
            raise CriticSwapPilotError(
                "critic weights are not the only initial arm-state difference"
            )
        first = update_panel[:32]
        initial_gradient_diagnostics = _initial_gradient_diagnostics(
            control_probe, treatment_probe, first
        )
        control = _run_arm(
            sources,
            role="control",
            critic_state=sources.base_payload["learner"]["critic"],
            plan=plan,
            update_panel=update_panel,
            secondary_panel=secondary_panel,
            panel_proof=panel_proof,
            initial_gradient_diagnostics=initial_gradient_diagnostics,
        )
        treatment = _run_arm(
            sources,
            role="treatment",
            critic_state=sources.post_live_critic,
            plan=plan,
            update_panel=update_panel,
            secondary_panel=secondary_panel,
            panel_proof=panel_proof,
            initial_gradient_diagnostics=initial_gradient_diagnostics,
        )
        pair = {
            "schema_version": 1,
            "kind": "tmrl_qrsac_critic_swap_pair_diagnostic_v1",
            "diagnostic_only": True,
            "critic_weights_are_the_only_initial_arm_difference": (
                initial_states_equal_except_critic
            ),
            "control_initial_state_excluding_online_critic_sha256": (
                control_initial_without_critic
            ),
            "treatment_initial_state_excluding_online_critic_sha256": (
                treatment_initial_without_critic
            ),
            "control_initial_online_critic_sha256": state_digest(
                control_initial["critic"]
            ),
            "treatment_initial_online_critic_sha256": state_digest(
                treatment_initial["critic"]
            ),
            "fixed_attempts_not_kl_matched": True,
            "private_draws_equal": control.capsule["private_draws_sha256"]
            == treatment.capsule["private_draws_sha256"],
            "fixed_panels_equal": control.capsule["fixed_panels"]
            == treatment.capsule["fixed_panels"],
            "initial_gradient_diagnostics": copy.deepcopy(initial_gradient_diagnostics),
            "final_update_panel_treatment_minus_control_actions": _action_delta(
                control.final_actions["update"], treatment.final_actions["update"]
            ),
            "final_secondary_panel_treatment_minus_control_actions": _action_delta(
                control.final_actions["secondary"], treatment.final_actions["secondary"]
            ),
            "local_actor_gradient_and_action_diagnostics_not_whole_policy_returns": True,
        }
        pair["integrity_sha256"] = state_digest(pair)
        if (
            pair["private_draws_equal"] is not True
            or pair["fixed_panels_equal"] is not True
            or state_digest(sources.base_payload) != source_before
            or state_digest(sources.post_live_critic) != post_critic_before
            or state_digest(
                (
                    sources.teacher.observations,
                    sources.teacher.requested_actions,
                    sources.teacher.proof,
                )
            )
            != teacher_before
        ):
            raise CriticSwapPilotError("critic-swap paired evidence mutated or diverged")
        return CriticSwapPilotResult(control.capsule, treatment.capsule, pair)
    finally:
        try:
            random.setstate(python_before)
            np.random.set_state(numpy_before)
            torch.random.set_rng_state(torch_before)
            torch.set_num_threads(threads_before)
            torch.set_grad_enabled(gradient_mode_before)
        finally:
            # A source changed during either a successful or failed run is fatal.
            _verify_source_files(sources)
            _verify_teacher(sources.teacher)


def load_critic_swap_capsule(
    path: Path, *, expected_sha256: str, expected_role: str | None = None,
) -> dict[str, Any]:
    """Safe diagnostic readback only; never instantiate or resume a learner."""

    _require_hash(path, expected_sha256)
    try:
        capsule = _torch().load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CriticSwapPilotError("critic-swap capsule safe decoding failed") from exc
    _require_hash(path, expected_sha256)
    if not isinstance(capsule, dict):
        raise CriticSwapPilotError("critic-swap capsule root must be an object")
    validate_critic_swap_capsule(
        capsule,
        expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
        expected_parent_actor_sha256=BASE_ACTOR_SHA256,
        expected_config_identity_sha256=TARGET_IDENTITY_SHA256,
        expected_role=expected_role,
    )
    return capsule


def save_critic_swap_capsule_exclusive(capsule: dict[str, Any], path: Path) -> str:
    """Publish one immutable diagnostic capsule with strict safe-loader readback."""

    validate_critic_swap_capsule(
        capsule,
        expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
        expected_parent_actor_sha256=BASE_ACTOR_SHA256,
        expected_config_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    buffer = io.BytesIO()
    _torch().save(capsule, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise CriticSwapPilotError("short critic-swap capsule write")
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(encoded).hexdigest()
    reloaded = load_critic_swap_capsule(
        path, expected_sha256=digest, expected_role=capsule["role"]
    )
    if state_digest(reloaded) != state_digest(capsule):
        raise CriticSwapPilotError("critic-swap capsule changed during safe readback")
    return digest
