"""Quarantined 25/100-attempt dose trajectory under the frozen post-live critic.

The original actor, real Adam step-50 state, replay, entropy state, target critic,
fixed reference and counters are loaded from the authenticated actor-control bundle.
Only actor and actor-optimizer state may move.  The immutable historical 50-attempt
treatment capsule is an exact midpoint oracle: no dose capsule can be composed until
the actor, Adam, metrics, private draws, fixed panels, gradient proof and cumulative
diagnostics reproduce it bit for bit.

Outputs are diagnostic-only, non-resumable and non-promotable.  Fixed-count doses are
not KL matched, and local actor movement does not establish whole-policy lap return.
"""

from __future__ import annotations

import copy
import hashlib
import io
import math
import os
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.actor_control_preparation import (
    _optimizer_state,
)
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.distributed_migration import _torch, state_digest
from tmrl_speedrun.offline_actor_pilot import _ACTOR_SHAPES, _guarded_attempt
from tmrl_speedrun.offline_critic_calibration import _finite, file_sha256
from tmrl_speedrun.offline_critic_swap_pilot import (
    ARCHITECTURE,
    BASE_ACTOR_OPTIMIZER_SHA256,
    BASE_ALPHA_OPTIMIZER_SHA256,
    BASE_COUNTERS_SHA256,
    BASE_CRITIC_OPTIMIZER_SHA256,
    BASE_LOG_ALPHA_SHA256,
    BASE_PAYLOAD_SHA256,
    BASE_POLICY_GUARD_SHA256,
    BASE_PROTECTED_REPLAY_SHA256,
    BASE_REFERENCE_ACTOR_SHA256,
    BASE_REPLAY_SHA256,
    BASE_TARGET_CRITIC_SHA256,
    EXPECTED_PRIVATE_DRAWS_SHA256,
    POST_LIVE_CRITIC_SHA256,
    STEP_KL_LIMIT,
    CriticSwapSources,
    _action_delta,
    _deterministic_actions,
    _initial_gradient_diagnostics,
    _learner,
    load_critic_swap_capsule,
    load_critic_swap_sources,
)
from tmrl_speedrun.offline_critic_swap_pilot import (
    BASE_ACTOR_SHA256 as BASE_ACTOR_SHA256,
)
from tmrl_speedrun.offline_critic_swap_pilot import (
    BASE_BUNDLE_SHA256 as BASE_BUNDLE_SHA256,
)
from tmrl_speedrun.offline_critic_swap_pilot import (
    PARENT_CHECKPOINT_SHA256 as PARENT_CHECKPOINT_SHA256,
)
from tmrl_speedrun.offline_critic_swap_pilot import (
    POST_CHECKPOINT_SHA256 as POST_CHECKPOINT_SHA256,
)
from tmrl_speedrun.offline_critic_swap_pilot import (
    TARGET_IDENTITY_SHA256 as TARGET_IDENTITY_SHA256,
)
from tmrl_speedrun.own_fast_lap_teacher import (
    EXPECTED_TEACHER_PROOF_SHA256,
    TEACHER_ROWS,
    VerifiedOwnFastLapTeacher,
)

CAPSULE_KIND = "tmrl_qrsac_postcritic_actor_dose_pilot_v1"
TRAJECTORY_KIND = "tmrl_qrsac_postcritic_actor_dose_trajectory_v1"
MIDPOINT_CAPSULE_SHA256 = (
    "7fc96ef660116c25376508cddd08f37b2498b012aa72b574188a8c57e374e26f"
)
MIDPOINT_PAYLOAD_SHA256 = (
    "86c199f4dfa2768187f9df777dd870192bee66624583d804ec921354944ba829"
)
MIDPOINT_ACTOR_SHA256 = "cc48ef73f1bef5e66290f39e81fcd342eb89b415d469a6dea1eaa9e4a4ec468b"
MIDPOINT_ACTOR_OPTIMIZER_SHA256 = (
    "6b1cd69266818474cc8c7b83a9722538a6ad9910f229603c3f30191398499658"
)
MIDPOINT_METRICS_SHA256 = "7eb21c549ad19ade17c201ee9ecb4c58bf31ba7d0f9ef4181b8c7363bb80f20c"
MIDPOINT_FIXED_PANELS_SHA256 = (
    "85dc1f668020b6c34a01f14760a6b8d548cba4a5d9e4a933d5e9c9a2fc7965c7"
)
MIDPOINT_INITIAL_GRADIENTS_SHA256 = (
    "c0428fe8316bdd742cfba3501a8e8e0a9205addb213b0acc46a61d9bcc3df409"
)
MIDPOINT_CUMULATIVE_SHA256 = (
    "b912f39b67a802f49fb990c861ea87c65b32e4902b3883cde779b0c71c393a5e"
)
DOSE_ATTEMPTS = (25, 100)
MIDPOINT_ATTEMPTS = 50
MAX_ATTEMPTS = 100
OBSERVATION_DIM = 106

FIXED_PANELS = {
    "update_rows": 1600,
    "secondary_rows": 1600,
    "update_observations_sha256": (
        "cecd4423c0bf3334e7acb40f670b3d7aecda3435cccd4793eb74508166ad35eb"
    ),
    "secondary_observations_sha256": (
        "cdb822dcda99d549879105f7924c0353078fcbb7839003762a33558bf31c851f"
    ),
    "panels_are_replayed_training_and_teacher_observations_not_held_out": True,
}
PILOT_SETTINGS: dict[str, Any] = {
    "max_attempts": MAX_ATTEMPTS,
    "snapshot_attempts": list(DOSE_ATTEMPTS),
    "authenticated_midpoint_attempts": MIDPOINT_ATTEMPTS,
    "actor_lr": 0.00001,
    "max_actor_step_kl": STEP_KL_LIMIT,
    "auxiliary_coefficient": 0.0,
    "main_batch": 28,
    "protected_batch": 4,
    "secondary_teacher_observation_batch": 32,
    "fixed_panel_attempts": MIDPOINT_ATTEMPTS,
    "sampling": "legacy_row_uniform_28_main_4_raw1step_protected",
    "device": "cpu",
    "private_numpy_seed": 2026100901,
    "private_torch_seed": 2026100902,
    "private_gradient_torch_seed": 2026100902,
    "fixed_attempt_count_not_kl_matched": True,
    "production_schedule_advanced": False,
}
SOURCE_PINS = {
    "config_sha256": (
        "2e0ae8cc7395cc4cc451fd451621d37433f9182272969c343816297e9f156718"
    ),
    "bundle_sha256": BASE_BUNDLE_SHA256,
    "bundle_parent_sha256": (
        "8f31789b4f4dbb4890aedf5213f9fb5a500427a6e0a2e9a916345b4c2b522e49"
    ),
    "base_payload_sha256": BASE_PAYLOAD_SHA256,
    "post_checkpoint_sha256": POST_CHECKPOINT_SHA256,
    "parent_evaluation_gate_sha256": PARENT_CHECKPOINT_SHA256,
    "distributed_identity_sha256": TARGET_IDENTITY_SHA256,
    "run_id": "tmrl-qrsac-speed-vnext-actor-control-v1-pb-goal-actor-control01-20261009",
    "lineage_id": "tmrl-qrsac-speed-vnext-actor-control-v1-lineage-v1",
    "base_actor_sha256": BASE_ACTOR_SHA256,
    "base_actor_optimizer_sha256": BASE_ACTOR_OPTIMIZER_SHA256,
    "pre_live_critic_sha256": (
        "843cb0371e5156c8f061040229c0f6ab40ada20db87260ee2066a58387d4077f"
    ),
    "post_live_critic_sha256": POST_LIVE_CRITIC_SHA256,
    "base_reference_actor_sha256": BASE_REFERENCE_ACTOR_SHA256,
    "midpoint_capsule_sha256": MIDPOINT_CAPSULE_SHA256,
    "midpoint_payload_sha256": MIDPOINT_PAYLOAD_SHA256,
    "midpoint_actor_sha256": MIDPOINT_ACTOR_SHA256,
    "midpoint_actor_optimizer_sha256": MIDPOINT_ACTOR_OPTIMIZER_SHA256,
}
BASE_ACTOR_OPTIMIZER_PARAM_GROUPS_SHA256 = (
    "2d702ae19815f9ac6fe99d71f078448956db5c0c8d5168c8e9810a65c3f61f9a"
)
EXPECTED_IMMUTABLE_LEARNER_SECTION_DIGESTS = {
    "action_dim": "623524c4dd8e4d3941b4d816b483b78b1df82c522ce5da70f50a8412653ca0b4",
    "algorithm": "2cdcaa4b57f23111274b5a1a9ffe4c4334b7bcc601b171096c4c77ee20259707",
    "alpha_optimizer": BASE_ALPHA_OPTIMIZER_SHA256,
    "config": "7c398e78223d3b13cc91256e3f33baf341def1ef27a1a6e3e5763e737d9e72d2",
    "critic": POST_LIVE_CRITIC_SHA256,
    "critic_optimizer": BASE_CRITIC_OPTIMIZER_SHA256,
    "log_alpha": BASE_LOG_ALPHA_SHA256,
    "numpy_random_state": (
        "8fcb8c98ab78159192ba224b58aeb780ae0c22405454ddb4717f8131578fdf63"
    ),
    "observation_dim": (
        "ecb1ee47b7f544270abee8869c0f1e312b8fb4c8f7b63137da340195a7ca2c45"
    ),
    "policy_guard": BASE_POLICY_GUARD_SHA256,
    "python_random_state": (
        "1ce59386adb008022ebaa27312891634185ed18cf4151eefd93b0985d3e48b07"
    ),
    "schema_version": (
        "5f6c7ed7991ef83a2dbdd5dc767dc1ac5f882e543d2219f4b0029e62d8879079"
    ),
    "seed": "78b2b170615de2cb3c2647565c495c1faf0a90171413cfc43c9122ae987ef371",
    "target_critic": BASE_TARGET_CRITIC_SHA256,
    "torch_random_state": (
        "71931ac55918fd0aebce75a32f220e47dde47ababcbc98bdbe0126fe274e1799"
    ),
    "updates": "4f12229510192f62064375607d5006daed28594a860d0fe5d87b4af8eb3983b0",
}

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
_CAPSULE_KEYS = {
    "schema_version",
    "kind",
    "diagnostic_only",
    "resume_eligible",
    "promotable",
    "role",
    "dose_attempts",
    "source_pins",
    "architecture",
    "pilot_settings",
    "active_online_critic_sha256",
    "actor",
    "actor_optimizer",
    "optimizer_parameter_steps",
    "ledger",
    "metrics",
    "private_draws_prefix_sha256",
    "fixed_panels",
    "initial_gradient_diagnostics",
    "cumulative_policy_diagnostics",
    "preservation_proof",
    "midpoint_verification",
    "integrity_sha256",
}
_CUMULATIVE_KEYS = {
    "base_to_snapshot_update_panel_kl",
    "base_to_snapshot_secondary_panel_kl",
    "accepted_step_kl_count",
    "accepted_step_kl_sum_not_policy_kl",
    "accepted_step_kl_mean",
    "accepted_step_kl_max",
    "update_panel_deterministic_action_delta",
    "secondary_panel_deterministic_action_delta",
    "fixed_panel_rows",
    "fixed_attempt_count_not_kl_matched",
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
_MIDPOINT_KEYS = {
    "midpoint_attempts",
    "capsule_sha256",
    "payload_sha256",
    "actor_sha256",
    "actor_optimizer_sha256",
    "metrics_sha256",
    "private_draws_sha256",
    "fixed_panels_sha256",
    "initial_gradient_diagnostics_sha256",
    "cumulative_policy_diagnostics_sha256",
    "actor_exact",
    "actor_optimizer_exact",
    "metrics_exact",
    "private_draws_exact",
    "fixed_panels_exact",
    "initial_gradient_diagnostics_exact",
    "cumulative_policy_diagnostics_exact",
    "all_exact",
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
    "target_critic_optimizer_alpha_reference_replay_counters_unchanged",
}


class CriticDosePilotError(ValueError):
    """Unverified source, failed midpoint reproduction, or invalid dose capsule."""


@dataclass(frozen=True, slots=True)
class CriticDoseSources:
    swap_sources: CriticSwapSources
    midpoint_capsule: dict[str, Any]
    midpoint_capsule_path: Path
    source_file_pins: tuple[tuple[Path, str], ...]


@dataclass(frozen=True, slots=True)
class CriticDosePilotResult:
    dose25: dict[str, Any]
    dose100: dict[str, Any]
    trajectory_diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _DrawPlan:
    rows: tuple[dict[str, np.ndarray[Any, Any]], ...]
    numpy_states: dict[int, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class _Snapshot:
    attempts: int
    actor: dict[str, Any]
    actor_optimizer: dict[str, Any]
    optimizer_parameter_steps: list[dict[str, Any]]
    ledger: dict[str, Any]
    metrics: list[dict[str, Any]]
    private_draws_prefix_sha256: str
    cumulative: dict[str, Any]
    preservation: dict[str, Any]
    final_actions: dict[str, Any]


def _require_hash(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise CriticDosePilotError(f"immutable critic-dose input changed: {path}")


def _hash_string(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _float(value: Any, label: str, *, minimum: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise CriticDosePilotError(f"{label} must be finite")
    number = float(value)
    if minimum is not None and number < minimum:
        raise CriticDosePilotError(f"{label} is below its minimum")
    return number


def _verify_teacher(teacher: VerifiedOwnFastLapTeacher) -> None:
    proof = teacher.proof
    if (
        not isinstance(proof, dict)
        or state_digest(proof) != EXPECTED_TEACHER_PROOF_SHA256
        or proof.get("observations_sha256") != state_digest(teacher.observations)
        or proof.get("requested_actions_sha256")
        != state_digest(teacher.requested_actions)
    ):
        raise CriticDosePilotError("critic-dose teacher payload or proof changed")


def _verify_sources(sources: CriticDoseSources) -> None:
    for path, expected in sources.source_file_pins:
        _require_hash(path, expected)
    _verify_teacher(sources.swap_sources.teacher)
    if (
        state_digest(sources.swap_sources.base_payload) != BASE_PAYLOAD_SHA256
        or state_digest(sources.swap_sources.post_live_critic)
        != POST_LIVE_CRITIC_SHA256
        or state_digest(sources.midpoint_capsule) != MIDPOINT_PAYLOAD_SHA256
    ):
        raise CriticDosePilotError("critic-dose in-memory source changed")


def load_critic_dose_sources(
    *,
    repo_root: Path,
    config_path: Path,
    bundle_path: Path,
    post_checkpoint_path: Path,
    midpoint_capsule_path: Path,
) -> CriticDoseSources:
    """Load all genuine immutable inputs without constructing a learner."""

    _require_hash(midpoint_capsule_path, MIDPOINT_CAPSULE_SHA256)
    swap = load_critic_swap_sources(
        repo_root=repo_root,
        config_path=config_path,
        bundle_path=bundle_path,
        post_checkpoint_path=post_checkpoint_path,
    )
    midpoint = load_critic_swap_capsule(
        midpoint_capsule_path,
        expected_sha256=MIDPOINT_CAPSULE_SHA256,
        expected_role="treatment",
    )
    if (
        state_digest(midpoint) != MIDPOINT_PAYLOAD_SHA256
        or state_digest(midpoint["actor"]) != MIDPOINT_ACTOR_SHA256
        or state_digest(midpoint["actor_optimizer"])
        != MIDPOINT_ACTOR_OPTIMIZER_SHA256
        or state_digest(midpoint["metrics"]) != MIDPOINT_METRICS_SHA256
        or midpoint["private_draws_sha256"] != EXPECTED_PRIVATE_DRAWS_SHA256
        or state_digest(midpoint["fixed_panels"]) != MIDPOINT_FIXED_PANELS_SHA256
        or midpoint["fixed_panels"] != FIXED_PANELS
        or state_digest(midpoint["initial_gradient_diagnostics"])
        != MIDPOINT_INITIAL_GRADIENTS_SHA256
        or state_digest(midpoint["cumulative_policy_diagnostics"])
        != MIDPOINT_CUMULATIVE_SHA256
    ):
        raise CriticDosePilotError("historical treatment midpoint changed")
    source_file_pins = (
        *swap.source_file_pins,
        (midpoint_capsule_path, MIDPOINT_CAPSULE_SHA256),
    )
    result = CriticDoseSources(
        swap_sources=swap,
        midpoint_capsule=copy.deepcopy(midpoint),
        midpoint_capsule_path=midpoint_capsule_path,
        source_file_pins=source_file_pins,
    )
    _verify_sources(result)
    return result


def _draw_plan(sources: CriticDoseSources) -> _DrawPlan:
    rng = np.random.default_rng(PILOT_SETTINGS["private_numpy_seed"])
    payload = sources.swap_sources.base_payload
    main = payload["replay"]["data"]["observations"]
    protected = payload["protected_success_replay"]["replay"]["data"]["observations"]
    rows = []
    states: dict[int, dict[str, Any]] = {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        rows.append(
            {
                "main": rng.integers(len(main), size=PILOT_SETTINGS["main_batch"]),
                "protected": rng.integers(
                    len(protected), size=PILOT_SETTINGS["protected_batch"]
                ),
                "teacher": rng.integers(
                    TEACHER_ROWS,
                    size=PILOT_SETTINGS["secondary_teacher_observation_batch"],
                ),
            }
        )
        if attempt in {*DOSE_ATTEMPTS, MIDPOINT_ATTEMPTS}:
            states[attempt] = copy.deepcopy(dict(rng.bit_generator.state))
    return _DrawPlan(tuple(rows), states)


def _fixed_panels(
    sources: CriticDoseSources, plan: _DrawPlan,
) -> tuple[Any, Any, dict[str, Any]]:
    torch = _torch()
    payload = sources.swap_sources.base_payload
    main = payload["replay"]["data"]["observations"]
    protected = payload["protected_success_replay"]["replay"]["data"]["observations"]
    first = plan.rows[:MIDPOINT_ATTEMPTS]
    update = torch.from_numpy(
        np.concatenate(
            [
                np.concatenate((main[item["main"]], protected[item["protected"]])).copy()
                for item in first
            ]
        )
    )
    secondary = torch.from_numpy(
        np.concatenate(
            [sources.swap_sources.teacher.observations[item["teacher"]].copy() for item in first]
        )
    )
    proof = {
        "update_rows": int(update.shape[0]),
        "secondary_rows": int(secondary.shape[0]),
        "update_observations_sha256": state_digest(update),
        "secondary_observations_sha256": state_digest(secondary),
        "panels_are_replayed_training_and_teacher_observations_not_held_out": True,
    }
    if proof != FIXED_PANELS or state_digest(proof) != MIDPOINT_FIXED_PANELS_SHA256:
        raise CriticDosePilotError("critic-dose fixed 50-draw panels changed")
    return update, secondary, proof


def _ledger(attempts: int, metrics: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = sum(int(metric["accepted"]) for metric in metrics)
    return {
        "attempted": attempts,
        "accepted": accepted,
        "rolled_back": attempts - accepted,
        "main_samples": PILOT_SETTINGS["main_batch"] * attempts,
        "protected_samples": PILOT_SETTINGS["protected_batch"] * attempts,
        "secondary_samples": PILOT_SETTINGS["secondary_teacher_observation_batch"]
        * attempts,
        "normal_updates_advanced": 0,
        "critic_updates": 0,
        "target_updates": 0,
        "alpha_updates": 0,
        "production_rng_advanced": False,
    }


def _cumulative(
    learner: SACLearner,
    *,
    base_update_distribution: Any,
    base_secondary_distribution: Any,
    update_panel: Any,
    secondary_panel: Any,
    initial_actions: dict[str, Any],
    final_actions: dict[str, Any],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    update_kl = learner._actor_step_kl(base_update_distribution, update_panel)
    secondary_kl = learner._actor_step_kl(base_secondary_distribution, secondary_panel)
    if update_kl is None or secondary_kl is None:
        raise CriticDosePilotError("critic-dose base-to-snapshot KL is ambiguous")
    accepted_kls = [
        float(metric["main_step_kl"])
        for metric in metrics
        if metric["accepted"] and metric["main_step_kl"] is not None
    ]
    return {
        "base_to_snapshot_update_panel_kl": update_kl,
        "base_to_snapshot_secondary_panel_kl": secondary_kl,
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
        "fixed_panel_rows": int(update_panel.shape[0]),
        "fixed_attempt_count_not_kl_matched": True,
    }


def _legacy_midpoint_cumulative(cumulative: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "base_to_final_update_panel_kl": cumulative[
            "base_to_snapshot_update_panel_kl"
        ],
        "base_to_final_secondary_panel_kl": cumulative[
            "base_to_snapshot_secondary_panel_kl"
        ],
        "accepted_step_kl_count": cumulative["accepted_step_kl_count"],
        "accepted_step_kl_sum_not_policy_kl": cumulative[
            "accepted_step_kl_sum_not_policy_kl"
        ],
        "accepted_step_kl_mean": cumulative["accepted_step_kl_mean"],
        "accepted_step_kl_max": cumulative["accepted_step_kl_max"],
        "update_panel_deterministic_action_delta": copy.deepcopy(
            cumulative["update_panel_deterministic_action_delta"]
        ),
        "secondary_panel_deterministic_action_delta": copy.deepcopy(
            cumulative["secondary_panel_deterministic_action_delta"]
        ),
        "fixed_50_attempts_not_kl_matched": True,
    }


def _preservation(
    sources: CriticDoseSources,
    initial: Mapping[str, Any],
    final: Mapping[str, Any],
) -> dict[str, Any]:
    if set(initial) != _LEARNER_STATE_KEYS or set(final) != _LEARNER_STATE_KEYS:
        raise CriticDosePilotError("critic-dose learner state fields changed")
    immutable_keys = sorted(_LEARNER_STATE_KEYS - {"actor", "actor_optimizer"})
    initial_optimizer = initial["actor_optimizer"]
    final_optimizer = final["actor_optimizer"]
    initial_groups = state_digest(initial_optimizer["param_groups"])
    final_groups = state_digest(final_optimizer["param_groups"])
    group = final_optimizer["param_groups"][0]
    proof = {
        "source_payload_sha256": state_digest(sources.swap_sources.base_payload),
        "initial_actor_optimizer_sha256": state_digest(initial_optimizer),
        "final_actor_optimizer_sha256": state_digest(final_optimizer),
        "initial_actor_optimizer_param_groups_sha256": initial_groups,
        "final_actor_optimizer_param_groups_sha256": final_groups,
        "actor_optimizer_param_groups_unchanged": initial_groups == final_groups,
        "actor_optimizer_lr": group.get("lr"),
        "actor_optimizer_betas": group.get("betas"),
        "actor_optimizer_eps": group.get("eps"),
        "active_critic_initial_sha256": state_digest(initial["critic"]),
        "active_critic_final_sha256": state_digest(final["critic"]),
        "target_critic_sha256": state_digest(final["target_critic"]),
        "critic_optimizer_sha256": state_digest(final["critic_optimizer"]),
        "log_alpha_sha256": state_digest(final["log_alpha"]),
        "alpha_optimizer_sha256": state_digest(final["alpha_optimizer"]),
        "policy_guard_sha256": state_digest(final["policy_guard"]),
        "replay_sha256": state_digest(sources.swap_sources.base_payload["replay"]),
        "protected_success_replay_sha256": state_digest(
            sources.swap_sources.base_payload["protected_success_replay"]
        ),
        "counters_sha256": state_digest(sources.swap_sources.base_payload["counters"]),
        "immutable_learner_section_digests": {
            key: state_digest(final[key]) for key in immutable_keys
        },
        "only_actor_and_actor_optimizer_mutated": all(
            state_digest(initial[key]) == state_digest(final[key]) for key in immutable_keys
        ),
        "target_critic_optimizer_alpha_reference_replay_counters_unchanged": True,
    }
    if (
        proof["source_payload_sha256"] != BASE_PAYLOAD_SHA256
        or proof["initial_actor_optimizer_sha256"] != BASE_ACTOR_OPTIMIZER_SHA256
        or proof["initial_actor_optimizer_param_groups_sha256"]
        != BASE_ACTOR_OPTIMIZER_PARAM_GROUPS_SHA256
        or proof["final_actor_optimizer_param_groups_sha256"]
        != BASE_ACTOR_OPTIMIZER_PARAM_GROUPS_SHA256
        or proof["actor_optimizer_param_groups_unchanged"] is not True
        or proof["actor_optimizer_lr"] != PILOT_SETTINGS["actor_lr"]
        or proof["actor_optimizer_betas"] != (0.9, 0.999)
        or proof["actor_optimizer_eps"] != 1e-8
        or proof["active_critic_initial_sha256"] != POST_LIVE_CRITIC_SHA256
        or proof["active_critic_final_sha256"] != POST_LIVE_CRITIC_SHA256
        or proof["target_critic_sha256"] != BASE_TARGET_CRITIC_SHA256
        or proof["critic_optimizer_sha256"] != BASE_CRITIC_OPTIMIZER_SHA256
        or proof["log_alpha_sha256"] != BASE_LOG_ALPHA_SHA256
        or proof["alpha_optimizer_sha256"] != BASE_ALPHA_OPTIMIZER_SHA256
        or proof["policy_guard_sha256"] != BASE_POLICY_GUARD_SHA256
        or proof["replay_sha256"] != BASE_REPLAY_SHA256
        or proof["protected_success_replay_sha256"] != BASE_PROTECTED_REPLAY_SHA256
        or proof["counters_sha256"] != BASE_COUNTERS_SHA256
        or proof["immutable_learner_section_digests"]
        != EXPECTED_IMMUTABLE_LEARNER_SECTION_DIGESTS
        or proof["only_actor_and_actor_optimizer_mutated"] is not True
    ):
        raise CriticDosePilotError("critic-dose immutable component changed")
    return proof


def _snapshot(
    sources: CriticDoseSources,
    learner: SACLearner,
    *,
    attempts: int,
    initial: Mapping[str, Any],
    metrics: list[dict[str, Any]],
    draw_records: list[dict[str, Any]],
    numpy_state: dict[str, Any],
    generator: Any,
    base_update_distribution: Any,
    base_secondary_distribution: Any,
    update_panel: Any,
    secondary_panel: Any,
    initial_actions: dict[str, Any],
) -> _Snapshot:
    final = copy.deepcopy(learner.state_dict())
    current_metrics = copy.deepcopy(metrics)
    ledger = _ledger(attempts, current_metrics)
    actions = {
        "update": _deterministic_actions(learner, update_panel),
        "secondary": _deterministic_actions(learner, secondary_panel),
    }
    cumulative = _cumulative(
        learner,
        base_update_distribution=base_update_distribution,
        base_secondary_distribution=base_secondary_distribution,
        update_panel=update_panel,
        secondary_panel=secondary_panel,
        initial_actions=initial_actions,
        final_actions=actions,
        metrics=current_metrics,
    )
    private_draws = state_digest(
        {
            "draws": copy.deepcopy(draw_records),
            "numpy_final": copy.deepcopy(numpy_state),
            "torch_final": generator.get_state().clone(),
        }
    )
    return _Snapshot(
        attempts=attempts,
        actor=learner.actor_state_cpu(),
        actor_optimizer=copy.deepcopy(final["actor_optimizer"]),
        optimizer_parameter_steps=_dose_optimizer_step_proof(
            initial["actor_optimizer"],
            final["actor_optimizer"],
            accepted=ledger["accepted"],
        ),
        ledger=ledger,
        metrics=current_metrics,
        private_draws_prefix_sha256=private_draws,
        cumulative=cumulative,
        preservation=_preservation(sources, initial, final),
        final_actions=actions,
    )


def _dose_optimizer_step_proof(
    initial: Any, final: Any, *, accepted: int
) -> list[dict[str, Any]]:
    """Prove real inherited Adam progression for a dose as large as 100."""

    if type(accepted) is not int or not 0 <= accepted <= MAX_ATTEMPTS:
        raise CriticDosePilotError("critic-dose accepted optimizer attempts are invalid")
    before, initial_ids = _optimizer_state(initial, "critic-dose initial")
    after, final_ids = _optimizer_state(final, "critic-dose final")
    if (
        initial_ids != final_ids
        or set(before) != set(initial_ids)
        or set(after) != set(final_ids)
        or state_digest(initial["param_groups"])
        != state_digest(final["param_groups"])
    ):
        raise CriticDosePilotError("critic-dose Adam mapping or settings changed")
    proof: list[dict[str, Any]] = []
    for parameter_id, name in zip(initial_ids, _ACTOR_SHAPES, strict=True):
        old_step = _adam_step(
            before[parameter_id]["step"], f"critic-dose initial Adam step for {name}"
        )
        new_step = _adam_step(
            after[parameter_id]["step"], f"critic-dose final Adam step for {name}"
        )
        if old_step != 50 or new_step != old_step + accepted:
            raise CriticDosePilotError(
                f"critic-dose Adam accepted-step progression differs for {name}"
            )
        proof.append(
            {
                "parameter_id": parameter_id,
                "name": name,
                "initial_state_present": True,
                "initial_step": old_step,
                "final_step": new_step,
            }
        )
    return proof


def _midpoint_verification(
    sources: CriticDoseSources,
    snapshot: _Snapshot,
    *,
    fixed_panels: dict[str, Any],
    gradients: dict[str, Any],
) -> dict[str, Any]:
    expected = sources.midpoint_capsule
    legacy_cumulative = _legacy_midpoint_cumulative(snapshot.cumulative)
    proof = {
        "midpoint_attempts": MIDPOINT_ATTEMPTS,
        "capsule_sha256": MIDPOINT_CAPSULE_SHA256,
        "payload_sha256": state_digest(expected),
        "actor_sha256": state_digest(snapshot.actor),
        "actor_optimizer_sha256": state_digest(snapshot.actor_optimizer),
        "metrics_sha256": state_digest(snapshot.metrics),
        "private_draws_sha256": snapshot.private_draws_prefix_sha256,
        "fixed_panels_sha256": state_digest(fixed_panels),
        "initial_gradient_diagnostics_sha256": state_digest(gradients),
        "cumulative_policy_diagnostics_sha256": state_digest(legacy_cumulative),
        "actor_exact": state_digest(snapshot.actor) == state_digest(expected["actor"]),
        "actor_optimizer_exact": state_digest(snapshot.actor_optimizer)
        == state_digest(expected["actor_optimizer"]),
        "metrics_exact": state_digest(snapshot.metrics) == state_digest(expected["metrics"]),
        "private_draws_exact": snapshot.private_draws_prefix_sha256
        == expected["private_draws_sha256"],
        "fixed_panels_exact": state_digest(fixed_panels)
        == state_digest(expected["fixed_panels"]),
        "initial_gradient_diagnostics_exact": state_digest(gradients)
        == state_digest(expected["initial_gradient_diagnostics"]),
        "cumulative_policy_diagnostics_exact": state_digest(legacy_cumulative)
        == state_digest(expected["cumulative_policy_diagnostics"]),
    }
    proof["all_exact"] = all(
        proof[key]
        for key in (
            "actor_exact",
            "actor_optimizer_exact",
            "metrics_exact",
            "private_draws_exact",
            "fixed_panels_exact",
            "initial_gradient_diagnostics_exact",
            "cumulative_policy_diagnostics_exact",
        )
    )
    if (
        proof["payload_sha256"] != MIDPOINT_PAYLOAD_SHA256
        or proof["actor_sha256"] != MIDPOINT_ACTOR_SHA256
        or proof["actor_optimizer_sha256"] != MIDPOINT_ACTOR_OPTIMIZER_SHA256
        or proof["metrics_sha256"] != MIDPOINT_METRICS_SHA256
        or proof["private_draws_sha256"] != EXPECTED_PRIVATE_DRAWS_SHA256
        or proof["fixed_panels_sha256"] != MIDPOINT_FIXED_PANELS_SHA256
        or proof["initial_gradient_diagnostics_sha256"]
        != MIDPOINT_INITIAL_GRADIENTS_SHA256
        or proof["cumulative_policy_diagnostics_sha256"]
        != MIDPOINT_CUMULATIVE_SHA256
        or proof["all_exact"] is not True
    ):
        raise CriticDosePilotError("critic-dose trajectory failed exact historical midpoint")
    return proof


def _capsule(
    snapshot: _Snapshot,
    *,
    fixed_panels: dict[str, Any],
    gradients: dict[str, Any],
    midpoint: dict[str, Any],
) -> dict[str, Any]:
    capsule = {
        "schema_version": 1,
        "kind": CAPSULE_KIND,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "role": "treatment",
        "dose_attempts": snapshot.attempts,
        "source_pins": copy.deepcopy(SOURCE_PINS),
        "architecture": copy.deepcopy(ARCHITECTURE),
        "pilot_settings": copy.deepcopy(PILOT_SETTINGS),
        "active_online_critic_sha256": POST_LIVE_CRITIC_SHA256,
        "actor": copy.deepcopy(snapshot.actor),
        "actor_optimizer": copy.deepcopy(snapshot.actor_optimizer),
        "optimizer_parameter_steps": copy.deepcopy(snapshot.optimizer_parameter_steps),
        "ledger": copy.deepcopy(snapshot.ledger),
        "metrics": copy.deepcopy(snapshot.metrics),
        "private_draws_prefix_sha256": snapshot.private_draws_prefix_sha256,
        "fixed_panels": copy.deepcopy(fixed_panels),
        "initial_gradient_diagnostics": copy.deepcopy(gradients),
        "cumulative_policy_diagnostics": copy.deepcopy(snapshot.cumulative),
        "preservation_proof": copy.deepcopy(snapshot.preservation),
        "midpoint_verification": copy.deepcopy(midpoint),
    }
    capsule["integrity_sha256"] = state_digest(capsule)
    validate_critic_dose_capsule(
        capsule,
        expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
        expected_parent_actor_sha256=BASE_ACTOR_SHA256,
        expected_config_identity_sha256=TARGET_IDENTITY_SHA256,
        expected_dose_attempts=snapshot.attempts,
    )
    return capsule


def create_critic_dose_pilots(sources: CriticDoseSources) -> CriticDosePilotResult:
    """Execute one post-critic trajectory; publish nothing unless step 50 is exact."""

    torch = _torch()
    if torch.cuda.is_initialized():
        raise CriticDosePilotError("critic-dose pilot requires an uninitialized GPU runtime")
    _verify_sources(sources)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    threads_before = torch.get_num_threads()
    gradient_mode_before = torch.is_grad_enabled()
    payload_before = state_digest(sources.swap_sources.base_payload)
    critic_before = state_digest(sources.swap_sources.post_live_critic)
    midpoint_before = state_digest(sources.midpoint_capsule)
    teacher_before = state_digest(
        (
            sources.swap_sources.teacher.observations,
            sources.swap_sources.teacher.requested_actions,
            sources.swap_sources.teacher.proof,
        )
    )
    try:
        torch.set_num_threads(1)
        torch.set_grad_enabled(True)
        plan = _draw_plan(sources)
        update_panel, secondary_panel, fixed_panels = _fixed_panels(sources, plan)
        control_probe = _learner(
            sources.swap_sources,
            critic_state=sources.swap_sources.base_payload["learner"]["critic"],
        )
        treatment_probe = _learner(
            sources.swap_sources,
            critic_state=sources.swap_sources.post_live_critic,
        )
        gradients = _initial_gradient_diagnostics(
            control_probe, treatment_probe, update_panel[:32]
        )
        if state_digest(gradients) != MIDPOINT_INITIAL_GRADIENTS_SHA256:
            raise CriticDosePilotError("critic-dose initial gradient proof changed")

        learner = _learner(
            sources.swap_sources,
            critic_state=sources.swap_sources.post_live_critic,
        )
        initial = copy.deepcopy(learner.state_dict())
        base_update_distribution = learner._actor_distribution_snapshot(update_panel)
        base_secondary_distribution = learner._actor_distribution_snapshot(secondary_panel)
        initial_actions = {
            "update": _deterministic_actions(learner, update_panel),
            "secondary": _deterministic_actions(learner, secondary_panel),
        }
        generator = torch.Generator(device="cpu").manual_seed(
            PILOT_SETTINGS["private_torch_seed"]
        )
        payload = sources.swap_sources.base_payload
        main = payload["replay"]["data"]["observations"]
        protected = payload["protected_success_replay"]["replay"]["data"][
            "observations"
        ]
        draw_records: list[dict[str, Any]] = []
        metrics: list[dict[str, Any]] = []
        snapshots: dict[int, _Snapshot] = {}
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
                sources.swap_sources.teacher.observations[rows["teacher"]].copy()
            )
            teacher_actions = torch.from_numpy(
                sources.swap_sources.teacher.requested_actions[rows["teacher"]].copy()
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
                raise CriticDosePilotError("critic-dose pilot applied an auxiliary loss")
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
            if attempt in {*DOSE_ATTEMPTS, MIDPOINT_ATTEMPTS}:
                snapshots[attempt] = _snapshot(
                    sources,
                    learner,
                    attempts=attempt,
                    initial=initial,
                    metrics=metrics,
                    draw_records=draw_records,
                    numpy_state=plan.numpy_states[attempt],
                    generator=generator,
                    base_update_distribution=base_update_distribution,
                    base_secondary_distribution=base_secondary_distribution,
                    update_panel=update_panel,
                    secondary_panel=secondary_panel,
                    initial_actions=initial_actions,
                )

        midpoint = _midpoint_verification(
            sources,
            snapshots[MIDPOINT_ATTEMPTS],
            fixed_panels=fixed_panels,
            gradients=gradients,
        )
        dose25 = _capsule(
            snapshots[25],
            fixed_panels=fixed_panels,
            gradients=gradients,
            midpoint=midpoint,
        )
        dose100 = _capsule(
            snapshots[100],
            fixed_panels=fixed_panels,
            gradients=gradients,
            midpoint=midpoint,
        )
        trajectory = {
            "schema_version": 1,
            "kind": TRAJECTORY_KIND,
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
            "source_pins": copy.deepcopy(SOURCE_PINS),
            "pilot_settings": copy.deepcopy(PILOT_SETTINGS),
            "midpoint_verification": copy.deepcopy(midpoint),
            "snapshot_actor_sha256": {
                "dose25": state_digest(snapshots[25].actor),
                "midpoint50": state_digest(snapshots[50].actor),
                "dose100": state_digest(snapshots[100].actor),
            },
            "snapshot_actor_optimizer_sha256": {
                "dose25": state_digest(snapshots[25].actor_optimizer),
                "midpoint50": state_digest(snapshots[50].actor_optimizer),
                "dose100": state_digest(snapshots[100].actor_optimizer),
            },
            "private_draws_prefix_sha256": {
                "dose25": snapshots[25].private_draws_prefix_sha256,
                "midpoint50": snapshots[50].private_draws_prefix_sha256,
                "dose100": snapshots[100].private_draws_prefix_sha256,
            },
            "dose25_to_dose100_update_action_delta": _action_delta(
                snapshots[25].final_actions["update"],
                snapshots[100].final_actions["update"],
            ),
            "dose25_to_dose100_secondary_action_delta": _action_delta(
                snapshots[25].final_actions["secondary"],
                snapshots[100].final_actions["secondary"],
            ),
            "only_actor_and_actor_optimizer_mutated": True,
            "fixed_attempts_not_kl_matched": True,
            "observations_are_in_sample_not_held_out": True,
            "local_actor_movement_not_whole_policy_return": True,
            "performance_improvement_claim": False,
        }
        trajectory["integrity_sha256"] = state_digest(trajectory)
        if (
            state_digest(sources.swap_sources.base_payload) != payload_before
            or state_digest(sources.swap_sources.post_live_critic) != critic_before
            or state_digest(sources.midpoint_capsule) != midpoint_before
            or state_digest(
                (
                    sources.swap_sources.teacher.observations,
                    sources.swap_sources.teacher.requested_actions,
                    sources.swap_sources.teacher.proof,
                )
            )
            != teacher_before
        ):
            raise CriticDosePilotError("critic-dose source mutated during execution")
        _finite(trajectory)
        return CriticDosePilotResult(dose25, dose100, trajectory)
    finally:
        try:
            random.setstate(python_before)
            np.random.set_state(numpy_before)
            torch.random.set_rng_state(torch_before)
            torch.set_num_threads(threads_before)
            torch.set_grad_enabled(gradient_mode_before)
        finally:
            _verify_sources(sources)


def _adam_step(value: Any, label: str) -> int:
    torch = _torch()
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != torch.Size([])
        or value.dtype != torch.float32
        or value.device.type != "cpu"
        or value.requires_grad
        or value.grad is not None
        or not bool(torch.isfinite(value))
    ):
        raise CriticDosePilotError(f"{label} must be a finite CPU scalar")
    number = float(value)
    if number < 0 or not number.is_integer():
        raise CriticDosePilotError(f"{label} must be a nonnegative integral Adam step")
    return int(number)


def _validate_action_delta(value: Any, *, rows: int, label: str) -> None:
    if not isinstance(value, dict) or set(value) != _ACTION_DELTA_KEYS:
        raise CriticDosePilotError(f"{label} fields changed")
    changed = value["pedal_mode_changed_rows"]
    if (
        type(value["rows"]) is not int
        or value["rows"] != rows
        or type(changed) is not int
        or not 0 <= changed <= rows
        or not _hash_string(value["before_actions_sha256"])
        or not _hash_string(value["after_actions_sha256"])
    ):
        raise CriticDosePilotError(f"{label} counts or hashes changed")
    mean_delta = _float(value["mean_absolute_steering_delta"], label, minimum=0.0)
    max_delta = _float(value["max_absolute_steering_delta"], label, minimum=0.0)
    fraction = _float(value["pedal_mode_changed_fraction"], label, minimum=0.0)
    if (
        mean_delta > max_delta
        or fraction > 1.0
        or not math.isclose(fraction, changed / rows, abs_tol=1e-7)
    ):
        raise CriticDosePilotError(f"{label} values changed")


def validate_critic_dose_capsule(
    capsule: dict[str, Any],
    *,
    expected_parent_sha256: str,
    expected_parent_actor_sha256: str,
    expected_config_identity_sha256: str,
    expected_dose_attempts: int | None = None,
) -> None:
    """Validate one exact dose snapshot without granting resume or promotion."""

    if not isinstance(capsule, dict) or set(capsule) != _CAPSULE_KEYS:
        raise CriticDosePilotError("critic-dose capsule fields changed")
    dose = capsule["dose_attempts"]
    if (
        type(capsule["schema_version"]) is not int
        or capsule["schema_version"] != 1
        or capsule["kind"] != CAPSULE_KIND
        or capsule["diagnostic_only"] is not True
        or capsule["resume_eligible"] is not False
        or capsule["promotable"] is not False
        or capsule["role"] != "treatment"
        or type(dose) is not int
        or dose not in DOSE_ATTEMPTS
        or (
            expected_dose_attempts is not None
            and (
                type(expected_dose_attempts) is not int
                or expected_dose_attempts not in DOSE_ATTEMPTS
            )
        )
        or (expected_dose_attempts is not None and dose != expected_dose_attempts)
    ):
        raise CriticDosePilotError("critic-dose capsule quarantine, role or dose changed")
    if (
        expected_parent_sha256 != PARENT_CHECKPOINT_SHA256
        or expected_parent_actor_sha256 != BASE_ACTOR_SHA256
        or expected_config_identity_sha256 != TARGET_IDENTITY_SHA256
        or not isinstance(capsule["source_pins"], dict)
        or capsule["source_pins"] != SOURCE_PINS
        or capsule["source_pins"].get("parent_evaluation_gate_sha256")
        != expected_parent_sha256
        or capsule["source_pins"].get("base_actor_sha256")
        != expected_parent_actor_sha256
        or capsule["source_pins"].get("distributed_identity_sha256")
        != expected_config_identity_sha256
        or capsule["architecture"] != ARCHITECTURE
        or capsule["pilot_settings"] != PILOT_SETTINGS
        or capsule["active_online_critic_sha256"] != POST_LIVE_CRITIC_SHA256
    ):
        raise CriticDosePilotError("critic-dose source, architecture or settings changed")
    torch = _torch()
    actor = capsule["actor"]
    if not isinstance(actor, dict) or set(actor) != set(_ACTOR_SHAPES):
        raise CriticDosePilotError("critic-dose actor fields changed")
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
            finite = (
                isinstance(value, torch.Tensor)
                and bool(torch.isfinite(value).all())
            )
            raise CriticDosePilotError(
                f"invalid critic-dose actor tensor: {name} "
                f"(requires_grad={getattr(value, 'requires_grad', None)}, "
                f"has_grad={getattr(value, 'grad', None) is not None}, finite={finite})"
            )
    optimizer = capsule["actor_optimizer"]
    optimizer_state, parameter_ids = _optimizer_state(optimizer, "critic-dose final")
    group = optimizer["param_groups"][0]
    if (
        set(optimizer_state) != set(parameter_ids)
        or group.get("lr") != PILOT_SETTINGS["actor_lr"]
        or group.get("betas") != (0.9, 0.999)
        or group.get("eps") != 1e-8
    ):
        raise CriticDosePilotError("critic-dose Adam settings or state coverage changed")

    ledger = capsule["ledger"]
    ledger_keys = {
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
    if not isinstance(ledger, dict) or set(ledger) != ledger_keys:
        raise CriticDosePilotError("critic-dose ledger fields changed")
    if (
        any(
            type(value) is not int or value < 0
            for key, value in ledger.items()
            if key != "production_rng_advanced"
        )
        or ledger["attempted"] != dose
        or ledger["accepted"] + ledger["rolled_back"] != dose
        or ledger["main_samples"] != PILOT_SETTINGS["main_batch"] * dose
        or ledger["protected_samples"] != PILOT_SETTINGS["protected_batch"] * dose
        or ledger["secondary_samples"]
        != PILOT_SETTINGS["secondary_teacher_observation_batch"] * dose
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
        raise CriticDosePilotError("critic-dose ledger is invalid or advanced production")

    metrics = capsule["metrics"]
    if not isinstance(metrics, list) or len(metrics) != dose:
        raise CriticDosePilotError("critic-dose metrics are incomplete")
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
            raise CriticDosePilotError("critic-dose metric schema or coefficient changed")
        for key in _METRIC_KEYS - {
            "attempt",
            "accepted",
            "rolled_back",
            "main_step_kl",
            "secondary_step_kl",
        }:
            _float(metric[key], f"critic-dose metric {key}")
        for key in ("main_step_kl", "secondary_step_kl"):
            value = metric[key]
            if value is None:
                if metric["accepted"]:
                    raise CriticDosePilotError("accepted critic-dose step has ambiguous KL")
            elif (
                _float(value, f"critic-dose metric {key}", minimum=0.0) > STEP_KL_LIMIT
                and metric["accepted"]
            ):
                raise CriticDosePilotError("accepted critic-dose step exceeded KL guard")
        accepted += int(metric["accepted"])
    if accepted != ledger["accepted"]:
        raise CriticDosePilotError("critic-dose accepted count disagrees with metrics")

    proof = capsule["optimizer_parameter_steps"]
    proof_keys = {
        "parameter_id",
        "name",
        "initial_state_present",
        "initial_step",
        "final_step",
    }
    if not isinstance(proof, list) or len(proof) != len(_ACTOR_SHAPES):
        raise CriticDosePilotError("critic-dose Adam progression proof is incomplete")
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
                f"critic-dose final Adam step for {name}",
            )
            != item["final_step"]
        ):
            raise CriticDosePilotError("critic-dose Adam progression changed")

    if (
        not _hash_string(capsule["private_draws_prefix_sha256"])
        or capsule["fixed_panels"] != FIXED_PANELS
        or state_digest(capsule["fixed_panels"]) != MIDPOINT_FIXED_PANELS_SHA256
        or not isinstance(capsule["initial_gradient_diagnostics"], dict)
        or state_digest(capsule["initial_gradient_diagnostics"])
        != MIDPOINT_INITIAL_GRADIENTS_SHA256
    ):
        raise CriticDosePilotError("critic-dose draws, panels or gradient proof changed")
    cumulative = capsule["cumulative_policy_diagnostics"]
    if (
        not isinstance(cumulative, dict)
        or set(cumulative) != _CUMULATIVE_KEYS
        or cumulative["fixed_attempt_count_not_kl_matched"] is not True
        or type(cumulative["fixed_panel_rows"]) is not int
        or cumulative["fixed_panel_rows"] != 1600
        or type(cumulative["accepted_step_kl_count"]) is not int
        or cumulative["accepted_step_kl_count"] != accepted
    ):
        raise CriticDosePilotError("critic-dose cumulative diagnostics changed")
    for key in (
        "base_to_snapshot_update_panel_kl",
        "base_to_snapshot_secondary_panel_kl",
        "accepted_step_kl_sum_not_policy_kl",
        "accepted_step_kl_mean",
        "accepted_step_kl_max",
    ):
        _float(cumulative[key], f"critic-dose cumulative {key}", minimum=0.0)
    _validate_action_delta(
        cumulative["update_panel_deterministic_action_delta"],
        rows=1600,
        label="critic-dose update-panel action delta",
    )
    _validate_action_delta(
        cumulative["secondary_panel_deterministic_action_delta"],
        rows=1600,
        label="critic-dose secondary-panel action delta",
    )
    midpoint = capsule["midpoint_verification"]
    if (
        not isinstance(midpoint, dict)
        or set(midpoint) != _MIDPOINT_KEYS
        or type(midpoint["midpoint_attempts"]) is not int
        or midpoint["midpoint_attempts"] != MIDPOINT_ATTEMPTS
        or midpoint["capsule_sha256"] != MIDPOINT_CAPSULE_SHA256
        or midpoint["payload_sha256"] != MIDPOINT_PAYLOAD_SHA256
        or midpoint["actor_sha256"] != MIDPOINT_ACTOR_SHA256
        or midpoint["actor_optimizer_sha256"] != MIDPOINT_ACTOR_OPTIMIZER_SHA256
        or midpoint["metrics_sha256"] != MIDPOINT_METRICS_SHA256
        or midpoint["private_draws_sha256"] != EXPECTED_PRIVATE_DRAWS_SHA256
        or midpoint["fixed_panels_sha256"] != MIDPOINT_FIXED_PANELS_SHA256
        or midpoint["initial_gradient_diagnostics_sha256"]
        != MIDPOINT_INITIAL_GRADIENTS_SHA256
        or midpoint["cumulative_policy_diagnostics_sha256"]
        != MIDPOINT_CUMULATIVE_SHA256
        or any(
            midpoint[key] is not True
            for key in (
                "actor_exact",
                "actor_optimizer_exact",
                "metrics_exact",
                "private_draws_exact",
                "fixed_panels_exact",
                "initial_gradient_diagnostics_exact",
                "cumulative_policy_diagnostics_exact",
                "all_exact",
            )
        )
    ):
        raise CriticDosePilotError("critic-dose midpoint verification changed")
    preservation = capsule["preservation_proof"]
    immutable_keys = _LEARNER_STATE_KEYS - {"actor", "actor_optimizer"}
    if (
        not isinstance(preservation, dict)
        or set(preservation) != _PRESERVATION_KEYS
        or preservation.get("source_payload_sha256") != BASE_PAYLOAD_SHA256
        or preservation.get("initial_actor_optimizer_sha256")
        != BASE_ACTOR_OPTIMIZER_SHA256
        or preservation.get("final_actor_optimizer_sha256") != state_digest(optimizer)
        or preservation.get("initial_actor_optimizer_param_groups_sha256")
        != BASE_ACTOR_OPTIMIZER_PARAM_GROUPS_SHA256
        or preservation.get("final_actor_optimizer_param_groups_sha256")
        != BASE_ACTOR_OPTIMIZER_PARAM_GROUPS_SHA256
        or preservation.get("actor_optimizer_param_groups_unchanged") is not True
        or preservation.get("actor_optimizer_lr") != PILOT_SETTINGS["actor_lr"]
        or preservation.get("actor_optimizer_betas") != (0.9, 0.999)
        or preservation.get("actor_optimizer_eps") != 1e-8
        or preservation.get("active_critic_initial_sha256") != POST_LIVE_CRITIC_SHA256
        or preservation.get("active_critic_final_sha256") != POST_LIVE_CRITIC_SHA256
        or preservation.get("target_critic_sha256") != BASE_TARGET_CRITIC_SHA256
        or preservation.get("critic_optimizer_sha256") != BASE_CRITIC_OPTIMIZER_SHA256
        or preservation.get("log_alpha_sha256") != BASE_LOG_ALPHA_SHA256
        or preservation.get("alpha_optimizer_sha256") != BASE_ALPHA_OPTIMIZER_SHA256
        or preservation.get("policy_guard_sha256") != BASE_POLICY_GUARD_SHA256
        or preservation.get("replay_sha256") != BASE_REPLAY_SHA256
        or preservation.get("protected_success_replay_sha256")
        != BASE_PROTECTED_REPLAY_SHA256
        or preservation.get("counters_sha256") != BASE_COUNTERS_SHA256
        or preservation.get("only_actor_and_actor_optimizer_mutated") is not True
        or preservation.get(
            "target_critic_optimizer_alpha_reference_replay_counters_unchanged"
        )
        is not True
        or not isinstance(preservation.get("immutable_learner_section_digests"), dict)
        or set(preservation["immutable_learner_section_digests"]) != immutable_keys
        or preservation["immutable_learner_section_digests"]
        != EXPECTED_IMMUTABLE_LEARNER_SECTION_DIGESTS
    ):
        raise CriticDosePilotError("critic-dose preservation proof changed")
    unsigned = dict(capsule)
    integrity = unsigned.pop("integrity_sha256")
    if not _hash_string(integrity) or state_digest(unsigned) != integrity:
        raise CriticDosePilotError("critic-dose capsule integrity mismatch")
    _finite(capsule)


def load_critic_dose_capsule(
    path: Path,
    *,
    expected_sha256: str,
    expected_dose_attempts: int | None = None,
) -> dict[str, Any]:
    """Safe diagnostic readback only; never construct or resume a learner."""

    _require_hash(path, expected_sha256)
    try:
        capsule = _torch().load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CriticDosePilotError("critic-dose capsule safe decoding failed") from exc
    _require_hash(path, expected_sha256)
    if not isinstance(capsule, dict):
        raise CriticDosePilotError("critic-dose capsule root must be an object")
    validate_critic_dose_capsule(
        capsule,
        expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
        expected_parent_actor_sha256=BASE_ACTOR_SHA256,
        expected_config_identity_sha256=TARGET_IDENTITY_SHA256,
        expected_dose_attempts=expected_dose_attempts,
    )
    return capsule


def save_critic_dose_capsule_exclusive(capsule: dict[str, Any], path: Path) -> str:
    """Publish one immutable diagnostic dose capsule with safe-loader readback."""

    validate_critic_dose_capsule(
        capsule,
        expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
        expected_parent_actor_sha256=BASE_ACTOR_SHA256,
        expected_config_identity_sha256=TARGET_IDENTITY_SHA256,
        expected_dose_attempts=capsule.get("dose_attempts"),
    )
    buffer = io.BytesIO()
    _torch().save(capsule, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise CriticDosePilotError("short critic-dose capsule write")
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(encoded).hexdigest()
    reloaded = load_critic_dose_capsule(
        path,
        expected_sha256=digest,
        expected_dose_attempts=capsule["dose_attempts"],
    )
    if state_digest(reloaded) != state_digest(capsule):
        raise CriticDosePilotError("critic-dose capsule changed during safe readback")
    return digest
