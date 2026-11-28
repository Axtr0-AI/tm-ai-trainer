"""Quarantined, matched fresh-critic native-projection calibration pilot.

Only copied critics, target critics and two private critic Adam states change.
Requested-command replay, actor, old reference actor, entropy temperature and
production schedules remain untouched. All panels are seen training data; a low
moving-target Bellman residual is not counterfactual value or performance truth.
"""

from __future__ import annotations

import copy
import hashlib
import io
import math
import os
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.algorithms.sac import SACLearner, _torch
from tmrl_speedrun.config import config_summary, normalized_algorithm_config
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.observation import ObservationBuilder
from tmrl_speedrun.offline_critic_calibration import _batch
from tmrl_speedrun.offline_critic_swap_pilot import (
    BASE_COMPONENT_DIGESTS,
    BASE_PAYLOAD_SHA256,
    BASE_REFERENCE_ACTOR_SHA256,
    POST_LIVE_CRITIC_SHA256,
    SOURCE_PINS,
    CriticSwapSources,
    _base_component_digests,
    _draw_plan,
    _verify_source_files,
    _verify_teacher,
    load_critic_swap_sources,
)
from tmrl_speedrun.offline_steering_q_audit import (
    _actor_panel,
    _all_state_sections,
    _candidate_panel,
    _factory_view,
    _forward_rows,
    _freeze,
    _immutable_files,
    _panel,
)
from tmrl_speedrun.own_fast_lap_teacher import EVENTS_RELATIVE_PATH, EVENTS_SHA256
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.projected_critic import (
    CriticActionProjectionSpec,
    create_projected_action_critic,
    load_projected_critic_state,
)
from tmrl_speedrun.replay import ReplayBatch, concatenate_replay_batches

DIAGNOSTIC_PROTOCOL: dict[str, Any] = {
    "kind": "tmrl_paired_fresh_projected_critic_calibration_protocol_v1",
    "critic_updates_per_arm": 2000,
    "snapshots": [0, 250, 500, 1000, 2000],
    "main_batch": 28,
    "protected_batch": 4,
    "sampling": "legacy_row_uniform_28_main_4_raw1step_protected",
    "source_action_semantics": "requested_command_v2",
    "source_steering_rate_per_s": 8.0,
    "source_frequency_hz": 20.0,
    "previous_steering_observation": "now/previous_steering",
    "previous_steering_index": 103,
    "private_init_seed": 2026100911,
    "private_main_seed": 2026100912,
    "private_protected_seed": 2026100913,
    "private_target_seed": 2026100914,
    "private_diagnostic_seed": 2026100915,
    "fixed_panel_seed": 2026100901,
    "initial_panel_rows": 64,
    "full_update_panel_rows": 1600,
    "full_own_lap_panel_rows": 1600,
    "full_own_lap_panel_use": "identity_provenance_only_not_evaluated",
    "complete_own_lap_return_scale_evaluated_rows": 1075,
    "target_draws": "same_private_steering_and_categorical_draws_each_matched_batch",
    "fresh_identical_online_and_target_weights": True,
    "fresh_identical_critic_adam": True,
    "only_causal_difference": "raw_requested_vs_native_projected_critic_steering_input",
    "actor_updates": 0,
    "temperature_updates": 0,
    "production_schedule_advanced": False,
    "post_live_critic_used": "admission_provenance_only_never_initialization",
    "device": "cpu",
    "max_absolute_q_quantile": 1000.0,
    "final_moving_target_loss_relative_to_control_limit": 1.05,
    "final_moving_target_loss_absolute_slack": 0.01,
    "final_moving_target_td_relative_to_control_limit": 1.05,
    "final_moving_target_td_absolute_slack": 0.01,
    "alias_zero_is_not_calibration_success": True,
    "moving_target_residual_is_self_consistency_only": True,
    "seen_training_and_own_lap_panels_not_held_out": True,
    "no_current_policy_mc_or_lap_evidence": True,
    "own_lap_return_scale_diagnostic": (
        "exact_authenticated_raw1step_discounted_behavior_reward_only"
    ),
    "own_lap_returns_include_entropy": False,
    "own_lap_return_scale_is_current_policy_truth": False,
    "actor_pilot_authorized_by_this_protocol": False,
    "promotable": False,
    "resume_eligible": False,
}
ARTIFACT_KIND = "tmrl_paired_projected_critic_diagnostic_tensors_v1"
_ARTIFACT_KEYS = {
    "schema_version",
    "kind",
    "diagnostic_only",
    "resume_eligible",
    "promotable",
    "source_pins",
    "diagnostic_protocol",
    "projection_spec",
    "immutable_policy_digests",
    "critic_updates",
    "arms",
    "integrity_sha256",
}
_ARM_STATE_KEYS = {"critic", "target_critic", "critic_optimizer"}


class ProjectedCriticCalibrationError(ValueError):
    """A pinned input, matched-arm invariant or quarantine boundary failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProjectedCriticCalibrationError(message)


def _finite(value: Any) -> None:
    torch = _torch()[0]
    if torch.is_tensor(value):
        _require(bool(torch.isfinite(value).all().item()), "non-finite diagnostic tensor")
    elif isinstance(value, np.ndarray):
        _require(bool(np.isfinite(value).all()), "non-finite diagnostic array")
    elif isinstance(value, Mapping):
        for child in value.values():
            _finite(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _finite(child)
    elif isinstance(value, float):
        _require(math.isfinite(value), "non-finite diagnostic scalar")


@contextmanager
def preserved_calibration_context() -> Iterator[None]:
    """Allow isolated CPU critic gradients while preserving all caller RNG modes."""
    torch = _torch()[0]
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    threads, grad_enabled = torch.get_num_threads(), torch.is_grad_enabled()
    cuda_initialized = bool(torch.cuda.is_initialized())
    cuda_states = torch.cuda.get_rng_state_all() if cuda_initialized else []
    try:
        torch.set_num_threads(1)
        with torch.inference_mode(False), torch.enable_grad():
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_initialized:
            torch.cuda.set_rng_state_all(cuda_states)
        torch.set_num_threads(threads)
        torch.set_grad_enabled(grad_enabled)
        _require(random.getstate() == python_state, "Python RNG restoration failed")
        current_numpy: Any = np.random.get_state()
        saved_numpy: Any = numpy_state
        _require(
            current_numpy[0] == saved_numpy[0]
            and np.array_equal(current_numpy[1], saved_numpy[1])
            and current_numpy[2:] == saved_numpy[2:],
            "NumPy RNG restoration failed",
        )
        _require(bool(torch.equal(torch.get_rng_state(), torch_state)), "CPU RNG restoration")
        _require(torch.get_num_threads() == threads, "thread restoration failed")
        _require(torch.is_grad_enabled() == grad_enabled, "gradient-mode restoration failed")
        _require(
            bool(torch.cuda.is_initialized()) == cuda_initialized, "CPU pilot initialized CUDA"
        )
        if cuda_initialized:
            _require(
                all(
                    torch.equal(old, new)
                    for old, new in zip(
                        cuda_states,
                        torch.cuda.get_rng_state_all(),
                        strict=True,
                    )
                ),
                "CUDA RNG restoration failed",
            )


def _projection_spec(sources: CriticSwapSources) -> CriticActionProjectionSpec:
    action = sources.config.action
    _require(
        sources.config.replay.action_semantics == "requested_command_v2"
        and action.steering_rate_limit_per_s == 8.0
        and action.frequency_hz == 20.0
        and action.pedal_rate_limit_per_s / action.frequency_hz >= 1.0
        and action.pedal_mode == "binary"
        and not action.mutually_exclusive_pedals
        and action.controller_pedal_semantics == "independent_pedals_v2",
        "native requested-command 8/20 independent binary pedal contract changed",
    )
    # The named ordering depends on observation config, not centerline geometry.
    # A real centerline is still loaded; the pinned entry point guards it on disk.
    centerline_path = (
        sources.config_path.resolve().parents[1] / sources.config.progress.centerline_path
    )
    names = ObservationBuilder(
        sources.config.observation,
        Centerline.from_csv(centerline_path),
    ).spec.names
    spec = CriticActionProjectionSpec.from_observation_names(
        names,
        steering_rate_per_s=action.steering_rate_limit_per_s,
        frequency_hz=action.frequency_hz,
        pedal_modes=4,
    )
    _require(
        spec.observation_dim == 106 and spec.previous_steering_index == 103,
        "named previous executed steering ordering changed",
    )
    return spec


def _replay_data(sources: CriticSwapSources) -> tuple[dict[str, Any], dict[str, Any]]:
    main = sources.base_payload["replay"]["data"]
    protected = sources.base_payload["protected_success_replay"]["replay"]["data"]
    for role, data in (("main", main), ("protected", protected)):
        _require(isinstance(data, dict), "replay data must be explicit arrays")
        rows = len(data["observations"])
        _require(rows > 0, "empty calibration replay")
        for key, shape in (
            ("observations", (rows, 106)),
            ("next_observations", (rows, 106)),
            ("actions", (rows, 3)),
            ("rewards", (rows,)),
        ):
            value = data[key]
            _require(
                isinstance(value, np.ndarray)
                and value.shape == shape
                and value.dtype == np.dtype(np.float32)
                and bool(np.isfinite(value).all()),
                f"invalid float32 {role}/{key}",
            )
        components = data["reward_components"]
        _require(
            isinstance(components, np.ndarray)
            and components.ndim == 2
            and components.shape[0] == rows
            and components.dtype == np.dtype(np.float32)
            and bool(np.isfinite(components).all()),
            "invalid reward components",
        )
        for key in ("terminated", "truncated"):
            value = data[key]
            _require(
                isinstance(value, np.ndarray)
                and value.shape == (rows,)
                and bool(((value == 0) | (value == 1)).all()),
                "invalid terminal flags",
            )
        horizon = data["n_steps"]
        _require(
            isinstance(horizon, np.ndarray)
            and horizon.shape == (rows,)
            and horizon.dtype == np.dtype(np.uint8)
            and bool(((horizon >= 1) & (horizon <= sources.config.algorithm.n_step)).all()),
            "invalid explicit n-step horizons",
        )
        _require(role != "protected" or bool((horizon == 1).all()), "protected must be raw1step")
        for key in ("observations", "next_observations"):
            _require(bool((np.abs(data[key][:, 103]) <= 1).all()), "invalid previous steering")
        actions = data["actions"]
        _require(
            bool((np.abs(actions[:, 0]) <= 1).all())
            and bool(((actions[:, 1:] == 0) | (actions[:, 1:] == 1)).all()),
            "requested actions must be bounded steering and exact binary pedals",
        )
    _require(
        main["reward_components"].shape[1] == protected["reward_components"].shape[1],
        "reward component dimensions differ",
    )
    return main, protected


def _admit(sources: CriticSwapSources) -> None:
    _verify_source_files(sources)
    _verify_teacher(sources.teacher)
    _require(state_digest(sources.base_payload) == BASE_PAYLOAD_SHA256, "base payload pin changed")
    _require(
        _base_component_digests(sources.base_payload) == BASE_COMPONENT_DIGESTS,
        "base component pin changed",
    )
    _require(
        state_digest(sources.post_live_critic) == POST_LIVE_CRITIC_SHA256,
        "post-live provenance critic pin changed",
    )
    learner = sources.base_payload["learner"]
    _require(
        isinstance(learner.get("config"), Mapping)
        and state_digest(normalized_algorithm_config(learner["config"]))
        == state_digest(normalized_algorithm_config(asdict(sources.config.algorithm))),
        "copied in-memory algorithm config differs from admitted source",
    )
    _require(
        sources.config.policy_guard is not None
        and state_digest(learner["policy_guard"].get("config"))
        == state_digest(asdict(sources.config.policy_guard)),
        "copied in-memory policy guard config differs from admitted source",
    )


def _policy_digests(view: SACLearner) -> dict[str, str]:
    if view.reference_actor is None:
        raise ProjectedCriticCalibrationError("immutable reference actor missing")
    return {
        "actor": state_digest(view.actor.state_dict()),
        "reference_actor": state_digest(view.reference_actor.state_dict()),
        "log_alpha": state_digest(view.log_alpha),
    }


def _fresh_pair(
    sources: CriticSwapSources, spec: CriticActionProjectionSpec
) -> dict[str, SACLearner]:
    torch = _torch()[0]
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(
            torch.Generator(device="cpu")
            .manual_seed(
                DIAGNOSTIC_PROTOCOL["private_init_seed"],
            )
            .get_state()
        )
        first = _factory_view(sources)
        state = sources.base_payload["learner"]
        first.actor = _freeze(first._build_actor(), state["actor"])
        first.reference_actor = _freeze(
            first._build_actor(), state["policy_guard"]["reference_actor"]
        )
        first.log_alpha = state["log_alpha"].detach().cpu().clone().requires_grad_(False)
        first.updates = int(state["updates"])
        first.quantile_fractions = (
            torch.arange(first.num_quantiles, dtype=torch.float32) + 0.5
        ) / first.num_quantiles
        # Reset the construction stream: fresh critic initialization is independent
        # of actor architecture or how many immutable policy modules were copied.
        torch.set_rng_state(
            torch.Generator(device="cpu")
            .manual_seed(
                DIAGNOSTIC_PROTOCOL["private_init_seed"],
            )
            .get_state()
        )
        fresh = first._build_critic()
        treatment = _factory_view(sources)
        for key in ("actor", "reference_actor", "log_alpha", "updates", "quantile_fractions"):
            setattr(treatment, key, copy.deepcopy(getattr(first, key)))
        first.critic = fresh
        treatment.critic = create_projected_action_critic(copy.deepcopy(fresh), spec)
        arms = {"raw_control": first, "projected_treatment": treatment}
        for view in arms.values():
            view.critic.train()
            view.target_critic = copy.deepcopy(view.critic).eval()
            for parameter in view.target_critic.parameters():
                parameter.requires_grad_(False)
            view.critic_optimizer = torch.optim.Adam(
                view.critic.parameters(),
                lr=view.config.critic_lr,
            )
            _require(not view.critic_optimizer.state, "fresh critic Adam already has moments")
            _require(
                not hasattr(view, "actor_optimizer") and not hasattr(view, "alpha_optimizer"),
                "actor/temperature optimizer must never exist",
            )
        _require(
            state_digest(first.critic.state_dict())
            == state_digest(treatment.critic.critic.state_dict()),
            "fresh paired weights differ",
        )
        _require(
            state_digest(first.critic_optimizer.state_dict())
            == state_digest(treatment.critic_optimizer.state_dict()),
            "fresh paired Adam differs",
        )
        _require(_policy_digests(first) == _policy_digests(treatment), "copied policies differ")
        return arms


def _optimizer_steps(view: SACLearner, expected: int) -> list[int]:
    state = view.critic_optimizer.state_dict()
    _finite(state)
    steps = [int(float(value["step"].item())) for value in state["state"].values()]
    _require(
        (expected == 0 and not steps)
        or (len(steps) == len(list(view.critic.parameters())) and set(steps) == {expected}),
        "critic Adam parameter steps differ from bounded pilot count",
    )
    _finite(view.critic.state_dict())
    _finite(view.target_critic.state_dict())
    return steps


def _fixed_batches(sources: CriticSwapSources) -> tuple[ReplayBatch, dict[str, Any]]:
    main, protected = _replay_data(sources)
    plan = _draw_plan(sources)
    batch = concatenate_replay_batches(
        *[
            concatenate_replay_batches(
                _batch(main, draw["main"]), _batch(protected, draw["protected"])
            )
            for draw in plan.rows
        ]
    )
    _require(batch.observations.shape == (1600, 106), "fixed update panel dimensions changed")
    full_panel = _panel(sources, expanded=True)
    return batch, {
        "fixed_update_rows": 1600,
        "hashed_own_lap_panel_rows": 1600,
        "hashed_own_lap_panel_identity_only_not_evaluated": True,
        "complete_own_lap_return_scale_evaluated_rows": 1075,
        "initial_rows": 64,
        "draw_plan_sha256": state_digest(
            {"rows": plan.rows, "numpy_final": plan.numpy_final_state}
        ),
        "update_batch_sha256": state_digest(asdict(batch)),
        "source_panel_observations_sha256": state_digest(full_panel.observations),
        "source_panel_requested_actions_sha256": state_digest(full_panel.requested_actions),
        "source_panel_row_identities_sha256": state_digest(full_panel.row_identities),
        "in_sample_not_held_out": True,
        "own_lap_is_behavior_evidence_not_current_policy_mc_truth": True,
    }


def _verified_behavior_returns(sources: CriticSwapSources) -> dict[str, Any]:
    """Exact completed own lap only, never a current-policy counterfactual target."""
    _, raw = _replay_data(sources)
    proof = sources.teacher.proof
    interval = proof.get("protected_row_slice")
    if not isinstance(interval, list):
        raise ProjectedCriticCalibrationError("own lap slice is unverified")
    _require(
        isinstance(interval, list)
        and len(interval) == 2
        and all(type(value) is int for value in interval),
        "own lap slice is unverified",
    )
    start, stop = interval
    _require(
        0 <= start < stop <= len(raw["rewards"])
        and stop - start == len(sources.teacher.observations),
        "own lap slice bounds differ",
    )
    selected = slice(start, stop)
    arrays = {
        key: raw[key][selected]
        for key in (
            "observations",
            "next_observations",
            "actions",
            "rewards",
            "reward_components",
            "terminated",
            "truncated",
            "n_steps",
        )
    }
    _require(
        state_digest(arrays) == proof.get("raw_episode_arrays_sha256"),
        "admitted own lap full raw episode arrays differ",
    )
    _require(
        np.array_equal(arrays["observations"], sources.teacher.observations)
        and np.array_equal(arrays["actions"], sources.teacher.requested_actions),
        "own lap replay does not exactly match authenticated teacher",
    )
    _require(
        bool((arrays["n_steps"] == 1).all())
        and bool(arrays["terminated"][-1])
        and not bool(arrays["terminated"][:-1].any())
        and not bool(arrays["truncated"].any()),
        "own lap is not a complete raw1step finish",
    )
    returns = np.zeros(stop - start, dtype=np.float64)
    running = 0.0
    for index in reversed(range(len(returns))):
        running = float(arrays["rewards"][index]) + sources.config.algorithm.gamma * running
        returns[index] = running
    _finite(returns)
    return {
        "observations": arrays["observations"],
        "actions": arrays["actions"],
        "returns": returns,
        "proof": {
            "protected_row_slice": interval,
            "raw_episode_arrays_sha256": state_digest(arrays),
            "discounted_behavior_returns_sha256": state_digest(returns),
            "gamma": sources.config.algorithm.gamma,
            "rows": len(returns),
            "return_at_lap_start": float(returns[0]),
            "return_mean": float(returns.mean()),
            "return_min": float(returns.min()),
            "return_max": float(returns.max()),
            "actual_episode_finish_time_ms": proof.get("actual_episode_finish_time_ms"),
            "run_best_finish_time_ms": proof.get("run_best_finish_time_ms"),
            "reward_only_no_requested_entropy_bonus": True,
            "historical_behavior_not_current_policy_mc_truth": True,
            "original_timing_interruptions_included_not_filtered": True,
            "cannot_clear_actor_pilot_or_policy_performance_gate": True,
        },
    }


def _behavior_scale_diagnostics(view: SACLearner, behavior: Mapping[str, Any]) -> dict[str, Any]:
    torch = view.torch
    means: list[np.ndarray[Any, Any]] = []
    with torch.no_grad():
        for start in range(0, len(behavior["returns"]), 32):
            obs = torch.from_numpy(behavior["observations"][start : start + 32].copy())
            actions = torch.from_numpy(behavior["actions"][start : start + 32].copy())
            q1, q2 = view.critic(obs, view._env_actions_to_critic_features(actions))
            means.append(torch.minimum(q1.mean(-1), q2.mean(-1)).cpu().numpy().copy())
    predicted = np.concatenate(means).astype(np.float64)
    error = predicted - behavior["returns"]
    return {
        "rows": len(predicted),
        "conservative_q_mean": float(predicted.mean()),
        "conservative_q_at_lap_start": float(predicted[0]),
        "signed_difference_from_behavior_reward_return_mean": float(error.mean()),
        "absolute_difference_from_behavior_reward_return_mean": float(np.abs(error).mean()),
        "absolute_difference_from_behavior_reward_return_max": float(np.abs(error).max()),
        "behavior_reward_return_not_current_policy_soft_q_truth": True,
        "not_used_as_actor_or_performance_authorization": True,
    }


def _bellman_diagnostics(view: SACLearner, batch: ReplayBatch) -> dict[str, Any]:
    torch = view.torch
    generator = torch.Generator(device="cpu").manual_seed(
        DIAGNOSTIC_PROTOCOL["private_diagnostic_seed"],
    )
    quantities: dict[str, list[np.ndarray[Any, Any]]] = {
        key: [] for key in ("q1", "q2", "target", "td1", "td2", "disagreement")
    }
    losses: list[float] = []
    max_absolute_quantile = 0.0
    batch_fields: dict[str, Any] = {
        key: getattr(batch, key)
        for key in (
            "observations",
            "actions",
            "rewards",
            "next_observations",
            "terminated",
            "truncated",
            "reward_components",
            "n_steps",
        )
    }
    with torch.no_grad():
        for start in range(0, len(batch.rewards), 32):
            segment_fields: dict[str, Any] = {
                key: None if value is None else value[start : start + 32]
                for key, value in batch_fields.items()
            }
            segment = ReplayBatch(**segment_fields)
            _, q1, q2, target, loss = view._qrsac_critic_terms(segment, generator=generator)
            mean1, mean2, target_mean = q1.mean(-1), q2.mean(-1), target.mean(-1)
            losses.append(float(loss.item()))
            for key, value in (
                ("q1", mean1),
                ("q2", mean2),
                ("target", target_mean),
                ("td1", mean1 - target_mean),
                ("td2", mean2 - target_mean),
                ("disagreement", (mean1 - mean2).abs()),
            ):
                quantities[key].append(value.cpu().numpy().copy())
            max_absolute_quantile = max(
                max_absolute_quantile,
                float(q1.abs().max().item()),
                float(q2.abs().max().item()),
                float(target.abs().max().item()),
            )
    arrays = {key: np.concatenate(value).astype(np.float64) for key, value in quantities.items()}
    td = np.concatenate((arrays["td1"], arrays["td2"]))
    result = {
        "rows": len(batch.rewards),
        "quantile_huber_loss": float(np.mean(losses)),
        "signed_td_mean": float(td.mean()),
        "absolute_td_mean": float(np.abs(td).mean()),
        "absolute_td_p90": float(np.percentile(np.abs(td), 90)),
        "absolute_td_max": float(np.abs(td).max()),
        "q1_mean": float(arrays["q1"].mean()),
        "q2_mean": float(arrays["q2"].mean()),
        "conservative_twin_mean": float(np.minimum(arrays["q1"], arrays["q2"]).mean()),
        "target_mean": float(arrays["target"].mean()),
        "twin_mean_disagreement_mean": float(arrays["disagreement"].mean()),
        "twin_mean_disagreement_max": float(arrays["disagreement"].max()),
        "max_absolute_q_or_target_quantile": max_absolute_quantile,
        "private_generator_final_sha256": state_digest(generator.get_state()),
        "arm_specific_moving_target_self_consistency_not_value_truth": True,
    }
    _finite(result)
    return result


def _snapshot(
    sources: CriticSwapSources,
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
    batch: ReplayBatch,
    update: int,
    behavior: Mapping[str, Any],
) -> dict[str, Any]:
    torch = _torch()[0]
    result: dict[str, Any] = {"critic_updates_per_arm": update, "arms": {}}
    for role, view in arms.items():
        result["arms"][role] = {
            "bellman": _bellman_diagnostics(view, batch),
            "critic_sha256": state_digest(view.critic.state_dict()),
            "target_critic_sha256": state_digest(view.target_critic.state_dict()),
            "critic_optimizer_sha256": state_digest(view.critic_optimizer.state_dict()),
            "optimizer_parameter_steps": _optimizer_steps(view, update),
            "authenticated_own_lap_behavior_return_scale": _behavior_scale_diagnostics(
                view, behavior
            ),
        }
    panel = _panel(sources, expanded=False)
    with torch.no_grad():
        actor = _actor_panel(arms["raw_control"], panel.observations)
        candidates, _ = _candidate_panel(sources, panel, actor, spec.previous_steering_index)
        _, aggregate = _forward_rows(
            arms["raw_control"],
            {role: view.critic for role, view in arms.items()},
            panel,
            candidates,
        )
    result["fixed64_alias_sensitivity"] = aggregate
    result["unchanged_requested_actor_entropy_and_reference"] = actor["segments"]
    _require(
        result["arms"]["raw_control"]["bellman"]["private_generator_final_sha256"]
        == result["arms"]["projected_treatment"]["bellman"]["private_generator_final_sha256"],
        "diagnostic target draw cadence differs",
    )
    return result


def _artifact(
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
    immutable_policy: Mapping[str, str],
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": 1,
        "kind": ARTIFACT_KIND,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "source_pins": copy.deepcopy(SOURCE_PINS),
        "diagnostic_protocol": copy.deepcopy(DIAGNOSTIC_PROTOCOL),
        "projection_spec": spec.to_state_dict(),
        "immutable_policy_digests": dict(immutable_policy),
        "critic_updates": DIAGNOSTIC_PROTOCOL["critic_updates_per_arm"],
        "arms": {
            role: {
                "critic": copy.deepcopy(view.critic.state_dict()),
                "target_critic": copy.deepcopy(view.target_critic.state_dict()),
                "critic_optimizer": copy.deepcopy(view.critic_optimizer.state_dict()),
            }
            for role, view in arms.items()
        },
    }
    value["integrity_sha256"] = state_digest(value)
    return value


def validate_diagnostic_critic_artifact(
    value: Any,
    *,
    projection_spec: CriticActionProjectionSpec,
) -> None:
    """Validate only the explicit diagnostic envelope, never a production learner."""
    _require(
        isinstance(value, dict) and set(value) == _ARTIFACT_KEYS,
        "diagnostic artifact fields differ or normal learner payload supplied",
    )
    _require(
        type(value["schema_version"]) is int
        and value["schema_version"] == 1
        and value["kind"] == ARTIFACT_KIND
        and value["diagnostic_only"] is True
        and value["resume_eligible"] is False
        and value["promotable"] is False,
        "diagnostic artifact version or quarantine flags differ",
    )
    _require(
        state_digest(value["source_pins"]) == state_digest(SOURCE_PINS)
        and state_digest(value["diagnostic_protocol"]) == state_digest(DIAGNOSTIC_PROTOCOL)
        and state_digest(value["projection_spec"]) == state_digest(projection_spec.to_state_dict()),
        "diagnostic artifact source/protocol/projection binding differs",
    )
    _require(
        type(value["critic_updates"]) is int
        and value["critic_updates"] == DIAGNOSTIC_PROTOCOL["critic_updates_per_arm"],
        "diagnostic critic dose differs",
    )
    _require(
        isinstance(value["arms"], dict)
        and set(value["arms"]) == {"raw_control", "projected_treatment"},
        "diagnostic paired roles differ",
    )
    _require(
        isinstance(value["immutable_policy_digests"], dict)
        and set(value["immutable_policy_digests"]) == {"actor", "reference_actor", "log_alpha"},
        "immutable policy digest fields differ",
    )
    _require(
        value["immutable_policy_digests"]
        == {
            "actor": BASE_COMPONENT_DIGESTS["actor"],
            "reference_actor": BASE_REFERENCE_ACTOR_SHA256,
            "log_alpha": BASE_COMPONENT_DIGESTS["log_alpha"],
        },
        "immutable diagnostic policy identity differs",
    )
    for arm in value["arms"].values():
        _require(
            isinstance(arm, dict) and set(arm) == _ARM_STATE_KEYS,
            "diagnostic artifact contains actor/temperature or incomplete critic state",
        )
    _finite(value)
    _require(
        state_digest({key: child for key, child in value.items() if key != "integrity_sha256"})
        == value["integrity_sha256"],
        "diagnostic artifact integrity differs",
    )


def _save_reload_artifact(
    value: dict[str, Any],
    path: Path,
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
) -> dict[str, Any]:
    torch = _torch()[0]
    validate_diagnostic_critic_artifact(value, projection_spec=spec)
    buffer = io.BytesIO()
    torch.save(value, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    verified_bytes = path.read_bytes()
    _require(verified_bytes == encoded, "diagnostic artifact bytes changed before safe reload")
    reloaded = torch.load(io.BytesIO(verified_bytes), map_location="cpu", weights_only=True)
    validate_diagnostic_critic_artifact(reloaded, projection_spec=spec)
    _require(state_digest(reloaded) == state_digest(value), "diagnostic artifact reload differs")
    for role, view in arms.items():
        before = state_digest({key: getattr(view, key).state_dict() for key in _ARM_STATE_KEYS})
        loaded = reloaded["arms"][role]
        for key in ("critic", "target_critic"):
            if role == "projected_treatment":
                load_projected_critic_state(getattr(view, key), loaded[key], strict=True)
            else:
                getattr(view, key).load_state_dict(loaded[key], strict=True)
        view.critic_optimizer.load_state_dict(loaded["critic_optimizer"])
        _require(
            before
            == state_digest({key: getattr(view, key).state_dict() for key in _ARM_STATE_KEYS}),
            "strict paired critic/target/Adam reload changed state",
        )
        _optimizer_steps(view, DIAGNOSTIC_PROTOCOL["critic_updates_per_arm"])
    _require(path.read_bytes() == encoded, "diagnostic artifact bytes changed after safe reload")
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "size_bytes": len(encoded),
        "strict_paired_reload_verified": True,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "contains_actor_weights_or_normal_learner": False,
    }


def _gates(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    initial, final = snapshots[0], snapshots[-1]
    control = final["arms"]["raw_control"]["bellman"]
    treatment = final["arms"]["projected_treatment"]["bellman"]
    checks = {
        "both_finite_and_value_scale_bounded": all(
            snapshot["arms"][role]["bellman"]["max_absolute_q_or_target_quantile"]
            <= DIAGNOSTIC_PROTOCOL["max_absolute_q_quantile"]
            for snapshot in snapshots
            for role in ("raw_control", "projected_treatment")
        ),
        "projected_moving_target_loss_not_materially_worse_than_control": treatment[
            "quantile_huber_loss"
        ]
        <= control["quantile_huber_loss"]
        * DIAGNOSTIC_PROTOCOL["final_moving_target_loss_relative_to_control_limit"]
        + DIAGNOSTIC_PROTOCOL["final_moving_target_loss_absolute_slack"],
        "projected_moving_target_td_not_materially_worse_than_control": treatment[
            "absolute_td_mean"
        ]
        <= control["absolute_td_mean"]
        * DIAGNOSTIC_PROTOCOL["final_moving_target_td_relative_to_control_limit"]
        + DIAGNOSTIC_PROTOCOL["final_moving_target_td_absolute_slack"],
        "both_moving_target_losses_below_their_initial_values": all(
            final["arms"][role]["bellman"]["quantile_huber_loss"]
            < initial["arms"][role]["bellman"]["quantile_huber_loss"]
            for role in ("raw_control", "projected_treatment")
        ),
    }
    return {
        "prospective_comparability_and_self_consistency_checks": checks,
        "all_self_consistency_checks_passed": all(checks.values()),
        "alias_zero_not_used_as_success_gate": True,
        "current_policy_return_calibration_cleared": False,
        "held_out_performance_cleared": False,
        "actor_pilot_authorized": False,
        "next_scope": "additional_value_calibration_required_not_live_or_actor_training",
    }


def run_projected_critic_calibration(
    sources: CriticSwapSources,
    *,
    diagnostic_tensor_artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Run the fixed 2,000-step paired CPU critic-only dose, without production hooks."""
    with preserved_calibration_context():
        _admit(sources)
        spec = _projection_spec(sources)
        main, protected = _replay_data(sources)
        source_before = state_digest(
            {
                "base": sources.base_payload,
                "post": sources.post_live_critic,
                "teacher": asdict(sources.teacher),
            }
        )
        source_config_before = state_digest(config_summary(sources.config))
        source_sections = _all_state_sections(sources.base_payload)
        arms = _fresh_pair(sources, spec)
        immutable_policy = _policy_digests(arms["raw_control"])
        _require(
            immutable_policy
            == {
                "actor": BASE_COMPONENT_DIGESTS["actor"],
                "reference_actor": state_digest(
                    sources.base_payload["learner"]["policy_guard"]["reference_actor"]
                ),
                "log_alpha": BASE_COMPONENT_DIGESTS["log_alpha"],
            },
            "immutable copied policy differs from admitted source",
        )
        initial_weights = state_digest(arms["raw_control"].critic.state_dict())
        _require(
            initial_weights
            not in (
                BASE_COMPONENT_DIGESTS["critic"],
                BASE_COMPONENT_DIGESTS["target_critic"],
                POST_LIVE_CRITIC_SHA256,
            ),
            "fresh critics unexpectedly equal a donor critic",
        )
        fixed_batch, panels = _fixed_batches(sources)
        behavior = _verified_behavior_returns(sources)
        panels["authenticated_own_lap_behavior_return_proof"] = behavior["proof"]
        main_rng = np.random.default_rng(DIAGNOSTIC_PROTOCOL["private_main_seed"])
        protected_rng = np.random.default_rng(DIAGNOSTIC_PROTOCOL["private_protected_seed"])
        generators = {
            role: view.torch.Generator(device="cpu").manual_seed(
                DIAGNOSTIC_PROTOCOL["private_target_seed"],
            )
            for role, view in arms.items()
        }
        draws: list[dict[str, Any]] = []
        snapshots = [_snapshot(sources, arms, spec, fixed_batch, 0, behavior)]
        update_metric_records: dict[str, list[dict[str, Any]]] = {role: [] for role in arms}
        for update in range(1, DIAGNOSTIC_PROTOCOL["critic_updates_per_arm"] + 1):
            main_indices = main_rng.integers(len(main["observations"]), size=28)
            protected_indices = protected_rng.integers(len(protected["observations"]), size=4)
            batch = concatenate_replay_batches(
                _batch(main, main_indices), _batch(protected, protected_indices)
            )
            draws.append(
                {
                    "main": main_indices,
                    "protected": protected_indices,
                    "target_rng_before": generators["raw_control"].get_state().clone(),
                }
            )
            for role, view in arms.items():
                metrics = asdict(view.critic_only_update(batch, generator=generators[role]))
                _finite(metrics)
                update_metric_records[role].append(metrics)
            _require(
                arms["raw_control"].torch.equal(
                    generators["raw_control"].get_state(),
                    generators["projected_treatment"].get_state(),
                ),
                "matched training target draws diverged",
            )
            if update in DIAGNOSTIC_PROTOCOL["snapshots"]:
                snapshots.append(_snapshot(sources, arms, spec, fixed_batch, update, behavior))
                for view in arms.values():
                    _require(
                        _policy_digests(view) == immutable_policy, "immutable copied policy changed"
                    )
                    _require(
                        view.updates == int(sources.base_payload["learner"]["updates"]),
                        "production update schedule advanced",
                    )
        _require(
            state_digest(
                {
                    "base": sources.base_payload,
                    "post": sources.post_live_critic,
                    "teacher": asdict(sources.teacher),
                }
            )
            == source_before,
            "source payload/components changed during critic calibration",
        )
        _require(
            _all_state_sections(sources.base_payload) == source_sections, "source sections changed"
        )
        _require(
            state_digest(config_summary(sources.config)) == source_config_before,
            "source runtime config changed during critic calibration",
        )
        _admit(sources)
        artifact = None
        if diagnostic_tensor_artifact_path is not None:
            artifact = _save_reload_artifact(
                _artifact(arms, spec, immutable_policy), diagnostic_tensor_artifact_path, arms, spec
            )
        result: dict[str, Any] = {
            "schema_version": 1,
            "kind": "tmrl_paired_projected_critic_calibration_report_v1",
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
            "performance_improvement_claim": False,
            "training_authorized": False,
            "source_pins": copy.deepcopy(SOURCE_PINS),
            "diagnostic_protocol": copy.deepcopy(DIAGNOSTIC_PROTOCOL),
            "projection_spec": spec.to_state_dict(),
            "fixed_panels": panels,
            "fresh_paired_critic_weights_sha256": initial_weights,
            "immutable_policy_digests": immutable_policy,
            "critic_updates_per_arm": DIAGNOSTIC_PROTOCOL["critic_updates_per_arm"],
            "actor_updates": 0,
            "temperature_updates": 0,
            "private_training_draws_sha256": state_digest(
                {
                    "draws": draws,
                    "main_numpy_final": main_rng.bit_generator.state,
                    "protected_numpy_final": protected_rng.bit_generator.state,
                    "torch_final": generators["raw_control"].get_state(),
                }
            ),
            "matched_target_draws_verified_every_update": True,
            "snapshots": snapshots,
            "gates": _gates(snapshots),
            "training_metrics": {
                role: {
                    "all_updates_sha256": state_digest(records),
                    "updates": len(records),
                    "first": records[0],
                    "last": records[-1],
                    "max_critic_gradient_norm": max(row["critic_gradient_norm"] for row in records),
                }
                for role, records in update_metric_records.items()
            },
            "preservation_proof": {
                "all_source_payloads_sha256_before_and_after": source_before,
                "base_sections_before_and_after": source_sections,
                "source_component_digests_before_and_after": _base_component_digests(
                    sources.base_payload
                ),
                "copied_policy_unchanged": True,
                "actor_or_alpha_optimizer_constructed": False,
                "production_schedule_advanced": False,
                "source_runtime_config_sha256_before_and_after": source_config_before,
            },
            "diagnostic_tensor_artifact": artifact,
            "limitations": [
                "CPU float32, not a bitwise ROCm equivalence claim",
                "all panels were seen training data, not held out",
                "arm-specific moving targets only measure self-consistency",
                "no current-policy Monte Carlo return or live lap evidence",
                "zero projected aliases is structural, not a performance gate",
            ],
        }
        _finite(result)
        return result


def run_pinned_projected_critic_calibration(
    *,
    repo_root: Path,
    config_path: Path,
    bundle_path: Path,
    post_checkpoint_path: Path,
    diagnostic_tensor_artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Strict admission and before/after SHA/size/mtime guard of every source file."""
    with preserved_calibration_context():
        sources = load_critic_swap_sources(
            repo_root=repo_root,
            config_path=config_path,
            bundle_path=bundle_path,
            post_checkpoint_path=post_checkpoint_path,
        )
        paths = (
            config_path,
            bundle_path,
            post_checkpoint_path,
            repo_root / EVENTS_RELATIVE_PATH,
            sources.config_path.resolve().parents[1] / sources.config.progress.centerline_path,
        )
        files_before = _immutable_files(paths)
        _require(
            files_before[str((repo_root / EVENTS_RELATIVE_PATH).resolve())]["sha256"]
            == EVENTS_SHA256,
            "verified own-gameplay events changed",
        )
        result = run_projected_critic_calibration(
            sources,
            diagnostic_tensor_artifact_path=diagnostic_tensor_artifact_path,
        )
        _require(
            _immutable_files(paths) == files_before, "immutable source file SHA/size/mtime changed"
        )
        result["immutable_source_files_before_and_after"] = files_before
        result["global_rng_threads_and_gradient_mode_restored"] = True
        return result
