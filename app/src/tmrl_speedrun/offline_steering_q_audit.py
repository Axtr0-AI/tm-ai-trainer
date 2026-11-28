"""Forward-only, pinned requested-command steering-alias diagnostics.

This is not a learner, an evaluation gate, or a training checkpoint.  Its replay
and own-gameplay panels are previously seen training data, not held-out evidence.
No optimizer, gradient, live controller, transport, or replay writer is created.
"""

from __future__ import annotations

import copy
import hashlib
import os
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from tmrl_speedrun.algorithms.sac import SACLearner, _torch
from tmrl_speedrun.distributed_learner import load_distributed_evaluation_checkpoint
from tmrl_speedrun.distributed_migration import load_migration_bundle, state_digest
from tmrl_speedrun.observation import ObservationBuilder
from tmrl_speedrun.offline_critic_calibration import file_sha256
from tmrl_speedrun.offline_critic_swap_pilot import (
    BASE_COMPONENT_DIGESTS,
    BASE_PAYLOAD_SHA256,
    EXPECTED_PRIVATE_DRAWS_SHA256,
    POST_CHECKPOINT_SHA256,
    RUN_ID,
    SOURCE_PINS,
    CriticSwapSources,
    _base_component_digests,
    _draw_plan,
    _verify_source_files,
    _verify_teacher,
    load_critic_swap_sources,
)
from tmrl_speedrun.own_fast_lap_teacher import EVENTS_RELATIVE_PATH, EVENTS_SHA256
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.qrsac_actor_control_migration import (
    SOURCE_BUNDLE_SHA256,
    TARGET_IDENTITY_SHA256,
    TARGET_LINEAGE_ID,
)
from tmrl_speedrun.steering_q_alias import (
    SteeringAliasClass,
    build_steering_candidates,
    group_steering_aliases,
    summarize_alias_q,
)
from tmrl_speedrun.steering_q_source_diagnostics import (
    conditional_action_support,
    gaussian_steering_projection_mass,
    raw_one_step_recurrence,
)

DIAGNOSTIC_PROTOCOL: dict[str, Any] = {
    "kind": "tmrl_requested_steering_q_alias_protocol_v1",
    "forward_only": True,
    "source_action_semantics": "requested_command_v2",
    "source_steering_rate_per_s": 8.0,
    "source_frequency_hz": 20.0,
    "previous_steering_observation": "now/previous_steering",
    "private_numpy_seed": 2026100901,
    "private_torch_seed": 2026100902,
    "initial_rows": 64,
    "initial_panel_order": "draw0_main28_protected4_own_lap32",
    "expansion_rows": 3200,
    "expansion_panel_order": "draw0_to49_each_main28_protected4_own_lap32",
    "expansion_only_if_unique_nontrivial_alias_states_below": 8,
    "expansion_raw_request_span_threshold": 0.0001,
    "stochastic_draw_cadence": "one_private_steering_sample_per_32_row_segment",
    "candidate_rules": (
        "recorded_actor_deterministic_shared_stochastic_each_canonical_and_interior_tails"
    ),
    "pedal_modes": [0, 1, 2, 3],
    "alias_execution_tolerance": 0.000001,
    "alias_boundary_margin": 0.000001,
    "only_source_action_rate_not_experimental_rate": True,
    "seen_training_observations_not_held_out": True,
    "invariance_is_not_counterfactual_return_truth": True,
    "no_promotion_or_resume_authorization": True,
}


class SteeringQAuditError(ValueError):
    """Admission, preservation, or a forward-only audit invariant failed."""


@dataclass(frozen=True, slots=True)
class _Panel:
    observations: np.ndarray[Any, Any]
    requested_actions: np.ndarray[Any, Any]
    row_identities: tuple[dict[str, Any], ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SteeringQAuditError(message)


@contextmanager
def _preserved_forward_context() -> Iterator[dict[str, Any]]:
    """Restore initialization RNG and reject all optimizer/gradient construction."""

    torch, _, _ = _torch()
    python_state = random.getstate()
    numpy_state: Any = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    threads = torch.get_num_threads()
    grad_enabled = torch.is_grad_enabled()
    cuda_initialized = bool(torch.cuda.is_initialized())
    cuda_states = torch.cuda.get_rng_state_all() if cuda_initialized else []
    counters = {"optimizer_constructor_calls": 0, "backward_calls": 0}

    def forbid_optimizer(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        counters["optimizer_constructor_calls"] += 1
        raise SteeringQAuditError("forward-only audit attempted to construct an optimizer")

    def forbid_gradient(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        counters["backward_calls"] += 1
        raise SteeringQAuditError("forward-only audit attempted backward/autograd")

    try:
        torch.set_num_threads(1)
        with (
            patch.object(torch.optim.Optimizer, "__init__", forbid_optimizer),
            patch.object(torch.Tensor, "backward", forbid_gradient),
            patch.object(torch.autograd, "backward", forbid_gradient),
            patch.object(torch.autograd, "grad", forbid_gradient),
            torch.no_grad(),
        ):
            yield counters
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
        _require(
            current_numpy[0] == numpy_state[0]
            and np.array_equal(current_numpy[1], numpy_state[1])
            and current_numpy[2:] == numpy_state[2:],
            "NumPy RNG restoration failed",
        )
        _require(
            bool(torch.equal(torch.get_rng_state(), torch_state)), "CPU RNG restoration failed"
        )
        _require(torch.get_num_threads() == threads, "thread count restoration failed")
        _require(torch.is_grad_enabled() == grad_enabled, "gradient mode restoration failed")
        _require(
            bool(torch.cuda.is_initialized()) == cuda_initialized, "CUDA initialized by CPU audit"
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


def _factory_view(sources: CriticSwapSources) -> SACLearner:
    """Use the exact network factories without calling the learner constructor."""

    torch, nn, functional = _torch()
    config = replace(sources.config.algorithm, device="cpu")
    _require(
        config.name == "qrsac"
        and config.critic_type == "quantile"
        and config.pedal_modes == 4
        and config.hybrid_mode_distribution == "joint_residual_v1"
        and config.actor_log_probability_semantics == "stable_pretanh_v2",
        "pinned hybrid actor/critic architecture changed",
    )
    view = object.__new__(SACLearner)
    view.torch, view.nn, view.functional = torch, nn, functional
    view.config = config
    view.policy_guard = sources.config.policy_guard
    view.observation_dim = int(sources.base_payload["learner"]["observation_dim"])
    view.action_dim = 3
    view.hybrid = True
    view.distributional = True
    view.num_quantiles = config.num_quantiles
    view.pedal_modes = config.pedal_modes
    view.actor_pedal_logits = config.pedal_modes
    view.critic_action_dim = 1 + config.pedal_modes
    view.device = torch.device("cpu")
    return view


def _freeze(module: Any, state: Mapping[str, Any]) -> Any:
    module.load_state_dict(copy.deepcopy(dict(state)), strict=True)
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    _require(
        not module.training
        and not any(parameter.requires_grad for parameter in module.parameters()),
        "copied network is not frozen in evaluation mode",
    )
    return module


def _networks(sources: CriticSwapSources) -> tuple[SACLearner, dict[str, Any]]:
    view = _factory_view(sources)
    learner_state = sources.base_payload["learner"]
    view.actor = _freeze(view._build_actor(), learner_state["actor"])
    view.reference_actor = _freeze(
        view._build_actor(),
        learner_state["policy_guard"]["reference_actor"],
    )
    view.log_alpha = learner_state["log_alpha"].detach().cpu().clone()
    critics = {
        "pre_live_online": _freeze(view._build_critic(), learner_state["critic"]),
        "post_live_online": _freeze(view._build_critic(), sources.post_live_critic),
        "pre_live_target": _freeze(view._build_critic(), learner_state["target_critic"]),
    }
    _require(
        not any("optimizer" in key for key in vars(view)), "optimizer leaked into factory view"
    )
    return view, critics


def _panel(sources: CriticSwapSources, *, expanded: bool) -> _Panel:
    plan = _draw_plan(sources)
    main = sources.base_payload["replay"]["data"]
    protected = sources.base_payload["protected_success_replay"]["replay"]["data"]
    arrays: list[np.ndarray[Any, Any]] = []
    actions: list[np.ndarray[Any, Any]] = []
    identities: list[dict[str, Any]] = []
    for draw_number, draw in enumerate(plan.rows if expanded else plan.rows[:1]):
        for source, data in (
            ("main", main),
            ("protected", protected),
            (
                "own_lap",
                {
                    "observations": sources.teacher.observations,
                    "actions": sources.teacher.requested_actions,
                },
            ),
        ):
            indices = draw["teacher" if source == "own_lap" else source]
            arrays.append(data["observations"][indices].copy())
            actions.append(data["actions"][indices].copy())
            identities.extend(
                {
                    "source": source,
                    "source_row": int(index),
                    "draw": draw_number,
                    "draw_position": position,
                }
                for position, index in enumerate(indices)
            )
    result = _Panel(np.concatenate(arrays), np.concatenate(actions), tuple(identities))
    _require(result.observations.shape == (3200 if expanded else 64, 106), "panel shape changed")
    _require(result.requested_actions.shape == (len(identities), 3), "requested action panel shape")
    _require(bool(np.isfinite(result.observations).all()), "non-finite observations")
    _require(bool(np.isfinite(result.requested_actions).all()), "non-finite requested actions")
    _require(result.observations.dtype == np.dtype(np.float32), "panel observations not float32")
    _require(result.requested_actions.dtype == np.dtype(np.float32), "panel requests not float32")
    return result


def _full_source_panel_proof(sources: CriticSwapSources) -> dict[str, Any]:
    """Verify the old 1,600/1,600 panels without evaluating extra outcomes."""

    torch = _torch()[0]
    full = _panel(sources, expanded=True)
    update_indices = [
        index
        for index, identity in enumerate(full.row_identities)
        if identity["source"] != "own_lap"
    ]
    own_indices = [
        index
        for index, identity in enumerate(full.row_identities)
        if identity["source"] == "own_lap"
    ]
    update_digest = state_digest(torch.from_numpy(full.observations[update_indices].copy()))
    own_digest = state_digest(torch.from_numpy(full.observations[own_indices].copy()))
    _require(
        update_digest == "cecd4423c0bf3334e7acb40f670b3d7aecda3435cccd4793eb74508166ad35eb",
        "predefined full update panel changed",
    )
    _require(
        own_digest == "cdb822dcda99d549879105f7924c0353078fcbb7839003762a33558bf31c851f",
        "predefined full own-lap panel changed",
    )
    return {
        "update_rows": len(update_indices),
        "own_lap_rows": len(own_indices),
        "update_observations_torch_state_sha256": update_digest,
        "own_lap_observations_torch_state_sha256": own_digest,
        "update_source_row_identities_sha256": state_digest(
            tuple(full.row_identities[index] for index in update_indices)
        ),
        "own_lap_source_row_identities_sha256": state_digest(
            tuple(full.row_identities[index] for index in own_indices)
        ),
        "same_legacy_panel_observation_arrays_and_multiplicities": True,
        "audit_interleaves_per_draw_but_source_panel_hashes_use_legacy_separate_order": True,
    }


def _actor_panel(view: SACLearner, observations: np.ndarray[Any, Any]) -> dict[str, Any]:
    torch = view.torch
    generator = torch.Generator(device="cpu")
    generator.manual_seed(DIAGNOSTIC_PROTOCOL["private_torch_seed"])
    segments: list[dict[str, Any]] = []
    deterministic: list[np.ndarray[Any, Any]] = []
    stochastic: list[np.ndarray[Any, Any]] = []
    for start in range(0, len(observations), 32):
        obs = torch.from_numpy(observations[start : start + 32].copy())
        mean, log_std, logits = view.actor.parameters_for_distribution(obs)
        steer, steer_logp, pedal_probs, pedal_logps = view.actor.steering_sample(
            obs, generator=generator
        )
        expected_requested_logp = steer_logp.reshape(-1) + (pedal_probs * pedal_logps).sum(dim=1)
        reference_kl = float(view._reference_policy_kl(obs).cpu())
        guard = view.policy_guard
        if guard is None:
            raise SteeringQAuditError("reference policy guard missing")
        emergency = reference_kl >= guard.max_reference_kl
        entropy = float(-expected_requested_logp.mean().cpu())
        alpha = float(view.alpha.cpu())
        segments.append(
            {
                "start_row": start,
                "rows": len(obs),
                "reference_kl_current_to_fixed_reference_batch_mean": reference_kl,
                "reference_kl_threshold": guard.max_reference_kl,
                "reference_kl_coefficient": guard.kl_coefficient,
                "weighted_reference_kl": guard.kl_coefficient * reference_kl,
                "reference_kl_per_row": [
                    float(
                        view._reference_policy_kl(
                            obs[index : index + 1],
                        ).cpu()
                    )
                    for index in range(len(obs))
                ],
                "actor_objective_branch": "reference_only"
                if emergency
                else "q_entropy_plus_reference",
                "q_and_requested_entropy_suppressed_by_emergency_branch": emergency,
                "expected_requested_entropy_single_shared_draw": entropy,
                "alpha": alpha,
                "alpha_weighted_requested_entropy_single_shared_draw": alpha * entropy,
                "actor_loss_requested_entropy_term": -alpha * entropy if not emergency else 0.0,
                "requested_steering_log_probability": steer_logp.reshape(-1).cpu().tolist(),
                "pedal_probabilities": pedal_probs.cpu().tolist(),
                "pedal_log_probabilities": pedal_logps.cpu().tolist(),
                "steering_gaussian_mean": mean.reshape(-1).cpu().tolist(),
                "steering_gaussian_log_std": log_std.reshape(-1).cpu().tolist(),
                "pedal_distribution_logits": logits.cpu().tolist(),
            }
        )
        deterministic.append(torch.tanh(mean).reshape(-1).cpu().numpy().copy())
        stochastic.append(steer.reshape(-1).cpu().numpy().copy())
    return {
        "deterministic": np.concatenate(deterministic),
        "stochastic": np.concatenate(stochastic),
        "segments": segments,
        "private_generator_final_state_sha256": state_digest(generator.get_state()),
    }


def _candidate_panel(
    sources: CriticSwapSources,
    panel: _Panel,
    actor: Mapping[str, Any],
    previous_index: int,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    qualifying: set[tuple[str, int]] = set()
    rate, frequency = (
        sources.config.action.steering_rate_limit_per_s,
        sources.config.action.frequency_hz,
    )
    _require(
        sources.config.action.pedal_rate_limit_per_s / frequency >= 1.0,
        "pedal changes may be limited; same-mode labels no longer prove full-action aliases",
    )
    for index, (observation, recorded_action) in enumerate(
        zip(
            panel.observations,
            panel.requested_actions,
            strict=True,
        )
    ):
        previous = float(observation[previous_index])
        candidate = build_steering_candidates(
            previous,
            float(recorded_action[0]),
            float(actor["deterministic"][index]),
            float(actor["stochastic"][index]),
            rate_per_s=rate,
            frequency_hz=frequency,
        )
        # Candidate-major Cartesian order makes each row's identical steering probes
        # available under all four exact independent binary pedal modes.
        requests = np.repeat(candidate.requested, 4)
        projected = np.repeat(candidate.projected, 4)
        modes = np.tile(np.arange(4, dtype=np.int64), len(candidate.requested))
        canonical = np.repeat(candidate.canonical_mask, 4)
        classes = group_steering_aliases(
            previous,
            requests,
            modes,
            rate_per_s=rate,
            frequency_hz=frequency,
            canonical_mask=canonical,
            tolerance=DIAGNOSTIC_PROTOCOL["alias_execution_tolerance"],
            boundary_margin=DIAGNOSTIC_PROTOCOL["alias_boundary_margin"],
        )
        if any(
            group.nontrivial
            and not group.boundary_ambiguous
            and np.ptp(requests[list(group.indices)])
            > DIAGNOSTIC_PROTOCOL["expansion_raw_request_span_threshold"]
            for group in classes
        ):
            identity = panel.row_identities[index]
            qualifying.add((identity["source"], identity["source_row"]))
        rows.append(
            {
                "previous": previous,
                "requests": requests,
                "projected": projected,
                "modes": modes,
                "canonical": canonical,
                "classes": classes,
                "labels": [
                    f"{label}/pedal{mode}" for label in candidate.labels for mode in range(4)
                ],
            }
        )
    return rows, len(qualifying)


def _canonical_ranking(
    classes: tuple[SteeringAliasClass, ...],
    canonical: np.ndarray[Any, Any],
    conservative: np.ndarray[Any, Any],
) -> dict[str, Any]:
    scores: list[tuple[int, int, float]] = []
    for class_index, group in enumerate(classes):
        if group.boundary_ambiguous:
            continue
        selected = [index for index in group.indices if canonical[index]]
        if selected:
            # Multiple canonical probes are explicit duplicates at the same physical
            # request. Select deterministically; never maximize over alias requests.
            index = selected[0]
            scores.append((class_index, index, float(conservative[index])))
    raw_candidate = int(np.argmax(conservative))
    raw_class = next(index for index, group in enumerate(classes) if raw_candidate in group.indices)
    collapsed = max(scores, key=lambda item: (item[2], -item[0])) if scores else None
    genuine_gap = max(
        (
            abs(left[2] - right[2])
            for left in scores
            for right in scores
            if (
                classes[left[0]].pedal_mode != classes[right[0]].pedal_mode
                or abs(classes[left[0]].projected_steering - classes[right[0]].projected_steering)
                > 1e-6
            )
        ),
        default=0.0,
    )
    alias_gap = max(
        (
            float(np.ptp(conservative[list(group.indices)]))
            for group in classes
            if group.nontrivial and not group.boundary_ambiguous
        ),
        default=0.0,
    )
    return {
        "canonical_scored_class_count": len(scores),
        "usable_class_without_canonical_count": sum(
            not group.boundary_ambiguous and not any(canonical[index] for index in group.indices)
            for group in classes
        ),
        "canonical_class_scores": [
            {"class_index": group, "candidate_index": candidate, "conservative_mean": score}
            for group, candidate, score in scores
        ],
        "raw_winner_candidate_index": raw_candidate,
        "raw_winner_class_index": raw_class,
        "raw_winner_boundary_ambiguous": classes[raw_class].boundary_ambiguous,
        "canonical_winner_class_index": collapsed[0] if collapsed else None,
        "canonical_winner_candidate_index": collapsed[1] if collapsed else None,
        "max_genuine_canonical_class_conservative_mean_gap": genuine_gap,
        "max_alias_conservative_mean_spread": alias_gap,
        "max_alias_to_genuine_canonical_gap_ratio": (
            alias_gap / genuine_gap if genuine_gap > 0.0 else None
        ),
        "physical_winner_class_changed_after_canonical_collapse": (
            raw_class != collapsed[0]
            if collapsed is not None and not classes[raw_class].boundary_ambiguous
            else None
        ),
        "canonical_collapse_is_only_a_ranking_sensitivity_not_a_policy_correction": True,
    }


def _forward_rows(
    view: SACLearner,
    critics: Mapping[str, Any],
    panel: _Panel,
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    torch = view.torch
    rows: list[dict[str, Any]] = []
    aggregates: dict[str, list[dict[str, Any]]] = {role: [] for role in critics}
    for index, candidate in enumerate(candidates):
        requests, modes = candidate["requests"], candidate["modes"]
        features = np.concatenate((requests[:, None], np.eye(4, dtype=np.float64)[modes]), axis=1)
        feature_tensor = torch.from_numpy(features.astype(np.float32))
        observation_tensor = torch.from_numpy(panel.observations[index : index + 1].copy()).expand(
            len(requests),
            -1,
        )
        row_critics: dict[str, Any] = {}
        for role, critic in critics.items():
            q1, q2 = critic(observation_tensor, feature_tensor)
            first, second = q1.cpu().numpy().copy(), q2.cpu().numpy().copy()
            _require(
                bool(np.isfinite(first).all() and np.isfinite(second).all()),
                "non-finite critic output",
            )
            summary = summarize_alias_q(candidate["classes"], first, second)
            # Match the actual actor-loss reduction, including float32 mean rounding.
            # Generic quantile spread diagnostics separately use float64 reductions.
            conservative = torch.minimum(q1.mean(dim=-1), q2.mean(dim=-1)).cpu().numpy()
            summary["canonical_ranking"] = _canonical_ranking(
                candidate["classes"],
                candidate["canonical"],
                conservative,
            )
            row_critics[role] = {
                **summary,
                "production_cpu_float32_candidate_conservative_means": conservative.tolist(),
                "q1_quantile_vectors": first.tolist(),
                "q2_quantile_vectors": second.tolist(),
            }
            aggregates[role].append(summary)
        rows.append(
            {
                "panel_row": index,
                "source_identity": panel.row_identities[index],
                "observation_sha256": state_digest(panel.observations[index]),
                "previous_executed_software_steering_float32_reconstruction": candidate["previous"],
                "recorded_requested_action": panel.requested_actions[index].tolist(),
                "candidate_labels": candidate["labels"],
                "candidate_requested_steering": requests.tolist(),
                "candidate_projected_steering": candidate["projected"].tolist(),
                "candidate_pedal_modes": modes.tolist(),
                "candidate_is_canonical": candidate["canonical"].tolist(),
                "critic_features_sha256": state_digest(feature_tensor),
                "critics": row_critics,
            }
        )
    aggregate: dict[str, Any] = {}
    for role, values in aggregates.items():
        gaps = np.asarray([item["max_alias_conservative_mean_spread"] for item in values])
        ratios = [
            item["max_alias_to_genuine_gap_ratio"]
            for item in values
            if item["max_alias_to_genuine_gap_ratio"] is not None
        ]
        rank_changes = [
            item["canonical_ranking"]["physical_winner_class_changed_after_canonical_collapse"]
            for item in values
        ]
        aggregate[role] = {
            "states": len(values),
            "max_alias_conservative_mean_spread": float(gaps.max()),
            "mean_alias_conservative_mean_spread": float(gaps.mean()),
            "median_alias_conservative_mean_spread": float(np.median(gaps)),
            "max_alias_to_genuine_gap_ratio": max(ratios) if ratios else None,
            "canonical_ranking_comparable_states": sum(value is not None for value in rank_changes),
            "physical_winner_class_changes_after_canonical_collapse": sum(
                value is True for value in rank_changes
            ),
            "class_average_winner_class_changes_sensitivity_only": sum(
                bool(item["diagnostic_winner_class_changed"]) for item in values
            ),
            "max_twin_mean_disagreement": max(
                item["twin_mean_disagreement_max"] for item in values
            ),
            "max_alias_q1_quantile_vector_spread": max(
                item["max_alias_q1_quantile_vector_spread"] for item in values
            ),
            "max_alias_q2_quantile_vector_spread": max(
                item["max_alias_q2_quantile_vector_spread"] for item in values
            ),
            "generic_spread_metrics_reduce_float32_cpu_quantiles_in_float64": True,
            "primary_canonical_ranking_uses_production_cpu_float32_minimum_of_twin_means": True,
            "no_bitwise_rocm_equivalence_claim": True,
        }
    return rows, aggregate


def _all_state_sections(payload: Mapping[str, Any]) -> dict[str, str]:
    return {
        **{f"learner/{key}": state_digest(value) for key, value in payload["learner"].items()},
        **{key: state_digest(value) for key, value in payload.items() if key != "learner"},
    }


def _source_diagnostics(
    sources: CriticSwapSources,
    panel: _Panel,
    candidates: list[dict[str, Any]],
    previous_index: int,
    actor: Mapping[str, Any],
    *,
    compact_support_exclusions: bool = False,
) -> dict[str, Any]:
    main = sources.base_payload["replay"]["data"]
    protected = sources.base_payload["protected_success_replay"]["replay"]["data"]
    protected_identities = [
        identity for identity in panel.row_identities if identity["source"] == "protected"
    ]
    protected_rows = np.asarray(
        [identity["source_row"] for identity in protected_identities], dtype=np.int64
    )
    # Explicit one-step links only. Main replay is five-step and is never used
    # to infer the immediately executed software command.
    terminated = protected["terminated"][protected_rows]
    truncated = protected["truncated"][protected_rows]
    valid = ~(terminated | truncated)
    recurrence = raw_one_step_recurrence(
        protected["observations"][protected_rows],
        protected["actions"][protected_rows],
        protected["next_observations"][protected_rows],
        protected["n_steps"][protected_rows],
        previous_steering_index=previous_index,
        rate_per_s=sources.config.action.steering_rate_limit_per_s,
        frequency_hz=sources.config.action.frequency_hz,
        valid_mask=valid,
        exclusion_reasons=[
            "terminal_or_truncated_next_state_not_assumed" if excluded else None
            for excluded in ~valid
        ],
    )
    recurrence["selected_source_identities"] = protected_identities
    reference_observations = np.concatenate(
        (main["observations"], protected["observations"], sources.teacher.observations)
    )
    reference_actions = np.concatenate(
        (main["actions"], protected["actions"], sources.teacher.requested_actions)
    )
    offsets = {
        "main": 0,
        "protected": len(main["observations"]),
        "own_lap": len(main["observations"]) + len(protected["observations"]),
    }
    width = max(len(candidate["requests"]) for candidate in candidates)
    request_matrix = np.zeros((len(candidates), width), dtype=np.float64)
    mode_matrix = np.zeros((len(candidates), width), dtype=np.int64)
    for index, candidate in enumerate(candidates):
        count = len(candidate["requests"])
        request_matrix[index, :count] = candidate["requests"]
        mode_matrix[index, :count] = candidate["modes"]
        request_matrix[index, count:] = candidate["requests"][-1]
        mode_matrix[index, count:] = candidate["modes"][-1]
    support = conditional_action_support(
        reference_observations,
        reference_actions,
        panel.observations,
        request_matrix,
        mode_matrix,
        previous_steering_index=previous_index,
        rate_per_s=sources.config.action.steering_rate_limit_per_s,
        frequency_hz=sources.config.action.frequency_hz,
        query_reference_indices=np.asarray(
            [
                offsets[identity["source"]] + identity["source_row"]
                for identity in panel.row_identities
            ],
            dtype=np.int64,
        ),
        compact_exclusions=compact_support_exclusions,
    )
    support_rows: list[dict[str, Any]] = []
    for index, query in enumerate(support.pop("queries")):
        query["candidates"] = query["candidates"][: len(candidates[index]["requests"])]
        support_rows.append(
            {"panel_row": index, "source_identity": panel.row_identities[index], "query": query}
        )
    gaussian_mean = np.asarray(
        [value for segment in actor["segments"] for value in segment["steering_gaussian_mean"]],
        dtype=np.float64,
    )
    gaussian_log_std = np.asarray(
        [value for segment in actor["segments"] for value in segment["steering_gaussian_log_std"]],
        dtype=np.float64,
    )
    clipping: dict[str, Any] = {}
    for name, candidate_index in (
        ("recorded_requested", 0),
        ("actor_deterministic", 4),
        ("actor_shared_stochastic", 8),
    ):
        clipped = [
            bool(abs(row["requests"][candidate_index] - row["projected"][candidate_index]) > 1e-6)
            for row in candidates
        ]
        clipping[name] = {
            "rows": len(clipped),
            "rate_clipped_rows": sum(clipped),
            "rate_clipped_fraction": sum(clipped) / len(clipped),
        }
    return {
        "actual_selected_panel_request_clipping": clipping,
        "constructed_alias_tail_probe_coverage_is_not_actor_clipping_prevalence": True,
        "analytic_requested_steering_projection_mass": gaussian_steering_projection_mass(
            panel.observations[:, previous_index],
            gaussian_mean,
            gaussian_log_std,
            rate_per_s=sources.config.action.steering_rate_limit_per_s,
            frequency_hz=sources.config.action.frequency_hz,
        ),
        "selected_protected_raw_one_step_recurrence": recurrence,
        "main_five_step_next_observations_never_used_for_immediate_recurrence": True,
        "own_lap_adjacent_row_recurrence_not_assumed": True,
        "conditional_support": {
            "kind": "same_pedal_full_normalized_state_nearest_neighbor_heuristic",
            "reference_rows": len(reference_observations),
            "reference_source_offsets": offsets,
            "reference_source_rows": {
                "main": len(main["observations"]),
                "protected": len(protected["observations"]),
                "own_lap": len(sources.teacher.observations),
            },
            "reference_observations_sha256": state_digest(reference_observations),
            "reference_requested_actions_sha256": state_digest(reference_actions),
            "references_overlap_and_repeated_historical_rows_are_not_new_evidence": True,
            "exact_duplicate_query_states_and_self_are_excluded": True,
            "same_pedal_modes_only": True,
            "neighbors_and_candidates_projected_at_query_previous_steering": True,
            "not_counterfactual_ground_truth_or_confidence": True,
            "shared_source_metadata": support,
            "internal_ragged_candidate_padding_repeats_last_probe_then_is_discarded": True,
            "rows": support_rows,
        },
    }


def _post_payload(sources: CriticSwapSources) -> dict[str, Any]:
    bundle = load_migration_bundle(
        sources.bundle_path,
        expected_parent_sha256=SOURCE_BUNDLE_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    loaded = load_distributed_evaluation_checkpoint(
        sources.post_checkpoint_path,
        expected_checkpoint_sha256=POST_CHECKPOINT_SHA256,
        config=sources.config,
        bundle=bundle,
        bundle_path=sources.bundle_path,
        expected_parent_sha256=SOURCE_BUNDLE_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
        run_id=RUN_ID,
        lineage_id=TARGET_LINEAGE_ID,
    )
    return loaded.payload


def _immutable_files(paths: tuple[Path, ...]) -> dict[str, dict[str, Any]]:
    return {
        str(path.resolve()): {
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in paths
    }


def run_pinned_steering_q_audit(
    *,
    repo_root: Path,
    config_path: Path,
    bundle_path: Path,
    post_checkpoint_path: Path,
    compact_support_exclusions: bool = False,
) -> dict[str, Any]:
    """Perform only copied-network forwards on strictly pinned historical panels."""

    with _preserved_forward_context() as tripwires:
        sources = load_critic_swap_sources(
            repo_root=repo_root,
            config_path=config_path,
            bundle_path=bundle_path,
            post_checkpoint_path=post_checkpoint_path,
        )
        _verify_source_files(sources)
        _verify_teacher(sources.teacher)
        _require(
            _base_component_digests(sources.base_payload) == BASE_COMPONENT_DIGESTS,
            "base component preservation admission failed",
        )
        _require(
            state_digest(sources.base_payload) == BASE_PAYLOAD_SHA256, "base payload pin changed"
        )
        _require(
            sources.config.replay.action_semantics == "requested_command_v2",
            "requested-command replay semantics changed",
        )
        _require(
            sources.config.action.steering_rate_limit_per_s == 8.0
            and sources.config.action.frequency_hz == 20.0,
            "source execution rate changed",
        )
        centerline_path = repo_root / sources.config.progress.centerline_path
        files = (
            config_path,
            bundle_path,
            post_checkpoint_path,
            repo_root / EVENTS_RELATIVE_PATH,
            centerline_path,
        )
        files_before = _immutable_files(files)
        _require(
            files_before[str((repo_root / EVENTS_RELATIVE_PATH).resolve())]["sha256"]
            == EVENTS_SHA256,
            "verified own-gameplay events changed",
        )
        names = ObservationBuilder(
            sources.config.observation, Centerline.from_csv(centerline_path)
        ).spec.names
        _require(
            len(names) == 106 and names.count("now/previous_steering") == 1,
            "previous executed software steering observation is ambiguous",
        )
        previous_index = names.index("now/previous_steering")
        post_payload = _post_payload(sources)
        base_before = state_digest(sources.base_payload)
        post_before = state_digest(post_payload)
        base_sections_before = _all_state_sections(sources.base_payload)
        post_sections_before = _all_state_sections(post_payload)
        full_source_panel_proof = _full_source_panel_proof(sources)
        view, critics = _networks(sources)
        network_modules = {"actor": view.actor, "reference_actor": view.reference_actor, **critics}
        networks_before = {
            key: state_digest(module.state_dict()) for key, module in network_modules.items()
        }
        copied_log_alpha_before = state_digest(view.log_alpha)
        initial_panel = _panel(sources, expanded=False)
        initial_actor = _actor_panel(view, initial_panel.observations)
        initial_candidates, initial_alias_unique = _candidate_panel(
            sources,
            initial_panel,
            initial_actor,
            previous_index,
        )
        expanded = (
            initial_alias_unique
            < DIAGNOSTIC_PROTOCOL["expansion_only_if_unique_nontrivial_alias_states_below"]
        )
        if expanded:
            panel = _panel(sources, expanded=True)
            actor_panel = _actor_panel(view, panel.observations)
            candidates, alias_unique = _candidate_panel(sources, panel, actor_panel, previous_index)
        else:
            panel, actor_panel, candidates, alias_unique = (
                initial_panel,
                initial_actor,
                initial_candidates,
                initial_alias_unique,
            )
        rows, aggregate = _forward_rows(view, critics, panel, candidates)
        source_diagnostics = _source_diagnostics(
            sources, panel, candidates, previous_index, actor_panel,
            compact_support_exclusions=compact_support_exclusions,
        )
        networks_after = {
            key: state_digest(module.state_dict()) for key, module in network_modules.items()
        }
        _require(networks_after == networks_before, "copied forward-only network mutated")
        _require(
            state_digest(view.log_alpha) == copied_log_alpha_before,
            "copied log-alpha tensor mutated",
        )
        _require(
            all(
                not module.training
                and not any(parameter.requires_grad for parameter in module.parameters())
                for module in network_modules.values()
            ),
            "copied network left frozen evaluation mode",
        )
        _require(
            _immutable_files(files) == files_before, "immutable input file changed during audit"
        )
        _verify_source_files(sources)
        _verify_teacher(sources.teacher)
        _require(state_digest(sources.base_payload) == base_before, "base payload mutated")
        _require(state_digest(post_payload) == post_before, "full diagnostic donor payload mutated")
        _require(
            _all_state_sections(sources.base_payload) == base_sections_before,
            "base state section mutated",
        )
        _require(
            _all_state_sections(post_payload) == post_sections_before, "donor state section mutated"
        )
        _require(
            state_digest(sources.post_live_critic) == SOURCE_PINS["post_live_critic_sha256"],
            "post-live critic extraction mutated",
        )
        report = {
            "schema_version": 1,
            "kind": "tmrl_requested_steering_q_alias_audit_v1",
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
            "performance_improvement_claim": False,
            "training_authorized": False,
            "diagnostic_protocol": copy.deepcopy(DIAGNOSTIC_PROTOCOL),
            "source_pins": copy.deepcopy(SOURCE_PINS),
            "source_files_before_and_after_identical": files_before,
            "panel": {
                "rows": len(panel.observations),
                "expanded": expanded,
                "initial_unique_nontrivial_alias_states": initial_alias_unique,
                "selected_unique_nontrivial_alias_states": alias_unique,
                "observations_sha256": state_digest(panel.observations),
                "recorded_requested_actions_sha256": state_digest(panel.requested_actions),
                "row_identities_sha256": state_digest(panel.row_identities),
                "row_identities": list(panel.row_identities),
                "private_numpy_plan_sha256": state_digest(
                    {
                        "rows": _draw_plan(sources).rows,
                        "numpy_final": _draw_plan(sources).numpy_final_state,
                    }
                ),
                "historical_pilot_full_joint_draws_sha256_not_this_forward_audit_draws": (
                    EXPECTED_PRIVATE_DRAWS_SHA256
                ),
                "full_predefined_source_panels": full_source_panel_proof,
                "previous_steering_index": previous_index,
                "previous_steering_name": names[previous_index],
                "source_observations_are_float32_native_software_steering_was_float64": True,
                "projection_uses_reconstructed_float64_from_float32_previous_steering": True,
                "seen_training_and_own_lap_not_held_out": True,
                "historical_own_lap_scheduling_exception_not_hidden": True,
            },
            "actor_diagnostics": {
                "segments": actor_panel["segments"],
                "deterministic_requested_steering_sha256": state_digest(
                    actor_panel["deterministic"]
                ),
                "shared_stochastic_requested_steering_sha256": state_digest(
                    actor_panel["stochastic"]
                ),
                "private_generator_final_state_sha256": actor_panel[
                    "private_generator_final_state_sha256"
                ],
                "requested_entropy_is_not_clipped_executed_entropy": True,
                "reference_kl_is_not_one_update_step_kl": True,
            },
            "critic_aggregate": aggregate,
            "states": rows,
            "source_diagnostics": source_diagnostics,
            "preservation_proof": {
                "base_payload_before_sha256": base_before,
                "base_payload_after_sha256": state_digest(sources.base_payload),
                "full_donor_payload_before_sha256": post_before,
                "full_donor_payload_after_sha256": state_digest(post_payload),
                "base_all_sections_before_and_after": base_sections_before,
                "donor_all_sections_before_and_after": post_sections_before,
                "base_components_before_and_after": BASE_COMPONENT_DIGESTS,
                "copied_networks_before_and_after": networks_before,
                "copied_log_alpha_before_and_after_sha256": copied_log_alpha_before,
                **tripwires,
                "optimizer_steps": 0,
                "replay_writes": 0,
                "live_interfaces_created": 0,
                "global_rng_threads_and_grad_restored_on_exit": True,
            },
            "limitations": [
                "Same-state aliases use float32 replay previous steering, "
                "not native event double precision.",
                "The panel is seen-training evidence, not new current-policy "
                "visitation or a held-out driving benchmark.",
                "Static Q alias disagreement does not prove its unique cause "
                "or actual counterfactual lap returns.",
                "Requested-action entropy is not executed-action entropy; "
                "clipping creates boundary atoms.",
                "No checkpoint, actor, critic, optimizer, replay, lineage, "
                "or production schedule is modified.",
            ],
        }
    return report


def save_audit_exclusive(report: Mapping[str, Any], path: Path) -> str:
    """Persist immutable diagnostic JSON only; never overwrite historical evidence."""

    import json

    encoded = (json.dumps(dict(report), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise OSError("short Q alias audit write; partial evidence retained")
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(encoded).hexdigest()
    _require(file_sha256(path) == digest, "persisted Q alias report differs from exact bytes")
    return digest
