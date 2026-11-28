"""Quarantined fresh projected critics with a modest terminal-rehearsal objective.

The treatment changes critic sampling/weighting, not policy or production replay.
Pinned replay custody is not fabricated per-row event authentication. Only the
separately verified own lap has that stronger proof. Content deduplication retains
all source coordinates and deliberately does not assert episode/occurrence identity.
Raw one-step absorbing targets are stored immediate rewards; multi-step terminal
targets are recorded behavior aggregates, never current-policy Monte Carlo truth.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun import offline_critic_swap_pilot as swap
from tmrl_speedrun import offline_projected_critic_calibration as phase01
from tmrl_speedrun import offline_projected_critic_extended_calibration as extended
from tmrl_speedrun.algorithms.sac import SACLearner, _torch, quantile_huber_loss
from tmrl_speedrun.config import config_summary
from tmrl_speedrun.critic_terminal_diagnostics import terminal_quantile_diagnostics
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.offline_critic_calibration import _batch
from tmrl_speedrun.offline_critic_swap_pilot import SOURCE_PINS, CriticSwapSources
from tmrl_speedrun.offline_steering_q_audit import _all_state_sections, _immutable_files
from tmrl_speedrun.own_fast_lap_teacher import EVENTS_RELATIVE_PATH, EVENTS_SHA256
from tmrl_speedrun.projected_critic import (
    CriticActionProjectionSpec,
    create_projected_action_critic,
    load_projected_critic_state,
)
from tmrl_speedrun.replay import ReplayBatch, concatenate_replay_batches

PARENT_REPORT_SHA256 = "b46c5790260829278afdc216a277b7f4055055a7173c095cda1ff810f8ea3896"
TOTAL_UPDATES = 5000
ROLES = ("ordinary_control", "terminal_rehearsal")
REPORT_KIND = "tmrl_paired_terminal_rehearsal_calibration_report_v1"
ARTIFACT_KIND = "tmrl_paired_terminal_rehearsal_diagnostic_tensors_v1"
REHEARSAL_PROTOCOL: dict[str, Any] = {
    "kind": "tmrl_paired_terminal_rehearsal_calibration_protocol_v1",
    "critic_updates_per_arm": TOTAL_UPDATES,
    "snapshots": [0, 500, 1000, 2000, 5000],
    "parent_extended_report_sha256": PARENT_REPORT_SHA256,
    "parent_critic_or_adam_state_used_for_initialization": False,
    "fresh_identical_online_and_target_weights": True,
    "fresh_identical_critic_adam": True,
    "fresh_projected_initial_states_equal_parent_snapshot0": True,
    "both_critics_use_native_projected_steering": True,
    "only_causal_difference": "ordinary_qr_huber_vs_0.9_base_plus_0.1_terminal_qr_huber",
    "base_sampling": "legacy_row_uniform_28_main_4_raw1step_protected",
    "main_batch": 28,
    "protected_batch": 4,
    "auxiliary_terminal_batch": 4,
    "treatment_base_weight": 0.9,
    "treatment_terminal_weight": 0.1,
    "auxiliary_sampling": "uniform_with_replacement_over_exact_content_deduplicated_raw1_terminals",
    "extra_anchor_rows_change_total_critic_sampling_objective": True,
    "unbiased_production_replay_objective_claim": False,
    "anchor_eligibility": "terminated_true_and_explicit_n_steps_1_no_success_or_reward_filter",
    "anchor_custody": "pinned_admitted_replay_not_generic_per_row_event_authentication",
    "deduplication": (
        "all_eight_typed_one_row_arrays_only_float_signed_zero_normalized_on_copies_v1"
    ),
    "deduplication_is_episode_or_occurrence_identity": False,
    "source_action_semantics": "requested_command_v2",
    "source_steering_rate_per_s": 8.0,
    "source_frequency_hz": 20.0,
    "previous_steering_observation": "now/previous_steering",
    "previous_steering_index": 103,
    "private_init_seed": phase01.DIAGNOSTIC_PROTOCOL["private_init_seed"],
    "private_main_seed": 2026100912,
    "private_protected_seed": 2026100913,
    "private_target_seed": 2026100914,
    "private_diagnostic_seed": phase01.DIAGNOSTIC_PROTOCOL["private_diagnostic_seed"],
    "private_anchor_seed": 2026100931,
    "base_target_draws_identical_each_update": True,
    "one_combined_backward_adam_and_polyak_per_update": True,
    "hidden_sizes": [64, 64],
    "num_quantiles": 32,
    "critic_lr": 0.0003,
    "gamma": 0.999,
    "tau": 0.005,
    "quantile_huber_kappa": 1.0,
    "actor_updates": 0,
    "temperature_updates": 0,
    "production_schedule_advanced": False,
    "device": "cpu",
    "max_absolute_q_quantile": 1000.0,
    "full_update_panel_rows": 1600,
    "fixed_reference": "each_snapshot_frozen_control_target_common_private_draws_nonterminal_rows",
    "fixed_reference_is_current_policy_value_truth": False,
    "moving_target_residual_is_self_consistency_only": True,
    "terminal_target": "explicit_stored_raw1_reward_no_bootstrap_or_entropy",
    "nstep_terminal_target": "explicit_stored_behavior_aggregate_not_current_policy_truth",
    "terminal_each_row_twin_mean_abs_error_limit": 5.0,
    "terminal_each_twin_individual_quantile_absolute_error_limit": 10.0,
    "fixed_terminal_twin_mean_absolute_error_p90_limit": 5.0,
    "fixed_terminal_twin_mean_absolute_error_max_limit": 10.0,
    "comparability_relative_limit": 1.05,
    "comparability_absolute_slack": 0.01,
    "seen_training_and_own_lap_panels_not_held_out": True,
    "mc_supervision": False,
    "actor_pilot_authorized_by_this_protocol": False,
    "automatic_extension_or_actor_pilot": False,
    "promotable": False,
    "resume_eligible": False,
}
_FIELDS = (
    "observations",
    "actions",
    "rewards",
    "next_observations",
    "terminated",
    "truncated",
    "reward_components",
    "n_steps",
)
_ARM_KEYS = {"critic", "target_critic", "critic_optimizer"}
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
    "parent_extended_report_sha256",
    "terminal_pool_provenance",
    "private_anchor_draws_stream_sha256",
    "update_cadence",
    "arms",
    "integrity_sha256",
}


class TerminalRehearsalCalibrationError(ValueError):
    """Pinned custody, matched updates or quarantine failed closed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TerminalRehearsalCalibrationError(message)


def _load_parent(path: Path) -> tuple[dict[str, Any], bytes]:
    encoded = path.read_bytes()
    _require(hashlib.sha256(encoded).hexdigest() == PARENT_REPORT_SHA256, "parent SHA differs")
    value = json.loads(
        encoded, object_pairs_hook=extended._pairs, parse_constant=extended._invalid_constant
    )
    phase01._finite(value)
    _require(
        isinstance(value, dict)
        and type(value.get("schema_version")) is int
        and value["schema_version"] == 1
        and value.get("kind") == extended.REPORT_KIND
        and value.get("diagnostic_only") is True
        and all(
            value.get(k) is False
            for k in (
                "promotable",
                "resume_eligible",
                "performance_improvement_claim",
                "training_authorized",
            )
        )
        and all(
            type(value.get(k)) is int and value[k] == 0
            for k in ("actor_updates", "temperature_updates")
        )
        and type(value.get("critic_updates_per_arm")) is int
        and value["critic_updates_per_arm"] == extended.TOTAL_UPDATES,
        "parent report scope/dose differs",
    )
    _require(
        state_digest(value.get("source_pins")) == state_digest(SOURCE_PINS)
        and state_digest(value.get("diagnostic_protocol"))
        == state_digest(extended.EXTENDED_PROTOCOL),
        "parent source/protocol differs",
    )
    return value, encoded


def _fresh_pair(
    sources: CriticSwapSources, spec: CriticActionProjectionSpec
) -> dict[str, SACLearner]:
    pair = phase01._fresh_pair(sources, spec)
    control = pair["raw_control"]
    # Wrapping by reference preserves the exact online parameter objects owned by
    # the already-fresh Adam. No third optimizer or reinterpreted donor weights.
    control.critic = create_projected_action_critic(control.critic, spec)
    control.target_critic = create_projected_action_critic(control.target_critic, spec)
    arms = {ROLES[0]: control, ROLES[1]: pair["projected_treatment"]}
    for view in arms.values():
        if view.reference_actor is None:
            raise TerminalRehearsalCalibrationError("frozen reference actor missing")
        owned = [p for group in view.critic_optimizer.param_groups for p in group["params"]]
        online = list(view.critic.parameters())
        _require(
            len(owned) == len(online) and all(a is b for a, b in zip(owned, online, strict=True)),
            "Adam does not own exact projected online parameters",
        )
        forbidden = {
            id(p)
            for module in (view.target_critic, view.actor, view.reference_actor)
            for p in module.parameters()
        }
        _require(not any(id(p) in forbidden for p in owned), "Adam owns frozen parameters")
    for key in _ARM_KEYS:
        _require(
            state_digest(getattr(arms[ROLES[0]], key).state_dict())
            == state_digest(getattr(arms[ROLES[1]], key).state_dict()),
            f"fresh paired {key} differs",
        )
    return arms


def _terminal_pool(
    main: dict[str, Any], protected: dict[str, Any]
) -> tuple[ReplayBatch, ReplayBatch, dict[str, Any]]:
    """Exact content classes, not authenticated event/episode identifiers."""
    classes: dict[str, dict[str, Any]] = {}
    retained: list[ReplayBatch] = []
    raw_positions: list[int] = []
    counts: dict[str, dict[str, int]] = {}
    for source, data in (("main", main), ("protected", protected)):
        flags = data["terminated"]
        horizon = data["n_steps"]
        _require(
            isinstance(flags, np.ndarray)
            and flags.ndim == 1
            and isinstance(horizon, np.ndarray)
            and horizon.shape == flags.shape
            and horizon.dtype == np.dtype(np.uint8)
            and bool(((flags == 0) | (flags == 1)).all())
            and bool(((horizon >= 1) & (horizon <= 5)).all()),
            "terminal pool flags/horizons invalid",
        )
        counts[source] = {
            "all_rows": len(flags),
            "terminal_raw1_rows": 0,
            "terminal_aggregated_nstep_rows": 0,
            "nonterminal_rows": 0,
        }
        for index in range(len(flags)):
            if not bool(flags[index]):
                counts[source]["nonterminal_rows"] += 1
                continue
            _require(
                not bool(data["truncated"][index]),
                "terminated and truncated source row is ambiguous",
            )
            raw = int(horizon[index]) == 1
            counts[source]["terminal_raw1_rows" if raw else "terminal_aggregated_nstep_rows"] += 1
            # _batch intentionally casts flags for learner tensors. Identity must
            # instead preserve the ORIGINAL source dtype and one-row shape.
            original: dict[str, Any] = {key: data[key][index : index + 1].copy() for key in _FIELDS}
            _require(
                all(
                    isinstance(value, np.ndarray) and bool(np.isfinite(value).all())
                    for value in original.values()
                ),
                "non-finite terminal pool content",
            )
            one = ReplayBatch(**original)
            normalized = {key: value.copy() for key, value in original.items()}
            for value in normalized.values():
                if np.issubdtype(value.dtype, np.floating):
                    value[value == 0] = 0
            content = state_digest(
                {"kind": "tmrl_typed_terminal_numeric_content_signed_zero_v1", "arrays": normalized}
            )
            origin = {
                "source": source,
                "row_index": index,
                "original_byte_content_sha256": state_digest(original),
            }
            if content in classes:
                previous = retained[classes[content]["full_pool_position"]]
                _require(
                    all(
                        getattr(previous, key).dtype == original[key].dtype
                        and getattr(previous, key).shape == original[key].shape
                        and np.array_equal(getattr(previous, key), original[key])
                        for key in _FIELDS
                    ),
                    "content digest collision or nonequivalent arrays",
                )
                classes[content]["source_coordinates"].append(origin)
                continue
            position = len(retained)
            retained.append(one)
            if raw:
                raw_positions.append(position)
            classes[content] = {
                "content_sha256": content,
                "canonical_source_coordinate": origin,
                "source_coordinates": [origin],
                "n_steps": int(horizon[index]),
                "full_pool_position": position,
                "terminated": True,
                "truncated": bool(one.truncated[0]),
                "generic_row_individually_event_authenticated": False,
            }
    _require(bool(raw_positions), "no pinned-custody raw1 terminal anchors")
    full = concatenate_replay_batches(*retained)
    anchors = _select(full, np.array(raw_positions, dtype=np.int64))
    provenance = {
        "kind": "tmrl_typed_terminal_numeric_content_signed_zero_pool_custody_v1",
        "source_pins": copy.deepcopy(SOURCE_PINS),
        "source_counts_before_content_deduplication": counts,
        "content_classes": list(classes.values()),
        "unique_all_terminal_rows": len(retained),
        "unique_raw1_terminal_anchors": len(raw_positions),
        "unique_aggregated_nstep_terminal_rows": len(retained) - len(raw_positions),
        "duplicate_content_rows_collapsed": sum(
            len(c["source_coordinates"]) - 1 for c in classes.values()
        ),
        "raw1_pool_positions_in_full_terminal_pool": raw_positions,
        "full_terminal_arrays_sha256": state_digest(asdict(full)),
        "raw1_anchor_arrays_sha256": state_digest(asdict(anchors)),
        "content_dedup_preserves_all_original_array_dtype_shape": True,
        "only_float_signed_zero_normalized_on_private_identity_copies": True,
        "original_byte_hashes_arrays_and_historical_hashes_unchanged": True,
        "content_equivalence_not_episode_or_occurrence_identity": True,
        "no_success_reward_or_truncation_filter": True,
        "generic_row_episode_ids_or_transition_hashes_available": False,
        "custody_not_individual_event_authentication": True,
    }
    provenance["integrity_sha256"] = state_digest(provenance)
    return anchors, full, provenance


def _select(batch: ReplayBatch, indices: Any) -> ReplayBatch:
    fields: dict[str, Any] = {
        key: None if getattr(batch, key) is None else getattr(batch, key)[indices].copy()
        for key in _FIELDS
    }
    return ReplayBatch(**fields)


def _terminal_loss(view: SACLearner, anchors: ReplayBatch) -> Any:
    _require(
        len(anchors.rewards) == REHEARSAL_PROTOCOL["auxiliary_terminal_batch"]
        and anchors.n_steps is not None
        and bool((anchors.n_steps == 1).all())
        and bool(anchors.terminated.astype(np.bool_).all()),
        "auxiliary rows must be exactly four raw1 absorbing terminal anchors",
    )
    torch = view.torch
    obs = torch.from_numpy(anchors.observations.copy())
    actions = torch.from_numpy(anchors.actions.copy())
    q1, q2 = view.critic(obs, view._env_actions_to_critic_features(actions))
    targets = torch.from_numpy(anchors.rewards.copy()).unsqueeze(1).detach()
    phase01._finite((q1, q2, targets))
    return quantile_huber_loss(
        q1, targets, view.quantile_fractions, kappa=view.config.quantile_huber_kappa
    ) + quantile_huber_loss(
        q2, targets, view.quantile_fractions, kappa=view.config.quantile_huber_kappa
    )


def _update(
    view: SACLearner,
    batch: ReplayBatch,
    anchors: ReplayBatch,
    *,
    generator: Any,
    rehearsal: bool,
) -> dict[str, float]:
    # Exactly one base terms pass and target draw sequence for each arm.
    _, q1, q2, targets, base_loss = view._qrsac_critic_terms(batch, generator=generator)
    auxiliary = _terminal_loss(view, anchors) if rehearsal else None
    combined = (
        base_loss
        if auxiliary is None
        else (
            REHEARSAL_PROTOCOL["treatment_base_weight"] * base_loss
            + REHEARSAL_PROTOCOL["treatment_terminal_weight"] * auxiliary
        )
    )
    phase01._finite((base_loss, auxiliary, combined))
    norm = view._qrsac_critic_optimizer_step(combined)
    view._polyak_update_critic()
    return {
        "critic_loss": float(combined.detach().cpu()),
        "base_critic_loss": float(base_loss.detach().cpu()),
        "auxiliary_terminal_loss": 0.0 if auxiliary is None else float(auxiliary.detach().cpu()),
        "q_mean": float(view.torch.minimum(q1.mean(-1), q2.mean(-1)).mean().detach().cpu()),
        "target_q_mean": float(targets.mean().detach().cpu()),
        "critic_gradient_norm": float(view.torch.as_tensor(norm).detach().cpu()),
    }


def _reference_targets(view: SACLearner, fixed: ReplayBatch) -> dict[str, Any]:
    torch = view.torch
    generator = torch.Generator(device="cpu").manual_seed(
        REHEARSAL_PROTOCOL["private_diagnostic_seed"]
    )
    targets = []
    target_digest = state_digest(view.target_critic.state_dict())
    with torch.no_grad():
        for start in range(0, len(fixed.rewards), 32):
            segment = _select(fixed, slice(start, start + 32))
            _, q1, q2, target, _ = view._qrsac_critic_terms(segment, generator=generator)
            phase01._finite((q1, q2, target))
            _require(
                max(float(v.abs().max()) for v in (q1, q2, target)) <= 1000,
                "common reference quantile exceeds bound",
            )
            targets.append(target.cpu().numpy().copy())
    values = np.concatenate(targets)
    return {
        "targets": values,
        "sha256": state_digest(values),
        "common_control_target_critic_sha256": target_digest,
        "private_generator_final_sha256": state_digest(generator.get_state()),
        "nonterminal_rows": int((~fixed.terminated.astype(np.bool_)).sum()),
        "common_reference_not_current_policy_value_truth": True,
    }


def _fixed_reference_diagnostics(
    view: SACLearner, fixed: ReplayBatch, reference: Mapping[str, Any]
) -> dict[str, Any]:
    _require(
        state_digest(reference["targets"]) == reference["sha256"], "frozen target panel changed"
    )
    mask = ~fixed.terminated.astype(np.bool_)
    _require(bool(mask.any()), "common reference nonterminal panel empty")
    batch = _select(fixed, mask)
    target_values = reference["targets"][mask]
    torch = view.torch
    errors, losses = [], []
    maximum = 0.0
    with torch.no_grad():
        for start in range(0, len(batch.rewards), 32):
            obs = torch.from_numpy(batch.observations[start : start + 32].copy())
            actions = torch.from_numpy(batch.actions[start : start + 32].copy())
            q1, q2 = view.critic(obs, view._env_actions_to_critic_features(actions))
            target = torch.from_numpy(target_values[start : start + 32].copy())
            phase01._finite((q1, q2, target))
            maximum = max(maximum, *[float(v.abs().max()) for v in (q1, q2, target)])
            loss = quantile_huber_loss(
                q1, target, view.quantile_fractions, kappa=view.config.quantile_huber_kappa
            ) + quantile_huber_loss(
                q2, target, view.quantile_fractions, kappa=view.config.quantile_huber_kappa
            )
            losses.append((float(loss), len(obs)))
            errors.append(
                torch.stack((q1.mean(-1) - target.mean(-1), q2.mean(-1) - target.mean(-1)))
                .cpu()
                .numpy()
            )
    error = np.concatenate(errors, axis=1).astype(np.float64)
    _require(maximum <= 1000, "fixed reference online/target probe exceeds bound")
    _require(batch.n_steps is not None, "fixed reference horizons absent")
    strata = {}
    for horizon in range(1, 6):
        selected = error[:, batch.n_steps == horizon]
        strata[str(horizon)] = {
            "rows": selected.shape[1],
            "absolute_td_mean": None if selected.size == 0 else float(np.abs(selected).mean()),
            "absolute_td_max": None if selected.size == 0 else float(np.abs(selected).max()),
        }
    return {
        "rows": len(batch.rewards),
        "common_frozen_targets_sha256": reference["sha256"],
        "quantile_huber_loss": sum(loss * rows for loss, rows in losses) / len(batch.rewards),
        "signed_td_mean": float(error.mean()),
        "absolute_td_mean": float(np.abs(error).mean()),
        "absolute_td_p90": float(np.percentile(np.abs(error), 90)),
        "absolute_td_max": float(np.abs(error).max()),
        "max_absolute_quantile": maximum,
        "nonterminal_only": True,
        "engineering_drift_not_value_or_policy_truth": True,
        "explicit_horizon_strata": strata,
    }


def _terminal_diagnostics(view: SACLearner, pool: ReplayBatch) -> dict[str, Any]:
    torch = view.torch
    one, two = [], []
    maximum = 0.0
    with torch.no_grad():
        for start in range(0, len(pool.rewards), 32):
            obs = torch.from_numpy(pool.observations[start : start + 32].copy())
            actions = torch.from_numpy(pool.actions[start : start + 32].copy())
            features = view._env_actions_to_critic_features(actions)
            q1, q2 = view.critic(obs, features)
            t1, t2 = view.target_critic(obs, features)
            phase01._finite((q1, q2, t1, t2))
            maximum = max(maximum, *[float(v.abs().max()) for v in (q1, q2, t1, t2)])
            one.append(q1.cpu().numpy().copy())
            two.append(q2.cpu().numpy().copy())
    _require(maximum <= 1000, "terminal online/target probe exceeds bound")
    q1, q2 = np.concatenate(one), np.concatenate(two)

    def subset(mask: Any) -> dict[str, Any]:
        return terminal_quantile_diagnostics(
            rewards=pool.rewards[mask],
            terminated=pool.terminated[mask].astype(np.bool_),
            q1=q1[mask],
            q2=q2[mask],
        )

    if pool.n_steps is None:
        raise TerminalRehearsalCalibrationError("terminal pool horizons missing")
    return {
        "all_content_unique_terminal_rows": subset(np.ones(len(pool.rewards), dtype=np.bool_)),
        "raw_one_step_terminal_rows": subset(pool.n_steps == 1),
        "aggregated_nstep_terminal_rows": subset(pool.n_steps > 1),
        "explicit_horizon_strata": {str(n): subset(pool.n_steps == n) for n in range(1, 6)},
        "max_absolute_online_or_target_quantile": maximum,
        "raw1_no_bootstrap_or_entropy": True,
        "aggregated_nstep_behavior_intermediate_actions_not_current_policy_truth": True,
    }


def _snapshot(
    arms: Mapping[str, SACLearner],
    fixed: ReplayBatch,
    pool: ReplayBatch,
    own_finish: ReplayBatch,
    update: int,
) -> dict[str, Any]:
    common = copy.copy(arms[ROLES[0]])
    common.target_critic = copy.deepcopy(arms[ROLES[0]].target_critic).eval()
    for parameter in common.target_critic.parameters():
        parameter.requires_grad_(False)
    reference = _reference_targets(common, fixed)
    rows: dict[str, Any] = {}
    for role, view in arms.items():
        rows[role] = {
            **extended._arm_digests(view),
            "optimizer_parameter_steps": phase01._optimizer_steps(view, update),
            "bellman": phase01._bellman_diagnostics(view, fixed),
            "fixed_reference_nonterminal": _fixed_reference_diagnostics(view, fixed, reference),
            "terminal_calibration": extended._terminal_snapshot(view, fixed, own_finish),
            "full_terminal_pool": _terminal_diagnostics(view, pool),
        }
        _require(
            rows[role]["bellman"]["max_absolute_q_or_target_quantile"] <= 1000,
            "moving Bellman quantile exceeds bound",
        )
    _require(
        rows[ROLES[0]]["bellman"]["private_generator_final_sha256"]
        == rows[ROLES[1]]["bellman"]["private_generator_final_sha256"],
        "diagnostic target draws differ",
    )
    return {
        "critic_updates_per_arm": update,
        "arms": rows,
        "common_frozen_control_target_reference": {
            k: v for k, v in reference.items() if k != "targets"
        },
    }


def _twin_terminal_checks(diagnostic: Mapping[str, Any]) -> dict[str, bool]:
    if diagnostic["terminal_rows"] == 0 or diagnostic["metrics"] is None:
        return {"q1": False, "q2": False}
    metrics = diagnostic["metrics"]
    return {
        twin: metrics["mean_td_errors"][twin]["absolute_max"]
        <= REHEARSAL_PROTOCOL["terminal_each_row_twin_mean_abs_error_limit"]
        and metrics["individual_quantile_errors"][twin]["absolute_max"]
        <= REHEARSAL_PROTOCOL["terminal_each_twin_individual_quantile_absolute_error_limit"]
        for twin in ("q1", "q2")
    }


def _gates(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    final = snapshots[-1]
    terminal: dict[str, Any] = {}
    for role in ROLES:
        arm = final["arms"][role]
        tc = arm["terminal_calibration"]
        own = _twin_terminal_checks(tc["verified_own_lap_finish_row"])
        pool = arm["full_terminal_pool"]
        all_rows = _twin_terminal_checks(pool["all_content_unique_terminal_rows"])
        raw = _twin_terminal_checks(pool["raw_one_step_terminal_rows"])
        aggregate = pool["aggregated_nstep_terminal_rows"]
        aggregate_checks = (
            None if aggregate["terminal_rows"] == 0 else _twin_terminal_checks(aggregate)
        )
        fixed = tc["fixed_update_panel"]
        fixed_checks = {
            twin: fixed["terminal_rows"] > 0
            and fixed["metrics"] is not None
            and fixed["metrics"]["mean_td_errors"][twin]["absolute_p90"]
            <= REHEARSAL_PROTOCOL["fixed_terminal_twin_mean_absolute_error_p90_limit"]
            and fixed["metrics"]["mean_td_errors"][twin]["absolute_max"]
            <= REHEARSAL_PROTOCOL["fixed_terminal_twin_mean_absolute_error_max_limit"]
            for twin in ("q1", "q2")
        }
        terminal[role] = {
            "own_finish_each_twin_checks": own,
            "full_pool_each_twin_checks": all_rows,
            "raw1_pool_each_twin_checks": raw,
            "aggregated_nstep_pool_each_twin_checks": aggregate_checks,
            "empty_aggregate_subset_is_not_a_passing_measurement": aggregate_checks is None,
            "fixed_terminal_each_twin_checks": fixed_checks,
            "raw1_terminal_engineering_checks_passed": all(own.values()) and all(raw.values()),
            "recorded_aggregate_and_fixed_panel_engineering_checks_passed": all(
                fixed_checks.values()
            )
            and all(all_rows.values())
            and (aggregate_checks is None or all(aggregate_checks.values())),
            "terminal_engineering_checks_passed": all(own.values()) and all(raw.values()),
        }
    control, treatment = (final["arms"][role] for role in ROLES)
    ratio, slack = (
        REHEARSAL_PROTOCOL[k]
        for k in ("comparability_relative_limit", "comparability_absolute_slack")
    )
    comparison = {
        "moving_target_loss_not_materially_worse": treatment["bellman"]["quantile_huber_loss"]
        <= control["bellman"]["quantile_huber_loss"] * ratio + slack,
        "moving_target_td_not_materially_worse": treatment["bellman"]["absolute_td_mean"]
        <= control["bellman"]["absolute_td_mean"] * ratio + slack,
        "common_fixed_nonterminal_loss_not_materially_worse": treatment[
            "fixed_reference_nonterminal"
        ]["quantile_huber_loss"]
        <= control["fixed_reference_nonterminal"]["quantile_huber_loss"] * ratio + slack,
        "common_fixed_nonterminal_td_not_materially_worse": treatment[
            "fixed_reference_nonterminal"
        ]["absolute_td_mean"]
        <= control["fixed_reference_nonterminal"]["absolute_td_mean"] * ratio + slack,
    }
    return {
        "terminal_engineering_checks": terminal,
        "all_terminal_engineering_checks_passed": all(
            v["terminal_engineering_checks_passed"] for v in terminal.values()
        ),
        "comparability_and_self_consistency_checks": comparison,
        "all_comparability_and_self_consistency_checks_passed": all(comparison.values()),
        "comparability_is_conservative_triage_not_hard_terminal_or_value_gate": True,
        "moving_target_loss_below_initial_diagnostic_only": {
            role: final["arms"][role]["bellman"]["quantile_huber_loss"]
            < snapshots[0]["arms"][role]["bellman"]["quantile_huber_loss"]
            for role in ROLES
        },
        "treatment_vs_control_final_terminal_atom_error": {
            twin: {
                "control_max": control["full_terminal_pool"]["raw_one_step_terminal_rows"][
                    "metrics"
                ]["individual_quantile_errors"][twin]["absolute_max"],
                "treatment_max": treatment["full_terminal_pool"]["raw_one_step_terminal_rows"][
                    "metrics"
                ]["individual_quantile_errors"][twin]["absolute_max"],
            }
            for twin in ("q1", "q2")
        },
        "engineering_only_not_current_policy_value_truth": True,
        "actor_pilot_authorized": False,
        "current_policy_return_calibration_cleared": False,
        "held_out_performance_cleared": False,
        "automatic_extension_authorized": False,
        "next_scope": "review_fixed_terminal_rehearsal_dose_no_actor_live_or_automatic_extension",
    }


def _cadence() -> dict[str, Any]:
    return {
        "optimizer_steps_per_arm": TOTAL_UPDATES,
        "polyak_steps_per_arm": TOTAL_UPDATES,
        "base_rows_per_update": 32,
        "main_rows_per_update": 28,
        "protected_rows_per_update": 4,
        "auxiliary_terminal_rows_per_update": 4,
        "treatment_base_weight": 0.9,
        "treatment_terminal_weight": 0.1,
    }


def _artifact(
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
    policy: Mapping[str, str],
    provenance: Mapping[str, Any],
    anchor_digest: str,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": 1,
        "kind": ARTIFACT_KIND,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "source_pins": copy.deepcopy(SOURCE_PINS),
        "diagnostic_protocol": copy.deepcopy(REHEARSAL_PROTOCOL),
        "projection_spec": spec.to_state_dict(),
        "immutable_policy_digests": dict(policy),
        "critic_updates": TOTAL_UPDATES,
        "parent_extended_report_sha256": PARENT_REPORT_SHA256,
        "terminal_pool_provenance": copy.deepcopy(dict(provenance)),
        "private_anchor_draws_stream_sha256": anchor_digest,
        "update_cadence": _cadence(),
        "arms": {
            role: {key: copy.deepcopy(getattr(view, key).state_dict()) for key in _ARM_KEYS}
            for role, view in arms.items()
        },
    }
    value["integrity_sha256"] = state_digest(value)
    return value


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_provenance(value: Any) -> None:
    _require(isinstance(value, dict), "terminal provenance is not explicit")
    for key in (
        "unique_all_terminal_rows",
        "unique_raw1_terminal_anchors",
        "unique_aggregated_nstep_terminal_rows",
        "duplicate_content_rows_collapsed",
    ):
        _require(
            type(value.get(key)) is int and value[key] >= 0, "terminal provenance count invalid"
        )
    _require(
        value["unique_raw1_terminal_anchors"] > 0
        and value["unique_all_terminal_rows"]
        == value["unique_raw1_terminal_anchors"] + value["unique_aggregated_nstep_terminal_rows"],
        "terminal provenance pool counts inconsistent",
    )
    _require(
        value.get("kind") == "tmrl_typed_terminal_numeric_content_signed_zero_pool_custody_v1"
        and state_digest(value.get("source_pins")) == state_digest(SOURCE_PINS)
        and value.get("custody_not_individual_event_authentication") is True
        and value.get("content_equivalence_not_episode_or_occurrence_identity") is True,
        "terminal provenance custody/version differs",
    )
    for key in ("integrity_sha256", "full_terminal_arrays_sha256", "raw1_anchor_arrays_sha256"):
        _require(_is_sha256(value.get(key)), "terminal provenance digest invalid")
    classes = value.get("content_classes")
    _require(
        isinstance(classes, list) and len(classes) == value["unique_all_terminal_rows"],
        "terminal provenance classes differ",
    )
    source_counts = value.get("source_counts_before_content_deduplication")
    _require(
        isinstance(source_counts, dict) and set(source_counts) == {"main", "protected"},
        "terminal provenance source counts missing",
    )
    for counts in source_counts.values():
        _require(
            isinstance(counts, dict)
            and set(counts)
            == {
                "all_rows",
                "terminal_raw1_rows",
                "terminal_aggregated_nstep_rows",
                "nonterminal_rows",
            }
            and all(type(count) is int and count >= 0 for count in counts.values())
            and counts["all_rows"]
            == counts["terminal_raw1_rows"]
            + counts["terminal_aggregated_nstep_rows"]
            + counts["nonterminal_rows"],
            "terminal provenance source counts invalid",
        )
    total_refs, raw_positions, content_ids = 0, [], set()
    coordinate_ids: set[tuple[str, int]] = set()
    for position, row in enumerate(classes):
        _require(
            isinstance(row, dict)
            and _is_sha256(row.get("content_sha256"))
            and row["content_sha256"] not in content_ids
            and type(row.get("n_steps")) is int
            and 1 <= row["n_steps"] <= 5
            and type(row.get("full_pool_position")) is int
            and row["full_pool_position"] == position
            and row.get("terminated") is True
            and row.get("truncated") is False
            and row.get("generic_row_individually_event_authenticated") is False,
            "terminal provenance class invalid",
        )
        content_ids.add(row["content_sha256"])
        coordinates = row.get("source_coordinates")
        _require(
            isinstance(coordinates, list)
            and bool(coordinates)
            and isinstance(row.get("canonical_source_coordinate"), dict)
            and state_digest(row["canonical_source_coordinate"]) == state_digest(coordinates[0]),
            "terminal provenance canonical coordinate invalid",
        )
        for coordinate in coordinates:
            _require(
                isinstance(coordinate, dict)
                and coordinate.get("source") in ("main", "protected")
                and type(coordinate.get("row_index")) is int
                and coordinate["row_index"] >= 0
                and _is_sha256(coordinate.get("original_byte_content_sha256")),
                "terminal provenance original source coordinate invalid",
            )
            identity = (coordinate["source"], coordinate["row_index"])
            _require(
                identity not in coordinate_ids
                and identity[1] < source_counts[identity[0]]["all_rows"],
                "terminal provenance source coordinate duplicated/outside source",
            )
            coordinate_ids.add(identity)
        total_refs += len(coordinates)
        if row["n_steps"] == 1:
            raw_positions.append(position)
    _require(
        isinstance(value.get("raw1_pool_positions_in_full_terminal_pool"), list)
        and all(
            type(position) is int for position in value["raw1_pool_positions_in_full_terminal_pool"]
        )
        and raw_positions == value["raw1_pool_positions_in_full_terminal_pool"]
        and len(raw_positions) == value["unique_raw1_terminal_anchors"]
        and total_refs - len(classes) == value["duplicate_content_rows_collapsed"],
        "terminal provenance coordinate/pool counts inconsistent",
    )
    _require(
        total_refs
        == sum(
            c["terminal_raw1_rows"] + c["terminal_aggregated_nstep_rows"]
            for c in source_counts.values()
        ),
        "terminal source/coordinate counts differ",
    )
    _require(
        value["integrity_sha256"]
        == state_digest({k: v for k, v in value.items() if k != "integrity_sha256"}),
        "terminal provenance integrity differs",
    )


def _validate_arm_tensors(arm: Any, binding: Mapping[str, Any]) -> None:
    torch = _torch()[0]
    _require(isinstance(arm, dict) and set(arm) == _ARM_KEYS, "artifact contains noncritic state")
    hidden = REHEARSAL_PROTOCOL["hidden_sizes"]
    width = REHEARSAL_PROTOCOL["num_quantiles"]
    shapes = {
        f"critic.{twin}.{layer}.{field}": shape
        for twin in ("q1", "q2")
        for layer, weight, bias in (
            (0, (hidden[0], 111), (hidden[0],)),
            (2, (hidden[1], hidden[0]), (hidden[1],)),
            (4, (width, hidden[1]), (width,)),
        )
        for field, shape in (("weight", weight), ("bias", bias))
    }
    for key in ("critic", "target_critic"):
        state = arm[key]
        _require(
            isinstance(state, Mapping)
            and set(state) == set(shapes) | {"_extra_state"}
            and state_digest(state.get("_extra_state")) == state_digest(binding),
            "online/target projected version binding or fields differ",
        )
        for name, shape in shapes.items():
            tensor = state[name]
            _require(
                torch.is_tensor(tensor)
                and tensor.dtype == torch.float32
                and tensor.device.type == "cpu"
                and tuple(tensor.shape) == shape,
                "online/target tensor shape/dtype/device differs",
            )
    optimizer = arm["critic_optimizer"]
    _require(
        isinstance(optimizer, Mapping)
        and set(optimizer) == {"state", "param_groups"}
        and isinstance(optimizer["state"], Mapping)
        and all(type(identifier) is int for identifier in optimizer["state"])
        and set(optimizer["state"]) == set(range(12))
        and isinstance(optimizer["param_groups"], list)
        and len(optimizer["param_groups"]) == 1,
        "artifact Adam fields/parameter identifiers differ",
    )
    group = optimizer["param_groups"][0]
    _require(
        isinstance(group.get("params"), list)
        and all(type(identifier) is int for identifier in group["params"])
        and group["params"] == list(range(12))
        and group.get("lr") == REHEARSAL_PROTOCOL["critic_lr"]
        and group.get("betas") == (0.9, 0.999)
        and group.get("eps") == 1e-8
        and group.get("weight_decay") == 0
        and group.get("amsgrad") is False
        and group.get("maximize") is False,
        "artifact Adam configuration differs",
    )
    ordered_shapes = list(shapes.values())
    for index, moments in optimizer["state"].items():
        _require(
            isinstance(moments, Mapping) and set(moments) == {"step", "exp_avg", "exp_avg_sq"},
            "artifact Adam moments fields differ",
        )
        step = moments["step"]
        _require(
            torch.is_tensor(step)
            and step.dtype == torch.float32
            and tuple(step.shape) == ()
            and step.device.type == "cpu"
            and float(step.item()) == TOTAL_UPDATES,
            "artifact Adam bounded counters differ",
        )
        for name in ("exp_avg", "exp_avg_sq"):
            tensor = moments[name]
            _require(
                torch.is_tensor(tensor)
                and tensor.dtype == torch.float32
                and tensor.device.type == "cpu"
                and tuple(tensor.shape) == ordered_shapes[index],
                "artifact Adam moment shape/dtype/device differs",
            )
        _require(bool((moments["exp_avg_sq"] >= 0).all()), "artifact Adam second moment negative")


def validate_terminal_rehearsal_diagnostic_artifact(
    value: Any, *, projection_spec: CriticActionProjectionSpec
) -> None:
    _require(isinstance(value, dict) and set(value) == _ARTIFACT_KEYS, "artifact fields differ")
    _require(
        type(value["schema_version"]) is int
        and value["schema_version"] == 1
        and value["kind"] == ARTIFACT_KIND
        and value["diagnostic_only"] is True
        and value["promotable"] is False
        and value["resume_eligible"] is False,
        "artifact quarantine/version differs",
    )
    _require(
        state_digest(value["source_pins"]) == state_digest(SOURCE_PINS)
        and state_digest(value["diagnostic_protocol"]) == state_digest(REHEARSAL_PROTOCOL)
        and state_digest(value["projection_spec"]) == state_digest(projection_spec.to_state_dict())
        and value["parent_extended_report_sha256"] == PARENT_REPORT_SHA256
        and type(value["critic_updates"]) is int
        and value["critic_updates"] == TOTAL_UPDATES
        and state_digest(value["update_cadence"]) == state_digest(_cadence()),
        "artifact source/protocol/projection/dose differs",
    )
    _require(
        value["immutable_policy_digests"]
        == {
            "actor": swap.BASE_COMPONENT_DIGESTS["actor"],
            "reference_actor": swap.BASE_REFERENCE_ACTOR_SHA256,
            "log_alpha": swap.BASE_COMPONENT_DIGESTS["log_alpha"],
        },
        "artifact immutable policy differs",
    )
    _validate_provenance(value["terminal_pool_provenance"])
    _require(
        _is_sha256(value["private_anchor_draws_stream_sha256"]),
        "artifact anchor draw digest invalid",
    )
    _require(
        isinstance(value["arms"], dict) and set(value["arms"]) == set(ROLES), "artifact arms differ"
    )
    binding = {
        "schema_version": 1,
        "kind": "tmrl_projected_action_critic_state_v1",
        "projection_spec": projection_spec.to_state_dict(),
    }
    for arm in value["arms"].values():
        _validate_arm_tensors(arm, binding)
    phase01._finite(value)
    _require(
        value["integrity_sha256"]
        == state_digest({k: v for k, v in value.items() if k != "integrity_sha256"}),
        "artifact integrity differs",
    )


def _save_reload(
    value: dict[str, Any],
    path: Path,
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
) -> dict[str, Any]:
    torch = _torch()[0]
    validate_terminal_rehearsal_diagnostic_artifact(value, projection_spec=spec)
    buffer = io.BytesIO()
    torch.save(value, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    read = path.read_bytes()
    _require(read == encoded, "artifact bytes changed before weights-only decode")
    loaded = torch.load(io.BytesIO(read), map_location="cpu", weights_only=True)
    validate_terminal_rehearsal_diagnostic_artifact(loaded, projection_spec=spec)
    _require(state_digest(loaded) == state_digest(value), "artifact safe roundtrip differs")
    for role, view in arms.items():
        before = extended._arm_digests(view)
        for key in ("critic", "target_critic"):
            load_projected_critic_state(getattr(view, key), loaded["arms"][role][key], strict=True)
        view.critic_optimizer.load_state_dict(loaded["arms"][role]["critic_optimizer"])
        _require(extended._arm_digests(view) == before, "strict paired reload changed state")
        phase01._optimizer_steps(view, TOTAL_UPDATES)
    _require(path.read_bytes() == encoded, "artifact changed after reload")
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "size_bytes": len(encoded),
        "diagnostic_only": True,
        "promotable": False,
        "resume_eligible": False,
        "strict_paired_reload_verified": True,
        "weights_only_reload_verified": True,
        "contains_actor_weights_or_normal_learner": False,
    }


def run_terminal_rehearsal_calibration(
    sources: CriticSwapSources,
    *,
    parent_extended_report_path: Path,
    expected_terminal_pool_sha256: str,
    diagnostic_tensor_artifact_path: Path | None = None,
) -> dict[str, Any]:
    """A fresh fixed critic-only dose, never a parent-model continuation."""
    with phase01.preserved_calibration_context():
        parent, parent_bytes = _load_parent(parent_extended_report_path)
        phase01._admit(sources)
        _require(
            type(TOTAL_UPDATES) is int
            and 0 < TOTAL_UPDATES <= 5000
            and REHEARSAL_PROTOCOL["critic_updates_per_arm"] == TOTAL_UPDATES,
            "bounded rehearsal dose differs",
        )
        for key in ("critic_lr", "gamma", "tau", "quantile_huber_kappa", "num_quantiles"):
            _require(
                getattr(sources.config.algorithm, key) == REHEARSAL_PROTOCOL[key],
                f"admitted {key} differs",
            )
        _require(
            list(sources.config.algorithm.hidden_sizes) == REHEARSAL_PROTOCOL["hidden_sizes"],
            "admitted architecture differs",
        )
        _require(
            REHEARSAL_PROTOCOL["private_init_seed"]
            == phase01.DIAGNOSTIC_PROTOCOL["private_init_seed"]
            and REHEARSAL_PROTOCOL["private_diagnostic_seed"]
            == phase01.DIAGNOSTIC_PROTOCOL["private_diagnostic_seed"],
            "frozen helper seeds differ",
        )
        spec = phase01._projection_spec(sources)
        main, protected = phase01._replay_data(sources)
        anchors, pool, provenance = _terminal_pool(main, protected)
        _require(
            isinstance(expected_terminal_pool_sha256, str)
            and len(expected_terminal_pool_sha256) == 64
            and all(c in "0123456789abcdef" for c in expected_terminal_pool_sha256)
            and provenance["integrity_sha256"] == expected_terminal_pool_sha256,
            "prospectively registered terminal pool SHA differs",
        )
        source_digest = state_digest(
            {
                "base": sources.base_payload,
                "post": sources.post_live_critic,
                "teacher": asdict(sources.teacher),
            }
        )
        config_digest = state_digest(config_summary(sources.config))
        sections = _all_state_sections(sources.base_payload)
        arms = _fresh_pair(sources, spec)
        policy = phase01._policy_digests(arms[ROLES[0]])
        _require(
            policy
            == parent["immutable_policy_digests"]
            == {
                "actor": swap.BASE_COMPONENT_DIGESTS["actor"],
                "reference_actor": swap.BASE_REFERENCE_ACTOR_SHA256,
                "log_alpha": swap.BASE_COMPONENT_DIGESTS["log_alpha"],
            },
            "copied immutable policy differs",
        )
        initial = state_digest(arms[ROLES[0]].critic.state_dict())
        parent_initial = parent["snapshots"][0]
        _require(
            type(parent_initial["critic_updates_per_arm"]) is int
            and parent_initial["critic_updates_per_arm"] == 0
            and initial == parent_initial["arms"]["projected_treatment"]["critic_sha256"]
            and state_digest(arms[ROLES[0]].target_critic.state_dict())
            == parent_initial["arms"]["projected_treatment"]["target_critic_sha256"],
            "fresh projected initial critic/target differs from immutable parent snapshot0",
        )
        fixed, panels = phase01._fixed_batches(sources)
        behavior = phase01._verified_behavior_returns(sources)
        panels["authenticated_own_lap_behavior_return_proof"] = behavior["proof"]
        index = sources.teacher.proof["protected_row_slice"][1] - 1
        own_finish = _batch(protected, np.array([index], dtype=np.int64))
        _require(
            bool(own_finish.terminated[0])
            and not bool(own_finish.truncated[0])
            and own_finish.n_steps is not None
            and int(own_finish.n_steps[0]) == 1,
            "individually authenticated own finish boundary differs",
        )
        main_rng = np.random.default_rng(REHEARSAL_PROTOCOL["private_main_seed"])
        protected_rng = np.random.default_rng(REHEARSAL_PROTOCOL["private_protected_seed"])
        anchor_rng = np.random.default_rng(REHEARSAL_PROTOCOL["private_anchor_seed"])
        generators = {
            role: view.torch.Generator(device="cpu").manual_seed(
                REHEARSAL_PROTOCOL["private_target_seed"]
            )
            for role, view in arms.items()
        }
        base_stream = hashlib.sha256(b"tmrl_terminal_rehearsal_base_draws_v1\x00")
        anchor_stream = hashlib.sha256(b"tmrl_terminal_rehearsal_anchor_draws_v1\x00")
        exposures = np.zeros(len(anchors.rewards), dtype=np.int64)
        metrics_summary: dict[str, Any] = {
            role: {"updates": 0, "first": None, "last": None, "max_critic_gradient_norm": 0.0}
            for role in ROLES
        }

        def preserve() -> None:
            _require(
                source_digest
                == state_digest(
                    {
                        "base": sources.base_payload,
                        "post": sources.post_live_critic,
                        "teacher": asdict(sources.teacher),
                    }
                )
                and config_digest == state_digest(config_summary(sources.config))
                and sections == _all_state_sections(sources.base_payload),
                "immutable source payload/config/sections changed",
            )
            _require(
                state_digest(asdict(anchors)) == provenance["raw1_anchor_arrays_sha256"]
                and state_digest(asdict(pool)) == provenance["full_terminal_arrays_sha256"],
                "private terminal pool arrays changed",
            )
            _require(
                parent_extended_report_path.read_bytes() == parent_bytes, "immutable parent changed"
            )
            for view in arms.values():
                _require(
                    phase01._policy_digests(view) == policy
                    and view.updates == sources.base_payload["learner"]["updates"],
                    "policy or production schedule changed",
                )
                _require(
                    not hasattr(view, "actor_optimizer") and not hasattr(view, "alpha_optimizer"),
                    "policy optimizer constructed",
                )

        preserve()
        snapshots = [_snapshot(arms, fixed, pool, own_finish, 0)]
        preserve()
        for update in range(1, TOTAL_UPDATES + 1):
            record = {
                "main": main_rng.integers(len(main["observations"]), size=28),
                "protected": protected_rng.integers(len(protected["observations"]), size=4),
                "target_rng_before": generators[ROLES[0]].get_state().clone(),
            }
            selected = anchor_rng.integers(len(anchors.rewards), size=4)
            np.add.at(exposures, selected, 1)
            base_stream.update(update.to_bytes(8, "big"))
            base_stream.update(bytes.fromhex(state_digest(record)))
            anchor_stream.update(update.to_bytes(8, "big"))
            anchor_stream.update(bytes.fromhex(state_digest(selected)))
            batch = concatenate_replay_batches(
                _batch(main, record["main"]), _batch(protected, record["protected"])
            )
            selected_anchors = _select(anchors, selected)
            for role, view in arms.items():
                metrics = _update(
                    view,
                    batch,
                    selected_anchors,
                    generator=generators[role],
                    rehearsal=role == ROLES[1],
                )
                phase01._finite(metrics)
                summary = metrics_summary[role]
                summary["first"] = metrics if update == 1 else summary["first"]
                summary["last"], summary["updates"] = metrics, update
                summary["max_critic_gradient_norm"] = max(
                    summary["max_critic_gradient_norm"], metrics["critic_gradient_norm"]
                )
            _require(
                arms[ROLES[0]].torch.equal(
                    generators[ROLES[0]].get_state(), generators[ROLES[1]].get_state()
                ),
                "matched base target draws diverged",
            )
            if update in REHEARSAL_PROTOCOL["snapshots"]:
                preserve()
                snapshots.append(_snapshot(arms, fixed, pool, own_finish, update))
                preserve()
        _require(
            [s["critic_updates_per_arm"] for s in snapshots] == REHEARSAL_PROTOCOL["snapshots"],
            "snapshot schedule differs",
        )
        preserve()
        phase01._admit(sources)
        artifact = (
            None
            if diagnostic_tensor_artifact_path is None
            else _save_reload(
                _artifact(arms, spec, policy, provenance, anchor_stream.hexdigest()),
                diagnostic_tensor_artifact_path,
                arms,
                spec,
            )
        )
        preserve()
        result: dict[str, Any] = {
            "schema_version": 1,
            "kind": REPORT_KIND,
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
            "performance_improvement_claim": False,
            "training_authorized": False,
            "source_pins": copy.deepcopy(SOURCE_PINS),
            "diagnostic_protocol": copy.deepcopy(REHEARSAL_PROTOCOL),
            "projection_spec": spec.to_state_dict(),
            "critic_updates_per_arm": TOTAL_UPDATES,
            "actor_updates": 0,
            "temperature_updates": 0,
            "fresh_paired_critic_weights_sha256": initial,
            "fresh_projected_initial_states_verified_against_parent_snapshot0": True,
            "immutable_policy_digests": policy,
            "fixed_panels": panels,
            "terminal_pool_provenance": provenance,
            "snapshots": snapshots,
            "terminal_pool_sha256": expected_terminal_pool_sha256,
            "update_cadence": _cadence(),
            "single_adam_and_polyak_per_update_verified": True,
            "matched_base_target_draws_verified_every_update": True,
            "matched_target_draws_verified_every_update": True,
            "private_training_draws_stream_sha256": base_stream.hexdigest(),
            "private_anchor_draws_stream_sha256": anchor_stream.hexdigest(),
            "private_anchor_exposure_counts": exposures.tolist(),
            "private_anchor_exposure_counts_sha256": state_digest(exposures),
            "private_training_rng_final_sha256": state_digest(
                {
                    "main": main_rng.bit_generator.state,
                    "protected": protected_rng.bit_generator.state,
                    "anchor": anchor_rng.bit_generator.state,
                    "target": generators[ROLES[0]].get_state(),
                }
            ),
            "training_metrics": metrics_summary,
            "gates": _gates(snapshots),
            "diagnostic_tensor_artifact": artifact,
            "preservation_proof": {
                "all_source_payloads_sha256_before_and_after": source_digest,
                "base_sections_before_and_after": sections,
                "source_component_digests_before_and_after": swap._base_component_digests(
                    sources.base_payload
                ),
                "copied_policy_unchanged": True,
                "actor_or_alpha_optimizer_constructed": False,
                "production_schedule_advanced": False,
                "source_runtime_config_sha256_before_and_after": config_digest,
                "parent_critic_or_adam_state_used_for_initialization": False,
            },
            "parent_extended_report": {
                "path": str(parent_extended_report_path.resolve()),
                "sha256": PARENT_REPORT_SHA256,
                "verified_before_and_after": True,
            },
            "limitations": [
                "CPU float32 is not bitwise ROCm; in-sample panels are not held-out performance",
                "generic row custody is pinned content, not individual event authentication",
                "signed-zero identity copies never change original arrays or historical hashes",
                "content equivalence is not episode or occurrence identity",
                "raw1 rewards are immediate targets; nstep targets retain intermediate behavior",
                "common and moving residuals are engineering consistency, not policy value truth",
                "extra four anchors deliberately change total critic sampling objective",
                "no actor, live, promotion, resume, MC or automatic extension authorization",
            ],
        }
        phase01._finite(result)
        return result


def run_pinned_terminal_rehearsal_calibration(
    *,
    repo_root: Path,
    config_path: Path,
    bundle_path: Path,
    post_checkpoint_path: Path,
    parent_extended_report_path: Path,
    diagnostic_tensor_artifact_path: Path | None = None,
    expected_terminal_pool_sha256: str,
) -> dict[str, Any]:
    with phase01.preserved_calibration_context():
        sources = swap.load_critic_swap_sources(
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
            parent_extended_report_path,
        )
        before = _immutable_files(paths)
        _require(
            before[str((repo_root / EVENTS_RELATIVE_PATH).resolve())]["sha256"] == EVENTS_SHA256,
            "authenticated own gameplay events changed",
        )
        result = run_terminal_rehearsal_calibration(
            sources,
            parent_extended_report_path=parent_extended_report_path,
            expected_terminal_pool_sha256=expected_terminal_pool_sha256,
            diagnostic_tensor_artifact_path=diagnostic_tensor_artifact_path,
        )
        _require(_immutable_files(paths) == before, "immutable source SHA/size/mtime changed")
        result["immutable_source_files_before_and_after"] = before
        result["global_rng_threads_and_gradient_mode_restored"] = True
        return result
