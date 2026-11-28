"""Fresh paired 20k critic-only dose with an immutable 2k prefix proof.

No parent model is resumed, and historical behavior returns are diagnostics, not
supervision. The only arm difference remains the versioned critic projection.
Terminal targets are already-aggregated replay rewards, without bootstrap or
entropy. Terminal fit is an engineering check, not policy performance evidence.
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
from tmrl_speedrun.algorithms.sac import SACLearner, _torch
from tmrl_speedrun.config import config_summary
from tmrl_speedrun.critic_terminal_diagnostics import terminal_quantile_diagnostics
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.offline_critic_calibration import _batch
from tmrl_speedrun.offline_critic_swap_pilot import SOURCE_PINS, CriticSwapSources
from tmrl_speedrun.offline_steering_q_audit import _all_state_sections, _immutable_files
from tmrl_speedrun.own_fast_lap_teacher import EVENTS_RELATIVE_PATH, EVENTS_SHA256
from tmrl_speedrun.projected_critic import CriticActionProjectionSpec, load_projected_critic_state
from tmrl_speedrun.replay import ReplayBatch, concatenate_replay_batches

PARENT_REPORT_SHA256 = "15f3683227d8e5904b3ed4d4f3a36e7815852ecc271657ed1422dc9a7cc5c5f3"
PARENT_INITIAL_WEIGHTS_SHA256 = "85eddcd6b1b6a6eaa033beae0145d2a97463f7816d34b0190037b59b0166069d"
PARENT_FIRST_2000_DRAWS_SHA256 = "a4e586ecbebba243e7d78825703f6d4363b7432b074051b4d50946541f81a1a7"
PARENT_PREFIX_ARM_STATE_DIGESTS = {
    "raw_control": {
        "critic_sha256": "7fd51383baf23b0c209070c8415997af6303326006e7e1bd7e21426628771e33",
        "target_critic_sha256": "9a4b28e9a8e8a03601704ad7d718abaf41b11faa97335f4fadac4318b4860950",
        "critic_optimizer_sha256": (
            "25faf65a5d75ff28e7dbd42cb11181f573ba8e912a481cf58e9a9b4d194355aa"
        ),
    },
    "projected_treatment": {
        "critic_sha256": "6e82789a89dc348a6feb6a0e6dbdd8c2caa3c0d7b621508f23955444a7b196f9",
        "target_critic_sha256": "dbd5ecb8982bdc668e5bc8833cfada5eb5267e15ae6a93b318507b46e897a0cf",
        "critic_optimizer_sha256": (
            "fc0c1dd6e52960549179321bb19ca62761d5d3aaf9bcac3e0d502ed32994f2fe"
        ),
    },
}
PREFIX_UPDATES = 2000
TOTAL_UPDATES = 20_000
EXTENDED_PROTOCOL: dict[str, Any] = {
    **copy.deepcopy(phase01.DIAGNOSTIC_PROTOCOL),
    "kind": "tmrl_paired_extended_projected_critic_calibration_protocol_v1",
    "critic_updates_per_arm": TOTAL_UPDATES,
    "snapshots": [0, 2000, 5000, 10000, 20000],
    "parent_report_sha256": PARENT_REPORT_SHA256,
    "prefix_updates": PREFIX_UPDATES,
    "parent_first_2000_draws_sha256": PARENT_FIRST_2000_DRAWS_SHA256,
    "parent_initial_weights_sha256": PARENT_INITIAL_WEIGHTS_SHA256,
    "strict_prefix_equivalence_before_update_2001": True,
    "parent_critic_or_adam_state_used_for_initialization": False,
    "full_draw_digest": "sha256_domain_v1_then_u64be_update_and_32byte_state_digest_per_record",
    "critic_lr": 0.0003,
    "gamma": 0.999,
    "tau": 0.005,
    "quantile_huber_kappa": 1.0,
    "terminal_target": "explicit_already_aggregated_replay_reward_no_bootstrap_no_entropy",
    "own_finish_twin_mean_absolute_error_limit": 5.0,
    "own_finish_individual_quantile_absolute_error_limit": 10.0,
    "fixed_terminal_twin_mean_absolute_error_p90_limit": 5.0,
    "fixed_terminal_twin_mean_absolute_error_max_limit": 10.0,
    "terminal_calibration_is_policy_performance_evidence": False,
    "mc_supervision": False,
    "automatic_extension_or_actor_pilot": False,
}
ARTIFACT_KIND = "tmrl_paired_extended_projected_critic_diagnostic_tensors_v1"
REPORT_KIND = "tmrl_paired_extended_projected_critic_calibration_report_v1"
_ARM_KEYS = {"critic", "target_critic", "critic_optimizer"}
_ARTIFACT_KEYS = {
    "schema_version",
    "kind",
    "diagnostic_only",
    "resume_eligible",
    "promotable",
    "source_pins",
    "extended_protocol",
    "projection_spec",
    "immutable_policy_digests",
    "critic_updates",
    "parent_report_sha256",
    "prefix_equivalence",
    "arms",
    "integrity_sha256",
}
_DRAW_DOMAIN = b"tmrl_extended_projected_critic_training_draws_v1\x00"


class ExtendedCalibrationError(ValueError):
    """The fixed dose, prefix proof or diagnostic quarantine failed closed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ExtendedCalibrationError(message)


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, child in items:
        _require(key not in value, f"duplicate parent JSON field: {key}")
        value[key] = child
    return value


def _invalid_constant(value: str) -> Any:
    raise ExtendedCalibrationError(f"non-finite parent JSON constant: {value}")


def _load_parent(path: Path) -> tuple[dict[str, Any], bytes]:
    encoded = path.read_bytes()
    _require(
        hashlib.sha256(encoded).hexdigest() == PARENT_REPORT_SHA256,
        "immutable parent calibration report SHA-256 differs",
    )
    value = json.loads(encoded, object_pairs_hook=_pairs, parse_constant=_invalid_constant)
    phase01._finite(value)
    _require(
        isinstance(value, dict)
        and type(value.get("schema_version")) is int
        and value["schema_version"] == 1
        and value.get("kind") == "tmrl_paired_projected_critic_calibration_report_v1"
        and value.get("diagnostic_only") is True
        and all(
            value.get(key) is False
            for key in (
                "promotable",
                "resume_eligible",
                "performance_improvement_claim",
                "training_authorized",
            )
        ),
        "parent report escaped diagnostic scope",
    )
    _require(
        all(
            type(value.get(key)) is int and value[key] == 0
            for key in ("actor_updates", "temperature_updates")
        ),
        "parent actor dose differs",
    )
    _require(
        type(value.get("critic_updates_per_arm")) is int
        and value["critic_updates_per_arm"] == PREFIX_UPDATES,
        "parent fixed prefix dose differs",
    )
    _require(
        state_digest(value.get("source_pins")) == state_digest(SOURCE_PINS)
        and state_digest(value.get("diagnostic_protocol"))
        == state_digest(phase01.DIAGNOSTIC_PROTOCOL),
        "parent report source or original protocol differs",
    )
    _require(
        value.get("private_training_draws_sha256") == PARENT_FIRST_2000_DRAWS_SHA256
        and value.get("fresh_paired_critic_weights_sha256") == PARENT_INITIAL_WEIGHTS_SHA256,
        "parent prefix draw or initial weight binding differs",
    )
    return value, encoded


def _arm_digests(view: SACLearner) -> dict[str, str]:
    return {f"{key}_sha256": state_digest(getattr(view, key).state_dict()) for key in _ARM_KEYS}


def _verify_prefix(
    parent: Mapping[str, Any],
    arms: Mapping[str, SACLearner],
    initial_weights: str,
    private_draws_digest: str,
) -> dict[str, Any]:
    _require(
        initial_weights == PARENT_INITIAL_WEIGHTS_SHA256
        and private_draws_digest == PARENT_FIRST_2000_DRAWS_SHA256,
        "fresh 2k prefix initialization or private draws differ",
    )
    snapshot = parent["snapshots"][-1]
    _require(
        type(snapshot["critic_updates_per_arm"]) is int
        and snapshot["critic_updates_per_arm"] == PREFIX_UPDATES,
        "parent last snapshot is not the strict prefix boundary",
    )
    digests: dict[str, dict[str, str]] = {}
    for role, view in arms.items():
        steps = phase01._optimizer_steps(view, PREFIX_UPDATES)
        expected = snapshot["arms"][role]
        _require(
            len(steps) == 12
            and expected["optimizer_parameter_steps"] == steps
            and all(type(step) is int for step in expected["optimizer_parameter_steps"]),
            "prefix critic Adam twelve parameter-step counters differ",
        )
        digests[role] = _arm_digests(view)
        _require(
            all(expected.get(key) == digest for key, digest in digests[role].items()),
            f"{role} critic/target/Adam prefix differs before update 2001",
        )
    _require(
        state_digest(digests) == state_digest(PARENT_PREFIX_ARM_STATE_DIGESTS),
        "fresh prefix differs from compiled immutable six critic state bindings",
    )
    return {
        "verified_before_update_2001": True,
        "parent_report_sha256": PARENT_REPORT_SHA256,
        "private_first_2000_draws_sha256": private_draws_digest,
        "initial_weights_sha256": initial_weights,
        "arms_state_digests": digests,
        "parent_model_state_was_not_loaded_or_resumed": True,
    }


def _terminal_snapshot(
    view: SACLearner,
    batch: ReplayBatch,
    own_finish: ReplayBatch,
) -> dict[str, Any]:
    torch = view.torch
    generator = torch.Generator(device="cpu").manual_seed(
        EXTENDED_PROTOCOL["private_diagnostic_seed"],
    )
    values1, values2 = [], []
    max_absolute_online_or_target = 0.0
    with torch.no_grad():
        for start in range(0, len(batch.rewards), 32):
            fields: dict[str, Any] = {
                key: None if value is None else value[start : start + 32]
                for key, value in vars_batch(batch).items()
            }
            segment = ReplayBatch(**fields)
            _, q1, q2, targets, _ = view._qrsac_critic_terms(segment, generator=generator)
            mask = torch.as_tensor(segment.terminated.astype(np.bool_))
            expected = torch.from_numpy(segment.rewards.copy()).unsqueeze(1).expand_as(targets)
            _require(
                bool(torch.equal(targets[mask], expected[mask])),
                "terminal Bellman target differs from recorded aggregated reward",
            )
            values1.append(q1.cpu().numpy().copy())
            values2.append(q2.cpu().numpy().copy())
            # Bound both networks on the explicit recorded-action source probes;
            # target weights are evaluated separately, not only after a done mask.
            obs = torch.from_numpy(segment.observations.copy())
            features = view._env_actions_to_critic_features(
                torch.from_numpy(segment.actions.copy())
            )
            tq1, tq2 = view.target_critic(obs, features)
            phase01._finite((q1, q2, tq1, tq2, targets))
            max_absolute_online_or_target = max(
                max_absolute_online_or_target,
                *[float(value.abs().max().item()) for value in (q1, q2, tq1, tq2, targets)],
            )
        fixed = terminal_quantile_diagnostics(
            rewards=batch.rewards,
            terminated=batch.terminated.astype(np.bool_),
            q1=np.concatenate(values1),
            q2=np.concatenate(values2),
        )
        obs = torch.from_numpy(own_finish.observations.copy())
        features = view._env_actions_to_critic_features(torch.from_numpy(own_finish.actions.copy()))
        q1, q2 = view.critic(obs, features)
        tq1, tq2 = view.target_critic(obs, features)
        phase01._finite((q1, q2, tq1, tq2))
        max_absolute_online_or_target = max(
            max_absolute_online_or_target,
            *[float(value.abs().max().item()) for value in (q1, q2, tq1, tq2)],
        )
        own = terminal_quantile_diagnostics(
            rewards=own_finish.rewards,
            terminated=own_finish.terminated.astype(np.bool_),
            q1=q1.cpu().numpy().copy(),
            q2=q2.cpu().numpy().copy(),
        )
    _require(
        max_absolute_online_or_target <= EXTENDED_PROTOCOL["max_absolute_q_quantile"],
        "bounded online/target quantile exceeded 1000 on explicit diagnostic probes",
    )
    return {
        "fixed_update_panel": fixed,
        "verified_own_lap_finish_row": own,
        "terminal_targets_exactly_stored_aggregated_rewards_verified": True,
        "max_absolute_online_or_target_quantile_on_explicit_probes": max_absolute_online_or_target,
        "target_bound_probe": (
            "target_weights_on_recorded_source_state_action_not_policy_value_truth"
        ),
        "not_current_policy_or_lap_performance_authorization": True,
    }


def vars_batch(batch: ReplayBatch) -> dict[str, Any]:
    return {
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


def _snapshot(
    sources: CriticSwapSources,
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
    fixed: ReplayBatch,
    update: int,
    behavior: Mapping[str, Any],
    own_finish: ReplayBatch,
) -> dict[str, Any]:
    value = phase01._snapshot(sources, arms, spec, fixed, update, behavior)
    for role, view in arms.items():
        value["arms"][role]["terminal_calibration"] = _terminal_snapshot(view, fixed, own_finish)
        _require(
            value["arms"][role]["bellman"]["max_absolute_q_or_target_quantile"] <= 1000.0,
            "Bellman diagnostic quantile exceeded 1000",
        )
    return value


def _gates(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for role, arm in snapshots[-1]["arms"].items():
        diagnostics = arm["terminal_calibration"]
        own = diagnostics["verified_own_lap_finish_row"]
        fixed = diagnostics["fixed_update_panel"]
        _require(
            own["terminal_rows"] == 1 and own["metrics"] is not None,
            "verified completed own lap finish row missing",
        )
        own_checks = {
            twin: own["metrics"]["mean_td_errors"][twin]["absolute_mean"]
            <= EXTENDED_PROTOCOL["own_finish_twin_mean_absolute_error_limit"]
            and own["metrics"]["individual_quantile_errors"][twin]["absolute_max"]
            <= EXTENDED_PROTOCOL["own_finish_individual_quantile_absolute_error_limit"]
            for twin in ("q1", "q2")
        }
        fixed_checks = {
            twin: fixed["terminal_rows"] > 0
            and fixed["metrics"] is not None
            and fixed["metrics"]["mean_td_errors"][twin]["absolute_p90"]
            <= EXTENDED_PROTOCOL["fixed_terminal_twin_mean_absolute_error_p90_limit"]
            and fixed["metrics"]["mean_td_errors"][twin]["absolute_max"]
            <= EXTENDED_PROTOCOL["fixed_terminal_twin_mean_absolute_error_max_limit"]
            for twin in ("q1", "q2")
        }
        checks[role] = {
            "own_finish_each_twin_checks": own_checks,
            "fixed_terminal_each_twin_checks": fixed_checks,
            "terminal_engineering_checks_passed": all(own_checks.values())
            and all(fixed_checks.values()),
        }
    comparability = phase01._gates(snapshots)
    return {
        "terminal_engineering_checks": checks,
        "all_terminal_engineering_checks_passed": all(
            value["terminal_engineering_checks_passed"] for value in checks.values()
        ),
        "self_consistency_and_comparability": comparability,
        "actor_pilot_authorized": False,
        "current_policy_return_calibration_cleared": False,
        "held_out_performance_cleared": False,
        "alias_zero_not_used_as_success_gate": True,
        "automatic_extension_authorized": False,
        "next_scope": (
            "review_fixed_dose_terminal_and_value_calibration_no_automatic_actor_or_live_step"
        ),
    }


def _artifact(
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
    policy: Mapping[str, str],
    prefix: Mapping[str, Any],
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": 1,
        "kind": ARTIFACT_KIND,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "source_pins": copy.deepcopy(SOURCE_PINS),
        "extended_protocol": copy.deepcopy(EXTENDED_PROTOCOL),
        "projection_spec": spec.to_state_dict(),
        "immutable_policy_digests": dict(policy),
        "critic_updates": TOTAL_UPDATES,
        "parent_report_sha256": PARENT_REPORT_SHA256,
        "prefix_equivalence": copy.deepcopy(dict(prefix)),
        "arms": {
            role: {key: copy.deepcopy(getattr(view, key).state_dict()) for key in _ARM_KEYS}
            for role, view in arms.items()
        },
    }
    value["integrity_sha256"] = state_digest(value)
    return value


def validate_extended_diagnostic_critic_artifact(
    value: Any, *, projection_spec: CriticActionProjectionSpec
) -> None:
    _require(
        isinstance(value, dict) and set(value) == _ARTIFACT_KEYS,
        "extended diagnostic artifact fields differ",
    )
    _require(
        type(value["schema_version"]) is int
        and value["schema_version"] == 1
        and value["kind"] == ARTIFACT_KIND
        and value["diagnostic_only"] is True
        and value["promotable"] is False
        and value["resume_eligible"] is False,
        "extended artifact quarantine/version differs",
    )
    _require(
        state_digest(value["extended_protocol"]) == state_digest(EXTENDED_PROTOCOL)
        and state_digest(value["source_pins"]) == state_digest(SOURCE_PINS)
        and state_digest(value["projection_spec"]) == state_digest(projection_spec.to_state_dict())
        and value["parent_report_sha256"] == PARENT_REPORT_SHA256,
        "extended artifact protocol/source/projection/parent differs",
    )
    _require(
        value["immutable_policy_digests"]
        == {
            "actor": swap.BASE_COMPONENT_DIGESTS["actor"],
            "reference_actor": swap.BASE_REFERENCE_ACTOR_SHA256,
            "log_alpha": swap.BASE_COMPONENT_DIGESTS["log_alpha"],
        },
        "extended artifact immutable policy identity differs",
    )
    _require(
        type(value["critic_updates"]) is int
        and value["critic_updates"] == TOTAL_UPDATES
        and isinstance(value["arms"], dict)
        and set(value["arms"]) == {"raw_control", "projected_treatment"},
        "extended artifact paired critic dose differs",
    )
    prefix = value["prefix_equivalence"]
    _require(
        isinstance(prefix, dict)
        and set(prefix)
        == {
            "verified_before_update_2001",
            "parent_report_sha256",
            "private_first_2000_draws_sha256",
            "initial_weights_sha256",
            "arms_state_digests",
            "parent_model_state_was_not_loaded_or_resumed",
        }
        and prefix.get("verified_before_update_2001") is True
        and prefix.get("parent_report_sha256") == PARENT_REPORT_SHA256
        and prefix.get("private_first_2000_draws_sha256") == PARENT_FIRST_2000_DRAWS_SHA256
        and prefix.get("initial_weights_sha256") == PARENT_INITIAL_WEIGHTS_SHA256,
        "extended artifact prefix identity differs",
    )
    _require(
        state_digest(prefix.get("arms_state_digests"))
        == state_digest(PARENT_PREFIX_ARM_STATE_DIGESTS)
        and prefix.get("parent_model_state_was_not_loaded_or_resumed") is True,
        "extended artifact exact parent critic/target/Adam prefix differs",
    )
    for arm in value["arms"].values():
        _require(
            isinstance(arm, dict) and set(arm) == _ARM_KEYS,
            "extended artifact critic-only fields differ",
        )
    phase01._finite(value)
    _require(
        value["integrity_sha256"]
        == state_digest({key: child for key, child in value.items() if key != "integrity_sha256"}),
        "extended artifact integrity differs",
    )


def _save_reload(
    value: dict[str, Any],
    path: Path,
    arms: Mapping[str, SACLearner],
    spec: CriticActionProjectionSpec,
) -> dict[str, Any]:
    torch = _torch()[0]
    validate_extended_diagnostic_critic_artifact(value, projection_spec=spec)
    buffer = io.BytesIO()
    torch.save(value, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    read = path.read_bytes()
    _require(read == encoded, "extended artifact bytes changed before weights-only decode")
    loaded = torch.load(io.BytesIO(read), map_location="cpu", weights_only=True)
    validate_extended_diagnostic_critic_artifact(loaded, projection_spec=spec)
    _require(state_digest(loaded) == state_digest(value), "extended tensor roundtrip differs")
    for role, view in arms.items():
        before = _arm_digests(view)
        for key in ("critic", "target_critic"):
            if role == "projected_treatment":
                load_projected_critic_state(
                    getattr(view, key), loaded["arms"][role][key], strict=True
                )
            else:
                getattr(view, key).load_state_dict(loaded["arms"][role][key], strict=True)
        view.critic_optimizer.load_state_dict(loaded["arms"][role]["critic_optimizer"])
        _require(_arm_digests(view) == before, "extended critic/target/Adam strict reload differs")
        phase01._optimizer_steps(view, TOTAL_UPDATES)
    _require(path.read_bytes() == encoded, "extended artifact bytes changed after reload")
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


def run_extended_projected_critic_calibration(
    sources: CriticSwapSources,
    *,
    parent_calibration_report_path: Path,
    diagnostic_tensor_artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Fresh fixed 20k dose; no parent tensors or production learner are resumed."""
    with phase01.preserved_calibration_context():
        parent, parent_bytes = _load_parent(parent_calibration_report_path)
        phase01._admit(sources)
        _require(
            EXTENDED_PROTOCOL["critic_updates_per_arm"] == TOTAL_UPDATES
            and EXTENDED_PROTOCOL["prefix_updates"] == PREFIX_UPDATES
            and 0 < PREFIX_UPDATES < TOTAL_UPDATES <= 20000,
            "extended bounded protocol count differs",
        )
        for key in ("critic_lr", "gamma", "tau", "quantile_huber_kappa"):
            _require(
                getattr(sources.config.algorithm, key) == EXTENDED_PROTOCOL[key],
                f"extended source {key} differs",
            )
        spec = phase01._projection_spec(sources)
        main, protected = phase01._replay_data(sources)
        source_digest = state_digest(
            {
                "base": sources.base_payload,
                "post": sources.post_live_critic,
                "teacher": asdict(sources.teacher),
            }
        )
        config_digest = state_digest(config_summary(sources.config))
        sections = _all_state_sections(sources.base_payload)
        arms = phase01._fresh_pair(sources, spec)
        policy = phase01._policy_digests(arms["raw_control"])
        _require(
            policy
            == parent["immutable_policy_digests"]
            == {
                "actor": swap.BASE_COMPONENT_DIGESTS["actor"],
                "reference_actor": swap.BASE_REFERENCE_ACTOR_SHA256,
                "log_alpha": swap.BASE_COMPONENT_DIGESTS["log_alpha"],
            },
            "fresh copied actor/reference/temperature differ from admitted immutable policy",
        )
        initial_weights = state_digest(arms["raw_control"].critic.state_dict())
        _require(
            initial_weights == PARENT_INITIAL_WEIGHTS_SHA256,
            "fresh initial critic differs from parent prefix",
        )
        fixed, panels = phase01._fixed_batches(sources)
        behavior = phase01._verified_behavior_returns(sources)
        panels["authenticated_own_lap_behavior_return_proof"] = behavior["proof"]
        finish_index = sources.teacher.proof["protected_row_slice"][1] - 1
        own_finish = _batch(protected, np.array([finish_index], dtype=np.int64))
        _require(
            bool(own_finish.terminated[0])
            and not bool(own_finish.truncated[0])
            and own_finish.n_steps is not None
            and int(own_finish.n_steps[0]) == 1,
            "own authenticated completed lap terminal boundary differs",
        )
        main_rng = np.random.default_rng(EXTENDED_PROTOCOL["private_main_seed"])
        protected_rng = np.random.default_rng(EXTENDED_PROTOCOL["private_protected_seed"])
        generators = {
            role: view.torch.Generator(device="cpu").manual_seed(
                EXTENDED_PROTOCOL["private_target_seed"]
            )
            for role, view in arms.items()
        }
        prefix_records: list[dict[str, Any]] = []
        draw_stream = hashlib.sha256(_DRAW_DOMAIN)
        metric_streams = {
            role: hashlib.sha256(b"tmrl_extended_critic_metrics_v1\x00") for role in arms
        }
        metrics_summary: dict[str, Any] = {
            role: {"updates": 0, "first": None, "last": None, "max_critic_gradient_norm": 0.0}
            for role in arms
        }
        snapshots = [_snapshot(sources, arms, spec, fixed, 0, behavior, own_finish)]
        prefix: dict[str, Any] | None = None
        for update in range(1, TOTAL_UPDATES + 1):
            _require(
                update <= PREFIX_UPDATES or prefix is not None,
                "update 2001 attempted without strict 2k prefix proof",
            )
            record = {
                "main": main_rng.integers(len(main["observations"]), size=28),
                "protected": protected_rng.integers(len(protected["observations"]), size=4),
                "target_rng_before": generators["raw_control"].get_state().clone(),
            }
            draw_stream.update(update.to_bytes(8, "big"))
            draw_stream.update(bytes.fromhex(state_digest(record)))
            if update <= PREFIX_UPDATES:
                prefix_records.append(record)
            batch = concatenate_replay_batches(
                _batch(main, record["main"]), _batch(protected, record["protected"])
            )
            for role, view in arms.items():
                metrics = asdict(view.critic_only_update(batch, generator=generators[role]))
                phase01._finite(metrics)
                metric_streams[role].update(update.to_bytes(8, "big"))
                metric_streams[role].update(bytes.fromhex(state_digest(metrics)))
                summary = metrics_summary[role]
                summary["first"] = metrics if update == 1 else summary["first"]
                summary["last"], summary["updates"] = metrics, update
                summary["max_critic_gradient_norm"] = max(
                    summary["max_critic_gradient_norm"], metrics["critic_gradient_norm"]
                )
            _require(
                arms["raw_control"].torch.equal(
                    generators["raw_control"].get_state(),
                    generators["projected_treatment"].get_state(),
                ),
                "extended matched target draws diverged",
            )
            if update == PREFIX_UPDATES:
                digest = state_digest(
                    {
                        "draws": prefix_records,
                        "main_numpy_final": main_rng.bit_generator.state,
                        "protected_numpy_final": protected_rng.bit_generator.state,
                        "torch_final": generators["raw_control"].get_state(),
                    }
                )
                prefix = _verify_prefix(parent, arms, initial_weights, digest)
                _require(
                    parent_calibration_report_path.read_bytes() == parent_bytes,
                    "parent report changed at strict prefix boundary",
                )
                prefix_records.clear()
            if update in EXTENDED_PROTOCOL["snapshots"]:
                snapshots.append(
                    _snapshot(sources, arms, spec, fixed, update, behavior, own_finish)
                )
                for view in arms.values():
                    _require(
                        phase01._policy_digests(view) == policy,
                        "immutable actor/reference/temperature changed",
                    )
                    _require(
                        view.updates == sources.base_payload["learner"]["updates"],
                        "production update schedule advanced",
                    )
        _require(prefix is not None, "strict prefix never verified")
        if prefix is None:
            raise ExtendedCalibrationError("strict prefix never verified")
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
        phase01._admit(sources)
        _require(
            parent_calibration_report_path.read_bytes() == parent_bytes,
            "parent report changed after calibration",
        )
        artifact = (
            None
            if diagnostic_tensor_artifact_path is None
            else _save_reload(
                _artifact(arms, spec, policy, prefix),
                diagnostic_tensor_artifact_path,
                arms,
                spec,
            )
        )
        _require(
            parent_calibration_report_path.read_bytes() == parent_bytes,
            "parent report changed during publication",
        )
        for role, summary in metrics_summary.items():
            summary["all_updates_stream_sha256"] = metric_streams[role].hexdigest()
        result: dict[str, Any] = {
            "schema_version": 1,
            "kind": REPORT_KIND,
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
            "performance_improvement_claim": False,
            "training_authorized": False,
            "source_pins": copy.deepcopy(SOURCE_PINS),
            "diagnostic_protocol": copy.deepcopy(EXTENDED_PROTOCOL),
            "projection_spec": spec.to_state_dict(),
            "critic_updates_per_arm": TOTAL_UPDATES,
            "actor_updates": 0,
            "temperature_updates": 0,
            "fresh_paired_critic_weights_sha256": initial_weights,
            "immutable_policy_digests": policy,
            "prefix_equivalence": prefix,
            "fixed_panels": panels,
            "snapshots": snapshots,
            "matched_target_draws_verified_every_update": True,
            "private_training_draws_stream_sha256": draw_stream.hexdigest(),
            "private_training_rng_final_sha256": state_digest(
                {
                    "main_numpy_final": main_rng.bit_generator.state,
                    "protected_numpy_final": protected_rng.bit_generator.state,
                    "torch_final": generators["raw_control"].get_state(),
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
            },
            "parent_calibration_report": {
                "path": str(parent_calibration_report_path.resolve()),
                "sha256": PARENT_REPORT_SHA256,
                "verified_before_and_after": True,
            },
            "limitations": [
                "CPU float32 not bitwise ROCm equivalence",
                "panels are previously seen training data",
                "historical reward-only own-lap MC is not current-policy soft-Q truth",
                "moving-target residuals are self-consistency only",
                "terminal fit is not a lap/performance gate",
                "no automatic actor, live, promotion, resume, or further-dose authorization",
            ],
        }
        phase01._finite(result)
        return result


def run_pinned_extended_projected_critic_calibration(
    *,
    repo_root: Path,
    config_path: Path,
    bundle_path: Path,
    post_checkpoint_path: Path,
    parent_calibration_report_path: Path,
    diagnostic_tensor_artifact_path: Path | None = None,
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
            parent_calibration_report_path,
        )
        before = _immutable_files(paths)
        _require(
            before[str((repo_root / EVENTS_RELATIVE_PATH).resolve())]["sha256"] == EVENTS_SHA256,
            "extended authenticated own-gameplay events changed",
        )
        result = run_extended_projected_critic_calibration(
            sources,
            parent_calibration_report_path=parent_calibration_report_path,
            diagnostic_tensor_artifact_path=diagnostic_tensor_artifact_path,
        )
        _require(
            _immutable_files(paths) == before,
            "extended immutable source SHA/size/mtime changed",
        )
        result["immutable_source_files_before_and_after"] = before
        result["global_rng_threads_and_gradient_mode_restored"] = True
        return result
