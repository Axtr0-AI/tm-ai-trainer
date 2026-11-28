"""One externally pinned 25k continuation grant; not a checkpoint or role promotion.

The immutable historical structural/performance reports do not authorize continuation.
This separate prospective record binds their exact bytes and actual comparison rows to
one full final source. Consumers must STILL use the authoritative full-resume loader.
No tensors, learner, controller, replay or RNG state are loaded or changed here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from statistics import mean, median
from typing import Any, Final

AUTHORIZATION_KIND: Final = "tmrl_qrsac_independent_pedals_bounded_continuation_authorization_v1"
AUTHORIZATION_STATUS: Final = "authorized_bounded_continuation"
AUTHORIZED_SESSION_TAG: Final = "pb-goal-history-window05-20261013"
SOURCE_SESSION_TAG: Final = "pb-goal-history-window04-20261013"
SOURCE_CHECKPOINT_SHA256: Final = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
SOURCE_ENVIRONMENT_STEPS: Final = 1_280_477
SOURCE_TRAINING_UPDATES: Final = 1_280_445
SOURCE_TRANSITION_SHA256: Final = "6fb75a52e3c31b950398a266be18ac069962290a2a701c13f06c9cbf3eb02ce4"
SOURCE_SERVICE_GENERATION: Final = 1
NEXT_SERVICE_GENERATION: Final = 2
SOURCE_ACTOR_DIGEST: Final = "88d4301952f65cdafefea3b28167ef42c1de86e4770bc7ff5bd4b3a7d2e4ed90"
RUN_ID: Final = "tmrl-qrsac-speed-vnext-independent-pedals-v1-pb-goal-pedals01-20261009"
LINEAGE_ID: Final = "tmrl-qrsac-speed-vnext-independent-pedals-v1-lineage-v1"
CONFIG_SHA256: Final = "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890"
IDENTITY_SHA256: Final = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
BUNDLE_SHA256: Final = "58a0d82b08f251b083323d947d9c726d19f2162b6667c719ffc24b45f89e61b9"
GATE_SHA256: Final = "5833753c8648d33860b1c23b6e4948860e3a86a0afd3ddfbbba5fe33332bc253"
ORIGINAL_STABLE_SHA256: Final = "5442c369711ecd0353a97ea859430927457687095ee56e3846e9732b2bff39f7"
COMPARISON_SHA256: Final = "d5f94eab88aa585e241ec2aee5ca7e66baaf7e3b974da3fd19ee17e7a6475c82"
PROJECT_ROOT_WINDOWS: Final = r"C:\Projects\Trackmania-RL"
_OPERATOR = "dist/operator/pb-goal-20261009/"
_BASE = "dist/gpu/qrsac-speed-vnext-independent-pedals-v1/"
_SERVICE = _BASE + "service-speed-vnext-independent-pedals-v1-" + SOURCE_SESSION_TAG + "/"
_COLLECTOR = _BASE + "windows-collector-speed-vnext-independent-pedals-v1-" + SOURCE_SESSION_TAG
_LEARNER = "/home/user/tmrl-runs/qrsac-speed-vnext-independent-pedals-v1-" + SOURCE_SESSION_TAG
SOURCE_CHECKPOINT_PATH: Final = _LEARNER + "/checkpoints/learner-000001280477-000001280445-final.pt"
AUTHORIZATION_RELATIVE: Final = (
    _OPERATOR + AUTHORIZED_SESSION_TAG + "-continuation-authorization.json"
)

# Trusted source-code pins, not hashes selected by the grant or its evidence payloads.
_EVIDENCE: dict[str, tuple[str, str]] = {
    "structural_audit": (
        _SERVICE + "qrsac-long-learning-validation-audit.json",
        "6a8fe9f0fef69ae560cc20a3f7d7e737df39c862419f4e6ad5e134a2daa2d7f3",
    ),
    "completed_custody": (
        _OPERATOR + "legacy-history-window04-completed-custody-20261013.json",
        "25d5ecf5ca915705fe41c0ca7eb6ac2fa98004110b422dda4fc4f3960ce859ae",
    ),
    "performance_preregistration": (
        _OPERATOR + "legacy-history-window04-replication-preregistration-20261013.json",
        "23a4cd06a2146f80bf906a9c59c28d48f9b42f48bc86e693f64a653f21725ef5",
    ),
    "performance_results": (
        _OPERATOR + "legacy-history-window04-replication-results-20261013.json",
        "19032d2c4a1bbb48619c057aae6ca028db6813ea9e62b3884d75e3674bc1d65f",
    ),
    "full_state_equivalence": (
        _OPERATOR + "legacy-history-window04-gate-to-full-final-state-equivalence-20261013.json",
        "ff5737860eabc04a09df127a3c2508eb91bd9ceb35fec5abcc531fb48ba7c940",
    ),
    "diagnostic_descriptor": (
        _SERVICE + "qrsac-long-learning-validation-final.json",
        "5f0e896f1cac353b71910400bb365d18ab8620e415b87d538979bb5ee445e9e5",
    ),
    "collector_summary": (
        _COLLECTOR + "/collector-summary.json",
        "005a2854963505a3520a7740be98ddbb08a83039434ce6bf2a105c3f623c2400",
    ),
    "source_launch_manifest": (
        _SERVICE + "launch-manifest.json",
        "3daf0946f526775a6295a920a28fab0ffc8f2fb13d0197e0b7befcdd50a61a66",
    ),
    "collector_spool_manifest": (
        _SERVICE + "collector-state/spool/transition-log-manifest.json",
        "e633ba200293bc4b0713b52dff3926d1e93cdcb5bf0798d0d1888382a4dd3390",
    ),
    "collector_spool_segment": (
        _SERVICE + "collector-state/spool/transition-log-000000000017.bin",
        "bf4c9e21f4c25258e341e9ec58916ca271e4912cdd0691b0968e1d3547a1a92a",
    ),
    "collector_rng": (
        _SERVICE + "collector-state/collector-rng/collector-rng-v2.bin",
        "05410a4b4ee76590129e61e0da0d45dd1bb9dab0ada3a60675d743209a79a35c",
    ),
}


class ContinuationAuthorizationError(ValueError):
    """The prospective one-window grant or its pinned evidence failed closed."""


def _same(actual: Any, expected: Any, context: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        raise ContinuationAuthorizationError(f"{context} mismatch")
    if isinstance(expected, dict):
        for key, value in expected.items():
            _same(actual[key], value, f"{context}.{key}")
    elif isinstance(expected, list):
        for index, value in enumerate(expected):
            _same(actual[index], value, f"{context}[{index}]")


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ContinuationAuthorizationError(f"{context} must be an object")
    return value


def _sha(value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ContinuationAuthorizationError("a trusted lowercase SHA-256 is required")
    return value


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContinuationAuthorizationError("duplicate JSON field")
        result[key] = value
    return result


def _json(raw: bytes) -> dict[str, Any]:
    def invalid(value: str) -> None:
        raise ContinuationAuthorizationError(f"non-finite JSON constant: {value}")

    def finite_float(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ContinuationAuthorizationError("non-finite JSON number")
        return result

    try:
        value = json.loads(
            raw,
            object_pairs_hook=_unique,
            parse_constant=invalid,
            parse_float=finite_float,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ContinuationAuthorizationError("invalid authorization evidence JSON") from exc
    return _mapping(value, "JSON")


def _windows(relative: str) -> str:
    return str(PureWindowsPath(PROJECT_ROOT_WINDOWS, *relative.split("/")))


def _project_root() -> Path:
    return Path(PROJECT_ROOT_WINDOWS if os.name == "nt" else "/mnt/c/Projects/Trackmania-RL")


def _read_pinned(path: Path, expected: str, pins: dict[Path, str]) -> bytes:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ContinuationAuthorizationError(f"required evidence unavailable: {path}") from exc
    _same(hashlib.sha256(raw).hexdigest(), _sha(expected), f"evidence SHA-256 {path.name}")
    pins[path] = expected
    return raw


def _recheck(pins: Mapping[Path, str]) -> None:
    for path, expected in pins.items():
        _read_pinned(path, expected, {})


def _scope() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "qrsac_independent_pedals_one_window_authorization_v1",
        "grant_path": _windows(AUTHORIZATION_RELATIVE),
        "authorized_session_tag": AUTHORIZED_SESSION_TAG,
        "mode": "LongLearningValidation",
        "target_learner_root_wsl": _target_learner_root(),
        "target_service_root_windows": _windows(_target_service_root()),
        "target_collector_root_windows": _windows(_target_collector_root()),
        "bounded_continuation_authorized": True,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "source_service_generation": SOURCE_SERVICE_GENERATION,
        "next_service_generation": NEXT_SERVICE_GENERATION,
        "first_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
        "ending_environment_steps": SOURCE_ENVIRONMENT_STEPS + 25000,
        "ending_training_updates": SOURCE_TRAINING_UPDATES + 25000,
        "max_new_transitions": 25000,
        "additional_evaluation_gate_relative_steps": [5000, 10000, 25000],
        "actor_freeze_restart": False,
        "original_freeze_start_training_update": 1250445,
        "original_unfreeze_training_update": 1255445,
        "source_full_state_loader_required": True,
        "required_recovery_evidence_schema_version": 2,
        "final_checkpoint_resume_requires_clean_stop_and_audit": True,
        "infinite_authorized": False,
        "promotion_authorized": False,
        "stable_champion_role_write_authorized": False,
    }


def _target_learner_root() -> str:
    return "/home/user/tmrl-runs/qrsac-speed-vnext-independent-pedals-v1-" + AUTHORIZED_SESSION_TAG


def _target_service_root() -> str:
    return _BASE + "service-speed-vnext-independent-pedals-v1-" + AUTHORIZED_SESSION_TAG


def _target_collector_root() -> str:
    return _BASE + "windows-collector-speed-vnext-independent-pedals-v1-" + AUTHORIZED_SESSION_TAG


def _check_source_sections(descriptor: dict[str, Any]) -> None:
    identity = _mapping(descriptor.get("identity"), "source identity")
    for key, expected in (
        ("algorithm", "qrsac"),
        ("n_step", 5),
        ("config_sha256", CONFIG_SHA256),
        ("bundle_sha256", BUNDLE_SHA256),
        ("continuation_identity_sha256", IDENTITY_SHA256),
    ):
        _same(identity.get(key), expected, f"source identity {key}")
    session = _mapping(descriptor.get("source_session"), "source session")
    for key, expected in (
        ("session_tag", SOURCE_SESSION_TAG),
        ("run_id", RUN_ID),
        ("lineage_id", LINEAGE_ID),
    ):
        _same(session.get(key), expected, f"source session {key}")
    _same(
        session.get("launch_manifest_path"),
        _windows(_EVIDENCE["source_launch_manifest"][0]),
        "source manifest path",
    )
    checkpoint = _mapping(descriptor.get("checkpoint"), "full source")
    for key, expected in (
        ("path_wsl", SOURCE_CHECKPOINT_PATH),
        ("sha256", SOURCE_CHECKPOINT_SHA256),
        ("environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("training_updates", SOURCE_TRAINING_UPDATES),
        ("checkpointed_transition_id", SOURCE_ENVIRONMENT_STEPS),
        ("checkpointed_transition_sha256", SOURCE_TRANSITION_SHA256),
        ("service_generation", 1),
        ("clean_stop_reason", "max_environment_steps"),
    ):
        _same(checkpoint.get(key), expected, f"full source {key}")
    audit = _mapping(descriptor.get("audit"), "source audit")
    for key, expected in (
        ("path", _windows(_EVIDENCE["structural_audit"][0])),
        ("sha256", _EVIDENCE["structural_audit"][1]),
        ("kind", "qrsac_independent_pedals_long_learning_validation_audit_v1"),
        ("status", "passed"),
    ):
        _same(audit.get(key), expected, f"source audit {key}")
    collector = _mapping(descriptor.get("collector"), "collector")
    for key, expected in (
        ("state_root", _windows(_SERVICE + "collector-state")),
        ("summary_path", _windows(_EVIDENCE["collector_summary"][0])),
        ("summary_sha256", _EVIDENCE["collector_summary"][1]),
        ("spool_queue_depth", 0),
        ("transport_queue_depth", 0),
        ("stopped_reason", "max_environment_steps"),
    ):
        _same(collector.get(key), expected, f"collector {key}")


def _check_training_evidence(evidence: Mapping[str, dict[str, Any]]) -> None:
    audit = evidence["structural_audit"]
    for key, expected in (
        ("schema_version", 1),
        ("ok", True),
        ("status", "passed"),
        ("continuation_authorized", False),
        ("nonpromotable", True),
        ("kind", "qrsac_independent_pedals_long_learning_validation_audit_v1"),
        ("pure_rl", True),
        ("manual_or_demonstration_data", False),
    ):
        _same(audit.get(key), expected, f"historical structural audit {key}")
    checkpoints = _mapping(audit.get("checkpoints"), "audit checkpoints")
    _same(checkpoints.get("final_sha256"), SOURCE_CHECKPOINT_SHA256, "audit full final")
    _same(checkpoints.get("strict_production_resume_load"), True, "historical full resume")
    counters = _mapping(audit.get("counters"), "audit counters")
    for key, expected in (
        ("ending_environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("ending_training_updates", SOURCE_TRAINING_UPDATES),
        ("environment_steps_added", 25000),
        ("training_updates_added", 25000),
    ):
        _same(counters.get(key), expected, f"audit {key}")
    contract = _mapping(audit.get("long_learning_contract"), "original freeze contract")
    _same(contract.get("actor_freeze_restarted"), False, "original freeze unchanged")
    _same(contract.get("original_unfreeze_training_update"), 1255445, "completed original freeze")
    custody = evidence["completed_custody"]
    for key, expected in (
        ("session_tag", SOURCE_SESSION_TAG),
        ("structural_audit_only", True),
        ("continuation_authorized", False),
        ("infinite_authorized", False),
    ):
        _same(custody.get(key), expected, f"custody {key}")
    _same(custody.get("counters"), counters, "custody counter equality")
    summary = evidence["collector_summary"]
    _same(summary.get("ok"), True, "collector clean success")
    _same(summary.get("distributed_identity_sha256"), IDENTITY_SHA256, "collector identity")
    for key, expected in (
        ("run_id", RUN_ID),
        ("lineage_id", LINEAGE_ID),
        ("max_environment_steps", 25000),
    ):
        _same(summary.get(key), expected, f"collector summary {key}")
    stopped = _mapping(summary.get("summary"), "collector counters")
    _same(stopped.get("environment_steps"), SOURCE_ENVIRONMENT_STEPS, "collector ending boundary")
    _same(stopped.get("stopped_reason"), "max_environment_steps", "collector clean reason")
    transport = _mapping(summary.get("collector_transport"), "collector transport")
    for key, expected in (
        ("cleanly_stopped", True),
        ("connected", False),
        ("healthy", True),
        ("queue_depth", 0),
        ("inflight", 0),
        ("spool_checkpointed_through", SOURCE_ENVIRONMENT_STEPS),
        ("spool_accepted_through", SOURCE_ENVIRONMENT_STEPS),
    ):
        _same(transport.get(key), expected, f"collector drain {key}")
    spool = evidence["collector_spool_manifest"]
    for key, expected in (
        ("kind", "collector_spool"),
        ("base_transition_id", 1280478),
        ("checkpointed_through", SOURCE_ENVIRONMENT_STEPS),
        ("chain_anchor_sha256", SOURCE_TRANSITION_SHA256),
    ):
        _same(spool.get(key), expected, f"collector spool {key}")
    hello = _mapping(spool.get("hello"), "collector spool lineage")
    for key, expected in (
        ("run_id", RUN_ID),
        ("lineage_id", LINEAGE_ID),
        ("continuation_identity_sha256", IDENTITY_SHA256),
    ):
        _same(hello.get(key), expected, f"collector spool identity {key}")
    launch = evidence["source_launch_manifest"]
    for key, expected in (
        ("session_tag", SOURCE_SESSION_TAG),
        ("service_generation", 1),
        ("final_environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("final_training_updates", SOURCE_TRAINING_UPDATES),
        ("run_id", RUN_ID),
        ("lineage_id", LINEAGE_ID),
        ("config_sha256", CONFIG_SHA256),
        ("bundle_sha256", BUNDLE_SHA256),
        ("continuation_identity_sha256", IDENTITY_SHA256),
        ("steps", 25000),
    ):
        _same(launch.get(key), expected, f"source launch {key}")


def _check_equivalence(proof: dict[str, Any]) -> None:
    for key, expected in (
        ("schema_version", 1),
        ("kind", "tmrl_pb_goal_window04_gate_to_full_final_state_equivalence_v1"),
        ("full_final_checkpoint_sha256", SOURCE_CHECKPOINT_SHA256),
        ("gate_checkpoint_sha256", GATE_SHA256),
        ("full_final_kind", "distributed_final"),
        ("full_final_resume_eligible", True),
        ("full_final_clean_stop_reason", "max_environment_steps"),
        ("strict_resume_loader_passed", True),
        ("whole_learner_state_equal", True),
        ("gpu_update_generator_equal", True),
        ("environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("training_updates", SOURCE_TRAINING_UPDATES),
        ("actor_parameter_digest", SOURCE_ACTOR_DIGEST),
        ("evaluated_gate_actor_digest", SOURCE_ACTOR_DIGEST),
        (
            "learner_state_sha256",
            "bd2511b76742ea4cc44abe59190d674006f92415f8669b05e41059a15a02570f",
        ),
    ):
        _same(proof.get(key), expected, f"full-state equivalence {key}")
    components = _mapping(proof.get("learner_component_digests"), "learner components")
    _same(
        set(components),
        set(
            (
                "action_dim",
                "actor",
                "actor_optimizer",
                "algorithm",
                "alpha_optimizer",
                "config",
                "critic",
                "critic_optimizer",
                "log_alpha",
                "numpy_random_state",
                "observation_dim",
                "policy_guard",
                "python_random_state",
                "schema_version",
                "seed",
                "target_critic",
                "torch_random_state",
                "updates",
            )
        ),
        "complete learner components",
    )
    for name, component in components.items():
        value = _mapping(component, "learner component")
        _same(set(value), {"equal", "final_sha256", "gate_sha256"}, "component fields")
        _same(value["equal"], True, f"component {name} equal")
        _same(_sha(value["final_sha256"]), _sha(value["gate_sha256"]), f"component {name} digest")
    runtime = _mapping(proof.get("final_runtime"), "full runtime")
    for key, expected in (
        ("service_generation", 1),
        ("transition_id", SOURCE_ENVIRONMENT_STEPS),
        ("transition_sha256", SOURCE_TRANSITION_SHA256),
        ("run_id", RUN_ID),
        ("lineage_id", LINEAGE_ID),
        ("migration_bundle_sha256", BUNDLE_SHA256),
        ("resume_eligible", True),
    ):
        _same(runtime.get(key), expected, f"full runtime {key}")
    # Deliberately do NOT demand gate/final enclosing replay+n-step core identity.
    _same(runtime.get("core_state_sha256"), proof.get("final_core_state_sha256"), "final core pin")
    _sha(proof.get("final_core_state_sha256"))
    _sha(proof.get("gate_core_state_sha256"))


def _check_performance(
    evidence: Mapping[str, dict[str, Any]], root: Path, pins: dict[Path, str]
) -> None:
    plan, results = evidence["performance_preregistration"], evidence["performance_results"]
    _same(plan.get("block_order"), ["candidate", "source", "source", "candidate"], "block order")
    _same(plan.get("attempts_per_block"), 5, "preregistered attempts")
    _same(plan.get("total_attempts"), 20, "preregistered total")
    _same(
        results.get("preregistration_sha256"),
        _EVIDENCE["performance_preregistration"][1],
        "results preregistration pin",
    )
    _same(results.get("ok"), True, "performance results success")
    _same(results.get("status"), "passed_preregistered_bounded_comparison_gate", "performance gate")
    _same(results.get("comparison_identity_sha256"), COMPARISON_SHA256, "comparison identity")
    _same(
        results.get("source_checkpoint_sha256"),
        ORIGINAL_STABLE_SHA256,
        "comparison original source",
    )
    _same(results.get("candidate_evaluation_gate_sha256"), GATE_SHA256, "comparison evaluated gate")
    _same(
        results.get("candidate_full_final_checkpoint_sha256"),
        SOURCE_CHECKPOINT_SHA256,
        "comparison full final binding",
    )
    _same(
        results.get("performance_promotion_or_continuation_authorized_by_this_results_record"),
        False,
        "historical results authority unchanged",
    )
    blocks = results.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 4:
        raise ContinuationAuthorizationError("exactly four replication blocks required")
    candidate: list[int] = []
    source: list[int] = []
    medians: list[float] = []
    progress: dict[str, list[float]] = {"candidate": [], "source": []}
    for index, raw_block in enumerate(blocks):
        block = _mapping(raw_block, "replication block")
        arm = "candidate" if index in (0, 3) else "source"
        label = f"{index + 1:02d}-{arm}"
        _same(block.get("block"), label, "counterbalanced block")
        directory = root / "dist/eval" / f"pb-goal-history-window04-rep-{label}-five-20261013"
        summary = _json(
            _read_pinned(directory / "summary.json", _sha(block.get("summary_sha256")), pins)
        )
        rows_raw = _read_pinned(
            directory / "attempts.jsonl", _sha(block.get("attempts_sha256")), pins
        )
        if not rows_raw.endswith(b"\n"):
            raise ContinuationAuthorizationError("replication rows are not complete")
        rows = [_json(row) for row in rows_raw.splitlines()]
        _same(len(rows), 5, "five actual attempts")
        _same(summary.get("ok"), True, "actual evaluation success")
        _same(summary.get("status"), "complete", "actual evaluation complete")
        _same(summary.get("error"), None, "actual evaluation error")
        _same(summary.get("post_verification_error"), None, "actual post-verification error")
        _same(
            summary.get("protected_files_before"),
            summary.get("protected_files_after"),
            "actual protected inputs unchanged",
        )
        protected = summary.get("protected_files_before")
        if not isinstance(protected, list) or not protected:
            raise ContinuationAuthorizationError("actual protected input pins are missing")
        _same(
            summary.get("policy_source_before"),
            summary.get("policy_source_after"),
            "actual frozen source unchanged",
        )
        source_record = _mapping(summary.get("policy_source_before"), "actual frozen source")
        _same(
            _mapping(source_record.get("checkpoint"), "actual checkpoint").get("sha256"),
            GATE_SHA256 if arm == "candidate" else ORIGINAL_STABLE_SHA256,
            "actual evaluated checkpoint",
        )
        _same(
            source_record.get("checkpoint_kind"),
            "distributed_evaluation_gate" if arm == "candidate" else "distributed_final",
            "actual evaluated checkpoint kind",
        )
        isolation = _mapping(summary.get("isolation"), "actual evaluation isolation")
        for name, isolated in (
            ("deterministic_actor_mean_only", True),
            ("parameters_frozen", True),
            ("gradient_updates", False),
            ("learner_service_contacted", False),
            ("manual_or_demonstration_data", False),
            ("optimizer_created", False),
            ("replay_buffer_created", False),
            ("replay_writes", False),
            ("torch_gradient_mode_enabled", False),
        ):
            _same(isolation.get(name), isolated, f"actual isolation {name}")
        awake = _mapping(summary.get("keep_awake"), "actual keep-awake")
        _same(awake.get("active_during_evaluation"), True, "actual keep-awake active")
        _same(awake.get("cleared_on_shutdown"), True, "actual keep-awake cleared")
        neutral = _mapping(summary.get("immediate_neutral_proof"), "actual neutral shutdown")
        _same(neutral.get("ok"), True, "actual neutral shutdown success")
        neutral_frames = neutral.get("frames")
        if type(neutral_frames) is not int or neutral_frames < 8:
            raise ContinuationAuthorizationError("eight actual neutral shutdown frames required")
        for name in ("max_abs_steer", "max_brake", "max_gas"):
            control = neutral.get(name)
            if isinstance(control, bool) or not isinstance(control, (int, float)) or control != 0:
                raise ContinuationAuthorizationError("actual shutdown controls are not neutral")
        inner = _mapping(summary.get("summary"), "actual evaluation summary")
        digest = (
            SOURCE_ACTOR_DIGEST
            if arm == "candidate"
            else ("04baf0bea23f24b98ee42dee3ad83642466da31b5dcfa8bddbe6eb6c3a7d5362")
        )
        for key, expected in (
            ("parameter_digest_before", digest),
            ("parameter_digest_after", digest),
            ("attempts_requested", 5),
            ("attempts_completed", 5),
            ("finish_count", 5),
            ("control_interruptions", 0),
        ):
            _same(inner.get(key), expected, f"actual evaluation {key}")
        _same(
            _mapping(summary.get("comparison_identity"), "comparison").get("sha256"),
            COMPARISON_SHA256,
            "actual comparison identity",
        )
        times: list[int] = []
        for number, row in enumerate(rows, 1):
            for key, expected in (
                ("attempt", number),
                ("reason", "finish"),
                ("terminated", True),
                ("truncated", False),
                ("control_interruptions", 0),
                ("replay_write", False),
                ("gradient_update", False),
                ("stochastic_sampling", False),
                ("training_data", False),
            ):
                _same(row.get(key), expected, f"actual attempt {key}")
            lap = row.get("finish_time_ms")
            if type(lap) is not int or lap <= 0:
                raise ContinuationAuthorizationError("positive actual lap finish required")
            times.append(lap)
            value = row.get("max_progress_m")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ContinuationAuthorizationError("finite actual progress required")
            progress[arm].append(float(value))
        _same(block.get("times"), times, "results versus actual rows")
        _same(inner.get("finish_times_ms"), times, "summary versus actual rows")
        medians.append(float(median(times)))
        (candidate if arm == "candidate" else source).extend(times)
    if not (
        median(candidate) < median(source) and medians[0] < medians[1] and medians[3] < medians[2]
    ):
        raise ContinuationAuthorizationError("actual preregistered performance comparison failed")
    # The published, externally pinned decision is for THESE twenty rows only. Bind its
    # rounded progress statistics rather than inventing a new material-regression margin.
    for progress_key, computed_progress in (
        ("candidate_pooled_median_progress_m", round(median(progress["candidate"]), 8)),
        ("source_pooled_median_progress_m", round(median(progress["source"]), 8)),
        (
            "pooled_median_progress_difference_m",
            round(
                median(progress["candidate"]) - median(progress["source"]),
                7,
            ),
        ),
    ):
        observed_progress = results.get(progress_key)
        if (
            isinstance(observed_progress, bool)
            or not isinstance(observed_progress, (int, float))
            or observed_progress != computed_progress
        ):
            raise ContinuationAuthorizationError("actual pooled progress statistics mismatch")
    for key, result_expected in (
        ("candidate_finish_times_ms", candidate),
        ("source_finish_times_ms", source),
        ("candidate_finish_count", 10),
        ("source_finish_count", 10),
        ("control_interruptions", 0),
        ("unexpected_resets", 0),
        ("statistical_significance_claimed", False),
    ):
        _same(results.get(key), result_expected, f"replication results {key}")
    for key, computed in (
        ("candidate_median_finish_time_ms", median(candidate)),
        ("source_median_finish_time_ms", median(source)),
        ("median_improvement_ms", median(source) - median(candidate)),
        ("mean_improvement_ms", mean(source) - mean(candidate)),
    ):
        value = results.get(key)
        if type(value) not in (int, float) or value != computed:
            raise ContinuationAuthorizationError(f"computed replication {key} mismatch")


def build_continuation_authorization(
    *,
    evidence_root: Path,
    authorized_session_tag: str,
) -> dict[str, Any]:
    """Deterministic candidate payload; publication and strict full load are external."""
    _same(authorized_session_tag, AUTHORIZED_SESSION_TAG, "authorized one-window session")
    _same(evidence_root.resolve(), _project_root().resolve(), "canonical evidence root")
    pins: dict[Path, str] = {}
    evidence: dict[str, dict[str, Any]] = {}
    for name, (relative, digest) in _EVIDENCE.items():
        raw = _read_pinned(evidence_root / Path(relative), digest, pins)
        if relative.endswith(".json"):
            evidence[name] = _json(raw)
    descriptor = evidence["diagnostic_descriptor"]
    _same(descriptor.get("schema_version"), 1, "original descriptor schema")
    _same(
        descriptor.get("kind"),
        "tmrl_qrsac_long_learning_validation_diagnostic",
        "original descriptor",
    )
    _same(descriptor.get("checkpoint", {}).get("resume_eligible"), False, "original non-authority")
    _check_source_sections(descriptor)
    _check_training_evidence(evidence)
    _check_equivalence(evidence["full_state_equivalence"])
    _check_performance(evidence, evidence_root, pins)
    result = {
        name: deepcopy(descriptor[name])
        for name in (
            "binding_sha256",
            "identity",
            "source_session",
            "checkpoint",
            "collector",
            "learner",
            "audit",
        )
    }
    result.update(schema_version=1, kind=AUTHORIZATION_KIND, status=AUTHORIZATION_STATUS)
    result["checkpoint"]["resume_eligible"] = True
    result["authorization"] = {
        **_scope(),
        "evidence": {
            name: {"path": _windows(relative), "sha256": digest}
            for name, (relative, digest) in _EVIDENCE.items()
        },
    }
    _recheck(pins)
    return result


_ADMISSION_TOKEN = object()


@dataclass(frozen=True, slots=True)
class ContinuationAuthorization:
    path: Path
    sha256: str
    _payload_json: str
    _admission_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._admission_token is not _ADMISSION_TOKEN:
            raise ContinuationAuthorizationError(
                "authorization must be admitted by the pinned loader"
            )

    @property
    def payload(self) -> dict[str, Any]:
        return _json(self._payload_json.encode())

    @property
    def authorized_session_tag(self) -> str:
        return AUTHORIZED_SESSION_TAG

    @property
    def checkpoint_sha256(self) -> str:
        return SOURCE_CHECKPOINT_SHA256

    @property
    def environment_steps(self) -> int:
        return SOURCE_ENVIRONMENT_STEPS

    @property
    def training_updates(self) -> int:
        return SOURCE_TRAINING_UPDATES

    @property
    def transition_sha256(self) -> str:
        return SOURCE_TRANSITION_SHA256

    @property
    def service_generation(self) -> int:
        return SOURCE_SERVICE_GENERATION

    @property
    def next_service_generation(self) -> int:
        return NEXT_SERVICE_GENERATION

    @property
    def target_learner_root_wsl(self) -> str:
        return _target_learner_root()

    @property
    def target_service_root_windows(self) -> str:
        return _windows(_target_service_root())

    @property
    def target_collector_root_windows(self) -> str:
        return _windows(_target_collector_root())

    @property
    def target_service_root(self) -> str:
        return self.target_service_root_windows

    @property
    def target_collector_root(self) -> str:
        return self.target_collector_root_windows

    def verify_target(
        self,
        *,
        session_tag: str,
        learner_root: str | Path,
        collector_root: str | Path | None = None,
        service_root: str | Path | None = None,
    ) -> None:
        _same(session_tag, AUTHORIZED_SESSION_TAG, "one-window target session")
        _same(str(learner_root), self.target_learner_root_wsl, "one-window learner root")
        for observed, relative, context in (
            (collector_root, _target_collector_root(), "collector"),
            (service_root, _target_service_root(), "service"),
        ):
            if observed is not None:
                normalized = str(observed).replace("\\", "/")
                choices = (
                    _windows(relative).replace("\\", "/"),
                    "/mnt/c/Projects/Trackmania-RL/" + relative,
                )
                if normalized not in choices:
                    raise ContinuationAuthorizationError(f"one-window {context} root mismatch")

    def declaration(self) -> dict[str, Any]:
        return {**_scope(), "grant_sha256": self.sha256}

    def validate_current(self) -> None:
        load_continuation_authorization(
            self.path, self.sha256, expected_session_tag=self.authorized_session_tag
        )

    def verify_source(
        self,
        *,
        checkpoint_sha256: str,
        environment_steps: int,
        training_updates: int,
        transition_sha256: str,
        service_generation: int,
        run_id: str,
        lineage_id: str,
        config_sha256: str,
        identity_sha256: str,
        bundle_sha256: str,
        checkpoint_path: str | Path,
    ) -> None:
        observed = {
            "checkpoint_sha256": checkpoint_sha256,
            "environment_steps": environment_steps,
            "training_updates": training_updates,
            "transition_sha256": transition_sha256,
            "service_generation": service_generation,
            "run_id": run_id,
            "lineage_id": lineage_id,
            "config_sha256": config_sha256,
            "identity_sha256": identity_sha256,
            "bundle_sha256": bundle_sha256,
        }
        expected = {
            "checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "training_updates": SOURCE_TRAINING_UPDATES,
            "transition_sha256": SOURCE_TRANSITION_SHA256,
            "service_generation": 1,
            "run_id": RUN_ID,
            "lineage_id": LINEAGE_ID,
            "config_sha256": CONFIG_SHA256,
            "identity_sha256": IDENTITY_SHA256,
            "bundle_sha256": BUNDLE_SHA256,
        }
        for key, value in expected.items():
            _same(observed[key], value, f"authoritative full source {key}")
        path = str(checkpoint_path).replace("\\", "/")
        unc = "//wsl.localhost/Ubuntu-24.04" + SOURCE_CHECKPOINT_PATH
        if path not in (SOURCE_CHECKPOINT_PATH, unc):
            raise ContinuationAuthorizationError(
                "only the exact full final checkpoint path is authorized"
            )


def load_continuation_authorization(
    path: Path,
    expected_sha256: str,
    *,
    expected_session_tag: str | None = None,
) -> ContinuationAuthorization:
    """Recompute acceptance from trusted pins and actual rows, never self-claimed flags."""
    pins: dict[Path, str] = {}
    path = path.expanduser().resolve()
    _same(path, (_project_root() / AUTHORIZATION_RELATIVE).resolve(), "canonical grant path")
    expected_sha256 = _sha(expected_sha256)
    raw = _read_pinned(path, expected_sha256, pins)
    payload = _json(raw)
    if expected_session_tag is not None:
        _same(expected_session_tag, AUTHORIZED_SESSION_TAG, "caller authorized session")
    expected = build_continuation_authorization(
        evidence_root=_project_root(),
        authorized_session_tag=AUTHORIZED_SESSION_TAG,
    )
    _same(payload, expected, "exact prospective grant schema/content")
    _recheck(pins)
    return ContinuationAuthorization(
        path,
        expected_sha256,
        json.dumps(payload, allow_nan=False),
        _ADMISSION_TOKEN,
    )
