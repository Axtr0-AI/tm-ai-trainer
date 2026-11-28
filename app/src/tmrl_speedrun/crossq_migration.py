"""Exact C78 actor/temperature warm start into an entirely fresh CrossQ-inspired branch.

The historical QR-SAC source is not a resumable CrossQ checkpoint. In particular,
its five-step replay, critics, optimizer moments, RNG streams and counters never
enter this one-step experiment. This module grants no live or promotion authority.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from tmrl_speedrun.algorithms.crossq import validate_crossq_critic_state_dict
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import (
    AlgorithmConfig,
    PolicyGuardConfig,
    ProjectConfig,
    config_summary,
    normalized_algorithm_config,
)
from tmrl_speedrun.distributed_migration import (
    CROSSQ_BRANCH_KIND,
    RNG_DERIVATION,
    DistributedMigrationBundle,
    DistributedMigrationError,
    _derive_rng_split,
    _file_sha256,
    _torch,
    _validate_identity,
    _validate_rng_stream,
    state_digest,
)
from tmrl_speedrun.elite_replay import (
    INDEPENDENT_PEDALS_ACTION_CONTRACT,
    EpisodeSuccessReplayArchive,
)
from tmrl_speedrun.nstep import NStepAccumulator
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

CASE = "hybrid_crossq_warmstart_v1"
BRANCH_KIND = CROSSQ_BRANCH_KIND
SOURCE_CHECKPOINT_SHA256 = "c78b1ea99599a5ed79cb669627eed820b2d210adc218617adc89ed27a183817a"
SOURCE_ACTOR_SHA256 = "ca28223e3795d8550e47e106b955f046ab3dca1bd6071a7739d30dd3da4dac63"
SOURCE_LOG_ALPHA_SHA256 = "a14d376c2efe4d51fde4a95be6ca64141c8a8356d8360112b41b4d60000d77c1"
# The immutable published bootstrap contains this exact freshly seeded Windows CPU
# critic. PyTorch 2.9.1's default Linear initialization differs by a few ULPs between
# its Windows CPU and Linux ROCm builds even with the same CPU generator state. Bind the
# independently published bytes explicitly rather than treating platform-local floating
# math as a portable derivation. Every non-critic bootstrap field still reconstructs.
PUBLISHED_INITIAL_CRITIC_SHA256 = (
    "513977c61951652363c3a20a94eee4781ea0795ee770192aecc1bb05ba7d53de"
)
SOURCE_IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_CONFIRMATION_SHA256 = "8859f752ca93f60d02ccbbf6508bc2f1f5264fbfa4413882c6b6a00c68f4a188"
SOURCE_ENVIRONMENT_STEPS = 1_323_991
SOURCE_TRAINING_UPDATES = 1_323_959
TARGET_SEED = 20261018
ZERO_CHAIN_SHA256 = "0" * 64
TARGET: dict[str, Any] = {
    "case": CASE,
    "experiment": "tmrl-hybrid-crossq-v1",
    "config_name": "tmrl-train-hybrid-crossq-v1.toml",
    "config_sha256": "3f32f6050308f0a563744ffbe428272f75bc3e418fd3a34a542ca0b441716e07",
    "identity_sha256": "92d6589926c79b06d03a6667f8efad1f2a8dec75bb0bfc5e4628191bb166fb96",
    "lineage_id": "tmrl-hybrid-crossq-v1-lineage-v1",
    "n_step": 1,
}
EQUIVALENCE_NOTE = (
    "CrossQ-inspired hybrid actor/temperature warm start only; not a FULL-state "
    "continuation, not an official CrossQ reproduction, and not bitwise-equivalent "
    "to the historical synchronous or QR-SAC learning stream."
)
_COUNTERS = (
    "environment_steps", "training_updates", "episodes_started", "episodes_completed",
    "automatic_resets", "finishes",
)
_SOURCE_LEARNER_FIELDS = (
    "schema_version", "algorithm", "observation_dim", "action_dim", "seed", "config",
    "actor", "log_alpha", "updates",
)
_PUBLISHED_CRITIC_LINEAR_FIELDS = frozenset(
    f"{critic}.{layer}.{parameter}"
    for critic in ("q1", "q2")
    for layer in (1, 4, 7)
    for parameter in ("weight", "bias")
)


def _same(actual: Any, expected: Any, label: str) -> None:
    if isinstance(actual, set) and isinstance(expected, set):
        actual, expected = sorted(actual), sorted(expected)
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError("CrossQ " + label + " differs")


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise DistributedMigrationError("CrossQ " + label + " must be an object")
    return value


@contextmanager
def _preserve_global_rng() -> Iterator[None]:
    """Do not consume caller RNG, including already-initialized CUDA streams."""
    torch = _torch()
    before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.random.set_rng_state(before[2])
        if cuda_before is not None:
            torch.cuda.set_rng_state_all(cuda_before)


def _validate_source(source: dict[str, Any], identity: dict[str, Any]) -> None:
    _same(set(source), {"config", "learner", "environment_steps", "training_updates",
                        "status", "centerline_sha256"}, "source projection fields")
    _validate_identity(identity, "CrossQ source identity")
    _same(identity["sha256"], SOURCE_IDENTITY_SHA256, "source identity pin")
    _same(source["centerline_sha256"], identity["centerline_sha256"], "source map pin")
    _same(_normalized_continuation_config(source["config"]), identity["config"],
          "source normalized configuration")
    _same(source["environment_steps"], SOURCE_ENVIRONMENT_STEPS, "historical environment count")
    _same(source["training_updates"], SOURCE_TRAINING_UPDATES, "historical update count")
    learner = _mapping(source["learner"], "source learner projection")
    _same(set(learner), set(_SOURCE_LEARNER_FIELDS), "source learner projection fields")
    for key, value in {"schema_version": 1, "algorithm": "qrsac", "observation_dim": 106,
                       "action_dim": 3, "updates": SOURCE_TRAINING_UPDATES}.items():
        _same(learner[key], value, "source learner " + key)
    _same(normalized_algorithm_config(learner["config"]),
          normalized_algorithm_config(identity["config"]["algorithm"]),
          "source learner configuration")
    _same(learner["seed"], identity["config"]["experiment"]["seed"], "source seed")
    _same(state_digest(learner["actor"]), SOURCE_ACTOR_SHA256, "source actor pin")
    torch = _torch()
    alpha = learner["log_alpha"]
    if (not torch.is_tensor(alpha) or alpha.dtype != torch.float32 or tuple(alpha.shape) != ()
            or not bool(torch.isfinite(alpha).item())
            or not bool(torch.isfinite(alpha.exp()).item()) or alpha.exp().item() <= 0):
        raise DistributedMigrationError("CrossQ source log-alpha must be finite positive float32")
    _same(state_digest(alpha), SOURCE_LOG_ALPHA_SHA256, "source log-alpha pin")
    _same(source["status"], {"stopped_reason": "error:UnsafeInputError", "interrupted": False},
          "historical failed source status remains unchanged")


def _validate_target(source: dict[str, Any], snapshot: dict[str, Any],
                     identity: dict[str, Any]) -> None:
    _validate_identity(identity, "CrossQ target identity")
    _same(identity["sha256"], TARGET["identity_sha256"], "registered target identity")
    if PureWindowsPath(snapshot["source_path"]).name != TARGET["config_name"]:
        raise DistributedMigrationError("CrossQ target filename differs")
    expected = copy.deepcopy(source["config"])
    expected["source_path"] = snapshot["source_path"]
    expected["experiment"].update(name=TARGET["experiment"], seed=TARGET_SEED)
    expected["algorithm"].update(
        name="hybrid_crossq_v1", critic_type="scalar", num_quantiles=1, n_step=1,
        critic_lr=0.001, warmup_steps=256,
    )
    expected["replay"]["batch_size"] = 256
    expected["protected_replay"].update(
        samples_per_batch=32, retention_policy="fifo_success_v1", top_k_episodes=20,
    )
    expected["policy_guard"]["actor_update_interval"] = 1
    expected["checkpoint"].update(
        root="checkpoints/" + TARGET["experiment"],
        evaluation_gate_relative_steps=(5000, 10000, 25000, 50000),
    )
    expected["metrics"]["root"] = "runs/" + TARGET["experiment"]
    _same(snapshot, expected, "only declared CrossQ/configuration/ownership changes")
    _same(_normalized_continuation_config(snapshot), identity["config"], "target normalization")
    core = {
        "schema_version": 1, "config": _normalized_continuation_config(snapshot),
        "centerline_sha256": source["centerline_sha256"], "observation_dim": 106,
        "action_dim": 3, "learner_schema_version": 2, "replay_schema_version": 2,
        "normalization": "fixed_config_v1", "sha256": identity["sha256"],
    }
    _same(identity, core, "CrossQ learner schema2 with unchanged observation/map/action")


def _fresh_rng() -> tuple[str, Any, Any]:
    generator = _torch().Generator(device="cpu")
    generator.manual_seed(TARGET_SEED)
    return _derive_rng_split(SOURCE_CHECKPOINT_SHA256, generator.get_state())


def _bootstrap(source: dict[str, Any], snapshot: dict[str, Any],
               identity: dict[str, Any]) -> dict[str, Any]:
    _validate_target(source, snapshot, identity)
    settings = copy.deepcopy(snapshot["algorithm"])
    settings["hidden_sizes"] = tuple(settings["hidden_sizes"])
    settings["device"] = "cpu"
    algorithm = AlgorithmConfig(**settings)
    guard = PolicyGuardConfig(**snapshot["policy_guard"])
    learner = SACLearner(106, algorithm, seed=TARGET_SEED, policy_guard=guard)
    learner.actor.load_state_dict(source["learner"]["actor"], strict=True)
    with learner.torch.no_grad():
        learner.log_alpha.copy_(source["learner"]["log_alpha"])
    learner.configure_reference_policy(source["learner"]["actor"], anchor_start_updates=0)
    state = copy.deepcopy(learner.state_dict())
    state["config"] = copy.deepcopy(snapshot["algorithm"])
    _, learner_rng, _ = _fresh_rng()
    state["torch_random_state"] = learner_rng.reference_cpu_state.clone()
    state["numpy_random_state"] = np.random.RandomState(learner_rng.seed & 0xFFFFFFFF).get_state()
    state["python_random_state"] = random.Random(learner_rng.seed).getstate()
    replay = ReplayBuffer(snapshot["replay"]["capacity"], 106,
                          storage_dtype=snapshot["replay"]["storage_dtype"], seed=TARGET_SEED)
    protected = snapshot["protected_replay"]
    archive = EpisodeSuccessReplayArchive(
        protected["capacity"], 106, retention_policy=protected["retention_policy"],
        top_k_episodes=protected["top_k_episodes"],
        source_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        samples_per_batch=protected["samples_per_batch"],
        storage_dtype=snapshot["replay"]["storage_dtype"], seed=TARGET_SEED,
        n_step=1, gamma=algorithm.gamma,
        action_contract=INDEPENDENT_PEDALS_ACTION_CONTRACT,
    )
    return {
        "schema_version": 2, "kind": "distributed_branch_bootstrap",
        "training_source": "continued_pure_rl_policy", "effective_device": "cuda:0",
        "config": copy.deepcopy(snapshot), "continuation_identity": copy.deepcopy(identity),
        "learner": state, "replay": replay.state_dict(include_data=True),
        "protected_success_replay": archive.state_dict(),
        "n_step_accumulator": NStepAccumulator(
            n_step=1, gamma=algorithm.gamma, observation_dim=106, action_dim=3,
            component_names=tuple(replay.component_names),
        ).state_dict(),
        "counters": dict.fromkeys(_COUNTERS, 0),
        "achievements": {"best_progress_m": 0.0, "best_finish_time_ms": None},
        "normalization": {"schema_version": 1, "kind": "fixed_config", "learned_state": None},
        "environment_state": {"resumable": False, "fresh_race_reset_required": True},
        "lineage": {"generation": 0, "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                    "pure_rl": True, "crossq_warmstart": _branch(identity)},
        "status": {"stopped_reason": "crossq_actor_temperature_fresh_bootstrap",
                   "interrupted": False},
        "parameter_change": {"schema_version": 1, "kind": BRANCH_KIND,
                             "actor_and_log_alpha_only": True},
    }


def _branch(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": BRANCH_KIND, "case": CASE, "target_lineage_id": TARGET["lineage_id"],
        "target_continuation_identity_sha256": identity["sha256"],
        "initial_transition_sha256": ZERO_CHAIN_SHA256, "n_step": 1,
        "historical_source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "historical_source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_full_resume_authorized": False, "source_failed_status_relabelled": False,
        "state_transfer": {"actor": "exact", "log_alpha": "exact",
                           "reference_actor": "exact_source_actor",
                           "all_other_source_learning_state": "excluded"},
        "fresh_state": ["critics_with_BRN", "actor_optimizer", "critic_optimizer",
                        "alpha_optimizer", "main_replay", "protected_replay", "n_step",
                        "rng_streams", "counters", "achievements", "lineage", "runtime"],
        "target_critic": None,
        "policy_guard": {"anchor_start_updates": 0, "unfreeze_update": 5000,
                         "freeze_unit": "actual_completed_learner_updates",
                         "actor_update_interval": 1},
        "protected_replay": {"semantics": "authenticated_complete_episodes_one_step",
                             "retention_policy": "fifo_success_v1",
                             "sampling": "uniform_episode_then_uniform_row",
                             "samples_per_batch": 32, "batch_size": 256},
        "official_crossq_reproduction": False,
        "training_authorized": False, "promotion_authorized": False,
        "infinite_training_authorized": False,
    }


def _integrity(source: dict[str, Any], payload: dict[str, Any]) -> dict[str, str]:
    return {"source_projection_sha256": state_digest(source),
            "source_actor_sha256": SOURCE_ACTOR_SHA256,
            "source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
            "initial_critic_sha256": state_digest(payload["learner"]["critic"]),
            "migrated_payload_sha256": state_digest(payload)}


def _validated_published_initial_critic(
    saved: Any,
    platform_template: Any,
) -> Mapping[str, Any]:
    """Authenticate one published critic while reconstructing its complete structure.

    Only the twelve Linear parameter tensors may replace platform-local regenerated
    values. The full external digest pins those values, while every BRN parameter and
    buffer must remain bit-identical to the locally reconstructed zero-update template.
    """

    if not isinstance(saved, Mapping) or not isinstance(platform_template, Mapping):
        raise DistributedMigrationError("CrossQ published critic state must be a mapping")
    saved_state = saved
    template_state = platform_template
    _same(
        state_digest(saved_state),
        PUBLISHED_INITIAL_CRITIC_SHA256,
        "exact immutable published fresh critic pin",
    )
    _same(set(saved_state), set(template_state), "published critic fields")
    torch = _torch()
    for name in sorted(saved_state):
        actual = saved_state[name]
        template = template_state[name]
        if (
            not torch.is_tensor(actual)
            or not torch.is_tensor(template)
            or actual.dtype != template.dtype
            or tuple(actual.shape) != tuple(template.shape)
        ):
            raise DistributedMigrationError(
                "CrossQ published critic tensor metadata differs for " + name
            )
        if actual.is_floating_point() and not bool(torch.isfinite(actual).all().item()):
            raise DistributedMigrationError(
                "CrossQ published critic tensor is non-finite for " + name
            )
        if name not in _PUBLISHED_CRITIC_LINEAR_FIELDS:
            _same(actual, template, "published critic fixed BRN state " + name)
    validate_crossq_critic_state_dict(saved_state, critic_updates=0, torch=torch)
    return copy.deepcopy(saved_state)


def _validate_bundle(bundle: DistributedMigrationBundle) -> None:
    _same(bundle.kind, BRANCH_KIND, "migration kind")
    provenance = bundle.provenance
    _same(set(provenance), {"parent_checkpoint_path", "parent_checkpoint_sha256",
                           "parent_checkpoint_schema_version", "source_device", "target_device",
                           "rng_derivation", "parent_torch_rng_sha256", "target_config_path",
                           "target_config_sha256", "source_confirmation_path",
                           "source_confirmation_sha256", "bitwise_equivalent_to_synchronous_stream",
                           "equivalence_note", "branch", "source_projection"}, "provenance fields")
    for key, value in {
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "parent_checkpoint_schema_version": 2, "source_device": "cuda:0",
        "target_device": "cuda:0", "rng_derivation": RNG_DERIVATION,
        "target_config_sha256": TARGET["config_sha256"],
        "source_confirmation_sha256": SOURCE_CONFIRMATION_SHA256,
        "bitwise_equivalent_to_synchronous_stream": False, "equivalence_note": EQUIVALENCE_NOTE,
    }.items():
        _same(provenance[key], value, "provenance " + key)
    for key in ("parent_checkpoint_path", "target_config_path", "source_confirmation_path"):
        if type(provenance[key]) is not str or not provenance[key]:
            raise DistributedMigrationError("CrossQ provenance path is missing")
    source = _mapping(provenance["source_projection"], "source projection")
    _validate_source(source, bundle.source_continuation_identity)
    snapshot = _mapping(bundle.migrated_checkpoint.get("config"), "target configuration")
    _same(snapshot["source_path"], provenance["target_config_path"], "target path binding")
    _validate_target(source, snapshot, bundle.distributed_continuation_identity)
    parent_rng_sha, learner_rng, collector_rng = _fresh_rng()
    _same(provenance["parent_torch_rng_sha256"], parent_rng_sha, "fresh RNG derivation input")
    _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, collector_rng)
    expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity)
    # Authenticate and substitute only the externally pinned fresh critic. This is the
    # same narrow portability rule used by the existing soft-return migration: all actor,
    # alpha, optimizer, replay, RNG, counter, lineage and configuration state continues to
    # be reconstructed and compared in full below.
    expected["learner"]["critic"] = _validated_published_initial_critic(
        bundle.migrated_checkpoint["learner"]["critic"],
        expected["learner"]["critic"],
    )
    _same(bundle.migrated_checkpoint, expected, "reconstructed complete fresh bootstrap")
    _same(provenance["branch"], _branch(bundle.distributed_continuation_identity),
          "branch declaration")
    _same(bundle.integrity, _integrity(source, expected), "integrity proof")


def validate_crossq_bundle(bundle: DistributedMigrationBundle) -> None:
    """Reconstruct every fresh value without consuming the caller's RNG streams."""
    try:
        with _preserve_global_rng():
            _validate_bundle(bundle)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        if isinstance(exc, DistributedMigrationError):
            raise
        raise DistributedMigrationError("CrossQ migration validation failed: " + str(exc)) from exc


def validate_crossq_initial_state(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    validate_crossq_bundle(bundle)
    return {"schema_version": 1, "kind": "tmrl_hybrid_crossq_initial_state_audit_v1",
            "ok": True, "case": CASE, "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "source_actor_sha256": SOURCE_ACTOR_SHA256,
            "source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
            "initial_critic_sha256": bundle.integrity["initial_critic_sha256"],
            "actor_reference_and_log_alpha_exact": True,
            "all_other_source_learning_state_excluded": True, "target_critic": None,
            "fresh_optimizers_replay_rng_counters_chain": True,
            "actor_freeze_actual_updates": 5000, "n_step": 1,
            "source_full_resume_authorized": False, "promotion_authorized": False,
            "infinite_training_authorized": False}


def create_crossq_migration(
    source_checkpoint: str | Path, *, expected_source_sha256: str, target_config: ProjectConfig,
    source_confirmation_path: str | Path, expected_source_confirmation_sha256: str,
    trust_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Decode only an explicitly trusted exact source; publish nothing and run no updates."""
    if trust_source_checkpoint is not True:
        raise DistributedMigrationError("CrossQ source requires explicit exact-SHA pickle trust")
    _same(expected_source_sha256, SOURCE_CHECKPOINT_SHA256, "approved source pin")
    _same(expected_source_confirmation_sha256, SOURCE_CONFIRMATION_SHA256, "confirmation pin")
    source_path = Path(source_checkpoint).expanduser().resolve()
    confirmation = Path(source_confirmation_path).expanduser().resolve()
    config_path = target_config.source_path.expanduser().resolve()
    pins = ((source_path, SOURCE_CHECKPOINT_SHA256), (confirmation, SOURCE_CONFIRMATION_SHA256),
            (config_path, TARGET["config_sha256"]))
    for path, digest in pins:
        _same(_file_sha256(path), digest, "input file SHA-256 " + str(path))
    with _preserve_global_rng():
        try:
            raw = _mapping(_torch().load(source_path, map_location="cpu", weights_only=False),
                           "trusted source checkpoint")
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise DistributedMigrationError("could not decode exact trusted CrossQ source") from exc
        for key, value in {"schema_version": 2, "kind": "distributed_final",
                           "training_source": "continued_pure_rl_policy",
                           "effective_device": "cuda:0"}.items():
            _same(raw.get(key), value, "source " + key)
        learner = _mapping(raw.get("learner"), "source learner")
        source = {"config": copy.deepcopy(raw["config"]),
                  "learner": {key: copy.deepcopy(learner[key]) for key in _SOURCE_LEARNER_FIELDS},
                  "environment_steps": raw["counters"]["environment_steps"],
                  "training_updates": raw["counters"]["training_updates"],
                  "status": copy.deepcopy(raw["status"]),
                  "centerline_sha256": raw["continuation_identity"]["centerline_sha256"]}
        source_identity = copy.deepcopy(raw["continuation_identity"])
        _validate_source(source, source_identity)
        snapshot = config_summary(target_config)
        identity = _continuation_identity(target_config, observation_dim=106)
        payload = _bootstrap(source, snapshot, identity)
        parent_rng_sha, learner_rng, collector_rng = _fresh_rng()
        bundle = DistributedMigrationBundle(
            kind=BRANCH_KIND,
            provenance={"parent_checkpoint_path": str(source_path),
                        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                        "parent_checkpoint_schema_version": 2,
                        "source_device": "cuda:0", "target_device": "cuda:0",
                        "rng_derivation": RNG_DERIVATION,
                        "parent_torch_rng_sha256": parent_rng_sha,
                        "target_config_path": str(config_path),
                        "target_config_sha256": TARGET["config_sha256"],
                        "source_confirmation_path": str(confirmation),
                        "source_confirmation_sha256": SOURCE_CONFIRMATION_SHA256,
                        "bitwise_equivalent_to_synchronous_stream": False,
                        "equivalence_note": EQUIVALENCE_NOTE, "source_projection": source,
                        "branch": _branch(identity)},
            source_continuation_identity=source_identity,
            distributed_continuation_identity=identity, migrated_checkpoint=payload,
            integrity=_integrity(source, payload), learner_gpu_rng=learner_rng,
            collector_action_rng=collector_rng,
        )
        _validate_bundle(bundle)
    for path, digest in pins:
        _same(_file_sha256(path), digest, "unchanged input file " + str(path))
    return bundle
