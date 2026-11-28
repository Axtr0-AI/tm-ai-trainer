"""Fresh, paired QR-SAC bootstraps from the confirmed own-policy actor and alpha.

This is not a FULL continuation. Only the two explicitly pinned source tensors are
live seed state; historical counters/status remain provenance. Both arms start a
new ZERO chain with identical fresh critics, optimizers, replay and RNG streams.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.algorithms.sac import migrate_sac_actor_to_qrsac
from tmrl_speedrun.config import (
    AlgorithmConfig,
    PolicyGuardConfig,
    ProjectConfig,
    config_summary,
    normalized_algorithm_config,
)
from tmrl_speedrun.distributed_migration import (
    EQUIVALENCE_NOTE,
    QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND,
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
from tmrl_speedrun.nstep import NStepAccumulator
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

SOFT_RETURN_PAIR_BRANCH_KIND = QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND
ONE_STEP_ARM = "one_step_soft_v1"
FIVE_STEP_ARM = "endpoint_only_five_step_v1"
TARGET_SEED = 20261017
TARGETS: dict[str, dict[str, Any]] = {
    ONE_STEP_ARM: {
        "experiment": "tmrl-qrsac-soft-return-pair-n1-v1",
        "config_name": "tmrl-train-qrsac-soft-return-pair-n1-v1.toml",
        "config_sha256": "91c9b8e8b09f1fa94f562c9f49947f5124228d17cb364edb6a0aa315b9f114fe",
        "identity_sha256": "73a73e0bd2737a61f26c3dafa262f5bd663ef509f918ef7f2e99bbe6723aa270",
        "n_step": 1,
        "lineage_id": "tmrl-qrsac-soft-return-pair-n1-v1-lineage-v1",
    },
    FIVE_STEP_ARM: {
        "experiment": "tmrl-qrsac-soft-return-pair-n5-v1",
        "config_name": "tmrl-train-qrsac-soft-return-pair-n5-v1.toml",
        "config_sha256": "9c4574cfea75129e2b0e1b2b68694e0834d3d01e328b129f25cf70ec6dc38cab",
        "identity_sha256": "8bb4906477ff2bb58f54670ded4441410216ff610d19d9fe7458362f9136a2d6",
        "n_step": 5,
        "lineage_id": "tmrl-qrsac-soft-return-pair-n5-v1-lineage-v1",
    },
}
SOURCE_CHECKPOINT_SHA256 = "c78b1ea99599a5ed79cb669627eed820b2d210adc218617adc89ed27a183817a"
SOURCE_ACTOR_SHA256 = "ca28223e3795d8550e47e106b955f046ab3dca1bd6071a7739d30dd3da4dac63"
SOURCE_LOG_ALPHA_SHA256 = "a14d376c2efe4d51fde4a95be6ca64141c8a8356d8360112b41b4d60000d77c1"
# Both immutable published arms contain these exact freshly seeded Windows CPU
# critic bytes. Re-running orthogonal QR initialization under Linux ROCm/LAPACK
# differs by a few ULPs; consumers must load this common frozen state, not demand
# cross-platform bitwise reproducibility from a numerical initialization routine.
PUBLISHED_INITIAL_CRITIC_SHA256 = "3e163f7fd0a3cb9fefd807cfb322a67bbb4154c58782b5d477742da6fa99d8b8"
SOURCE_IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_CONFIRMATION_SHA256 = "8859f752ca93f60d02ccbbf6508bc2f1f5264fbfa4413882c6b6a00c68f4a188"
SOURCE_ENVIRONMENT_STEPS = 1323991
SOURCE_TRAINING_UPDATES = 1323959
ZERO_CHAIN_SHA256 = "0" * 64
_COUNTERS = (
    "environment_steps",
    "training_updates",
    "episodes_started",
    "episodes_completed",
    "automatic_resets",
    "finishes",
)
_SOURCE_LEARNER_FIELDS = (
    "schema_version",
    "algorithm",
    "observation_dim",
    "action_dim",
    "seed",
    "config",
    "actor",
    "log_alpha",
    "updates",
)


def _same(actual: Any, expected: Any, context: str) -> None:
    if isinstance(actual, set) and isinstance(expected, set):
        actual, expected = sorted(actual), sorted(expected)
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError("soft-return pair " + context + " mismatch")


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DistributedMigrationError("soft-return pair " + context + " must be an object")
    return value


@contextmanager
def _preserve_global_rng() -> Iterator[None]:
    torch = _torch()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def _arm(snapshot: dict[str, Any]) -> tuple[str, int, str]:
    horizon = snapshot.get("algorithm", {}).get("n_step")
    if type(horizon) is not int or horizon not in {1, 5}:
        raise DistributedMigrationError("soft-return pair arm must have explicit n_step 1 or 5")
    name = f"tmrl-qrsac-soft-return-pair-n{horizon}-v1"
    if snapshot.get("experiment", {}).get("name") != name:
        raise DistributedMigrationError("soft-return pair experiment name/horizon mismatch")
    return (ONE_STEP_ARM if horizon == 1 else FIVE_STEP_ARM), horizon, name


def _validate_source_projection(source: dict[str, Any], identity: dict[str, Any]) -> None:
    _same(
        set(source),
        {
            "config",
            "learner",
            "environment_steps",
            "training_updates",
            "status",
            "centerline_sha256",
        },
        "source projection fields",
    )
    _validate_identity(identity, "soft-return source identity")
    _same(identity["sha256"], SOURCE_IDENTITY_SHA256, "source identity pin")
    _same(source["centerline_sha256"], identity["centerline_sha256"], "source map digest")
    _same(
        _normalized_continuation_config(source["config"]),
        identity["config"],
        "source snapshot identity",
    )
    _same(source["environment_steps"], SOURCE_ENVIRONMENT_STEPS, "source environment watermark")
    _same(source["training_updates"], SOURCE_TRAINING_UPDATES, "source update watermark")
    learner = _mapping(source["learner"], "source learner projection")
    _same(set(learner), set(_SOURCE_LEARNER_FIELDS), "source learner projection fields")
    for key, value in {
        "schema_version": 1,
        "algorithm": "qrsac",
        "observation_dim": 106,
        "action_dim": 3,
        "updates": SOURCE_TRAINING_UPDATES,
    }.items():
        _same(learner[key], value, "source learner " + key)
    _same(
        normalized_algorithm_config(learner["config"]),
        normalized_algorithm_config(identity["config"]["algorithm"]),
        "source learner config",
    )
    _same(learner["seed"], identity["config"]["experiment"]["seed"], "source learner seed")
    _same(state_digest(learner["actor"]), SOURCE_ACTOR_SHA256, "source actor pin")
    torch = _torch()
    alpha = learner["log_alpha"]
    if (
        not torch.is_tensor(alpha)
        or alpha.dtype != torch.float32
        or tuple(alpha.shape) != ()
        or not bool(torch.isfinite(alpha).item())
        or not bool(torch.isfinite(alpha.exp()).item())
        or alpha.exp().item() <= 0
    ):
        raise DistributedMigrationError(
            "soft-return source log_alpha must be finite float32 scalar"
        )
    _same(state_digest(alpha), SOURCE_LOG_ALPHA_SHA256, "source log-alpha pin")
    _same(
        source["status"],
        {"stopped_reason": "error:UnsafeInputError", "interrupted": False},
        "historical failed source status remains unchanged",
    )


def _validate_target(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any]
) -> tuple[str, int, str]:
    arm, horizon, name = _arm(snapshot)
    _validate_identity(identity, "soft-return target identity")
    _same(identity["sha256"], TARGETS[arm]["identity_sha256"], "target identity pin")
    expected = copy.deepcopy(source["config"])
    expected["source_path"] = snapshot["source_path"]
    expected["experiment"]["name"] = name
    expected["experiment"]["seed"] = TARGET_SEED
    expected["algorithm"]["n_step"] = horizon
    expected["checkpoint"]["root"] = "checkpoints/" + name
    expected["metrics"]["root"] = "runs/" + name
    _same(snapshot, expected, "target changes only approved arm/routing/seed fields")
    _same(_normalized_continuation_config(snapshot), identity["config"], "target snapshot identity")
    expected_identity = {
        "schema_version": 1,
        "config": _normalized_continuation_config(snapshot),
        "centerline_sha256": source["centerline_sha256"],
        "observation_dim": 106,
        "action_dim": 3,
        "learner_schema_version": 1,
        "replay_schema_version": 2,
        "normalization": "fixed_config_v1",
    }
    observed_identity = copy.deepcopy(identity)
    observed_identity.pop("sha256")
    _same(observed_identity, expected_identity, "target unchanged map/schema/observation/action")
    return arm, horizon, name


def _settings(snapshot: dict[str, Any]) -> tuple[AlgorithmConfig, PolicyGuardConfig]:
    algorithm = copy.deepcopy(snapshot["algorithm"])
    algorithm["hidden_sizes"] = tuple(algorithm["hidden_sizes"])
    return AlgorithmConfig(**algorithm), PolicyGuardConfig(**snapshot["policy_guard"])


def _fresh_rng() -> tuple[str, Any, Any]:
    generator = _torch().Generator(device="cpu")
    generator.manual_seed(TARGET_SEED)
    # A newly seeded state, never the historical source's advanced RNG, is input.
    return _derive_rng_split(SOURCE_CHECKPOINT_SHA256, generator.get_state())


def _bootstrap(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any]
) -> dict[str, Any]:
    arm, horizon, name = _validate_target(source, snapshot, identity)
    algorithm, guard = _settings(snapshot)
    _, learner_rng, _ = _fresh_rng()
    learner = migrate_sac_actor_to_qrsac(
        source["learner"],
        target_config=algorithm,
        target_policy_guard=guard,
        reference_actor_state=source["learner"]["actor"],
        anchor_start_updates=0,
        initialization_seed=TARGET_SEED,
    )
    learner["updates"] = 0
    learner["torch_random_state"] = learner_rng.reference_cpu_state.clone()
    learner["numpy_random_state"] = np.random.RandomState(learner_rng.seed & 0xFFFFFFFF).get_state()
    learner["python_random_state"] = random.Random(learner_rng.seed).getstate()
    replay = ReplayBuffer(
        snapshot["replay"]["capacity"],
        106,
        storage_dtype=snapshot["replay"]["storage_dtype"],
        seed=TARGET_SEED,
    )
    protected = snapshot["protected_replay"]
    protected_buffer = ReplayBuffer(
        protected["capacity"],
        106,
        storage_dtype=snapshot["replay"]["storage_dtype"],
        seed=TARGET_SEED,
    )
    return {
        "schema_version": 2,
        "kind": "distributed_branch_bootstrap",
        "training_source": "continued_pure_rl_policy",
        "effective_device": "cuda:0",
        "config": copy.deepcopy(snapshot),
        "continuation_identity": copy.deepcopy(identity),
        "learner": learner,
        "replay": replay.state_dict(include_data=True),
        "n_step_accumulator": NStepAccumulator(
            n_step=horizon,
            gamma=algorithm.gamma,
            observation_dim=106,
            action_dim=3,
            component_names=tuple(replay.component_names),
        ).state_dict(),
        "protected_success_replay": {
            "schema_version": 1,
            "kind": "protected_success_replay",
            "capacity": protected["capacity"],
            "samples_per_batch": 4,
            "successful_episodes_archived": 0,
            "successful_transitions_archived": 0,
            "retained_episode_lengths": [],
            "replay": protected_buffer.state_dict(include_data=True),
        },
        "counters": dict.fromkeys(_COUNTERS, 0),
        "achievements": {"best_progress_m": 0.0, "best_finish_time_ms": None},
        "normalization": {"schema_version": 1, "kind": "fixed_config", "learned_state": None},
        "environment_state": {"resumable": False, "fresh_race_reset_required": True},
        "lineage": {
            "generation": 0,
            "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "pure_rl": True,
            "soft_return_pair": {
                "kind": SOFT_RETURN_PAIR_BRANCH_KIND,
                "arm": arm,
                "target_lineage_id": name + "-lineage-v1",
            },
        },
        "status": {
            "stopped_reason": "soft_return_pair_fresh_actor_bootstrap",
            "interrupted": False,
        },
        "parameter_change": {
            "schema_version": 1,
            "kind": SOFT_RETURN_PAIR_BRANCH_KIND,
            "arm": arm,
            "actor_and_log_alpha_only": True,
        },
    }


def _branch(snapshot: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    arm, horizon, name = _arm(snapshot)
    return {
        "kind": SOFT_RETURN_PAIR_BRANCH_KIND,
        "arm": arm,
        "n_step": horizon,
        "target_lineage_id": name + "-lineage-v1",
        "target_continuation_identity_sha256": identity["sha256"],
        "initial_transition_sha256": ZERO_CHAIN_SHA256,
        "source_full_resume_authorized": False,
        "source_failed_status_relabelled": False,
        "state_transfer": {
            "actor": "exact",
            "log_alpha": "exact",
            "all_other_source_learning_state": "excluded",
        },
        "fresh_state": [
            "critics",
            "target_critics",
            "actor_optimizer",
            "critic_optimizer",
            "alpha_optimizer",
            "main_replay",
            "protected_replay",
            "n_step",
            "rng_streams",
            "counters",
            "achievements",
            "lineage",
            "runtime",
        ],
        "policy_guard": {
            "anchor_start_updates": 0,
            "unfreeze_update": 5000,
            "freeze_unit": "actual_completed_learner_updates",
        },
        "protected_replay": {
            "semantics": "raw_one_step",
            "samples_per_batch": 4,
            "batch_size": 32,
            "retention_policy": "legacy_fifo_success_v1",
        },
    }


def _integrity(source: dict[str, Any], payload: dict[str, Any]) -> dict[str, str]:
    return {
        "source_projection_sha256": state_digest(source),
        "source_actor_sha256": SOURCE_ACTOR_SHA256,
        "source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "migrated_payload_sha256": state_digest(payload),
    }


def _validate_bundle(bundle: DistributedMigrationBundle) -> None:
    if bundle.kind != SOFT_RETURN_PAIR_BRANCH_KIND:
        raise DistributedMigrationError("soft-return pair migration kind mismatch")
    provenance = bundle.provenance
    _same(
        set(provenance),
        {
            "parent_checkpoint_path",
            "parent_checkpoint_sha256",
            "parent_checkpoint_schema_version",
            "source_device",
            "target_device",
            "rng_derivation",
            "parent_torch_rng_sha256",
            "target_config_path",
            "target_config_sha256",
            "source_confirmation_path",
            "source_confirmation_sha256",
            "bitwise_equivalent_to_synchronous_stream",
            "equivalence_note",
            "branch",
            "source_projection",
        },
        "provenance fields",
    )
    for key, value in {
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "parent_checkpoint_schema_version": 2,
        "source_device": "cuda:0",
        "target_device": "cuda:0",
        "rng_derivation": RNG_DERIVATION,
        "source_confirmation_sha256": SOURCE_CONFIRMATION_SHA256,
        "bitwise_equivalent_to_synchronous_stream": False,
        "equivalence_note": EQUIVALENCE_NOTE,
    }.items():
        _same(provenance[key], value, "provenance " + key)
    for key in ("parent_checkpoint_path", "target_config_path", "source_confirmation_path"):
        if type(provenance[key]) is not str or not provenance[key]:
            raise DistributedMigrationError("soft-return pair artifact path is missing")
    source = _mapping(provenance["source_projection"], "source projection")
    _validate_source_projection(source, bundle.source_continuation_identity)
    snapshot = _mapping(bundle.migrated_checkpoint.get("config"), "target snapshot")
    arm, _, _ = _validate_target(source, snapshot, bundle.distributed_continuation_identity)
    _same(provenance["target_config_sha256"], TARGETS[arm]["config_sha256"], "target TOML pin")
    _same(snapshot["source_path"], provenance["target_config_path"], "target path")
    parent_rng_sha, learner_rng, collector_rng = _fresh_rng()
    _same(provenance["parent_torch_rng_sha256"], parent_rng_sha, "fresh RNG derivation input")
    _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, collector_rng)
    expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity)
    saved_critic = bundle.migrated_checkpoint["learner"]["critic"]
    _same(
        state_digest(saved_critic),
        PUBLISHED_INITIAL_CRITIC_SHA256,
        "exact immutable published fresh critic pin",
    )
    _same(
        bundle.migrated_checkpoint["learner"]["target_critic"],
        saved_critic,
        "fresh target critic equals exact published critic",
    )
    # Only these independently pinned tensors replace platform-local regeneration.
    # Every other tensor, optimizer, counter, replay and RNG field remains exact.
    expected["learner"]["critic"] = copy.deepcopy(saved_critic)
    expected["learner"]["target_critic"] = copy.deepcopy(saved_critic)
    _same(bundle.migrated_checkpoint, expected, "exact actor-only/fresh bootstrap")
    _same(
        provenance["branch"],
        _branch(snapshot, bundle.distributed_continuation_identity),
        "branch declaration",
    )
    _same(bundle.integrity, _integrity(source, expected), "integrity proof")


def validate_qrsac_soft_return_pair_bundle(bundle: DistributedMigrationBundle) -> None:
    """Reconstruct all fresh state while preserving the caller's process RNG streams."""
    with _preserve_global_rng():
        _validate_bundle(bundle)


def create_qrsac_soft_return_pair_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    source_confirmation_path: str | Path,
    expected_source_confirmation_sha256: str,
    trust_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Extract only the exact confirmed actor/alpha; never authorize historical FULL resume."""
    if trust_source_checkpoint is not True:
        raise DistributedMigrationError(
            "soft-return source requires explicit exact-SHA pickle trust"
        )
    _same(expected_source_sha256, SOURCE_CHECKPOINT_SHA256, "approved source file pin")
    _same(expected_source_confirmation_sha256, SOURCE_CONFIRMATION_SHA256, "confirmation pin")
    source_path = Path(source_checkpoint).expanduser().resolve()
    confirmation_path = Path(source_confirmation_path).expanduser().resolve()
    config_path = target_config.source_path.expanduser().resolve()
    _same(_file_sha256(source_path), SOURCE_CHECKPOINT_SHA256, "source file SHA-256")
    _same(_file_sha256(confirmation_path), SOURCE_CONFIRMATION_SHA256, "confirmation file SHA-256")
    config_sha = _file_sha256(config_path)
    with _preserve_global_rng():
        try:
            payload = _torch().load(source_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            raise DistributedMigrationError("could not load trusted soft-return source") from exc
        payload = _mapping(payload, "source checkpoint")
        for key, value in {
            "schema_version": 2,
            "kind": "distributed_final",
            "training_source": "continued_pure_rl_policy",
            "effective_device": "cuda:0",
        }.items():
            _same(payload.get(key), value, "source " + key)
        learner = _mapping(payload.get("learner"), "source learner")
        if not set(_SOURCE_LEARNER_FIELDS).issubset(learner):
            raise DistributedMigrationError("soft-return source is missing actor/alpha metadata")
        counters = _mapping(payload.get("counters"), "source counters")
        source = {
            "config": copy.deepcopy(payload["config"]),
            "learner": {key: copy.deepcopy(learner[key]) for key in _SOURCE_LEARNER_FIELDS},
            "environment_steps": counters.get("environment_steps"),
            "training_updates": counters.get("training_updates"),
            "status": copy.deepcopy(payload.get("status")),
            "centerline_sha256": payload["continuation_identity"]["centerline_sha256"],
        }
        source_identity = copy.deepcopy(payload["continuation_identity"])
        _validate_source_projection(source, source_identity)
        snapshot = config_summary(target_config)
        target_identity = _continuation_identity(target_config, observation_dim=106)
        target = _bootstrap(source, snapshot, target_identity)
        parent_rng_sha, learner_rng, collector_rng = _fresh_rng()
        bundle = DistributedMigrationBundle(
            kind=SOFT_RETURN_PAIR_BRANCH_KIND,
            provenance={
                "parent_checkpoint_path": str(source_path),
                "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                "parent_checkpoint_schema_version": 2,
                "source_device": "cuda:0",
                "target_device": "cuda:0",
                "rng_derivation": RNG_DERIVATION,
                "parent_torch_rng_sha256": parent_rng_sha,
                "target_config_path": str(config_path),
                "target_config_sha256": config_sha,
                "source_confirmation_path": str(confirmation_path),
                "source_confirmation_sha256": SOURCE_CONFIRMATION_SHA256,
                "bitwise_equivalent_to_synchronous_stream": False,
                "equivalence_note": EQUIVALENCE_NOTE,
                "source_projection": source,
                "branch": _branch(snapshot, target_identity),
            },
            source_continuation_identity=source_identity,
            distributed_continuation_identity=target_identity,
            migrated_checkpoint=target,
            integrity=_integrity(source, target),
            learner_gpu_rng=learner_rng,
            collector_action_rng=collector_rng,
        )
        _validate_bundle(bundle)
    for path, digest in (
        (source_path, SOURCE_CHECKPOINT_SHA256),
        (confirmation_path, SOURCE_CONFIRMATION_SHA256),
        (config_path, config_sha),
    ):
        _same(_file_sha256(path), digest, "post-creation immutable file " + str(path))
    return bundle


def validate_qrsac_soft_return_pair(
    one_step: DistributedMigrationBundle,
    five_step: DistributedMigrationBundle,
) -> dict[str, Any]:
    """Prove all non-routing initial learning differences are exactly the declared horizon."""
    with _preserve_global_rng():
        _validate_bundle(one_step)
        _validate_bundle(five_step)
        projected: list[dict[str, Any]] = []
        for bundle, arm in ((one_step, ONE_STEP_ARM), (five_step, FIVE_STEP_ARM)):
            _same(bundle.provenance["branch"]["arm"], arm, "pair argument arm")
            value = copy.deepcopy(bundle.migrated_checkpoint)
            value["config"] = _normalized_continuation_config(value["config"])
            value["config"]["algorithm"]["n_step"] = 1
            value.pop("continuation_identity")
            value.pop("lineage")
            value.pop("parameter_change")
            value["learner"]["config"]["n_step"] = 1
            value["n_step_accumulator"]["n_step"] = 1
            projected.append(value)
        _same(projected[0], projected[1], "all non-routing initial learning state")
        _same(
            one_step.provenance["source_projection"],
            five_step.provenance["source_projection"],
            "pair source projection",
        )
        _same(
            one_step.learner_gpu_rng.to_state_dict(),
            five_step.learner_gpu_rng.to_state_dict(),
            "paired learner RNG",
        )
        _same(
            one_step.collector_action_rng.to_state_dict(),
            five_step.collector_action_rng.to_state_dict(),
            "paired collector RNG",
        )
        return {
            "kind": "qrsac_soft_return_pair_initial_state_audit_v1",
            "ok": True,
            "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "source_confirmation_sha256": SOURCE_CONFIRMATION_SHA256,
            "only_learning_difference": "main_replay_return_horizon_1_vs_5",
            "actor_and_log_alpha_exact": True,
            "all_other_learning_state_fresh": True,
            "paired_initial_learning_state_equal_except_horizon": True,
            "initial_transition_sha256": ZERO_CHAIN_SHA256,
            "actor_and_alpha_freeze_actual_updates": 5000,
        }
