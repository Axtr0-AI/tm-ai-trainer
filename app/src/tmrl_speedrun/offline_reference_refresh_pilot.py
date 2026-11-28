"""Pinned, mirrored reference-refresh actor diagnostics; never executable resume state.

The source's legacy protected schema keeps its raw one-step rows and episode boundaries.
A sampling-only view invokes the existing episode-uniform sampler without manufacturing
archive metadata or finish times. Both diagnostic arms use that common sampler, unlike
the source lineage's historical flat protected sampler. No teacher loss is used.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import io
import math
import os
import random
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from tmrl_speedrun.actor_pilot_loss import actor_objective
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
from tmrl_speedrun.distributed_migration import _torch, load_migration_bundle, state_digest
from tmrl_speedrun.elite_replay import EpisodeSuccessReplayArchive
from tmrl_speedrun.qrsac_reference_penalty_migration import _validate_source
from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer

CAPSULE_KIND = "tmrl_qrsac_reference_refresh_actor_pilot_v1"
SOURCE_CHECKPOINT_SHA256 = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
SOURCE_ACTOR_SHA256 = "88d4301952f65cdafefea3b28167ef42c1de86e4770bc7ff5bd4b3a7d2e4ed90"
SOURCE_REFERENCE_SHA256 = "04baf0bea23f24b98ee42dee3ad83642466da31b5dcfa8bddbe6eb6c3a7d5362"
SOURCE_PAYLOAD_SHA256 = "37b3086c39d827fbcaf3305372bbb131e45f19b82d40ff489c9a600e78328af9"
SOURCE_LEARNER_SHA256 = "bd2511b76742ea4cc44abe59190d674006f92415f8669b05e41059a15a02570f"
IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_CONFIG_SHA256 = "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890"
BUNDLE_SHA256 = "58a0d82b08f251b083323d947d9c726d19f2162b6667c719ffc24b45f89e61b9"
PARENT_SHA256 = "3444c3318a86c0d9e876e34e0d2bfbf11c9b8839295b8d5d50a94c577ea27a69"
RUN_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-pb-goal-pedals01-20261009"
LINEAGE_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-lineage-v1"
ATTEMPTS_PER_ROLE = 50
STEP_KL_LIMIT = 0.001
MAIN_SIZE = 40_000
PROTECTED_LENGTHS = (
    1087, 1075, 1091, 1082, 1108, 1130, 1096, 1089, 1118,
    1111, 1094, 1100, 1085, 1091, 1105, 1069, 1081, 1091,
)
PANEL_INDICES = (
    11833, 29336, 18050, 2727, 21634, 23518, 27798, 11343, 3224, 17839,
    20381, 1023, 11302, 17955, 754, 37154, 2656, 14580, 37960, 17479,
    33500, 22383, 23483, 2183, 28105, 32226, 20474, 33655, 27790, 37385,
    22922, 31530, 11491, 33175, 37376, 17898, 33692, 31822, 19947, 27830,
    20442, 35814, 37239, 17897, 31649, 12092, 749, 4769, 19837, 914,
    2995, 33635, 3116, 1445, 31718, 9703, 37540, 4139, 4174, 3283,
    32018, 39728, 39598, 20027,
)
PANEL_SHA256 = "5916005dbf5414d5ffc84ee661cc71275b5c7fbddefd30872e796df26daf408d"
ARCHITECTURE = {
    "observation_dim": 106, "hidden_sizes": [64, 64], "algorithm_name": "qrsac",
    "pedal_modes": 4, "hybrid_mode_distribution": "joint_residual_v1",
}
PILOT_SETTINGS: dict[str, Any] = {
    "attempts_per_role": 50, "actor_lr": 0.00001, "reference_kl_coefficient": 0.1,
    "max_actor_step_kl": STEP_KL_LIMIT, "max_panel_step_kl": STEP_KL_LIMIT,
    "main_batch": 28, "protected_batch": 4, "guard_panel_rows": 64,
    "protected_sampling": "uniform_episode_then_uniform_raw_one_step_row",
    "source_protected_schema": 1, "source_protected_sampling": "legacy_flat_row_uniform",
    "common_sampling_difference_from_source_production_disclosed": True,
    "main_sampling": "uniform_rows_excluding_exact_guard_panel_observations",
    "private_numpy_seed": 2026101402, "private_torch_seed": 2026101403,
    "device": "cpu", "production_schedule_advanced": False,
    "actor_update_interval_recorded_not_simulated": 4,
    "explicit_actor_attempts_after_verified_completed_freeze": True,
    "critic_updates": 0, "alpha_updates": 0, "auxiliary_loss": False,
}
SOURCE_PINS = {
    "checkpoint_sha256": SOURCE_CHECKPOINT_SHA256, "actor_sha256": SOURCE_ACTOR_SHA256,
    "reference_sha256": SOURCE_REFERENCE_SHA256, "payload_sha256": SOURCE_PAYLOAD_SHA256,
    "learner_sha256": SOURCE_LEARNER_SHA256, "config_sha256": SOURCE_CONFIG_SHA256,
    "bundle_sha256": BUNDLE_SHA256, "identity_sha256": IDENTITY_SHA256,
    "parent_sha256": PARENT_SHA256, "run_id": RUN_ID, "lineage_id": LINEAGE_ID,
}
PRESERVED_DIGESTS = {
    "critic": "cec3fb72ae4e4523494c2f66a55a6c8d40480d9045c3a4353e418249dfd21272",
    "target_critic": "f53fbd178a6969929d2ea20fa6abfc8498701cca1f30fa007de85d5bf7cb1795",
    "critic_optimizer": "99e354c0611a548f2efcd5f51c401eca7a660eefa6c7ab198b796863dafdbc46",
    "log_alpha": "722d75ac426dd16174025bb4f0ff055d5e4486e3a8c2396acafdccf4a0c0f793",
    "alpha_optimizer": "32bee8c4e78e3bf269947b3d0b3e70d2e48a6db6913835cfaf19bda7544e5a24",
    "numpy_random_state": "01e2cbd054e5a290073586f26a19e9a2d9846b0046416e3068171550e44f189c",
    "python_random_state": "af925052df6c2eb5bf41c91d603decec677d6e56444a14aa3001a7adb89c521c",
    "torch_random_state": "0493483298512fb1028d7544827693597baa24c017d300964b8e85055fdf015d",
    "policy_guard_without_reference":
        "b43f6604250057043d51b267f80c193bbba9bf20452c5edad90a55b5ddaccdeb",
    "replay": "a58f304640ea0b817426e258adfe0defdd0b70ea78be2d78d2fc439b5e3e6f5e",
    "protected_success_replay":
        "99200c703957aa6483e6d6b3a9453a53bb0cc5f27c3616409d6cb27a74a12e8b",
    "counters": "cc868760a40227c947fa3ee5e4e1340914bae20bd454f53e4da39c66a62c33a1",
    "n_step_accumulator": "19edb8ed3b4371e8fdeb636c720526dde3874ba6ae626ae0ce91316c7bb458d1",
    "distributed_runtime": "5f6797680aa67e6e2edefde2e7bf64a0817ac69494e1a2e19448dff7e207ba3a",
}
SOURCE_ADAM_SHA256 = "427636b81e891ddb5405ed19b02d6b7d06b797943de950201068a02559762218"
_ACTOR_SHAPES = {
    "trunk.0.weight": (64, 106), "trunk.0.bias": (64,),
    "trunk.2.weight": (64, 64), "trunk.2.bias": (64,),
    "steering_head.weight": (2, 64), "steering_head.bias": (2,),
    "pedal_logits.weight": (4, 64), "pedal_logits.bias": (4,),
    "joint_head.weight": (1, 64), "joint_head.bias": (1,),
}
_CAPSULE_KEYS = {
    "schema_version", "kind", "diagnostic_only", "resume_eligible", "promotable",
    "source_parent_sha256", "source_actor_sha256", "config_identity_sha256", "architecture",
    "role", "actor", "ledger", "source_pins", "pilot_settings", "preservation_proof",
    "reference_change", "panel_proof", "draws", "private_draws_sha256", "metrics",
    "initial_actor_optimizer_sha256", "final_actor_optimizer_sha256", "integrity_sha256",
}
_METRIC_KEYS = {
    "attempt", "accepted", "rolled_back", "main_step_kl", "panel_step_kl",
    "base_loss", "reference_kl", "weighted_reference_kl", "policy_entropy",
    "actor_policy_q_mean", "actor_gradient_norm", "cumulative_main_panel_kl",
    "cumulative_guard_panel_kl",
}
_LEDGER_KEYS = {
    "attempted", "accepted", "rolled_back", "main_samples", "protected_samples",
    "guard_panel_samples", "normal_updates_advanced", "critic_updates", "target_updates",
    "alpha_updates", "production_rng_advanced",
}


class ReferenceRefreshPilotError(ValueError):
    """Untrusted input or failed diagnostic isolation."""


@dataclass(frozen=True, slots=True)
class PilotSources:
    config: ProjectConfig
    payload: dict[str, Any]
    pins: tuple[tuple[Path, str], ...]


@dataclass(frozen=True, slots=True)
class RoleEngineResult:
    """Private role result; legacy capsules remain actor-only and byte-compatible."""

    capsule: dict[str, Any]
    actor_optimizer: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Boundary:
    length: int
    episode_id: str


@dataclass(frozen=True, slots=True)
class _Episode:
    metadata: _Boundary


class _LegacyBoundaryView:
    """Sampling-only duck view; neither an archive nor a new state/time attestation."""

    def __init__(self, replay: ReplayBuffer, lengths: tuple[int, ...], seed: int) -> None:
        if not lengths or any(type(n) is not int or n <= 0 for n in lengths):
            raise ReferenceRefreshPilotError("legacy protected boundaries are invalid")
        if sum(lengths) != replay.size or replay.position != replay.size:
            raise ReferenceRefreshPilotError("legacy protected rows are not a complete prefix")
        self.replay = replay
        self._episodes = [_Episode(_Boundary(n, f"legacy-boundary-{i}"))
                          for i, n in enumerate(lengths)]
        self._sampler_rng = np.random.default_rng(seed)
        self.samples_per_batch = 4
        self._sampling_batch_size: int | None = None
        self.sampling_update_batches = 0
        self.sampling_total_training_samples = 0
        self.protected_samples_drawn = 0
        self.episode_sample_counts: dict[str, int] = {}

    def _record_sampling_batch_size(self, total_batch_size: int) -> None:
        EpisodeSuccessReplayArchive._record_sampling_batch_size(cast(Any, self), total_batch_size)

    def sample(self) -> ReplayBatch:
        return EpisodeSuccessReplayArchive.sample(cast(Any, self), 4, total_batch_size=32)


def _hash_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verify_pins(pins: tuple[tuple[Path, str], ...]) -> None:
    for path, expected in pins:
        if not path.is_file() or path.is_symlink() or _hash_file(path) != expected:
            raise ReferenceRefreshPilotError(f"immutable source pin mismatch: {path}")


@contextmanager
def _global_state() -> Iterator[None]:
    torch = _torch()
    before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone(),
              torch.get_num_threads())
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        # A CPU build avoids unobservable lazy CUDA seed callbacks from torch.manual_seed.
        if torch.version.cuda is not None or torch.version.hip is not None:
            raise ReferenceRefreshPilotError("offline pilot requires a CPU PyTorch build")
        yield
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.random.set_rng_state(before[2])
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        torch.set_num_threads(before[3])


def load_pilot_sources(
    *, checkpoint_path: Path, config_path: Path, bundle_path: Path,
    expected_source_sha256: str, trust_exact_source_checkpoint: bool,
) -> PilotSources:
    if (trust_exact_source_checkpoint is not True
            or expected_source_sha256 != SOURCE_CHECKPOINT_SHA256):
        raise ReferenceRefreshPilotError("explicit trust of exact FULL397b is required")
    paths = (checkpoint_path.resolve(), config_path.resolve(), bundle_path.resolve())
    if len(set(paths)) != 3:
        raise ReferenceRefreshPilotError("source paths must be distinct")
    pins = tuple(zip(paths, (SOURCE_CHECKPOINT_SHA256, SOURCE_CONFIG_SHA256, BUNDLE_SHA256),
                     strict=True))
    _verify_pins(pins)  # Before either trusted pickle decoder.
    with _global_state():
        config = load_config(paths[1])
        bundle = load_migration_bundle(paths[2], expected_parent_sha256=PARENT_SHA256,
                                       expected_distributed_identity_sha256=IDENTITY_SHA256)
        state = load_distributed_resume_checkpoint(
            paths[0], expected_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256, config=config,
            bundle=bundle, bundle_path=paths[2], expected_parent_sha256=PARENT_SHA256,
            expected_distributed_identity_sha256=IDENTITY_SHA256, run_id=RUN_ID,
            lineage_id=LINEAGE_ID,
        )
        payload = copy.deepcopy(state.payload)
        _validate_source(payload)
        _validate_payload(payload)
        _verify_pins(pins)
        return PilotSources(config, payload, pins)


def _preservation(payload: dict[str, Any]) -> dict[str, str]:
    learner = payload["learner"]
    result = {key: state_digest(learner[key]) for key in PRESERVED_DIGESTS if key in learner}
    result.update({key: state_digest(payload[key]) for key in PRESERVED_DIGESTS if key in payload})
    guard = copy.deepcopy(learner["policy_guard"])
    guard.pop("reference_actor")
    result["policy_guard_without_reference"] = state_digest(guard)
    return result


def _validate_payload(payload: dict[str, Any]) -> None:
    if state_digest(payload) != SOURCE_PAYLOAD_SHA256 or (
        state_digest(payload["learner"]) != SOURCE_LEARNER_SHA256
        or state_digest(payload["learner"]["actor"]) != SOURCE_ACTOR_SHA256
        or state_digest(payload["learner"]["policy_guard"]["reference_actor"])
        != SOURCE_REFERENCE_SHA256
        or _preservation(payload) != PRESERVED_DIGESTS
        or state_digest(payload["learner"]["actor_optimizer"]) != SOURCE_ADAM_SHA256
    ):
        raise ReferenceRefreshPilotError("whole pinned source or preservation state mismatch")
    guard = payload["learner"]["policy_guard"]
    if (guard["anchor_start_updates"] != 1250445 or guard["unfreeze_update"] != 1255445
            or payload["learner"]["updates"] != 1280445
            or guard["config"]["kl_coefficient"] != 0.1):
        raise ReferenceRefreshPilotError("source completed freeze or coefficient changed")
    protected = payload["protected_success_replay"]
    if (protected["schema_version"] != 1 or protected["kind"] != "protected_success_replay"
            or tuple(protected["retained_episode_lengths"]) != PROTECTED_LENGTHS
            or protected["samples_per_batch"] != 4
            or protected["replay"]["size"] != sum(PROTECTED_LENGTHS)
            or protected["replay"]["position"] != sum(PROTECTED_LENGTHS)
            or payload["replay"]["size"] != MAIN_SIZE):
        raise ReferenceRefreshPilotError("source protected schema/boundaries changed")
    main = payload["replay"]["data"]["observations"]
    raw = protected["replay"]["data"]["observations"]
    panel = main[list(PANEL_INDICES)]
    keys = {row.tobytes() for row in panel}
    excluded = tuple(i for i, row in enumerate(main) if row.tobytes() in keys)
    if (len(keys) != 64 or excluded != tuple(sorted(PANEL_INDICES))
            or any(row.tobytes() in keys for row in raw)
            or state_digest(panel) != PANEL_SHA256):
        raise ReferenceRefreshPilotError("guard panel is not pinned and observation-disjoint")


def _panel_proof() -> dict[str, Any]:
    return {"main_indices": list(PANEL_INDICES), "observations_sha256": PANEL_SHA256,
            "excluded_main_indices": sorted(PANEL_INDICES), "rows": 64,
            "exact_observations_disjoint_from_all_update_sources": True,
            "previously_exposed_to_source_learning": True}


def _draw_plan() -> list[dict[str, list[int]]]:
    rng = np.random.default_rng(PILOT_SETTINGS["private_numpy_seed"])
    protected_rng = np.random.default_rng(PILOT_SETTINGS["private_numpy_seed"] + 1)
    eligible = np.delete(np.arange(MAIN_SIZE, dtype=np.int64), sorted(PANEL_INDICES))
    offsets = np.cumsum([0, *PROTECTED_LENGTHS], dtype=np.int64)
    result = []
    for _ in range(ATTEMPTS_PER_ROLE):
        main = eligible[rng.integers(0, len(eligible), size=28)]
        episodes = protected_rng.integers(0, len(PROTECTED_LENGTHS), size=4)
        protected = [int(offsets[int(e)] + protected_rng.integers(0, PROTECTED_LENGTHS[int(e)]))
                     for e in episodes]
        result.append({"main": main.tolist(), "protected_episodes": episodes.tolist(),
                       "protected": protected})
    return result


def _learner(sources: PilotSources, role: str) -> SACLearner:
    if role not in {"control", "treatment"}:
        raise ReferenceRefreshPilotError("unknown pilot role")
    config = replace(sources.config.algorithm, device="cpu")
    state = copy.deepcopy(sources.payload["learner"])
    state["config"] = asdict(config)
    if role == "treatment":
        state["policy_guard"]["reference_actor"] = copy.deepcopy(state["actor"])
    learner = SACLearner(106, config, seed=state["seed"], policy_guard=sources.config.policy_guard)
    learner.load_state_dict(state)
    if (learner.config.actor_lr != 0.00001 or learner.config.max_actor_step_kl != STEP_KL_LIMIT
            or learner.config.drop_top_quantiles != 0 or learner.policy_guard is None
            or learner.policy_guard.kl_coefficient != 0.1
            or learner.policy_guard_anchor_start_updates != 1250445
            or learner.policy_guard_unfreeze_update != 1255445 or learner.updates != 1280445
            or learner.updates < learner.policy_guard_unfreeze_update):
        raise ReferenceRefreshPilotError("pilot learning settings or completed freeze changed")
    for module in (learner.critic, learner.target_critic):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return learner


def _guarded_attempt(
    learner: SACLearner, *, observations: Any, panel: Any, generator: Any,
) -> dict[str, Any]:
    terms = actor_objective(learner, observations, generator=generator)
    previous_panel = learner._actor_distribution_snapshot(panel)
    actor_before = copy.deepcopy(learner.actor.state_dict())
    adam_before = copy.deepcopy(learner.actor_optimizer.state_dict())
    grad, accepted, rolled_back, main_kl = learner._actor_optimizer_step(
        terms.loss, observations, update_due=True,
    )
    panel_kl = learner._actor_step_kl(previous_panel, panel)
    if accepted and (panel_kl is None or panel_kl > STEP_KL_LIMIT):
        learner._restore_actor_update(actor_before, adam_before)
        accepted, rolled_back = False, True
    if accepted == rolled_back:
        raise ReferenceRefreshPilotError("actor attempt ledger is ambiguous")
    return {"accepted": accepted, "rolled_back": rolled_back, "main_step_kl": main_kl,
            "panel_step_kl": panel_kl, "base_loss": float(terms.base_loss.detach()),
            "reference_kl": float(terms.reference_kl.detach()),
            "weighted_reference_kl": float(terms.weighted_reference_kl.detach()),
            "policy_entropy": float(terms.policy_entropy.detach()),
            "actor_policy_q_mean": float(terms.conservative_q_mean.detach()),
            "actor_gradient_norm": float(grad)}


def _run_role_engine(sources: PilotSources, role: str) -> RoleEngineResult:
    learner = _learner(sources, role)
    initial = copy.deepcopy(learner.state_dict())
    torch = learner.torch
    main = sources.payload["replay"]["data"]["observations"]
    protected_state = sources.payload["protected_success_replay"]["replay"]
    replay = ReplayBuffer(20000, 106, seed=0)
    replay.load_state_dict(copy.deepcopy(protected_state))
    sampler = _LegacyBoundaryView(replay, PROTECTED_LENGTHS,
                                  PILOT_SETTINGS["private_numpy_seed"] + 1)
    plan = _draw_plan()
    panel = torch.from_numpy(main[list(PANEL_INDICES)].copy())
    base_panel = learner._actor_distribution_snapshot(panel)
    main_panel = torch.from_numpy(main[plan[0]["main"]].copy())
    base_main_panel = learner._actor_distribution_snapshot(main_panel)
    generator = torch.Generator(device="cpu").manual_seed(PILOT_SETTINGS["private_torch_seed"])
    metrics = []
    draws = []
    for attempt, row in enumerate(plan, 1):
        protected_batch = sampler.sample()  # Exactly the current shared sampler implementation.
        expected = replay.observations[row["protected"]]
        if not np.array_equal(protected_batch.observations, expected):
            raise ReferenceRefreshPilotError("shared protected sampler differs from mirrored plan")
        observations = torch.from_numpy(np.concatenate((main[row["main"]], expected)))
        draw = {**copy.deepcopy(row), "steering_rng_before_sha256":
                state_digest(generator.get_state())}
        metric = _guarded_attempt(learner, observations=observations, panel=panel,
                                  generator=generator)
        metric.update(cumulative_main_panel_kl=learner._actor_step_kl(base_main_panel, main_panel),
                      cumulative_guard_panel_kl=learner._actor_step_kl(base_panel, panel))
        metrics.append({"attempt": attempt, **metric})
        draws.append(draw)
    final = learner.state_dict()
    for key in set(initial) - {"actor", "actor_optimizer"}:
        if state_digest(initial[key]) != state_digest(final[key]):
            raise ReferenceRefreshPilotError(f"pilot changed immutable learner section: {key}")
    for module in (learner.critic, learner.target_critic):
        if any(parameter.grad is not None for parameter in module.parameters()):
            raise ReferenceRefreshPilotError("pilot accumulated critic gradients")
    accepted = sum(metric["accepted"] for metric in metrics)
    active_reference = SOURCE_ACTOR_SHA256 if role == "treatment" else SOURCE_REFERENCE_SHA256
    capsule = {
        "schema_version": 1, "kind": CAPSULE_KIND, "diagnostic_only": True,
        "resume_eligible": False, "promotable": False,
        "source_parent_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_actor_sha256": SOURCE_ACTOR_SHA256, "config_identity_sha256": IDENTITY_SHA256,
        "architecture": copy.deepcopy(ARCHITECTURE), "role": role,
        "actor": learner.actor_state_cpu(),
        "ledger": {"attempted": 50, "accepted": accepted, "rolled_back": 50 - accepted,
                   "main_samples": 1400, "protected_samples": 200, "guard_panel_samples": 3200,
                   "normal_updates_advanced": 0, "critic_updates": 0, "target_updates": 0,
                   "alpha_updates": 0, "production_rng_advanced": False},
        "source_pins": copy.deepcopy(SOURCE_PINS), "pilot_settings": copy.deepcopy(PILOT_SETTINGS),
        "preservation_proof": copy.deepcopy(PRESERVED_DIGESTS),
        "reference_change": {"refreshed": role == "treatment",
                             "source_reference_sha256": SOURCE_REFERENCE_SHA256,
                             "active_reference_sha256": active_reference},
        "panel_proof": _panel_proof(), "draws": draws,
        "private_draws_sha256": state_digest(draws), "metrics": metrics,
        "initial_actor_optimizer_sha256": state_digest(initial["actor_optimizer"]),
        "final_actor_optimizer_sha256": state_digest(final["actor_optimizer"]),
    }
    capsule["integrity_sha256"] = state_digest(capsule)
    validate_actor_capsule(capsule, expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                           expected_parent_actor_sha256=SOURCE_ACTOR_SHA256,
                           expected_config_identity_sha256=IDENTITY_SHA256)
    return RoleEngineResult(capsule, copy.deepcopy(final["actor_optimizer"]))


def _run_role(sources: PilotSources, role: str) -> dict[str, Any]:
    """Keep the historical capsule-only projection and its serialization unchanged."""
    return _run_role_engine(sources, role).capsule


def create_paired_pilots(sources: PilotSources) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exactly100 explicit actor attempts with isolated streams and immutable source."""
    torch = _torch()
    with _global_state():
        _validate_payload(sources.payload)
        payload_before = state_digest(sources.payload)
        _verify_pins(sources.pins)
        torch.set_num_threads(1)
        control = _run_role(sources, "control")
        treatment = _run_role(sources, "treatment")
        if control["private_draws_sha256"] != treatment["private_draws_sha256"]:
            raise ReferenceRefreshPilotError("paired replay/steering draws differ")
        if state_digest(sources.payload) != payload_before:
            raise ReferenceRefreshPilotError("pilot mutated original source")
        _verify_pins(sources.pins)
        return control, treatment


def _same(actual: Any, expected: Any, label: str) -> None:
    if state_digest(actual) != state_digest(expected):
        raise ReferenceRefreshPilotError(f"capsule {label} mismatch")


def validate_actor_capsule(
    capsule: dict[str, Any], *, expected_parent_sha256: str,
    expected_parent_actor_sha256: str, expected_config_identity_sha256: str,
) -> None:
    if type(capsule) is not dict or set(capsule) != _CAPSULE_KEYS:
        raise ReferenceRefreshPilotError("capsule fields or production-shaped state changed")
    for key, value in (("schema_version", 1), ("kind", CAPSULE_KIND), ("diagnostic_only", True),
                       ("resume_eligible", False), ("promotable", False)):
        if type(capsule[key]) is not type(value) or capsule[key] != value:
            raise ReferenceRefreshPilotError("capsule capability/kind is not diagnostic-only")
    if (expected_parent_sha256 != SOURCE_CHECKPOINT_SHA256
            or expected_parent_actor_sha256 != SOURCE_ACTOR_SHA256
            or expected_config_identity_sha256 != IDENTITY_SHA256
            or capsule["source_parent_sha256"] != expected_parent_sha256
            or capsule["source_actor_sha256"] != expected_parent_actor_sha256
            or capsule["config_identity_sha256"] != expected_config_identity_sha256):
        raise ReferenceRefreshPilotError("capsule source/actor/identity pin mismatch")
    role = capsule["role"]
    if role not in {"control", "treatment"}:
        raise ReferenceRefreshPilotError("capsule role is unknown")
    for key, expected in (("source_pins", SOURCE_PINS), ("pilot_settings", PILOT_SETTINGS),
                          ("preservation_proof", PRESERVED_DIGESTS), ("architecture", ARCHITECTURE),
                          ("panel_proof", _panel_proof()),
                          ("initial_actor_optimizer_sha256", SOURCE_ADAM_SHA256)):
        _same(capsule[key], expected, key)
    _same(capsule["reference_change"], {
        "refreshed": role == "treatment", "source_reference_sha256": SOURCE_REFERENCE_SHA256,
        "active_reference_sha256": SOURCE_ACTOR_SHA256 if role == "treatment"
        else SOURCE_REFERENCE_SHA256,
    }, "reference recipe")
    actor = capsule["actor"]
    torch = _torch()
    if type(actor) is not dict or set(actor) != set(_ACTOR_SHAPES):
        raise ReferenceRefreshPilotError("capsule actor fields mismatch")
    for key, shape in _ACTOR_SHAPES.items():
        value = actor[key]
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.dtype != torch.float32 or value.device.type != "cpu"
                or not bool(torch.isfinite(value).all())):
            raise ReferenceRefreshPilotError("capsule actor tensor is invalid")
    ledger = capsule["ledger"]
    if type(ledger) is not dict or set(ledger) != _LEDGER_KEYS:
        raise ReferenceRefreshPilotError("capsule ledger fields mismatch")
    if any(type(v) is not int or v < 0 for k, v in ledger.items()
           if k != "production_rng_advanced"):
        raise ReferenceRefreshPilotError("capsule ledger integers are invalid")
    for key, expected_count in (("attempted", 50), ("main_samples", 1400),
                          ("protected_samples", 200),
                          ("guard_panel_samples", 3200), ("normal_updates_advanced", 0),
                          ("critic_updates", 0), ("target_updates", 0), ("alpha_updates", 0),
                          ("production_rng_advanced", False)):
        _same(ledger[key], expected_count, key)
    if ledger["accepted"] + ledger["rolled_back"] != 50:
        raise ReferenceRefreshPilotError("capsule actor counts do not sum to50")
    draws = capsule["draws"]
    metrics = capsule["metrics"]
    if (type(draws) is not list or type(metrics) is not list
            or len(draws) != 50 or len(metrics) != 50):
        raise ReferenceRefreshPilotError("capsule complete draw/update transcript missing")
    plan = _draw_plan()
    generator = torch.Generator(device="cpu").manual_seed(PILOT_SETTINGS["private_torch_seed"])
    count = 0
    for index, (draw, metric, expected_draw) in enumerate(
        zip(draws, metrics, plan, strict=True), 1,
    ):
        expected_draw_full = {**expected_draw, "steering_rng_before_sha256":
                              state_digest(generator.get_state())}
        _same(draw, expected_draw_full, "mirrored private replay/steering draws")
        torch.randn((32, 1), dtype=torch.float32, generator=generator)
        if type(metric) is not dict or set(metric) != _METRIC_KEYS or (
            type(metric["attempt"]) is not int or metric["attempt"] != index
            or type(metric["accepted"]) is not bool or type(metric["rolled_back"]) is not bool
            or metric["accepted"] == metric["rolled_back"]
        ):
            raise ReferenceRefreshPilotError("capsule per-attempt accounting is invalid")
        for key in _METRIC_KEYS - {"attempt", "accepted", "rolled_back"}:
            value = metric[key]
            if value is None and key in {"main_step_kl", "panel_step_kl"}:
                if metric["accepted"]:
                    raise ReferenceRefreshPilotError("accepted capsule step has ambiguous KL")
            elif type(value) not in {int, float} or not math.isfinite(value):
                raise ReferenceRefreshPilotError("capsule metrics must be finite")
            elif key.endswith("kl") and value < -1e-6:
                raise ReferenceRefreshPilotError("capsule KL is negative")
        if metric["actor_gradient_norm"] < 0 or (
            metric["accepted"] and (metric["main_step_kl"] > STEP_KL_LIMIT
                                    or metric["panel_step_kl"] > STEP_KL_LIMIT)
        ):
            raise ReferenceRefreshPilotError("capsule accepted update exceeded the KL guards")
        if not math.isclose(metric["weighted_reference_kl"], 0.1 * metric["reference_kl"],
                            rel_tol=1e-6, abs_tol=1e-7):
            raise ReferenceRefreshPilotError("capsule coefficient differs from0.1")
        count += metric["accepted"]
    if count != ledger["accepted"]:
        raise ReferenceRefreshPilotError("capsule accepted ledger differs from transcript")
    _same(capsule["private_draws_sha256"], state_digest(draws), "private transcript digest")
    digest = capsule["final_actor_optimizer_sha256"]
    if (type(digest) is not str or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ReferenceRefreshPilotError("capsule final Adam digest is invalid")
    body = {key: value for key, value in capsule.items() if key != "integrity_sha256"}
    _same(capsule["integrity_sha256"], state_digest(body), "whole integrity")


def load_actor_capsule(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    if _hash_file(path) != expected_sha256:
        raise ReferenceRefreshPilotError("capsule physical SHA mismatch")
    value = _torch().load(path, map_location="cpu", weights_only=True)
    if _hash_file(path) != expected_sha256:
        raise ReferenceRefreshPilotError("capsule changed during safe decoding")
    validate_actor_capsule(value, expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                           expected_parent_actor_sha256=SOURCE_ACTOR_SHA256,
                           expected_config_identity_sha256=IDENTITY_SHA256)
    return cast(dict[str, Any], value)


def publish_bytes_exclusive(encoded: bytes, path: Path) -> str:
    """Fsync a unique sibling then atomically commit without replacing existing artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            if handle.write(encoded) != len(encoded):
                raise OSError("short diagnostic write")
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "nt":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            move = kernel32.MoveFileExW
            move.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
            move.restype = ctypes.c_int
            if not move(str(temporary), str(path), 0x8):  # WRITE_THROUGH, no REPLACE_EXISTING.
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    expected = hashlib.sha256(encoded).hexdigest()
    if _hash_file(path) != expected:
        raise ReferenceRefreshPilotError("committed artifact readback differs")
    return expected


def save_actor_capsule_exclusive(capsule: dict[str, Any], path: Path) -> str:
    validate_actor_capsule(capsule, expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                           expected_parent_actor_sha256=SOURCE_ACTOR_SHA256,
                           expected_config_identity_sha256=IDENTITY_SHA256)
    buffer = io.BytesIO()
    _torch().save(capsule, buffer)
    digest = publish_bytes_exclusive(buffer.getvalue(), path)
    load_actor_capsule(path, expected_sha256=digest)
    return digest
