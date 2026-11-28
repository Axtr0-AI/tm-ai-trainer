"""Quarantined, fixed-policy critic diagnostics; never a production checkpoint.

The pinned policy is checkpoint5442; the critic/replay substrate is checkpoint03.
Whole episodes withheld here were already exposed to the warm-start critics. They
are held out only from this additional calibration, not genuinely unseen evidence.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
from tmrl_speedrun.distributed_migration import (
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.episode_returns import complete_episode_n_step_arrays
from tmrl_speedrun.qrsac_smoke_audit import (
    SmokeExpectations,
    StepEvidence,
    _read_event_evidence,
)
from tmrl_speedrun.replay import ReplayBatch, concatenate_replay_batches

DIAGNOSTIC_KIND = "tmrl_qrsac_offline_critic_calibration_diagnostic_v1"
POLICY_SHA256 = "5442c369711ecd0353a97ea859430927457687095ee56e3846e9732b2bff39f7"
SUBSTRATE_SHA256 = "9cb7bb58cfa28260d5af77aec0381ea6a7ef0ecdd09a43e50a9eb10e9127c7db"
CONFIG_SHA256 = "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890"
BUNDLE_SHA256 = "58a0d82b08f251b083323d947d9c726d19f2162b6667c719ffc24b45f89e61b9"
PARENT_SHA256 = "3444c3318a86c0d9e876e34e0d2bfbf11c9b8839295b8d5d50a94c577ea27a69"
IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
RUN_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-pb-goal-pedals01-20261009"
LINEAGE_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-lineage-v1"
MAX_OFFLINE_UPDATES = 20_000
DIAGNOSTIC_INTERVAL = 5_000
POLICY_SECTIONS = ("actor", "actor_optimizer", "log_alpha", "alpha_optimizer", "policy_guard")
RNG_SECTIONS = ("numpy_random_state", "python_random_state", "torch_random_state")

# Five immutable event files cover all25,000 retained main rows. Public log hashes
# are provenance pins, not a claim that pruned raw HMAC payloads were re-decoded.
EVENT_PINS = (
    ("qrsac-speed-vnext", "vnext-smoke-20260827-2131-a7c4",
     "711fabd026a2c00f06acfa1ed28bc5aaa61157ed524678123c0901b51afcc7b2"),
    ("qrsac-speed-vnext", "pb-goal-window01-20261009",
     "85d0c9707cbbc61a02e76369d829e66a0e21aebcfc0c6c76310759c7971e79f6"),
    ("qrsac-speed-vnext-independent-pedals-v1", "pb-goal-pedals01-20261009",
     "04e0935035c627320296a74c05baef0884db30aab252a6255127642bb0aa68a7"),
    ("qrsac-speed-vnext-independent-pedals-v1", "pb-goal-pedals02-20261009",
     "e310bb94f991c1cee94d60d1dbfa2c2c24d873ea07566c16fd20783b9f029a88"),
    ("qrsac-speed-vnext-independent-pedals-v1", "pb-goal-pedals03-20261009",
     "cd91bdefc34339a0e4641ad5c73d968c013accc4e1354edbcc6325e4debafae2"),
)


class OfflineCalibrationError(ValueError):
    """Missing, ambiguous, non-finite or mutated diagnostic evidence."""


@dataclass(frozen=True, slots=True)
class VerifiedSources:
    config: ProjectConfig
    policy: dict[str, Any]
    substrate: dict[str, Any]
    steps: tuple[StepEvidence, ...]
    pins: tuple[tuple[Path, str], ...]


@dataclass(frozen=True, slots=True)
class Episode:
    protected_indices: np.ndarray[Any, Any]
    main_indices: np.ndarray[Any, Any]
    returns: np.ndarray[Any, Any]


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256")
    return digest.hexdigest()


def _require_hash(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise OfflineCalibrationError(f"immutable input hash mismatch: {path}")


def _finite(value: Any) -> None:
    torch = _torch()
    if torch.is_tensor(value):
        if (value.is_floating_point() or value.is_complex()) and not bool(
            torch.isfinite(value).all().item()
        ):
            raise OfflineCalibrationError("non-finite diagnostic tensor")
    elif isinstance(value, np.ndarray):
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise OfflineCalibrationError("non-finite diagnostic array")
    elif isinstance(value, (float, complex, np.floating, np.complexfloating)):
        if not bool(np.isfinite(value)):
            raise OfflineCalibrationError("non-finite diagnostic value")
    elif isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite(item)


def load_verified_sources(
    *, config_path: Path, bundle_path: Path, policy_path: Path, substrate_path: Path,
) -> VerifiedSources:
    """Strictly reload both pinned clean stops and their immutable event evidence."""
    pins: list[tuple[Path, str]] = [
        (config_path, CONFIG_SHA256), (bundle_path, BUNDLE_SHA256),
        (policy_path, POLICY_SHA256), (substrate_path, SUBSTRATE_SHA256),
    ]
    for path, digest in pins:
        _require_hash(path, digest)
    config = load_config(config_path)
    bundle = load_migration_bundle(
        bundle_path, expected_parent_sha256=PARENT_SHA256,
        expected_distributed_identity_sha256=IDENTITY_SHA256,
    )
    states = []
    for path, digest in ((policy_path, POLICY_SHA256), (substrate_path, SUBSTRATE_SHA256)):
        states.append(load_distributed_resume_checkpoint(
            path, expected_checkpoint_sha256=digest, config=config, bundle=bundle,
            bundle_path=bundle_path, expected_parent_sha256=PARENT_SHA256,
            expected_distributed_identity_sha256=IDENTITY_SHA256,
            run_id=RUN_ID, lineage_id=LINEAGE_ID,
        ))
    if (states[0].environment_steps, states[0].training_updates) != (1255477, 1255445):
        raise OfflineCalibrationError("unexpected immutable policy boundary")
    if (states[1].environment_steps, states[1].training_updates) != (1265477, 1265445):
        raise OfflineCalibrationError("unexpected immutable substrate boundary")
    old_identity = "78776523c4b7994a9ea799d203298a30d7ebdff498fe60ddd621a0f1ada6ced3"
    old_parent = "56389333ef994eb451708d6daf052c78a4044620003a5d85eb4aeddbcce0e55a"
    steps: list[StepEvidence] = []
    repo = config_path.resolve().parent.parent
    for index, (branch, tag, digest) in enumerate(EVENT_PINS):
        label = branch.removeprefix("qrsac-")
        path = repo / "dist/gpu" / branch / (
            f"windows-collector-{label}-{tag}/collector-metrics/events.jsonl"
        )
        _require_hash(path, digest)
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        start = next(event["metrics"] for event in raw if event["event"] == "run_start")
        ex = SmokeExpectations(
            run_id=("tmrl-qrsac-speed-vnext-vnext-smoke-20260827-2131-a7c4"
                    if index < 2 else RUN_ID),
            lineage_id=("tmrl-qrsac-speed-vnext-lineage-v1" if index < 2 else LINEAGE_ID),
            identity_sha256=(old_identity if index < 2 else IDENTITY_SHA256),
            parent_sha256=(old_parent if index < 2 else PARENT_SHA256),
            starting_environment_steps=start["starting_environment_steps"],
            starting_training_updates=start["starting_training_updates"],
            chain_anchor_sha256=start["chain_anchor_sha256"], new_steps=5000,
        )
        current, _ = _read_event_evidence(
            path, expectations=ex, replay_action_semantics="requested_command_v2",
        )
        if steps and current[0].previous_sha256 != steps[-1].content_sha256:
            raise OfflineCalibrationError("event evidence does not form the retained source chain")
        steps.extend(current)
        pins.append((path, digest))
    if steps[-1].content_sha256 != states[1].transition_sha256 or len(steps) != 25000:
        raise OfflineCalibrationError("event source positions do not reach the substrate head")
    for path, digest in pins:
        _require_hash(path, digest)
    return VerifiedSources(config, states[0].payload, states[1].payload, tuple(steps), tuple(pins))


def compose_fixed_policy_state(sources: VerifiedSources) -> dict[str, Any]:
    """Retain latest critics/moments/RNG/counters, restore entire immutable policy state."""
    state: dict[str, Any] = copy.deepcopy(sources.substrate["learner"])
    for section in POLICY_SECTIONS:
        state[section] = copy.deepcopy(sources.policy["learner"][section])
    _finite(state)
    return state


def reconstruct_episodes(sources: VerifiedSources) -> list[Episode]:
    """Exact source positions plus full five-step arrays, never approximate obs matching."""
    main = sources.substrate["replay"]["data"]
    archive = sources.substrate["protected_success_replay"]
    if archive["schema_version"] != 1 or not np.all(archive["replay"]["data"]["n_steps"] == 1):
        raise OfflineCalibrationError("this diagnostic requires unchanged legacy raw1step FIFO")
    data = archive["replay"]["data"]
    names = archive["replay"]["component_names"]
    if len(main["actions"]) != len(sources.steps):
        raise OfflineCalibrationError("main replay differs from exact event source positions")
    groups: dict[int, list[int]] = {}
    for index, step in enumerate(sources.steps):
        groups.setdefault(step.episode, []).append(index)
    episodes = []
    cursor = 0
    for length in archive["retained_episode_lengths"]:
        selected = np.arange(cursor, cursor + length, dtype=np.int64)
        matches = []
        for indices in groups.values():
            if len(indices) != length:
                continue
            raw = [sources.steps[index] for index in indices]
            if (not raw[-1].terminated or raw[-1].reason != "finish"
                    or any(step.terminated or step.truncated for step in raw[:-1])):
                continue
            actions = np.asarray([step.replay_action for step in raw], dtype=np.float32)
            candidate_rewards = np.asarray([step.reward for step in raw], dtype=np.float32)
            if (np.array_equal(actions, data["actions"][selected])
                    and np.array_equal(candidate_rewards, data["rewards"][selected])):
                matches.append(indices)
        if len(matches) != 1:
            raise OfflineCalibrationError("raw episode source positions are missing or ambiguous")
        positions = np.asarray(matches[0], dtype=np.int64)
        raw = [sources.steps[int(index)] for index in positions]
        rewards = [step.reward for step in raw]
        rebuilt = complete_episode_n_step_arrays(
            observations=data["observations"][selected], actions=data["actions"][selected],
            rewards=rewards, next_observations=data["next_observations"][selected],
            terminated=data["terminated"][selected], truncated=data["truncated"][selected],
            reward_components=[step.reward_components for step in raw],
            n_step=sources.config.algorithm.n_step, gamma=sources.config.algorithm.gamma,
            observation_dim=int(main["observations"].shape[1]), action_dim=3,
            component_names=names, storage_dtype="float32",
        )
        for key, value in rebuilt.items():
            if not np.array_equal(value, main[key][positions]):
                raise OfflineCalibrationError(
                    f"full episode five-step reconstruction failed: {key}"
                )
        returns = np.empty(length, dtype=np.float64)
        future = 0.0
        for index in range(length - 1, -1, -1):
            future = rewards[index] + sources.config.algorithm.gamma * future
            returns[index] = future
        episodes.append(Episode(selected, positions, returns))
        cursor += length
    if cursor != len(data["actions"]):
        raise OfflineCalibrationError("protected episode boundaries do not cover archive")
    return episodes


def _batch(data: dict[str, Any], indices: Any) -> ReplayBatch:
    return ReplayBatch(
        observations=data["observations"][indices], actions=data["actions"][indices],
        rewards=data["rewards"][indices], next_observations=data["next_observations"][indices],
        terminated=data["terminated"][indices].astype(np.float32),
        truncated=data["truncated"][indices].astype(np.float32),
        reward_components=data["reward_components"][indices], n_steps=data["n_steps"][indices],
    )


def partition_views(
    sources: VerifiedSources, episodes: list[Episode], held: tuple[int, ...],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    if not held or len(set(held)) != len(held) or any(i < 0 or i >= len(episodes) for i in held):
        raise OfflineCalibrationError("invalid whole-episode holdout selection")
    held_main = np.concatenate([episodes[i].main_indices for i in held])
    held_protected = np.concatenate([episodes[i].protected_indices for i in held])
    main = sources.substrate["replay"]["data"]
    protected = sources.substrate["protected_success_replay"]["replay"]["data"]
    main_keep = np.ones(len(main["actions"]), dtype=bool)
    protected_keep = np.ones(len(protected["actions"]), dtype=bool)
    main_keep[held_main] = False
    protected_keep[held_protected] = False
    held_positions = set(held_main.tolist())
    for index in np.flatnonzero(main_keep):
        horizon = int(main["n_steps"][index])
        if any(position in held_positions for position in range(int(index), int(index) + horizon)):
            raise OfflineCalibrationError("a retained n-step window overlaps a withheld episode")
    if main_keep.sum() < 28 or protected_keep.sum() < 4:
        raise OfflineCalibrationError(
            "whole-episode exclusion leaves insufficient28+4 training data"
        )
    return np.flatnonzero(main_keep), np.flatnonzero(protected_keep), held_protected


def _seed(label: str) -> int:
    material = f"{DIAGNOSTIC_KIND}|{POLICY_SHA256}|{SUBSTRATE_SHA256}|{label}"
    return int(hashlib.sha256(material.encode()).hexdigest()[:16], 16) % (2**63 - 1)


def _diagnostics(
    learner: Any, sources: VerifiedSources, episodes: list[Episode], held: tuple[int, ...],
) -> dict[str, Any]:
    torch = _torch()
    main = sources.substrate["replay"]["data"]
    raw = sources.substrate["protected_success_replay"]["replay"]["data"]
    selected = np.concatenate([episodes[i].protected_indices for i in held])
    selected_main = np.concatenate([episodes[i].main_indices for i in held])
    returns = np.concatenate([episodes[i].returns for i in held])
    output: dict[str, Any] = {"warm_start_already_exposed": True, "strata": {}}
    with torch.no_grad():
        obs = torch.as_tensor(raw["observations"][selected], dtype=torch.float32)
        act = torch.as_tensor(raw["actions"][selected], dtype=torch.float32)
        q1, q2 = learner.critic(obs, learner._env_actions_to_critic_features(act))
        q1, q2 = q1.mean(-1).numpy(), q2.mean(-1).numpy()
        q = np.minimum(q1, q2)
        progress = raw["observations"][selected, 78]
        for name, low, high in (("early", 0, 1 / 3), ("middle", 1 / 3, 2 / 3),
                                ("late", 2 / 3, 1.001)):
            mask = (progress >= low) & (progress < high)
            if not mask.any():
                raise OfflineCalibrationError(f"holdout lacks required {name} stratum")
            positions = selected_main[mask]
            positions = positions[np.linspace(0, len(positions) - 1, min(256, len(positions)),
                                               dtype=np.int64)]
            generator = torch.Generator(device="cpu").manual_seed(_seed("holdout-" + name))
            _, b1, b2, targets, loss = learner._qrsac_critic_terms(
                _batch(main, positions), generator=generator,
            )
            td = targets.mean(-1) - torch.minimum(b1.mean(-1), b2.mean(-1))
            output["strata"][name] = {
                "raw_rows": int(mask.sum()), "requested_action_q_mean": float(q[mask].mean()),
                "observed_behavior_return_mean": float(returns[mask].mean()),
                "behavior_return_abs_error": float(np.abs(q[mask] - returns[mask]).mean()),
                "twin_disagreement_mean": float(np.abs(q1[mask] - q2[mask]).mean()),
                "fixed_policy_bootstrap_signed_td": float(td.mean()),
                "fixed_policy_bootstrap_abs_td": float(td.abs().mean()),
                "quantile_huber_loss": float(loss),
            }
    _finite(output)
    return output


def _run_updates(
    learner: Any, sources: VerifiedSources, episodes: list[Episode], held: tuple[int, ...],
    *, updates: int, interval: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    main = sources.substrate["replay"]["data"]
    protected = sources.substrate["protected_success_replay"]["replay"]["data"]
    mi, pi, _ = partition_views(sources, episodes, held)
    main_rng = np.random.default_rng(_seed("main-row-sampler"))
    protected_rng = np.random.default_rng(_seed("protected-row-sampler"))
    generator = _torch().Generator(device="cpu").manual_seed(_seed("target-sampler"))
    before_rng = {"main": copy.deepcopy(main_rng.bit_generator.state),
                  "protected": copy.deepcopy(protected_rng.bit_generator.state),
                  "target": generator.get_state().clone()}
    snapshots = [{"offline_updates": 0, "diagnostics": _diagnostics(
        learner, sources, episodes, held,
    )}]
    fixed = compose_fixed_policy_state(sources)
    fixed_digests = {key: state_digest(fixed[key]) for key in (*POLICY_SECTIONS, *RNG_SECTIONS)}
    for update in range(1, updates + 1):
        batch = concatenate_replay_batches(
            _batch(main, mi[main_rng.integers(0, len(mi), size=28)]),
            _batch(protected, pi[protected_rng.integers(0, len(pi), size=4)]),
        )
        metrics = learner.critic_only_update(batch, generator=generator)
        _finite(asdict(metrics))
        # SAC checks critic parameters, but this also covers post-Polyak target
        # parameters and Adam moments before the next update can use them.
        _finite(learner.critic.state_dict())
        _finite(learner.target_critic.state_dict())
        _finite(learner.critic_optimizer.state_dict())
        if update % interval == 0 or update == updates:
            observed = learner.state_dict()
            for key, digest in fixed_digests.items():
                if state_digest(observed[key]) != digest:
                    raise OfflineCalibrationError(f"calibration mutated frozen section: {key}")
            if learner.updates != fixed["updates"]:
                raise OfflineCalibrationError("offline calibration advanced normal update counter")
            _finite(observed)
            snapshots.append({"offline_updates": update, "diagnostics": _diagnostics(
                learner, sources, episodes, held,
            )})
    after_rng = {"main": copy.deepcopy(main_rng.bit_generator.state),
                 "protected": copy.deepcopy(protected_rng.bit_generator.state),
                 "target": generator.get_state().clone()}
    return before_rng, after_rng, snapshots


def validate_diagnostic(artifact: dict[str, Any], sources: VerifiedSources) -> None:
    """Frozen-policy/source checks survive re-sealing a public integrity digest."""
    if (type(artifact.get("schema_version")) is not int or artifact.get("schema_version") != 1
            or artifact.get("kind") != DIAGNOSTIC_KIND
            or artifact.get("diagnostic_only") is not True
            or artifact.get("resume_eligible") is not False
            or artifact.get("promotable") is not False or "learner" in artifact):
        raise OfflineCalibrationError("artifact is not quarantined diagnostic evidence")
    core = {key: value for key, value in artifact.items() if key != "integrity_sha256"}
    if artifact.get("integrity_sha256") != state_digest(core):
        raise OfflineCalibrationError("diagnostic integrity mismatch")
    expected = compose_fixed_policy_state(sources)
    state = artifact["diagnostic_learner"]
    for key in (*POLICY_SECTIONS, *RNG_SECTIONS, "updates", "config", "seed"):
        if state_digest(state[key]) != state_digest(expected[key]):
            raise OfflineCalibrationError(f"diagnostic changed immutable section: {key}")
    if state_digest(artifact["normal_counters"]) != state_digest(sources.substrate["counters"]):
        raise OfflineCalibrationError("diagnostic changed production counters")
    expected_provenance = {
        "policy_sha256": POLICY_SHA256, "substrate_sha256": SUBSTRATE_SHA256,
        "config_sha256": CONFIG_SHA256, "bundle_sha256": BUNDLE_SHA256,
        "input_files": [(str(path), digest) for path, digest in sources.pins],
    }
    if artifact["provenance"] != expected_provenance:
        raise OfflineCalibrationError("diagnostic source provenance changed")
    updates = artifact["offline_update_ledger"]["updates"]
    if (isinstance(updates, bool) or not isinstance(updates, int)
            or not 0 < updates <= MAX_OFFLINE_UPDATES or updates % DIAGNOSTIC_INTERVAL):
        raise OfflineCalibrationError("invalid bounded offline update ledger")
    expected_ledger = {
        "updates": updates, "interval": DIAGNOSTIC_INTERVAL,
        "normal_updates_advanced": 0, "actor_updates": 0, "alpha_updates": 0,
        "main_samples": 28 * updates, "protected_samples": 4 * updates,
    }
    if (artifact["offline_update_ledger"] != expected_ledger or any(
        type(value) is not int for value in artifact["offline_update_ledger"].values()
    )):
        raise OfflineCalibrationError("offline sampling/update ledger mismatch")
    if artifact["sampling"] != "legacy_row_uniform_28_main_4_raw1step_protected":
        raise OfflineCalibrationError("diagnostic sampler semantics changed")
    if artifact["holdout"] != {
        "episode_indices": (0, 7, 10, 14), "warm_start_already_exposed": True,
        "unseen_generalization_claim": False,
        "behavior_return_is_current_policy_q_truth": False,
        "soft_q_includes_entropy_behavior_return_does_not": True,
        "five_step_rewards_from_behavior_policy": True,
        "fixed_policy_applies_only_to_bootstrap": True,
    }:
        raise OfflineCalibrationError("diagnostic holdout provenance changed")
    if artifact["actor_deterministic_and_stochastic_exact"] is not True:
        raise OfflineCalibrationError("diagnostic actor exactness not proven")
    if artifact["calibration_rng"]["production_streams_advanced"] is not False:
        raise OfflineCalibrationError("calibration changed production RNG streams")
    if [s["offline_updates"] for s in artifact["diagnostic_snapshots"]] != list(
        range(0, updates + 1, DIAGNOSTIC_INTERVAL)
    ):
        raise OfflineCalibrationError("offline diagnostic interval ledger mismatch")
    _finite(artifact)


def create_diagnostic(
    sources: VerifiedSources, *, updates: int = MAX_OFFLINE_UPDATES,
) -> dict[str, Any]:
    """Bounded CPU-only experiment; no game, production update, or automatic promotion."""
    if (isinstance(updates, bool) or not isinstance(updates, int)
            or not 0 < updates <= MAX_OFFLINE_UPDATES or updates % DIAGNOSTIC_INTERVAL):
        raise OfflineCalibrationError("updates must be5000/10000/15000/20000")
    torch = _torch()
    if torch.cuda.is_initialized():
        raise OfflineCalibrationError("CPU-only diagnostic requires an uninitialized GPU runtime")
    python_before, numpy_before = random.getstate(), np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    threads_before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        state = compose_fixed_policy_state(sources)
        cpu_config = replace(sources.config.algorithm, device="cpu")
        learner = SACLearner(
            int(sources.substrate["replay"]["observation_dim"]), cpu_config,
            seed=int(state["seed"]), policy_guard=sources.config.policy_guard,
        )
        load_state = copy.deepcopy(state)
        load_state["config"] = asdict(cpu_config)
        learner.load_state_dict(load_state)
        episodes = reconstruct_episodes(sources)
        held = (0, 7, 10, 14)
        reference = copy.deepcopy(learner.actor)
        probe = torch.from_numpy(sources.substrate["replay"]["data"]["observations"][:256])
        before_rng, after_rng, snapshots = _run_updates(
            learner, sources, episodes, held, updates=updates, interval=DIAGNOSTIC_INTERVAL,
        )
        with torch.no_grad():
            for deterministic in (True, False):
                first = torch.Generator(device="cpu").manual_seed(_seed("actor-invariance"))
                second = torch.Generator(device="cpu").manual_seed(_seed("actor-invariance"))
                expected = reference.sample(probe, deterministic=deterministic, generator=first)
                actual = learner.actor.sample(probe, deterministic=deterministic, generator=second)
                if any(not torch.equal(a, b) for a, b in zip(expected, actual, strict=True)):
                    raise OfflineCalibrationError("frozen actor outputs changed")
        final = learner.state_dict()
        final["config"] = copy.deepcopy(state["config"])
        artifact = {
            "schema_version": 1, "kind": DIAGNOSTIC_KIND, "diagnostic_only": True,
            "resume_eligible": False, "promotable": False, "diagnostic_learner": final,
            "normal_counters": copy.deepcopy(sources.substrate["counters"]),
            "provenance": {"policy_sha256": POLICY_SHA256, "substrate_sha256": SUBSTRATE_SHA256,
                           "config_sha256": CONFIG_SHA256, "bundle_sha256": BUNDLE_SHA256,
                           "input_files": [(str(path), digest) for path, digest in sources.pins]},
            "offline_update_ledger": {"updates": updates, "interval": DIAGNOSTIC_INTERVAL,
                                      "normal_updates_advanced": 0, "actor_updates": 0,
                                      "alpha_updates": 0, "main_samples": 28 * updates,
                                      "protected_samples": 4 * updates},
            "calibration_rng": {"before": before_rng, "after": after_rng,
                                "production_streams_advanced": False},
            "sampling": "legacy_row_uniform_28_main_4_raw1step_protected",
            "holdout": {"episode_indices": held, "warm_start_already_exposed": True,
                        "unseen_generalization_claim": False,
                        "behavior_return_is_current_policy_q_truth": False,
                        "soft_q_includes_entropy_behavior_return_does_not": True,
                        "five_step_rewards_from_behavior_policy": True,
                        "fixed_policy_applies_only_to_bootstrap": True},
            "execution": {"device": "cpu", "restored_global_rng_scope": "python_numpy_cpu_torch",
                          "production_gpu_rng_from_substrate_preserved_not_used": True},
            "actor_deterministic_and_stochastic_exact": True,
            "diagnostic_snapshots": snapshots,
        }
        artifact["integrity_sha256"] = state_digest(artifact)
        validate_diagnostic(artifact, sources)
        for path, digest in sources.pins:
            _require_hash(path, digest)
        return artifact
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)
        torch.random.set_rng_state(torch_before)
        torch.set_num_threads(threads_before)


def save_diagnostic_exclusive(artifact: dict[str, Any], path: Path) -> str:
    """Serialize before exclusive creation; never overwrite an existing artifact."""
    if (artifact.get("kind") != DIAGNOSTIC_KIND
            or artifact.get("diagnostic_only") is not True
            or artifact.get("resume_eligible") is not False
            or artifact.get("promotable") is not False or "learner" in artifact):
        raise OfflineCalibrationError("refusing to save a production-shaped diagnostic")
    buffer = io.BytesIO()
    _torch().save(artifact, buffer)
    encoded = buffer.getvalue()
    # Keep partial outputs on I/O failure as unusable evidence rather than remove files.
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise OfflineCalibrationError(
                "short diagnostic artifact write; partial evidence retained"
            )
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(encoded).hexdigest()
    _require_hash(path, digest)
    return digest


def load_saved_diagnostic(
    path: Path, *, expected_sha256: str, sources: VerifiedSources,
) -> dict[str, Any]:
    """Check actual persisted bytes and frozen state, not only the pre-write buffer."""
    _require_hash(path, expected_sha256)
    raw = _torch().load(path, map_location="cpu", weights_only=False)
    _require_hash(path, expected_sha256)
    if not isinstance(raw, dict):
        raise OfflineCalibrationError("saved diagnostic root is not an object")
    validate_diagnostic(raw, sources)
    return raw
