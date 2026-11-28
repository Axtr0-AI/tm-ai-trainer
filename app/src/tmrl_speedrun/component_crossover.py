"""Bounded diagnostic routing of two complete frozen actors' action outputs.

This is not an actor checkpoint, parameter migration, learner or promotion path.
Both original checkpoint descriptors retain their independently loaded metadata.
"""

from __future__ import annotations

import copy
import json
import math
import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.conditioned_rank2_search import required_runtime_paths
from tmrl_speedrun.config import config_summary, load_config
from tmrl_speedrun.evaluation import (
    DeterministicEvaluationError,
    FrozenDeterministicSACPolicy,
    FrozenPolicySource,
    ImmutableFileStamp,
    _torch,
    evaluation_comparison_identity,
    immutable_file_stamp,
    load_frozen_final_policy,
    require_immutable_file_unchanged,
)
from tmrl_speedrun.own_episode_evidence import json_digest
from tmrl_speedrun.steering_head_search import _arguments, _read_pinned, _sha256, _unique_object
from tmrl_speedrun.training import _continuation_identity
from tmrl_speedrun.types import Action

COMPONENT_CROSSOVER_CASE = "component_crossover_v1"
COMPONENT_CROSSOVER_ROLES = (
    "source_before", "final_steering_source_pedals", "final_full",
    "source_steering_final_pedals", "source_after",
)
CONTRACT_KIND = "tmrl_component_crossover_prospective_contract_v1"
IDENTITY_KIND = "tmrl_two_frozen_actor_output_component_identity_v1"
PROTOCOL: dict[str, Any] = {
    "stage": "diagnostic", "sequence": list(COMPONENT_CROSSOVER_ROLES),
    "attempts_per_block": 4, "total_attempts": 20,
    "evaluation_generation": 1, "actor_origin_generation": 0,
    "coordinate_scope": "diagnostic protocol coordinates, not either original actor lineage",
    "both_full_actors_every_role": True,
    "input": "identical independent float32 copies of one validated current observation",
    "output": "exact selected steering plus inseparable selected throttle/brake pair",
    "weight_splicing": False, "stochastic_sampling": False,
    "learning": False, "replay_writes": False, "promotion": False, "resume": False,
    "alternate_retries_or_budget_extension": False,
}


class ComponentCrossoverError(DeterministicEvaluationError):
    """A diagnostic input, action, routing identity or original source is unproved."""


def _routing(role: str) -> tuple[str, str]:
    if type(role) is not str or role not in COMPONENT_CROSSOVER_ROLES:
        raise ComponentCrossoverError("exact component-crossover role required")
    if role == "final_steering_source_pedals":
        return "final", "source"
    if role == "final_full":
        return "final", "final"
    if role == "source_steering_final_pedals":
        return "source", "final"
    return "source", "source"


def _config_digest(config: Any) -> str:
    # Existing config summaries contain tuples; their canonical JSON identity
    # represents these as arrays, without changing historical state digests.
    return json_digest(json.loads(json.dumps(config_summary(config), allow_nan=False)))


@contextmanager
def _preserved(*, single_thread: bool = False) -> Iterator[None]:
    """Restore state even on failure; an unexpected random draw still rejects admission."""
    torch = _torch()
    python_state = random.getstate()
    numpy_state: Any = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    threads, grad = torch.get_num_threads(), torch.is_grad_enabled()
    try:
        if single_thread:
            torch.set_num_threads(1)
        with torch.inference_mode():
            yield
    finally:
        current_numpy: Any = np.random.get_state()
        python_changed = random.getstate() != python_state
        numpy_changed = (
            current_numpy[0] != numpy_state[0]
            or not np.array_equal(current_numpy[1], numpy_state[1])
            or current_numpy[2:] != numpy_state[2:]
        )
        torch_changed = not torch.equal(torch.get_rng_state(), torch_state)
        thread_changed = torch.get_num_threads() != (1 if single_thread else threads)
        if python_changed:
            random.setstate(python_state)
        if numpy_changed:
            np.random.set_state(numpy_state)
        if torch_changed:
            torch.set_rng_state(torch_state)
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        if torch.is_grad_enabled() != grad:
            torch.set_grad_enabled(grad)
        if python_changed or numpy_changed or torch_changed or thread_changed:
            raise ComponentCrossoverError("component crossover changed RNG or thread state")


class FrozenComponentCrossoverPolicy:
    """Two CPU inference-only actors, with immutable output routing and no synthetic actor."""

    def __init__(
        self, *, source: FrozenDeterministicSACPolicy, final: FrozenDeterministicSACPolicy,
        role: str, contract_sha256: str,
    ) -> None:
        if (
            type(source) is not FrozenDeterministicSACPolicy
            or type(final) is not FrozenDeterministicSACPolicy
            or source is final or source.observation_dim != final.observation_dim
            or source.observation_dim != 106
            or source.algorithm_name != "qrsac" or final.algorithm_name != "qrsac"
            or source.hybrid_mode_distribution != "joint_residual_v1"
            or final.hybrid_mode_distribution != "joint_residual_v1"
            or source.pedal_modes != 4 or final.pedal_modes != 4
        ):
            raise ComponentCrossoverError(
                "two distinct strict 106-dimensional QR-SAC actors required"
            )
        self._source, self._final = source, final
        self._role = role
        self._steering_source, self._pedals_source = _routing(role)
        self._contract_sha256 = _sha256(contract_sha256, "component contract")
        self.torch = source.torch
        self.observation_dim, self.action_dim = source.observation_dim, 3
        self._initial_identity = self.parameter_digest()
        self.require_unchanged()

    @property
    def parameters_frozen(self) -> bool:
        return self._source.parameters_frozen and self._final.parameters_frozen

    def parameter_digest(self) -> str:
        return json_digest({
            "kind": IDENTITY_KIND, "case": COMPONENT_CROSSOVER_CASE,
            "role": self._role, "steering_source": self._steering_source,
            "pedals_source": self._pedals_source,
            "observation_dim": self.observation_dim, "action_dim": self.action_dim,
            "contract_sha256": self._contract_sha256,
            "source_checkpoint_sha256": self._source.source_checkpoint_sha256,
            "final_checkpoint_sha256": self._final.source_checkpoint_sha256,
            "source_actor_parameter_digest": self._source.require_unchanged(),
            "final_actor_parameter_digest": self._final.require_unchanged(),
        })

    def require_unchanged(self) -> str:
        if (
            _routing(self._role) != (self._steering_source, self._pedals_source)
            or self.torch is not self._source.torch or self.torch is not self._final.torch
            or not self.parameters_frozen or self.parameter_digest() != self._initial_identity
            or any(
                actor.actor.training or actor.observation_dim != 106 or actor.action_dim != 3
                or actor.algorithm_name != "qrsac" or actor.pedal_modes != 4
                or actor.hybrid_mode_distribution != "joint_residual_v1"
                or any(value.device.type != "cpu" for value in actor.actor.state_dict().values())
                for actor in (self._source, self._final)
            )
        ):
            raise ComponentCrossoverError("component routing or either frozen actor changed")
        return self._initial_identity

    @staticmethod
    def _valid_action(action: Any) -> Action:
        if type(action) is not Action or any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in action.as_tuple()
        ):
            raise ComponentCrossoverError("component actor returned a nonfinite or invalid Action")
        if not -1.0 <= action.steering <= 1.0 or (action.throttle, action.brake) not in (
            (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0),
        ):
            raise ComponentCrossoverError("component actor returned out-of-contract controls")
        return action

    def act(self, observation: Sequence[float] | NDArray[np.floating[Any]]) -> Action:
        self.require_unchanged()
        try:
            array = np.array(observation, dtype=np.float32, copy=True)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ComponentCrossoverError("component observation cannot be decoded") from exc
        if array.shape != (self.observation_dim,) or not np.isfinite(array).all():
            raise ComponentCrossoverError("component observation shape/finite check failed")
        original = array.tobytes()
        # Separate copies prevent one child from poisoning the other child's input.
        with _preserved():
            actions = {}
            for name, policy in (("source", self._source), ("final", self._final)):
                child_input = array.copy()
                try:
                    actions[name] = self._valid_action(policy.act(child_input))
                except Exception as exc:
                    raise ComponentCrossoverError(f"{name} component inference failed") from exc
                finally:
                    if child_input.tobytes() != original or array.tobytes() != original:
                        raise ComponentCrossoverError("component actor mutated its observation")
            steering = actions[self._steering_source]
            pedals = actions[self._pedals_source]
            result = self._valid_action(Action(steering.steering, pedals.throttle, pedals.brake))
            self.require_unchanged()
        return result


@dataclass(frozen=True, slots=True)
class FrozenComponentCrossoverSource:
    source: FrozenPolicySource
    final: FrozenPolicySource
    contract: ImmutableFileStamp
    config_file: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    parameter_digest: str
    role: str
    steering_source: str
    pedals_source: str
    source_pins: dict[str, Any]
    provenance_stamps: tuple[ImmutableFileStamp, ...]
    case: str = COMPONENT_CROSSOVER_CASE


def prospective_component_crossover_contract(
    source_pins: dict[str, Any], runtime_source_sha256: dict[str, str],
    comparison_identity: dict[str, Any],
) -> dict[str, Any]:
    """Pure canonical builder; root must seal it before any new live observations."""
    result: dict[str, Any] = json.loads(json.dumps({
        "schema_version": 1, "kind": CONTRACT_KIND, "case": COMPONENT_CROSSOVER_CASE,
        "stage": "diagnostic", "source_pins": copy.deepcopy(source_pins),
        "protocol": copy.deepcopy(PROTOCOL),
        "runtime_source_sha256": dict(sorted(runtime_source_sha256.items())),
        "runtime_source_inventory_sha256": json_digest(runtime_source_sha256),
        "comparison_identity": copy.deepcopy(comparison_identity),
        "diagnostic_only": True, "resume_eligible": False, "promotable": False,
    }, allow_nan=False))
    json_digest(result)
    return result


def _sources(
    final_checkpoint_path: str | Path, expected_final_checkpoint_sha256: str,
    source_arguments: dict[str, Any],
) -> tuple[Any, ...]:
    arguments = _arguments(source_arguments)
    _sha256(expected_final_checkpoint_sha256, "final checkpoint")
    config = arguments["config"]
    config_stamp = immutable_file_stamp(config.source_path)
    migration_stamp = immutable_file_stamp(arguments["migration_bundle_path"])
    if _config_digest(config) != _config_digest(load_config(config.source_path)):
        raise ComponentCrossoverError("in-memory and pinned configuration differ")
    source_policy, source = load_frozen_final_policy(**arguments)
    final_arguments = {
        **arguments, "checkpoint_path": final_checkpoint_path,
        "expected_checkpoint_sha256": expected_final_checkpoint_sha256,
    }
    final_policy, final = load_frozen_final_policy(**final_arguments)
    if (
        source.checkpoint.path == final.checkpoint.path
        or source.checkpoint.sha256 == final.checkpoint.sha256
        or final.environment_steps <= source.environment_steps
        or source.observation_dim != final.observation_dim
        or source.observation_dim != 106
        or source.parameter_digest != source_policy.require_unchanged()
        or final.parameter_digest != final_policy.require_unchanged()
        or source_policy.source_checkpoint_sha256 != source.checkpoint.sha256
        or final_policy.source_checkpoint_sha256 != final.checkpoint.sha256
        or config.algorithm.hidden_sizes != (64, 64)
        or _continuation_identity(config, observation_dim=source.observation_dim)["sha256"]
        != arguments["expected_distributed_identity_sha256"]
    ):
        raise ComponentCrossoverError(
            "distinct ordered checkpoints and exact common identity required"
        )
    pins = {
        "source": asdict(source), "final": asdict(final),
        "config_file": asdict(config_stamp), "migration_bundle": asdict(migration_stamp),
        "config_summary_sha256": _config_digest(config),
        "expected_parent_sha256": arguments["expected_parent_sha256"],
        "distributed_identity_sha256": arguments["expected_distributed_identity_sha256"],
        "run_id": arguments["run_id"], "lineage_id": arguments["lineage_id"],
    }
    for stamp in (config_stamp, migration_stamp, source.checkpoint, final.checkpoint):
        require_immutable_file_unchanged(stamp)
    source_policy.require_unchanged()
    final_policy.require_unchanged()
    return source_policy, final_policy, source, final, config_stamp, migration_stamp, pins


def describe_component_crossover_sources(
    *, final_checkpoint_path: str | Path, expected_final_checkpoint_sha256: str,
    **source_arguments: Any,
) -> dict[str, Any]:
    with _preserved(single_thread=True):
        return copy.deepcopy(_sources(
            final_checkpoint_path, expected_final_checkpoint_sha256, source_arguments,
        )[-1])


def _contract(
    path: str | Path, digest: str, pins: dict[str, Any], config: Any,
) -> tuple[ImmutableFileStamp, tuple[ImmutableFileStamp, ...]]:
    raw, stamp = _read_pinned(Path(path), digest)
    if len(raw) > 1024 * 1024:
        raise ComponentCrossoverError("bounded component contract required")
    try:
        document = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise ComponentCrossoverError("component contract decoding failed") from exc
    if not isinstance(document, dict):
        raise ComponentCrossoverError("component contract must be an object")
    inventory = document.get("runtime_source_sha256")
    if (
        not isinstance(inventory, dict) or any(type(name) is not str for name in inventory)
        or not set(required_runtime_paths()).issubset(inventory)
        or len(inventory) > 256 or len({name.casefold() for name in inventory}) != len(inventory)
    ):
        raise ComponentCrossoverError("complete distinct current runtime inventory required")
    comparison = evaluation_comparison_identity(
        config, reset_timeout_s=10.0, finish_results_confirmation_s=1.0,
        require_authenticated_sector_times=True,
    )
    if json_digest(document) != json_digest(prospective_component_crossover_contract(
        pins, inventory, comparison,
    )):
        raise ComponentCrossoverError("exact source-bound prospective component contract required")
    workspace = Path(__file__).resolve().parents[2]
    stamps = [stamp]
    for relative, expected in sorted(inventory.items()):
        if (
            type(relative) is not str or "\\" in relative
            or PurePosixPath(relative).as_posix() != relative
            or PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts
        ):
            raise ComponentCrossoverError("canonical repository-relative runtime path required")
        target = workspace / relative
        if target.is_symlink() or target.resolve() != target.absolute():
            raise ComponentCrossoverError("aliased runtime source rejected")
        if not target.resolve().is_relative_to(workspace):
            raise ComponentCrossoverError("runtime source escaped repository")
        _bytes, runtime_stamp = _read_pinned(target, expected)
        stamps.append(runtime_stamp)
    return stamp, tuple(stamps)


def load_frozen_component_crossover_policy(
    *, final_checkpoint_path: str | Path, expected_final_checkpoint_sha256: str,
    role: str, contract_path: str | Path, expected_contract_sha256: str,
    **source_arguments: Any,
) -> tuple[FrozenComponentCrossoverPolicy, FrozenComponentCrossoverSource]:
    _routing(role)
    with _preserved(single_thread=True):
        source_policy, final_policy, source, final, config_stamp, migration_stamp, pins = _sources(
            final_checkpoint_path, expected_final_checkpoint_sha256, source_arguments,
        )
        contract, provenance = _contract(
            contract_path, expected_contract_sha256, pins, source_arguments["config"],
        )
        policy = FrozenComponentCrossoverPolicy(
            source=source_policy, final=final_policy, role=role, contract_sha256=contract.sha256,
        )
        steering, pedals = _routing(role)
        result = FrozenComponentCrossoverSource(
            source=source, final=final, contract=contract, config_file=config_stamp,
            migration_bundle=migration_stamp, parameter_digest=policy.require_unchanged(),
            role=role, steering_source=steering, pedals_source=pedals,
            source_pins=copy.deepcopy(pins), provenance_stamps=tuple(dict.fromkeys((
                source.checkpoint, final.checkpoint, config_stamp, migration_stamp, *provenance,
            ))),
        )
        for stamp in result.provenance_stamps:
            require_immutable_file_unchanged(stamp)
        return policy, result


def verify_frozen_component_crossover_policy_unchanged(
    *, policy: FrozenComponentCrossoverPolicy, before: FrozenComponentCrossoverSource,
    **loader_arguments: Any,
) -> FrozenComponentCrossoverSource:
    with _preserved(single_thread=True):
        if (
            type(policy) is not FrozenComponentCrossoverPolicy
            or type(before) is not FrozenComponentCrossoverSource
            or policy.require_unchanged() != before.parameter_digest
        ):
            raise ComponentCrossoverError("active component policy changed")
        for stamp in before.provenance_stamps:
            require_immutable_file_unchanged(stamp)
        reloaded, after = load_frozen_component_crossover_policy(**loader_arguments)
        if reloaded.require_unchanged() != before.parameter_digest or after != before:
            raise ComponentCrossoverError("either original source or composite provenance changed")
        return after
