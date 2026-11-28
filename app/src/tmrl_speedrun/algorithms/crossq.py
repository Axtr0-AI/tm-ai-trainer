"""Versioned CrossQ critic recipe used by the Trackmania hybrid actor.

This is an explicit local adaptation of CrossQ rather than a claim of architectural
equivalence with the reference implementation: the existing 64x64 hybrid Trackmania actor
is retained without normalization, while the scalar critics use Batch Renormalization and
the CrossQ current/next joint-forward objective.  Keeping the complete recipe here avoids
adding experimental knobs to :class:`~tmrl_speedrun.config.AlgorithmConfig` and therefore
leaves every historical configuration identity unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

CROSSQ_ALGORITHM_NAME = "hybrid_crossq_v1"
CROSSQ_STATE_SCHEMA_VERSION = 2
CROSSQ_RECIPE_SCHEMA_VERSION = 1
CROSSQ_RECIPE_NAME = "trackmania_hybrid_crossq_v1"

CROSSQ_CRITIC_HIDDEN_SIZES = (2048, 2048)
CROSSQ_POLICY_DELAY = 3
CROSSQ_UTD = 1.0
CROSSQ_N_STEP = 1
CROSSQ_ACTOR_CRITIC_BETAS = (0.5, 0.999)
CROSSQ_ALPHA_BETAS = (0.9, 0.999)
CROSSQ_BATCH_RENORM_MOMENTUM = 0.01
CROSSQ_BATCH_RENORM_EPSILON = 0.001
CROSSQ_BATCH_RENORM_WARMUP_FORWARDS = 100_000
CROSSQ_BATCH_RENORM_RMAX = 3.0
CROSSQ_BATCH_RENORM_DMAX = 5.0


def _same_typed(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, Mapping):
        return set(actual) == set(expected) and all(
            _same_typed(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _same_typed(actual_item, expected_item)
            for actual_item, expected_item in zip(actual, expected, strict=True)
        )
    return bool(actual == expected)


def crossq_recipe_payload() -> dict[str, Any]:
    """Return the exact immutable recipe persisted in CrossQ learner checkpoints."""

    return {
        "schema_version": CROSSQ_RECIPE_SCHEMA_VERSION,
        "name": CROSSQ_RECIPE_NAME,
        "adaptation": "existing_hybrid_actor_crossq_critic_v1",
        "actor": {
            "hidden_sizes": [64, 64],
            "normalization": None,
            "pedal_objective": "exact_four_mode_expectation_v1",
        },
        "critic": {
            "count": 2,
            "output": "scalar",
            "hidden_sizes": list(CROSSQ_CRITIC_HIDDEN_SIZES),
            "linear_initialization": "pytorch_default_v1",
            "normalization": "batch_renorm_before_each_linear_v1",
            "batch_renorm": {
                "momentum": CROSSQ_BATCH_RENORM_MOMENTUM,
                "epsilon": CROSSQ_BATCH_RENORM_EPSILON,
                "warmup_training_forwards": CROSSQ_BATCH_RENORM_WARMUP_FORWARDS,
                "rmax": CROSSQ_BATCH_RENORM_RMAX,
                "dmax": CROSSQ_BATCH_RENORM_DMAX,
            },
        },
        "bellman": {
            "n_step": CROSSQ_N_STEP,
            "updates_per_env_step": CROSSQ_UTD,
            "target_critic": None,
            "joint_batch": "current_b_plus_sampled_next_b_v1",
            "next_action": "sampled_steering_and_categorical_pedal_v1",
            "next_actor_mode": "eval",
            "target_half_detached": True,
            "critic_loss": "half_sum_twin_mean_squared_error_v1",
        },
        "actor_update": {
            "policy_delay": CROSSQ_POLICY_DELAY,
            "critic_mode": "eval_running_statistics_v1",
            "actor_mode": "train_no_normalization_v1",
        },
        "optimizers": {
            "actor_betas": list(CROSSQ_ACTOR_CRITIC_BETAS),
            "critic_betas": list(CROSSQ_ACTOR_CRITIC_BETAS),
            "alpha_betas": list(CROSSQ_ALPHA_BETAS),
        },
    }


def validate_crossq_config(config: Any, policy_guard: Any | None) -> None:
    """Fail closed unless an algorithm config has the fixed v1 CrossQ semantics."""

    if getattr(config, "name", None) != CROSSQ_ALGORITHM_NAME:
        raise ValueError("CrossQ recipe requires algorithm.name='hybrid_crossq_v1'")
    if tuple(getattr(config, "hidden_sizes", ())) != (64, 64):
        raise ValueError("hybrid_crossq_v1 preserves the exact 64x64 hybrid actor")
    if (
        getattr(config, "critic_type", None) != "scalar"
        or getattr(config, "num_quantiles", None) != 1
        or getattr(config, "num_critics", None) != 2
        or getattr(config, "drop_top_quantiles", None) != 0
    ):
        raise ValueError("hybrid_crossq_v1 requires two scalar critics without truncation")
    if getattr(config, "n_step", None) != CROSSQ_N_STEP:
        raise ValueError("hybrid_crossq_v1 requires one-step replay targets")
    if getattr(config, "updates_per_env_step", None) != CROSSQ_UTD:
        raise ValueError("hybrid_crossq_v1 requires UTD=1")
    if getattr(config, "pedal_modes", None) != 4:
        raise ValueError("hybrid_crossq_v1 preserves the four-mode source actor")
    if getattr(config, "hybrid_mode_distribution", None) != "joint_residual_v1":
        raise ValueError("hybrid_crossq_v1 requires the source joint-residual actor")
    if getattr(config, "actor_log_probability_semantics", None) != "stable_pretanh_v2":
        raise ValueError("hybrid_crossq_v1 requires stable pre-tanh log probabilities")
    step_kl = getattr(config, "max_actor_step_kl", None)
    if (
        not isinstance(step_kl, (int, float))
        or isinstance(step_kl, bool)
        or not math.isfinite(float(step_kl))
        or step_kl <= 0
    ):
        raise ValueError("hybrid_crossq_v1 requires the actor step-KL rollback guard")
    if getattr(config, "target_entropy", None) != "auto":
        raise ValueError("hybrid_crossq_v1 requires automatic entropy tuning")
    if policy_guard is None:
        raise ValueError("hybrid_crossq_v1 requires the immutable reference-policy guard")
    if getattr(policy_guard, "actor_update_interval", None) != 1:
        raise ValueError("CrossQ policy delay is fixed at 3; policy_guard interval must be 1")
    if getattr(policy_guard, "freeze_alpha_with_actor", None) is not True:
        raise ValueError("hybrid_crossq_v1 must freeze actor and alpha together")


def validate_crossq_state_metadata(
    state: Mapping[str, Any],
    *,
    expected_updates: int | None = None,
) -> dict[str, int]:
    """Validate target-free CrossQ checkpoint metadata without loading model tensors."""

    if not isinstance(state, Mapping):
        raise ValueError("CrossQ learner state must be a mapping")
    raw_updates = state.get("updates")
    if isinstance(raw_updates, bool) or not isinstance(raw_updates, int) or raw_updates < 0:
        raise ValueError("CrossQ learner update watermark is invalid")
    if expected_updates is not None and (
        isinstance(expected_updates, bool)
        or not isinstance(expected_updates, int)
        or expected_updates < 0
        or raw_updates != expected_updates
    ):
        raise ValueError("CrossQ learner update watermark does not match expected value")
    if (
        type(state.get("schema_version")) is not int
        or state.get("schema_version") != CROSSQ_STATE_SCHEMA_VERSION
        or state.get("algorithm") != CROSSQ_ALGORITHM_NAME
        or state.get("target_critic", object()) is not None
    ):
        raise ValueError("CrossQ learner schema, algorithm, or target critic is invalid")
    metadata = state.get("crossq")
    if not isinstance(metadata, Mapping):
        raise ValueError("CrossQ learner metadata is missing")
    expected_keys = {
        "schema_version",
        "recipe",
        "initial_update_watermark",
        "critic_updates",
        "actor_update_attempts",
        "actor_updates_applied",
        "actor_updates_rolled_back",
        "alpha_updates",
    }
    if set(metadata) != expected_keys:
        raise ValueError("CrossQ learner metadata keys are invalid")
    if (
        type(metadata.get("schema_version")) is not int
        or metadata.get("schema_version") != 1
        or not _same_typed(metadata.get("recipe"), crossq_recipe_payload())
    ):
        raise ValueError("CrossQ learner recipe is invalid")
    counters: dict[str, int] = {}
    for key in expected_keys - {"schema_version", "recipe"}:
        value = metadata[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"CrossQ learner {key} is invalid")
        counters[key] = value
    if counters["initial_update_watermark"] + counters["critic_updates"] != raw_updates:
        raise ValueError("CrossQ learner update watermark is inconsistent")
    if (
        counters["actor_update_attempts"]
        != counters["actor_updates_applied"] + counters["actor_updates_rolled_back"]
        or counters["actor_update_attempts"] > counters["critic_updates"] // CROSSQ_POLICY_DELAY
        # ``freeze_alpha_with_actor`` is mandatory for this recipe.  A failed/rolled-back
        # actor attempt therefore cannot legitimately advance alpha.  Allow fewer alpha
        # updates than applied actor updates so a fail-closed exception between those two
        # optimizer steps can still be preserved as an honest diagnostic checkpoint.
        or counters["alpha_updates"] > counters["actor_updates_applied"]
    ):
        raise ValueError("CrossQ learner optimizer counters are inconsistent")
    return counters


def build_crossq_twin_critic(*, torch: Any, nn: Any, input_dim: int) -> Any:
    """Build the fixed 2048x2048 twin scalar critic with Batch Renormalization.

    PyTorch is supplied by the caller so importing this lightweight recipe module never
    imports a GPU runtime.  Each critic receives one training forward per optimizer step: the
    learner concatenates ``B`` current rows and ``B`` sampled-next rows before calling it.
    """

    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError("CrossQ critic input_dim must be a positive integer")

    class BatchRenorm1d(nn.Module):  # type: ignore[misc]
        _tmrl_crossq_batch_renorm = True

        def __init__(self, width: int) -> None:
            super().__init__()
            self.width = width
            self.weight = nn.Parameter(torch.ones(width, dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))
            self.register_buffer("running_mean", torch.zeros(width, dtype=torch.float32))
            self.register_buffer("running_var", torch.ones(width, dtype=torch.float32))
            self.register_buffer("training_forwards", torch.zeros((), dtype=torch.int64))

        def forward(self, values: Any) -> Any:
            if values.ndim != 2 or values.shape[1] != self.width:
                raise ValueError("CrossQ Batch Renorm expects a rank-2 fixed-width tensor")
            if not bool(torch.isfinite(values).all().item()):
                raise FloatingPointError("CrossQ Batch Renorm input is non-finite")
            if self.training:
                if values.shape[0] < 2:
                    raise ValueError("CrossQ Batch Renorm requires at least two joint rows")
                batch_mean = values.mean(dim=0)
                batch_var = values.var(dim=0, unbiased=False)
                batch_std = torch.sqrt(batch_var + CROSSQ_BATCH_RENORM_EPSILON)
                running_std = torch.sqrt(self.running_var + CROSSQ_BATCH_RENORM_EPSILON)
                if int(self.training_forwards.item()) >= CROSSQ_BATCH_RENORM_WARMUP_FORWARDS:
                    correction_scale = (batch_std / running_std).detach().clamp(
                        1.0 / CROSSQ_BATCH_RENORM_RMAX,
                        CROSSQ_BATCH_RENORM_RMAX,
                    )
                    correction_shift = ((batch_mean - self.running_mean) / running_std).detach()
                    correction_shift = correction_shift.clamp(
                        -CROSSQ_BATCH_RENORM_DMAX,
                        CROSSQ_BATCH_RENORM_DMAX,
                    )
                else:
                    correction_scale = torch.ones_like(batch_std)
                    correction_shift = torch.zeros_like(batch_mean)
                normalized = (values - batch_mean) / batch_std
                normalized = normalized * correction_scale + correction_shift
                with torch.no_grad():
                    self.running_mean.lerp_(
                        batch_mean.detach(), CROSSQ_BATCH_RENORM_MOMENTUM
                    )
                    self.running_var.lerp_(batch_var.detach(), CROSSQ_BATCH_RENORM_MOMENTUM)
                    self.training_forwards.add_(1)
            else:
                normalized = (values - self.running_mean) / torch.sqrt(
                    self.running_var + CROSSQ_BATCH_RENORM_EPSILON
                )
            result = normalized * self.weight + self.bias
            if not bool(torch.isfinite(result).all().item()):
                raise FloatingPointError("CrossQ Batch Renorm output is non-finite")
            return result

    def q_network() -> Any:
        layers: list[Any] = []
        previous = input_dim
        for width in CROSSQ_CRITIC_HIDDEN_SIZES:
            layers.extend((BatchRenorm1d(previous), nn.Linear(previous, width), nn.ReLU()))
            previous = width
        layers.extend((BatchRenorm1d(previous), nn.Linear(previous, 1)))
        return nn.Sequential(*layers)

    class TwinCrossQCritic(nn.Module):  # type: ignore[misc]
        _tmrl_crossq_twin_critic = True

        def __init__(self) -> None:
            super().__init__()
            self.q1 = q_network()
            self.q2 = q_network()

        def forward(self, observations: Any, actions: Any) -> tuple[Any, Any]:
            if observations.ndim != 2 or actions.ndim != 2:
                raise ValueError("CrossQ critic observations/actions must be rank-2")
            if observations.shape[0] != actions.shape[0]:
                raise ValueError("CrossQ critic observations/actions batch mismatch")
            features = torch.cat((observations, actions), dim=-1)
            if features.shape[1] != input_dim:
                raise ValueError("CrossQ critic feature dimension mismatch")
            return self.q1(features), self.q2(features)

    return TwinCrossQCritic()


def crossq_batch_renorm_layers(critic: Any) -> tuple[Any, ...]:
    """Return every v1 BRN layer in deterministic module traversal order."""

    layers = tuple(
        module
        for module in critic.modules()
        if getattr(module, "_tmrl_crossq_batch_renorm", False) is True
    )
    if len(layers) != 6:
        raise ValueError("CrossQ critic must contain exactly six Batch Renorm layers")
    return layers


def validate_crossq_critic_state(critic: Any, *, critic_updates: int, torch: Any) -> None:
    """Validate persisted BRN buffers and exact one-forward-per-update accounting."""

    if (
        isinstance(critic_updates, bool)
        or not isinstance(critic_updates, int)
        or critic_updates < 0
    ):
        raise ValueError("CrossQ critic update count is invalid")
    for index, layer in enumerate(crossq_batch_renorm_layers(critic)):
        if int(layer.training_forwards.item()) != critic_updates:
            raise ValueError(
                f"CrossQ Batch Renorm forward count mismatch at layer {index}"
            )
        if (
            layer.training_forwards.dtype != torch.int64
            or not bool(torch.isfinite(layer.running_mean).all().item())
            or not bool(torch.isfinite(layer.running_var).all().item())
            or bool((layer.running_var < 0).any().item())
        ):
            raise ValueError(f"CrossQ Batch Renorm buffers are invalid at layer {index}")


def validate_crossq_critic_state_dict(
    state: Mapping[str, Any],
    *,
    critic_updates: int,
    torch: Any,
) -> None:
    """Validate serialized BRN ages/variances before mutating a destination module."""

    if not isinstance(state, Mapping):
        raise ValueError("CrossQ critic state must be a mapping")
    forward_keys = sorted(key for key in state if key.endswith(".training_forwards"))
    variance_keys = sorted(key for key in state if key.endswith(".running_var"))
    mean_keys = sorted(key for key in state if key.endswith(".running_mean"))
    if len(forward_keys) != 6 or len(variance_keys) != 6 or len(mean_keys) != 6:
        raise ValueError("CrossQ critic state has incomplete Batch Renorm buffers")
    for key in forward_keys:
        value = state[key]
        if (
            not torch.is_tensor(value)
            or value.dtype != torch.int64
            or tuple(value.shape) != ()
            or int(value.item()) != critic_updates
        ):
            raise ValueError(f"CrossQ critic state {key} has an invalid forward count")
    for key in (*mean_keys, *variance_keys):
        value = state[key]
        if not torch.is_tensor(value) or not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"CrossQ critic state {key} is non-finite")
    for key in variance_keys:
        if bool((state[key] < 0).any().item()):
            raise ValueError(f"CrossQ critic state {key} contains negative variance")


def validate_crossq_adam_state_dict(
    candidate: Mapping[str, Any],
    *,
    optimizer: Any,
    expected: int,
    expected_lr: float,
    expected_betas: tuple[float, float],
    torch: Any,
    label: str,
) -> None:
    """Validate the complete fixed-recipe Adam state before it can be installed.

    The expected parameter-group payload comes from a fresh Adam built by the running
    PyTorch version.  This makes the check strict about every supported group option without
    hard-coding version-specific keys such as ``fused`` or ``differentiable``.  Per-parameter
    state is deliberately checked here rather than trusted to ``Optimizer.load_state_dict``;
    PyTorch accepts malformed moment shapes and reports them only on a later optimizer step.
    """

    if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
        raise ValueError(f"CrossQ {label} optimizer expected step is invalid")
    if not isinstance(candidate, Mapping) or set(candidate) != {"state", "param_groups"}:
        raise ValueError(f"CrossQ {label} optimizer state is malformed")
    parameters = tuple(
        parameter for group in optimizer.param_groups for parameter in group["params"]
    )
    if not parameters or len(optimizer.param_groups) != 1:
        raise ValueError(f"CrossQ {label} optimizer must have one non-empty parameter group")
    template = torch.optim.Adam(
        parameters,
        lr=expected_lr,
        betas=expected_betas,
    ).state_dict()
    candidate_groups = candidate["param_groups"]
    if not _same_typed(candidate_groups, template["param_groups"]):
        raise ValueError(f"CrossQ {label} optimizer parameter group violates the recipe")
    candidate_state = candidate["state"]
    if not isinstance(candidate_state, Mapping):
        raise ValueError(f"CrossQ {label} optimizer parameter state is malformed")
    parameter_ids = template["param_groups"][0]["params"]
    if (
        len(parameter_ids) != len(parameters)
        or any(isinstance(key, bool) or not isinstance(key, int) for key in candidate_state)
    ):
        raise ValueError(f"CrossQ {label} optimizer parameter identifiers are invalid")
    if expected == 0:
        if candidate_state:
            raise ValueError(f"fresh CrossQ {label} optimizer unexpectedly has parameter state")
        return
    if set(candidate_state) != set(parameter_ids):
        raise ValueError(f"CrossQ {label} optimizer parameter state is incomplete")
    for parameter_id, parameter in zip(parameter_ids, parameters, strict=True):
        state = candidate_state[parameter_id]
        if not isinstance(state, Mapping) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError(f"CrossQ {label} optimizer parameter state keys are invalid")
        step = state["step"]
        if (
            not torch.is_tensor(step)
            or step.dtype != torch.float32
            or tuple(step.shape) != ()
            or not bool(torch.isfinite(step).item())
            or float(step.item()) != float(expected)
        ):
            raise ValueError(f"CrossQ {label} optimizer step counters do not match metadata")
        for moment_name in ("exp_avg", "exp_avg_sq"):
            moment = state[moment_name]
            if (
                not torch.is_tensor(moment)
                or moment.dtype != parameter.dtype
                or tuple(moment.shape) != tuple(parameter.shape)
                or not bool(torch.isfinite(moment).all().item())
            ):
                raise ValueError(
                    f"CrossQ {label} optimizer {moment_name} is incompatible"
                )


def validate_crossq_adam_optimizer(
    optimizer: Any,
    *,
    expected: int,
    expected_lr: float,
    expected_betas: tuple[float, float],
    torch: Any,
    label: str,
) -> None:
    """Validate a live CrossQ Adam using the same strict serialized-state contract."""

    validate_crossq_adam_state_dict(
        optimizer.state_dict(),
        optimizer=optimizer,
        expected=expected,
        expected_lr=expected_lr,
        expected_betas=expected_betas,
        torch=torch,
        label=label,
    )
