"""Fail-closed limits while production has no automatic evaluation coordinator."""

from __future__ import annotations

from tmrl_speedrun.config import ProjectConfig

# This is a ceiling, not evidence that every bounded run is safe or promoted.
# A saved preflight gate or a scheduled checkpoint does not evaluate the live actor.
MAX_UNEVALUATED_RUN_TRANSITIONS = 25_000


def require_bounded_training_window(transition_target: int | None) -> None:
    """Reject unmonitored long runs before any controller/process is created."""

    if (
        isinstance(transition_target, bool)
        or not isinstance(transition_target, int)
        or not 1 <= transition_target <= MAX_UNEVALUATED_RUN_TRANSITIONS
    ):
        raise ValueError(
            "unmonitored long/infinite training is disabled: automatic deterministic "
            "evaluation and performance rollback are not implemented. Use a bounded "
            f"window of 1..{MAX_UNEVALUATED_RUN_TRANSITIONS} transitions, then run a "
            "matched, uninterrupted performance comparison before authorizing continuation. "
            "A historical gate or checkpoint snapshot is not a runtime performance gate."
        )


def require_cpu_live_profile_supported(config: ProjectConfig) -> None:
    """Do not silently discard distributed-only replay and scheduling features."""

    if (
        config.protected_replay is not None
        or config.policy_guard is not None
        or config.algorithm.n_step != 1
    ):
        raise ValueError(
            "this profile requires the distributed learner: the CPU live runner does not "
            "implement protected replay, policy-guard scheduling, or multi-step assembly. "
            "Package and validate a compatible distributed lineage instead."
        )
