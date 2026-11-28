"""The live-game trainer refuses a resume checkpoint that is not plain saved data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------------------
# A resume checkpoint is read as plain data before the live trainer opens it
# --------------------------------------------------------------------------------------

_RAN: list[str] = []


def _would_run_code() -> str:
    _RAN.append("ran")
    return "ran"


class _Booby:
    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_would_run_code, ())


def test_a_resume_checkpoint_must_load_as_plain_data(tmp_path: Path) -> None:
    import dataclasses

    import numpy as np
    import pytest
    import torch

    from tmrl_speedrun.algorithms.sac import SACLearner
    from tmrl_speedrun.cli import require_safe_checkpoint
    from tmrl_speedrun.config import load_config
    from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer
    from tmrl_speedrun.training import _checkpoint_payload

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs/tmrl-train-qrsac-scratch-v3.toml")
    learner = SACLearner(
        106, dataclasses.replace(config.algorithm, device="cpu"), seed=config.experiment.seed
    )
    learner.update(
        ReplayBatch(
            observations=np.zeros((32, 106), dtype=np.float32),
            actions=np.tile(np.array([0.1, 1.0, 1.0], dtype=np.float32), (32, 1)),
            rewards=np.zeros(32, dtype=np.float32),
            next_observations=np.zeros((32, 106), dtype=np.float32),
            terminated=np.zeros(32, dtype=np.float32),
            truncated=np.zeros(32, dtype=np.float32),
            reward_components=np.zeros((32, 10), dtype=np.float32),
        )
    )  # so the optimisers hold state, as a real checkpoint's do
    replay = ReplayBuffer(64, 106, seed=1)
    payload = _checkpoint_payload(
        kind="periodic", config=config, learner=learner, replay=replay,
        environment_steps=10, training_updates=1, episodes_started=1, episodes_completed=0,
        automatic_resets=0, stopped_reason=None, interrupted=False,
        parameter_change_l1=0.0, parameter_change_max_abs=0.0, finishes=0,
        best_progress_m=1.0, best_finish_time_ms=None, training_source="test",
        continuation_identity={"run": "t"}, lineage=None,
    )  # fmt: skip
    real = tmp_path / "checkpoint.pt"
    torch.save(payload, real)
    require_safe_checkpoint(real)  # what the live trainer writes is plain data
    # A file that would run code when opened is refused, and its code does not run.
    trap = tmp_path / "trap.pt"
    torch.save({"learner": _Booby()}, trap)
    with pytest.raises(ValueError, match="does not load as plain saved data"):
        require_safe_checkpoint(trap)
    assert _RAN == []
    with pytest.raises(ValueError, match="is not a file"):
        require_safe_checkpoint(tmp_path / "missing.pt")
