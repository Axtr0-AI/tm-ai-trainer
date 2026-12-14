"""The graph learner's switch: a league asks for it by its record, and the shared
learner builds it."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from tmrl_speedrun.config import load_config
from tmrl_speedrun.forever_league import SharedLearnerSpec
from tmrl_speedrun.graph_learner import GraphSACLearner
from tmrl_speedrun.networks import SIMBA, learner_class
from tmrl_speedrun.shared_learner import SharedLearner

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
OBS = 189


def test_a_league_asks_for_the_graph_learner_by_its_record() -> None:
    assert learner_class(None, fast=True, graph=True) is GraphSACLearner
    assert learner_class(None, graph=True) is GraphSACLearner
    simba = learner_class(SIMBA, graph=True)
    assert issubclass(simba, GraphSACLearner) and simba.__name__ == "SimbaGraphSACLearner"
    spec = SharedLearnerSpec(fast_update=True, graph_update=True)
    assert spec.to_json()["graph_update"] is True
    assert SharedLearnerSpec.from_json(spec.to_json()) == spec
    assert "graph_update" not in SharedLearnerSpec().to_json()
    assert SharedLearnerSpec.from_json({"device": "cuda"}).graph_update is False


def test_the_shared_learner_builds_the_graph_learner(tmp_path: Path) -> None:
    config = load_config(RECIPE)
    config = dataclasses.replace(
        config,
        algorithm=dataclasses.replace(config.algorithm, hidden_sizes=(24, 24), device="cpu"),
    )
    shared = SharedLearner(
        config, OBS, tmp_path, device="cpu", batch_size=64, capacity=1000,
        fast_update=True, graph_update=True, log=lambda _line: None,
    )  # fmt: skip
    assert isinstance(shared.learner, GraphSACLearner)
    # The shared learner turns the limit on the driver's step off: the update is rewritten.
    assert shared.learner._rewritten()
    status = shared.status(running=False)
    assert status["graph_update"] is True
    assert status["graph_recordings"] == 0 and status["graph_error"] is None
