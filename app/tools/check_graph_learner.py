#!/usr/bin/env python3
"""Check on the graphics card that the graph learner learns what the fast learner learns,
and time both.

The unit tests show the graph learner's rewritten update gives the fast learner's weights
bit for bit on the processor, where nothing can be recorded. This runs where the leagues
learn (in WSL, through ``tools/wsl_rocm721_exec.sh``), with the leagues' recipe as the
shared learner runs it (no limit on the driver's step):

    python tools/check_graph_learner.py equal [--updates 40] [--batch 4096]
        four learners fed the same batches:
          fast      the fast learner (what the leagues run now);
          plain     the rewritten update, step by step, with the plain Adam;
          stepwise  the rewritten update, step by step, with Adam's capturable form;
          graph     the rewritten update, recorded once and replayed.
        fast against plain shows the rewriting changes nothing on the card; stepwise
        against graph that the recording changes nothing; plain against stepwise how much
        the capturable Adam's rounding differs (it can't be avoided: the plain Adam cannot
        be recorded). Also: a save and load half way, saved states loading into the other
        learner, and an update with a bad number undoing itself.

    python tools/check_graph_learner.py speed [--batch 4096] [--seconds 12]
        milliseconds per update (drawing the batch included, as the shared learner does)
        for the fast and the graph learner, with the replay on the card.

It needs the graphics card to itself: run it when no league is learning.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (SRC_ROOT, PROJECT_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
from check_fast_learner import OBS, RECIPE, chunk  # noqa: E402


def _kinds() -> dict[str, Any]:
    from tmrl_speedrun.fast_learner import FastSACLearner
    from tmrl_speedrun.graph_learner import GraphSACLearner

    stepwise = type("StepwiseGraphLearner", (GraphSACLearner,), {"use_graphs": False})
    plain = type(
        "PlainGraphLearner", (GraphSACLearner,), {"use_graphs": False, "capturable_adam": False}
    )
    return {"fast": FastSACLearner, "plain": plain, "stepwise": stepwise, "graph": GraphSACLearner}


def _algorithm(device: str) -> tuple[Any, Any]:
    from tmrl_speedrun.config import load_config

    config = load_config(PROJECT_ROOT / RECIPE)
    # The shared learner turns the limit on the driver's step off (shared_learner.py).
    algorithm = dataclasses.replace(config.algorithm, device=device, max_actor_step_kl=None)
    return config, algorithm


def _weights(learner: Any) -> dict[str, Any]:
    values = {
        f"{part}.{key}": value.detach().cpu().clone()
        for part, module in (
            ("driver", learner.actor),
            ("critics", learner.critic),
            ("targets", learner.target_critic),
        )
        for key, value in module.state_dict().items()
    }
    values["log_alpha"] = learner.log_alpha.detach().cpu().clone().reshape(1)
    return values


def _furthest(first: dict[str, Any], second: dict[str, Any]) -> float:
    return max(float((first[key] - second[key]).abs().max()) for key in first)


def _finite(learner: Any) -> bool:
    return all(bool(np.isfinite(value.numpy()).all()) for value in _weights(learner).values())


def check_equal(device: str, updates: int = 40, batch: int = 4096) -> int:
    import torch

    from tmrl_speedrun.replay import ReplayBuffer
    from tmrl_speedrun.reward import REWARD_COMPONENTS
    from tmrl_speedrun.shared_learner import add_chunk

    torch.distributions.Distribution.set_default_validate_args(False)  # as the learner runs
    _config, algorithm = _algorithm(device)
    print(f"device: {torch.cuda.get_device_name(0) if device == 'cuda' else 'the CPU'}")
    print(f"recipe: pedal modes {algorithm.pedal_modes}, batch {batch}, {updates} updates")

    def replay() -> Any:
        rng = np.random.default_rng(3)
        rows = ReplayBuffer(60_000, OBS, seed=11)
        for _number in range(6):
            add_chunk(rows, chunk(9_000, rng, len(REWARD_COMPONENTS)))
        return rows

    def new(kind: str) -> Any:
        torch.manual_seed(5)
        return _kinds()[kind](OBS, algorithm, seed=7, policy_guard=None)

    def learn(
        kind: str, count: int = updates, reload_after: int | None = None, into: str | None = None
    ) -> tuple[dict[str, Any], dict[str, Any], Any]:
        rows = replay()
        learner = new(kind)
        start = _weights(learner)
        for step in range(count):
            if reload_after is not None and step == reload_after:
                again = new(into or kind)
                again.load_state_dict(learner.state_dict())
                learner = again
            learner.update(rows.sample(batch))
        if hasattr(learner, "settle"):
            learner.settle()
        return start, _weights(learner), learner

    start, fast, _learner = learn("fast")
    _start, fast_again, _learner = learn("fast")
    _start, plain, _learner = learn("plain")
    _start, stepwise, _learner = learn("stepwise")
    _start, graph, graph_learner = learn("graph")
    moved = _furthest(start, fast)
    by_itself = _furthest(fast, fast_again)
    limit = max(by_itself * 3, moved * 1e-6)
    print(f"after {updates} updates the weights moved by up to {moved:.3g}")
    print(f"fast against fast again (the card by itself): {by_itself:.3g}")
    print(
        f"graph learner: {graph_learner.graph_captures} recording(s), "
        f"{graph_learner.graph_replays} replays, error {graph_learner.graph_error!r}"
    )
    rewritten = _furthest(fast, plain)
    recorded = _furthest(stepwise, graph)
    print(f"fast against plain (the rewriting): {rewritten:.3g}")
    print(f"stepwise against graph (the recording): {recorded:.3g}")
    _start, plain_one, _learner = learn("plain", count=1)
    _start, stepwise_one, _learner = learn("stepwise", count=1)
    print(
        "plain against stepwise, the capturable Adam's rounding (for information): "
        f"after 1 update {_furthest(plain_one, stepwise_one):.3g}, "
        f"after {updates} {_furthest(plain, stepwise):.3g}"
    )
    print(f"fast against graph (for information): {_furthest(fast, graph):.3g}")

    half = updates // 2
    _start, stepwise_reloaded, _learner = learn("stepwise", reload_after=half)
    _start, graph_reloaded, reloaded = learn("graph", reload_after=half)
    reload_gap = _furthest(stepwise_reloaded, graph_reloaded)
    print(f"stepwise against graph, both saved and loaded half way: {reload_gap:.3g}")
    _start, _weights_a, into_fast = learn("graph", reload_after=half, into="fast")
    _start, _weights_b, into_graph = learn("fast", reload_after=half, into="graph")
    swapped = _finite(into_fast) and _finite(into_graph) and into_graph.graph_error is None
    print(f"saved states load into the other learner and go on: {swapped}")

    # A bad number: the update undoes itself on the card, and the error comes when read.
    rows = replay()
    learner = new("graph")
    for _step in range(6):
        learner.update(rows.sample(batch))
    learner.settle()
    before = _weights(learner)
    bad = rows.sample(batch)
    rewards = np.array(bad.rewards, copy=True)
    rewards[3] = np.nan
    try:
        # Recorded: no error yet, it comes when the result is read. Step by step: at once.
        learner.update(dataclasses.replace(bad, rewards=rewards))
        learner.settle()
        raised = False
    except FloatingPointError:
        raised = True
    undone = _furthest(before, _weights(learner)) == 0.0
    print(f"a bad number: undone {undone}, error raised {raised}")

    good = (
        rewritten <= limit
        and recorded <= limit
        and reload_gap <= limit
        and swapped
        and undone
        and raised
        and graph_learner.graph_error is None
        and graph_learner.graph_replays > 0
        and reloaded.graph_replays > 0
    )
    print("RESULT: the same" if good else "RESULT: DIFFERENT - do not use the graph learner")
    return 0 if good else 1


def check_speed(args: argparse.Namespace) -> int:
    import torch

    from tmrl_speedrun.card_replay import CardReplayBuffer
    from tmrl_speedrun.reward import REWARD_COMPONENTS
    from tmrl_speedrun.shared_learner import add_chunk

    torch.distributions.Distribution.set_default_validate_args(False)  # as the learner runs
    _config, algorithm = _algorithm(args.device)
    rng = np.random.default_rng(3)
    replay = CardReplayBuffer(args.rows, OBS, device=args.device, seed=11)
    left = args.rows
    while left > 0:
        count = min(left, 250_000)
        add_chunk(replay, chunk(count, rng, len(REWARD_COMPONENTS)))
        left -= count

    def wait() -> None:
        if args.device == "cuda":
            torch.cuda.synchronize()

    def timed(learner: Any, seconds: float) -> tuple[float, int]:
        wait()
        began = time.perf_counter()
        done = 0
        while time.perf_counter() - began < seconds:
            learner.update(replay.sample(args.batch))
            done += 1
        if hasattr(learner, "settle"):
            learner.settle()
        wait()
        return (time.perf_counter() - began) / done * 1000, done

    report: dict[str, Any] = {"batch": args.batch, "rows": args.rows}
    for kind in ("fast", "graph"):
        torch.manual_seed(5)
        learner = _kinds()[kind](OBS, algorithm, seed=7, policy_guard=None)
        timed(learner, min(3.0, args.seconds))  # warm the card's kernels (and record)
        ms, _done = timed(learner, args.seconds)
        report[f"{kind}_ms"] = round(ms, 2)
        report[f"{kind}_per_s"] = round(1000 / ms, 1)
        if kind == "graph":
            report["graph_recordings"] = learner.graph_captures
            report["graph_error"] = learner.graph_error
        del learner
    if report.get("fast_ms") and report.get("graph_ms"):
        report["speed_up"] = round(report["fast_ms"] / report["graph_ms"], 2)
    print(json.dumps(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("equal", "speed"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=600_000)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--updates", type=int, default=40, help="for equal")
    args = parser.parse_args(argv)
    if args.command == "equal":
        return check_equal(args.device, args.updates, args.batch)
    return check_speed(args)


if __name__ == "__main__":
    raise SystemExit(main())
