"""The learner, the cars' saved state and the replay, after the code check of 27 November
2026 (report items 9, 10, 11, 12, 21, 27 and 28).

* A run started from a champion with no replay rows (packaged from a car of a league with a
  shared learner, whose critics never learned) fits its critics before the driver learns,
  and offers its champion to its league only after that. A champion packaged with the
  trained critics of a league's learner needs no such warm-up.
* Rows from a run trained with longer n-step returns are left out instead of crashing.
* A learner continuing with a replay smaller than its usual wait still learns again.
* Finished laps kept under other kill blocks are not taken back. The same for the learner's
  main replay (28 November), which any change to the blocks leaves out.
* A car's replay is saved without copies of itself in memory; old saved replays still load.
* A car's old state becomes its backup by a second name, not a copy, and the newest state
  is never missing during a save; the learner's kept finished laps are written less often.
* The learner's state is flushed and backed up, and the backup is read when the newest will
  not load; the broken file is then put out of the way of the next backup.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tmrl_speedrun.forever_training as forever  # noqa: E402
from tmrl_speedrun import shared_learner  # noqa: E402
from tmrl_speedrun.algorithms.sac import SACLearner  # noqa: E402
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_training import ReplayRow  # noqa: E402
from tmrl_speedrun.kill_blocks import KillBlock  # noqa: E402
from tmrl_speedrun.replay import ReplayBuffer  # noqa: E402
from tmrl_speedrun.reward import REWARD_COMPONENTS  # noqa: E402
from tmrl_speedrun.safe_load import load_state  # noqa: E402
from tmrl_speedrun.shared_learner import (  # noqa: E402
    RowSpool,
    SharedLearner,
    add_chunk,
    read_chunk,
)

ROOT = Path(__file__).resolve().parents[1]
FOREVER_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-v1.toml"
LEAGUE_CONFIG = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
OBS_DIM = 8  # the forever trainer's tests
OBS = 136  # the league recipe's inputs (test_shared_learner.py)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _components(value: float = 0.0) -> dict[str, float]:
    return dict.fromkeys(REWARD_COMPONENTS, value)


def _fill(replay: ReplayBuffer, count: int, *, n_steps: int = 5, start: int = 0) -> None:
    rng = np.random.default_rng(start)
    for index in range(start, start + count):
        replay.add(
            rng.normal(size=replay.observation_dim).astype(np.float32),
            (0.0, 1.0, 0.0),
            float(index),
            rng.normal(size=replay.observation_dim).astype(np.float32),
            False,
            False,
            _components(0.5),
            n_steps=n_steps,
        )


def _forever_config() -> Any:
    return load_config(FOREVER_CONFIG)


def _write_source(
    path: Path, rows: list[tuple[int, int]], packaged_from: dict[str, Any] | None = None
) -> str:
    """A QR-SAC checkpoint like ``package_forever_source`` writes, with ``rows`` given as
    (count, n_steps) runs of replay rows (none: an empty replay, as a GPU-league car's).
    With ``packaged_from``, one like ``train_forever.package_with_learner_critics`` writes
    instead: that record, and no replay at all."""

    config = _forever_config()
    cpu = dataclasses.replace(config, algorithm=dataclasses.replace(config.algorithm, device="cpu"))
    learner = SACLearner(
        OBS_DIM,
        cpu.algorithm,
        seed=cpu.experiment.seed,
        policy_guard=cpu.policy_guard,
        temperature_control=cpu.temperature_control,
    )
    learner.configure_reference_policy(learner.actor_state_cpu())
    replay = ReplayBuffer(cpu.replay.capacity, OBS_DIM, seed=3)
    start = 0
    for count, n_steps in rows:
        _fill(replay, count, n_steps=n_steps, start=start)
        start += count
    payload: dict[str, Any] = {"learner": learner.state_dict()}
    if packaged_from is None:
        payload["replay"] = replay.state_dict(include_data=True)
    else:
        payload["packaged_from"] = packaged_from
    torch.save(payload, path)
    return forever.sha256_file(path)


# What ``train_forever.package_with_learner_critics`` notes in its package.
LEARNER_CRITICS = {
    "run_name": "gpu-m01",
    "league": "gpu",
    "critics_from": "learner-state.pt",
    "learner_updates": 4_321,
}


def _seed(
    tmp_path: Path,
    rows: list[tuple[int, int]],
    lines: list[str],
    packaged_from: dict[str, Any] | None = None,
    **overrides: Any,
) -> forever.ForeverTrainer:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "source.pt"
    sha = _write_source(source, rows, packaged_from)
    values: dict[str, Any] = {
        "run_root": tmp_path / "run",
        "eval_every_episodes": 2,
        "eval_laps_per_side": 2,
        "critic_warmup_updates": 3,
        "save_every_episodes": 1,
        "max_update_seconds_per_step": 30.0,  # every owed update, however slow the PC
    }
    values.update(overrides)
    return forever.ForeverTrainer.open(
        _forever_config(),
        forever.ForeverSettings(**values),
        source_path=source,
        expected_source_sha256=sha,
        log=lines.append,
    )


def _params(module: Any) -> list[Any]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def _same(first: list[Any], second: list[Any]) -> bool:
    return all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _league_config(hidden: tuple[int, ...] = (16, 16)) -> Any:
    config = load_config(ROOT / LEAGUE_CONFIG)
    return dataclasses.replace(
        config,
        algorithm=dataclasses.replace(
            config.algorithm, hidden_sizes=hidden, device="cpu", warmup_steps=32
        ),
    )


def _rows(count: int, *, n_steps: int | None = None, start: int = 0) -> list[ReplayRow]:
    rng = np.random.default_rng(start)
    return [
        ReplayRow(
            observation=rng.normal(size=OBS).astype(np.float32),
            action=(float(rng.uniform(-1, 1)), 1.0, 0.0),
            reward=float(index),
            next_observation=rng.normal(size=OBS).astype(np.float32),
            terminated=False,
            truncated=False,
            components=_components(0.1),
            n_steps=n_steps if n_steps is not None else 1 + index % 5,
        )
        for index in range(start, start + count)
    ]


def _chunk(rows: list[ReplayRow]) -> dict[str, Any]:
    spool = RowSpool()
    spool.add(rows)
    packed = spool.take()
    assert packed is not None
    return read_chunk(packed)


class _FakeServer:
    """Hands the learner chunks as its server would, without a socket."""

    def __init__(self, chunks: list[tuple[bytes, bool]]) -> None:
        self.chunks = chunks
        self.dropped_chunks = 0
        self.connections = 0

    def take_chunks(self) -> list[tuple[bytes, bool]]:
        chunks, self.chunks = self.chunks, []
        return chunks


def _packed(rows: list[ReplayRow], lap_ms: int | None = None) -> bytes:
    spool = RowSpool()
    spool.add(rows)
    packed = spool.take(lap_ms)
    assert packed is not None
    return packed


# --------------------------------------------------------------------------------------
# Item 9: a champion whose critics never learned
# --------------------------------------------------------------------------------------


def test_a_source_without_rows_fits_its_critics_before_the_driver_learns(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    trainer = _seed(tmp_path, [], lines)  # a GPU-league car's champion: no rows at all
    assert trainer.critic_warmup_left == 3
    assert trainer.source["critic_warmup_updates"] == 0  # nothing to fit from up front
    assert trainer.source["critic_warmup_online_updates"] == 3
    assert any("teach only the critics" in line for line in lines)
    assert trainer.status(running=False)["critic_warmup_left"] == 3

    # A restart carries on with what is left of it.
    again = forever.ForeverTrainer.open(
        _forever_config(), trainer.settings, source_path=None, expected_source_sha256=None,
        log=lines.append,
    )  # fmt: skip
    assert again.critic_warmup_left == 3

    # While driving: the first updates move only the critics, the driver stays.
    _fill(again.replay, 40)
    actor = _params(again.learner.actor)
    critic = _params(again.learner.critic)
    unfitted = {key: value.clone() for key, value in again.champion_state["critic"].items()}
    again.counters.training_steps = 2
    again._train_owed_updates()
    assert again.critic_warmup_left == 1 and again.counters.online_updates == 2
    assert _same(actor, _params(again.learner.actor))
    assert not _same(critic, _params(again.learner.critic))
    assert again.last_metrics is None  # no driver update yet

    # A rollback in the middle of it changes nothing: the driver is the champion's own.
    again._rollback({})
    assert again.counters.rollbacks == 0
    assert not _same(critic, _params(again.learner.critic))

    # The last one ends it: the champion takes the fitted critics ...
    again.counters.training_steps = 3
    again._train_owed_updates()
    assert again.critic_warmup_left == 0 and again.counters.online_updates == 3
    assert any("Critic warm-up done" in line for line in lines)
    fitted = again.learner.critic.state_dict()
    assert all(torch.equal(again.champion_state["critic"][key], fitted[key]) for key in fitted)
    assert not all(torch.equal(unfitted[key], fitted[key]) for key in fitted)
    assert _same(actor, _params(again.learner.actor)) and again.last_metrics is None
    # ... and from the next update on the driver learns.
    again.counters.training_steps = 4
    again._train_owed_updates()
    assert again.last_metrics is not None
    again.save(include_replay=False)
    state = load_state(again.root / forever.STATE_FILE)
    assert "critic_warmup_left" not in state  # done: the saved state is as it always was


def test_a_source_with_rows_still_warms_up_before_the_run_starts(tmp_path: Path) -> None:
    lines: list[str] = []
    trainer = _seed(tmp_path, [(64, 5)], lines)
    assert trainer.critic_warmup_left == 0 and trainer.source["critic_warmup_updates"] == 3
    assert "critic_warmup_online_updates" not in trainer.source
    state = load_state(trainer.root / forever.STATE_FILE)
    assert "critic_warmup_left" not in state  # the saved state keeps its old keys


def test_a_warm_up_switched_off_is_said_not_silent(tmp_path: Path) -> None:
    lines: list[str] = []
    trainer = _seed(tmp_path, [], lines, critic_warmup_updates=0)
    assert trainer.critic_warmup_left == 0
    assert any("Critic warm-up is off" in line for line in lines)


def test_a_car_of_a_shared_learner_league_never_holds_up_its_rollbacks(tmp_path: Path) -> None:
    trainer = _seed(tmp_path, [], [])
    trainer.remote = SimpleNamespace(metrics=None)  # type: ignore[assignment]  # only drives
    assert trainer.status(running=True)["critic_warmup_left"] == 0
    trainer._rollback({})
    assert trainer.counters.rollbacks == 1


def test_a_champion_packaged_with_a_learners_trained_critics_needs_no_warm_up(
    tmp_path: Path,
) -> None:
    # A CPU run or league continued from a GPU league: the champion's driver with the
    # critics of the league's learner, and no replay on purpose. Holding the driver for
    # thousands of updates would only waste the start, and the critics did learn.
    lines: list[str] = []
    trainer = _seed(tmp_path, [], lines, packaged_from=LEARNER_CRITICS)
    assert trainer.critic_warmup_left == 0
    assert "critic_warmup_online_updates" not in trainer.source
    assert not any("never learned" in line for line in lines)
    assert not any("Critic warm-up is off" in line for line in lines)
    assert any(
        "trained by a league's learner (learner-state.pt)" in line and "no critic warm-up" in line
        for line in lines
    )
    assert trainer.status(running=False)["critic_warmup_left"] == 0
    # Full updates (the driver's too) from the first one on.
    _fill(trainer.replay, 40)
    trainer.counters.training_steps = 1
    trainer._train_owed_updates()
    assert trainer.last_metrics is not None

    # Any other package without rows still warms up: nothing says its critics learned.
    others = ({"run_name": "car"}, {"critics_from": ""}, {"critics_from": 3})
    for index, other in enumerate(others):
        lines.clear()
        run = _seed(tmp_path / f"other{index}", [], lines, packaged_from=other)
        assert run.critic_warmup_left == 3
        assert any("nothing says they were trained" in line for line in lines)


class _Board:
    """A league's board of the fastest champion, kept in memory."""

    def __init__(self, record: dict[str, Any] | None = None, state: Any = None) -> None:
        self.record = record
        self.state = state
        self.published: list[dict[str, Any]] = []
        self.loads = 0

    def read(self) -> dict[str, Any] | None:
        return self.record

    def load(self) -> tuple[Any, dict[str, Any]]:
        self.loads += 1
        assert self.record is not None
        return self.state, self.record

    def publish(self, **offer: Any) -> bool:
        self.published.append(offer)
        self.record = {"member": offer["member"], "time_ms": offer["time_ms"],
                       "protocol": offer["protocol"]}  # fmt: skip
        self.state = offer["learner"]
        return True


def test_a_league_car_in_its_critic_warm_up_neither_offers_nor_takes_a_champion(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    trainer = _seed(tmp_path, [], lines)
    assert trainer.critic_warmup_left == 3
    unfitted = {key: value.clone() for key, value in trainer.champion_state["critic"].items()}
    board = _Board()
    trainer.league = forever.LeagueLink(member="m01", board=board, adopt_margin_ms=100.0)
    trainer.champion_record = {**trainer.champion_record, "time_ms": 16_000.0}

    # The board is empty and this champion has a time, but its critics never learned.
    trainer._league_sync(promoted=False)
    assert board.published == []
    assert any("neither offered nor compared" in line and "3 updates left" in line
               for line in lines)  # fmt: skip

    # Nor is a much faster champion of another member taken in the middle of it.
    board.record = {"member": "m02", "time_ms": 15_000.0, "protocol": "single_start_v1"}
    board.state = copy.deepcopy(trainer.champion_state)
    trainer._league_sync(promoted=False)
    assert board.loads == 0 and trainer.counters.adoptions == 0

    # Once the warm-up is done, the champion offered carries the fitted critics.
    board.record, board.state = None, None
    _fill(trainer.replay, 40)
    trainer.counters.training_steps = 3
    trainer._train_owed_updates()
    assert trainer.critic_warmup_left == 0
    trainer._league_sync(promoted=False)
    assert len(board.published) == 1
    offered = board.published[0]["learner"]["critic"]
    fitted = trainer.learner.critic.state_dict()
    assert all(torch.equal(offered[key], fitted[key]) for key in fitted)
    assert not all(torch.equal(offered[key], unfitted[key]) for key in fitted)


# --------------------------------------------------------------------------------------
# Item 10: rows with longer n-step returns than the recipe's
# --------------------------------------------------------------------------------------


def test_the_replay_leaves_out_rows_that_look_too_far_ahead() -> None:
    replay = ReplayBuffer(10, 3, seed=1)
    for index in range(7):
        replay.add(
            np.full(3, index, dtype=np.float32), (0.0, 1.0, 0.0), float(index),
            np.zeros(3, dtype=np.float32), False, False, _components(),
            n_steps=10 if index % 3 == 0 else 5,
        )  # fmt: skip
    assert replay.drop_rows_over_horizon(10) == 0 and replay.size == 7
    assert replay.drop_rows_over_horizon(5) == 3
    assert (replay.size, replay.position, replay.total_inserted) == (4, 4, 7)
    assert replay.rewards[:4].tolist() == [1.0, 2.0, 4.0, 5.0]
    assert replay.n_steps[:4].tolist() == [5, 5, 5, 5]

    # A full ring that has gone round: the rows that stay are put oldest first.
    ring = ReplayBuffer(5, 3, seed=1)
    for index in range(8):  # rows 3..7 remain, the oldest (3) at position 3
        ring.add(
            np.zeros(3, dtype=np.float32), (0.0, 1.0, 0.0), float(index),
            np.zeros(3, dtype=np.float32), False, False, _components(),
            n_steps=10 if index == 5 else 3,
        )  # fmt: skip
    assert (ring.size, ring.position) == (5, 3)
    assert ring.drop_rows_over_horizon(5) == 1
    assert (ring.size, ring.position) == (4, 4)
    assert ring.rewards[:4].tolist() == [3.0, 4.0, 6.0, 7.0]
    with pytest.raises(ValueError, match="positive integer"):
        ring.drop_rows_over_horizon(0)


def test_a_run_seeded_from_a_longer_return_source_drops_those_rows(tmp_path: Path) -> None:
    lines: list[str] = []
    # The recipe's n_step is 5: the 10-step rows would end the critic warm-up with an error.
    assert _forever_config().algorithm.n_step == 5
    trainer = _seed(tmp_path, [(64, 5), (40, 10)], lines)
    assert trainer.replay.size == 64
    assert int(trainer.replay.n_steps[: trainer.replay.size].max()) == 5
    assert trainer.source["critic_warmup_updates"] == 3  # and the warm-up ran on the rest
    assert any("Left out 40 of the source's replay rows" in line for line in lines)


def test_the_learner_leaves_out_long_rows_wherever_they_come_in(tmp_path: Path) -> None:
    lines: list[str] = []
    config = _league_config()
    assert config.algorithm.n_step == 5
    learner = SharedLearner(config, OBS, tmp_path, batch_size=64, capacity=500, log=lines.append)
    assert learner.max_n_steps == 5

    # add_chunk by itself: only with a limit.
    long_chunk = _chunk(_rows(20, n_steps=10))
    assert shared_learner.rows_over_horizon(long_chunk, 5) == 20
    assert shared_learner.rows_over_horizon(long_chunk, None) == 0
    assert add_chunk(ReplayBuffer(50, OBS, seed=0), long_chunk, max_n_steps=5) == 0
    assert add_chunk(ReplayBuffer(50, OBS, seed=0), long_chunk) == 20

    # From the cars: left out, said once, counted in the status.
    learner.server = _FakeServer(  # type: ignore[assignment]
        [(_packed(_rows(30, n_steps=10)), False), (_packed(_rows(100)), False)]
    )
    assert learner.ingest() == 100 and learner.replay.size == 100
    learner.server.chunks = [(_packed(_rows(5, n_steps=7)), True)]  # type: ignore[union-attr]
    assert learner.ingest() == 0
    assert (
        learner.long_rows_dropped == 35 and learner.status(running=True)["long_rows_dropped"] == 35
    )
    assert learner.finished is not None and learner.finished.size == 0
    said = [line for line in lines if "further ahead" in line]
    assert len(said) == 1 and "30 rows from the cars (counted" in said[0]
    assert int(learner.replay.n_steps[:100].max()) <= 5
    while learner.train(0.01) < 1:
        pass  # and it learns from what is left without an error

    # From a packaged champion's replay.
    source = ReplayBuffer(300, OBS, seed=0)
    for row in [*_rows(40, n_steps=10), *_rows(60, start=40)]:
        source.add(
            row.observation, row.action, row.reward, row.next_observation,
            row.terminated, row.truncated, row.components, n_steps=row.n_steps,
        )  # fmt: skip
    seeded = SharedLearner(config, OBS, tmp_path / "s", batch_size=64, capacity=500,
                           log=lines.append)  # fmt: skip
    assert seeded.seed_replay(source.state_dict(include_data=True)) == 60
    assert any("40 rows from the champion's replay" in line for line in lines)

    # From the league's own saved replay (a recipe changed from 10 to 5 steps).
    longer = dataclasses.replace(config, algorithm=dataclasses.replace(config.algorithm, n_step=10))
    old = SharedLearner(longer, OBS, tmp_path / "o", batch_size=64, capacity=500)
    add_chunk(old.replay, _chunk([*_rows(50, n_steps=10), *_rows(80, start=50)]))
    cache = tmp_path / "cache"
    old.save_replay(cache, "state-1")
    again = SharedLearner(config, OBS, tmp_path / "a", batch_size=64, capacity=500,
                          log=lines.append)  # fmt: skip
    assert again.load_replay(cache, "state-1") == 80
    assert any("50 rows from the saved replay" in line for line in lines)
    while again.train(0.01) < 1:
        pass


# --------------------------------------------------------------------------------------
# Item 11: a replay smaller than the restart wait
# --------------------------------------------------------------------------------------


def test_the_restart_wait_is_never_more_than_the_replay_holds(tmp_path: Path) -> None:
    assert shared_learner.warm_start_rows(300, 3_000_000) == 300 + shared_learner.WARM_START_ROWS
    assert shared_learner.warm_start_rows(300, 50_000) == 50_000
    learner = SharedLearner(_league_config(), OBS, tmp_path, batch_size=64, capacity=200)
    add_chunk(learner.replay, _chunk(_rows(250)))
    assert learner.replay.size == 200  # full
    learner.warmup_rows = 10**6  # an old wait, larger than the ring can ever be
    assert learner.train(0.01) >= 1


def _load_tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "shared_learner_tool_fix", ROOT / "tools" / "shared_learner.py"
    )
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    return tool


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What the learner command starts with: its learner is recorded, not run."""

    seen: dict[str, Any] = {}

    def run(self: SharedLearner, stop: Any, **_options: Any) -> None:
        seen["learner"] = self

    monkeypatch.setattr(SharedLearner, "run", run)
    monkeypatch.chdir(ROOT)
    return seen


def _league_learner(root: Path) -> SharedLearner:
    config = load_config(ROOT / LEAGUE_CONFIG)
    dim = shared_learner.observation_dim_for(config)
    return SharedLearner(config, dim, root, batch_size=64, capacity=1_000)


def _tool_args(root: Path, *extra: str) -> list[str]:
    return [
        "--run", str(root), "--config", LEAGUE_CONFIG, "--device", "cpu", "--batch", "64",
        "--capacity", "900", "--replay-cache", str(root / "cache"), *extra,
    ]  # fmt: skip


def test_the_learner_command_caps_the_wait_on_both_paths(
    tmp_path: Path, started: dict[str, Any]
) -> None:
    tool = _load_tool()
    root = tmp_path / "league space ä"
    first = _league_learner(root)
    add_chunk(first.replay, _chunk_for(first, 300))
    first.save(root / "cache")
    assert tool.main(_tool_args(root)) == 0
    learner = started["learner"]
    assert learner.replay.size == 300
    # Not 200,300, nor the recipe's own 1,000: the ring holds 900.
    assert learner.warmup_rows == 900
    assert "learning resumes at 900 rows" in (root / "learner-console.log").read_text(
        encoding="utf-8"
    )

    # From a packaged champion: the same cap.
    source = tmp_path / "champion.pt"
    replay = ReplayBuffer(500, first.replay.observation_dim, seed=0)
    _fill(replay, 120)
    torch.save({"learner": first.weights(), "replay": replay.state_dict(include_data=True)},
               source)  # fmt: skip
    fresh = tmp_path / "new league"
    assert tool.main(_tool_args(fresh, "--source", str(source))) == 0
    learner = started["learner"]
    assert learner.replay.size == 120 and learner.warmup_rows == 900
    assert learner.critic_warmup_left == 0  # it had rows: its critics learned with them


def _chunk_for(learner: SharedLearner, count: int) -> dict[str, Any]:
    dim = learner.replay.observation_dim
    rng = np.random.default_rng(7)
    return {
        "observations": rng.normal(size=(count, dim)).astype(np.float32),
        "actions": np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (count, 1)),
        "rewards": np.arange(count, dtype=np.float32),
        "next_observations": rng.normal(size=(count, dim)).astype(np.float32),
        "terminated": np.zeros(count, dtype=np.bool_),
        "truncated": np.zeros(count, dtype=np.bool_),
        "n_steps": np.full(count, 3, dtype=np.uint8),
        "reward_components": np.zeros((count, len(REWARD_COMPONENTS)), dtype=np.float32),
    }


def test_a_league_from_a_champion_without_rows_warms_up_its_critics(
    tmp_path: Path, started: dict[str, Any]
) -> None:
    tool = _load_tool()
    first = _league_learner(tmp_path / "car")
    source = tmp_path / "gpu-car-champion.pt"
    empty = ReplayBuffer(500, first.replay.observation_dim, seed=0)
    torch.save({"learner": first.weights(), "replay": empty.state_dict(include_data=True)},
               source)  # fmt: skip
    root = tmp_path / "next"
    assert tool.main(_tool_args(root, "--source", str(source))) == 0
    learner = started["learner"]
    assert learner.critic_warmup_left == shared_learner.SOURCE_CRITIC_WARMUP_UPDATES
    text = (root / "learner-console.log").read_text(encoding="utf-8")
    assert "has no replay rows" in text and "Critic warm-up: the first 20,000" in text
    # A warm-up asked for is kept as it was.
    assert tool.main(_tool_args(tmp_path / "asked", "--source", str(source),
                                "--critic-warmup", "500")) == 0  # fmt: skip
    assert started["learner"].critic_warmup_left == 500

    # A champion packaged with a league learner's trained critics: no rows on purpose, and
    # nothing to fit first.
    trained = tmp_path / "gpu-champion-critics.pt"
    torch.save({"learner": first.weights(), "packaged_from": LEARNER_CRITICS}, trained)
    root = tmp_path / "from trained"
    assert tool.main(_tool_args(root, "--source", str(trained))) == 0
    assert started["learner"].critic_warmup_left == 0
    text = (root / "learner-console.log").read_text(encoding="utf-8")
    assert "its critics were trained by a league's learner (learner-state.pt)" in text
    assert "never have learned" not in text and "Critic warm-up:" not in text


# --------------------------------------------------------------------------------------
# Item 12: kept finished laps and the map's kill blocks
# --------------------------------------------------------------------------------------


def _block(name: str, x: float) -> KillBlock:
    return KillBlock(name=name, center=(x, 10.0, 20.0), length_m=8.0, width_m=8.0, height_m=4.0)


def _learner_with_laps(root: Path, blocks: Any) -> SharedLearner:
    learner = SharedLearner(
        _league_config(), OBS, root, batch_size=64, capacity=500, finished_capacity=400,
        kill_blocks=blocks,
    )  # fmt: skip
    learner.server = _FakeServer(  # type: ignore[assignment]
        [(_packed(_rows(150, start=1000), lap_ms=16_000), True)]
    )
    learner.ingest()
    assert learner.finished is not None and learner.finished.size == 150
    return learner


def test_kept_finished_laps_are_left_out_after_a_new_kill_block(tmp_path: Path) -> None:
    first, second = _block("first", 0.0), _block("second", 100.0)
    keep = tmp_path / "kept"
    _learner_with_laps(tmp_path / "a", (first,)).save_finished(keep)
    meta = json.loads((keep / shared_learner.FINISHED_META).read_text(encoding="utf-8"))
    assert meta["kill_blocks"] == [first.to_json()]

    def reload(blocks: Any) -> tuple[SharedLearner, int, list[str]]:
        lines: list[str] = []
        learner = SharedLearner(
            _league_config(), OBS, tmp_path / "b", batch_size=64, capacity=500,
            finished_capacity=400, kill_blocks=blocks, log=lines.append,
        )  # fmt: skip
        return learner, learner.load_finished(keep), lines

    # The same blocks, a block taken away, or blocks not known: the laps come back.
    for blocks in ((first,), (), None):
        learner, rows, _lines = reload(blocks)
        assert rows == 150 and learner.fastest_lap_ms == 16_000
    # A block added or moved: left out, with the fastest time, and said.
    for blocks in ((first, second), (_block("first", 5.0),)):
        learner, rows, lines = reload(blocks)
        assert rows == 0 and learner.finished is not None and learner.finished.size == 0
        assert learner.fastest_lap_ms is None and learner.kept_laps == 0
        assert any("kill blocks changed" in line for line in lines)

    # A store written before blocks were recorded with it loads as it always did.
    del meta["kill_blocks"]
    (keep / shared_learner.FINISHED_META).write_text(json.dumps(meta), encoding="utf-8")
    learner, rows, _lines = reload((first, second))
    assert rows == 150


def test_kept_laps_with_no_record_of_their_blocks_are_said_and_watched_from_now_on(
    tmp_path: Path,
) -> None:
    first, second = _block("first", 0.0), _block("second", 100.0)
    keep = tmp_path / "kept"
    _learner_with_laps(tmp_path / "a", (first,)).save_finished(keep)
    meta_file = keep / shared_learner.FINISHED_META
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    del meta["kill_blocks"]  # as a league of version 0.4 saved it
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    def reload(blocks: Any, folder: Path) -> tuple[SharedLearner, int, list[str]]:
        lines: list[str] = []
        learner = SharedLearner(
            _league_config(), OBS, tmp_path / "b", batch_size=64, capacity=500,
            finished_capacity=400, kill_blocks=blocks, log=lines.append,
        )  # fmt: skip
        return learner, learner.load_finished(folder), lines

    # On a map with blocks: taken back as before (old leagues keep their laps), and said.
    learner, rows, lines = reload((first,), keep)
    assert rows == 150 and learner.fastest_lap_ms == 16_000
    said = [line for line in lines if "is not known" in line]
    assert len(said) == 1 and "kept finished laps (150 rows)" in said[0]
    # Its next save records the blocks of now, so that a block added later leaves them out
    # (saved with no record again, every later change would keep them as well).
    out = tmp_path / "out"
    learner.save_finished(out)
    saved = json.loads((out / shared_learner.FINISHED_META).read_text(encoding="utf-8"))
    assert saved["kill_blocks"] == [first.to_json()]
    _later, rows, lines = reload((first, second), out)
    assert rows == 0 and any("kill blocks changed" in line for line in lines)
    _same_blocks, rows, lines = reload((first,), out)
    assert rows == 150 and not any("is not known" in line for line in lines)

    # On a map with no blocks, or blocks not known here, there is nothing to say.
    for blocks in ((), None):
        _plain, rows, lines = reload(blocks, keep)
        assert rows == 150 and not any("is not known" in line for line in lines)


# The learner's main replay and the map's kill blocks (28 November 2026): it is not taken
# back after any change to the blocks, the way the kept finished laps are not.


def _learner_with_replay(root: Path, blocks: Any, folder: Path, rows: int = 120) -> None:
    learner = SharedLearner(
        _league_config(), OBS, root, batch_size=64, capacity=500, kill_blocks=blocks
    )
    add_chunk(learner.replay, _chunk(_rows(rows)))
    learner.save_replay(folder, "state-1")


def _replay_reload(
    tmp_path: Path, blocks: Any, folder: Path, state_id: str = "state-1"
) -> tuple[SharedLearner, int, list[str]]:
    lines: list[str] = []
    learner = SharedLearner(
        _league_config(), OBS, tmp_path / "b", batch_size=64, capacity=500,
        kill_blocks=blocks, log=lines.append,
    )  # fmt: skip
    return learner, learner.load_replay(folder, state_id), lines


def test_a_saved_replay_is_left_out_after_any_change_to_the_kill_blocks(tmp_path: Path) -> None:
    first, second = _block("first", 0.0), _block("second", 100.0)
    cache = tmp_path / "cache"
    _learner_with_replay(tmp_path / "a", (first,), cache)
    meta = json.loads((cache / shared_learner.REPLAY_CACHE_META).read_text(encoding="utf-8"))
    assert meta["kill_blocks"] == [first.to_json()]

    # The same blocks (whatever they are called now), or blocks not known: taken back.
    for blocks in ((first,), (_block("renamed", 0.0),), None):
        learner, rows, lines = _replay_reload(tmp_path, blocks, cache)
        assert rows == 120 and learner.replay.size == 120 and learner.rows == 120
        assert not any("kill blocks" in line for line in lines)
    # A block added, moved or taken away: left out, said in one line, and the learner starts
    # with an empty replay.
    for blocks in ((first, second), (_block("first", 5.0),), ()):
        learner, rows, lines = _replay_reload(tmp_path, blocks, cache)
        assert rows == 0 and learner.replay.size == 0 and learner.rows == 0
        said = [line for line in lines if "kill blocks changed" in line]
        assert len(said) == 1 and "saved replay was written (120 rows)" in said[0]
        assert "starts with an empty replay" in said[0]


def test_an_old_saved_replay_with_no_record_of_its_blocks_still_loads_and_is_watched(
    tmp_path: Path,
) -> None:
    first, second = _block("first", 0.0), _block("second", 100.0)
    cache = tmp_path / "cache"
    # Blocks not known when it was saved: its meta has exactly the keys of a replay saved by
    # version 0.5.
    _learner_with_replay(tmp_path / "a", None, cache)
    meta = json.loads((cache / shared_learner.REPLAY_CACHE_META).read_text(encoding="utf-8"))
    # (A save now also says where its ring had come to, and how large it was; 0.5's did not.)
    old_keys = {"state_id", "size", "observation_dim", "total_inserted"}
    assert set(meta) == old_keys | {"position", "capacity"}
    meta = {key: value for key, value in meta.items() if key in old_keys}
    (cache / shared_learner.REPLAY_CACHE_META).write_text(json.dumps(meta), encoding="utf-8")

    # On a map with blocks: taken back as before, and said once.
    learner, rows, lines = _replay_reload(tmp_path, (first,), cache)
    assert rows == 120 and learner.replay.size == 120
    said = [line for line in lines if "is not known" in line]
    assert len(said) == 1 and "saved replay (120 rows)" in said[0]
    # Its next save records the blocks of now, so that a change later leaves it out.
    out = tmp_path / "out"
    learner.save_replay(out, "state-2")
    saved = json.loads((out / shared_learner.REPLAY_CACHE_META).read_text(encoding="utf-8"))
    assert saved["kill_blocks"] == [first.to_json()]
    _later, rows, lines = _replay_reload(tmp_path, (first, second), out, "state-2")
    assert rows == 0 and any("kill blocks changed" in line for line in lines)
    _same, rows, lines = _replay_reload(tmp_path, (first,), out, "state-2")
    assert rows == 120 and not any("is not known" in line for line in lines)

    # On a map with no blocks, or blocks not known here, there is nothing to say.
    for blocks in ((), None):
        _plain, rows, lines = _replay_reload(tmp_path, blocks, cache)
        assert rows == 120 and not any("is not known" in line for line in lines)


def test_the_learner_in_wsl_or_here_gets_the_tracks_blocks_and_leaves_an_old_replay(
    tmp_path: Path, started: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.forever_league import LeagueSpec, SharedLearnerSpec, default_members
    from tmrl_speedrun.this_pc import LEARNER_HERE, LEARNER_WSL, ThisPC
    from tmrl_speedrun.tracks import apply_track, read_track

    # Both places a league can start its learner (in WSL, or here) tell it the league's
    # track, from which it reads the blocks as they are now.
    spec = importlib.util.spec_from_file_location(
        "train_forever_replay_blocks_fix", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    trainer_tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer_tool  # its dataclasses look themselves up there
    spec.loader.exec_module(trainer_tool)
    track = read_track(ROOT / "tracks", "tmrl-train")
    league = LeagueSpec(
        members=default_members("lg", 3), shared_learner=SharedLearnerSpec("cuda", 256, 1)
    )
    # A learner in WSL is only started from Windows: its paths are made from drive letters.
    places = (LEARNER_WSL, LEARNER_HERE) if os.name == "nt" else (LEARNER_HERE,)
    for place in places:
        monkeypatch.setattr(trainer_tool, "THIS_PC", ThisPC(gpu_learner=place))
        command = trainer_tool.shared_learner_command(tmp_path / "lg", league, track, None)
        assert command[command.index("--track") + 1] == "tmrl-train"
        assert (command[0] == "wsl.exe") == (place == LEARNER_WSL)

    # A replay saved under other blocks is not taken back by the learner so started: this
    # map has none now, and one saved with a block holds races that ended in it.
    assert track.kill_blocks == ()
    config = apply_track(load_config(ROOT / LEAGUE_CONFIG), track)
    dim = shared_learner.observation_dim_for(config)
    tool = _load_tool()
    for blocks, kept in (((_block("old", 0.0),), 0), ((), 300)):
        root = tmp_path / f"league-{kept}"
        first = SharedLearner(config, dim, root, batch_size=64, capacity=1_000, kill_blocks=blocks)
        add_chunk(first.replay, _chunk_for(first, 300))
        first.save(root / "cache")
        assert tool.main([*_tool_args(root), "--track", "tmrl-train"]) == 0
        assert started["learner"].replay.size == kept
        text = (root / "learner-console.log").read_text(encoding="utf-8")
        assert ("kill blocks changed since the saved replay" in text) == (kept == 0)
        assert f"with {kept:,} replay rows kept" in text
        # It is told the record's file too, which an old save is judged by.
        assert started["learner"].track_record == ROOT / "tracks" / "tmrl-train" / "track.json"
    assert tool.main(_tool_args(tmp_path / "no-track")) == 0
    assert started["learner"].track_record is None


# An old save (no blocks recorded with it, as version 0.5 wrote them) on a map that has
# blocks now: taken back only if it is newer than the track's record.


def _at(path: Path, seconds: float) -> None:
    os.utime(path, (seconds, seconds))


def test_an_old_save_on_a_map_with_blocks_comes_back_only_if_newer_than_the_record(
    tmp_path: Path,
) -> None:
    first = _block("first", 0.0)
    record = tmp_path / "tracks" / "t" / "track.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}", encoding="utf-8")
    cache = tmp_path / "cache"
    # Saves with no blocks recorded with them, as version 0.5 wrote them.
    _learner_with_replay(tmp_path / "a", None, cache)
    _learner_with_laps(tmp_path / "f", None).save_finished(cache)
    metas = (cache / shared_learner.REPLAY_CACHE_META, cache / shared_learner.FINISHED_META)
    assert all("kill_blocks" not in json.loads(meta.read_text(encoding="utf-8")) for meta in metas)

    def reload(blocks: Any, track_record: Path | None) -> tuple[SharedLearner, int, int, list[str]]:
        lines: list[str] = []
        learner = SharedLearner(
            _league_config(), OBS, tmp_path / "b", batch_size=64, capacity=500,
            finished_capacity=400, kill_blocks=blocks, track_record=track_record,
            log=lines.append,
        )  # fmt: skip
        return learner, learner.load_replay(cache, "state-1"), learner.load_finished(cache), lines

    # Saved after the record was last written: the blocks have not changed since. Taken
    # back, and said.
    _at(record, 1_000_000.0)
    for meta in metas:
        _at(meta, 2_000_000.0)
    learner, rows, laps, lines = reload((first,), record)
    assert rows == 120 and laps == 150 and learner.fastest_lap_ms == 16_000
    said = [line for line in lines if "after the track's record was last written" in line]
    assert len(said) == 2 and "saved replay (120 rows)" in said[0]
    assert "kept finished laps (150 rows)" in said[1]

    # Saved before it: a block may have changed since. Left out, one line each.
    _at(record, 3_000_000.0)
    learner, rows, laps, lines = reload((first,), record)
    assert rows == 0 and laps == 0 and learner.replay.size == 0
    assert learner.finished is not None and learner.finished.size == 0
    assert learner.fastest_lap_ms is None
    said = [line for line in lines if "may have" in line]
    assert len(said) == 2 and all("left out" in line for line in said)
    assert "saved replay (120 rows)" in said[0] and "kept finished laps (1 lap)" in said[1]
    # A record that cannot be read cannot show it either.
    _learner, rows, laps, _lines = reload((first,), tmp_path / "gone" / "track.json")
    assert rows == 0 and laps == 0

    # On a map with no blocks now, or blocks not known: as before, and nothing to say.
    for blocks in ((), None):
        _plain, rows, laps, lines = reload(blocks, record)
        assert rows == 120 and laps == 150
        assert not any("kill blocks" in line for line in lines)
    # Not told the record's file (a learner made outside the learner command): as before.
    _told_nothing, rows, laps, lines = reload((first,), None)
    assert rows == 120 and laps == 150
    assert len([line for line in lines if "is not known" in line]) == 2


# Where a learner in WSL keeps the replay (version 0.5.1): named after the league's whole
# folder, the same on both sides.


def _trainer_tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "train_forever_replay_name_fix", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(os.name != "nt", reason="WSL's paths are made from a Windows drive")
def test_both_sides_name_a_leagues_replay_folder_in_wsl_alike(tmp_path: Path) -> None:
    from tmrl_speedrun.wsl_replay_cache import WSL_REPLAY_FOLDER, wsl_replay_name

    trainer = _trainer_tool()
    tool = _load_tool()
    for league in ("x", "q-night-1-a", "lg é 2"):
        # What the learner is given as --run (shared_learner_command), and what it makes of
        # it: Path(), never resolved.
        given = trainer.wsl_path(trainer.RUNS_ROOT / league)
        assert given.startswith("/mnt/") and given.endswith(f"/runs/forever/{league}")
        learner_side = tool.replay_cache_for(Path(given), None)
        assert learner_side == Path.home() / WSL_REPLAY_FOLDER / wsl_replay_name(given)
        assert trainer.wsl_replay_folder(given) == f"{WSL_REPLAY_FOLDER}/{learner_side.name}"
        assert learner_side.name.startswith(f"{league}-")
    # Two copies' leagues of the same name get two folders; a path's capitals do not count.
    one = wsl_replay_name("/mnt/c/Users/me/tm-ai-trainer/runs/forever/x")
    other = wsl_replay_name("/mnt/d/tm-ai-trainer/runs/forever/x")
    assert one != other and one.startswith("x-") and other.startswith("x-")
    assert wsl_replay_name("/mnt/c/users/ME/TM-AI-trainer/runs/forever/x") == one
    # A learner on this side, or on native Linux, keeps it in the league's folder, as
    # before; one asked for a place keeps it there.
    assert tool.replay_cache_for(tmp_path / "x", None) == tmp_path / "x" / "learner-replay"
    assert tool.replay_cache_for(Path("/home/me/runs/forever/x"), None) == Path(
        "/home/me/runs/forever/x/learner-replay"
    )
    assert tool.replay_cache_for(Path("/mnt/c/a/x"), str(tmp_path)) == tmp_path


def test_a_replay_kept_under_the_league_name_alone_moves_only_if_it_is_this_leagues(
    tmp_path: Path,
) -> None:
    tool = _load_tool()
    home = tmp_path / "home" / "tmrl-runs" / "shared-learner"
    old, new = home / "lg", home / "lg-0123456789"
    old.mkdir(parents=True)
    (old / "replay.json").write_text(json.dumps({"state_id": "abc"}), encoding="utf-8")
    (old / "rewards.npy").write_bytes(b"rows")
    lines: list[str] = []
    # Saved with another state, or with none known: maybe another copy's league of the
    # same name. Left where it is, and said.
    for state_id in ("xyz", ""):
        lines.clear()
        assert not tool.take_over_replay_kept_by_name(old, new, state_id, lines.append)
        assert old.is_dir() and not new.exists()
        assert len(lines) == 1 and "may belong to another copy's league" in lines[0]
    # Saved with the very state the learner goes on from: moved, and said.
    lines.clear()
    assert tool.take_over_replay_kept_by_name(old, new, "abc", lines.append)
    assert not old.exists() and (new / "rewards.npy").read_bytes() == b"rows"
    assert len(lines) == 1 and "was moved" in lines[0]
    # Once the league's own folder is there, nothing is moved nor said.
    old.mkdir()
    (old / "replay.json").write_text(json.dumps({"state_id": "abc"}), encoding="utf-8")
    lines.clear()
    assert not tool.take_over_replay_kept_by_name(old, new, "abc", lines.append)
    assert old.is_dir() and lines == []
    # Only a learner in WSL ever kept one by name.
    by_name = tool.replay_kept_by_name(Path("/mnt/c/p/runs/forever/lg"), None)
    assert by_name == Path.home() / "tmrl-runs" / "shared-learner" / "lg"
    assert tool.replay_kept_by_name(Path("/mnt/c/p/runs/forever/lg"), str(tmp_path)) is None
    assert tool.replay_kept_by_name(tmp_path / "lg", None) is None


# --------------------------------------------------------------------------------------
# Item 21: a car's replay saved without copies of itself
# --------------------------------------------------------------------------------------


def test_a_replay_is_saved_from_its_own_memory_and_loads_back_exactly(tmp_path: Path) -> None:
    replay = ReplayBuffer(50, 4, storage_dtype="float16", seed=4)
    _fill(replay, 30, n_steps=3)
    replay.sample(4)  # move its random stream on
    state = replay.file_state()
    data = state["data"]
    assert all(isinstance(column, torch.Tensor) for column in data.values())
    assert np.shares_memory(data["observations"].numpy(), replay.observations)
    assert data["observations"].shape == (30, 4) and data["terminated"].dtype == torch.bool

    path = tmp_path / "replay.pt"
    torch.save(state, path)
    again = ReplayBuffer(50, 4, storage_dtype="float16", seed=99)
    again.load_state_dict(load_state(path))  # the safe loader takes it
    assert (again.size, again.position, again.total_inserted) == (30, 30, 30)
    for name in ("observations", "rewards", "n_steps", "reward_components", "truncated"):
        assert np.array_equal(getattr(again, name)[:30], getattr(replay, name)[:30])
    assert np.array_equal(again.sample(8).rewards, replay.sample(8).rewards)
    # An empty replay is saved the same way.
    empty = ReplayBuffer(5, 4, seed=1)
    buffer = io.BytesIO()
    torch.save(empty.file_state(), buffer)
    buffer.seek(0)
    ReplayBuffer(5, 4, seed=1).load_state_dict(load_state(buffer))


def test_a_cars_replay_file_is_tensors_and_old_files_still_load(tmp_path: Path) -> None:
    trainer = _seed(tmp_path, [(64, 5)], [])
    _fill(trainer.replay, 20, start=64)
    trainer.save(include_replay=True)
    saved = load_state(trainer.root / forever.REPLAY_FILE)
    assert isinstance(saved["data"]["observations"], torch.Tensor) and saved["size"] == 84
    resumed = forever.ForeverTrainer.open(
        _forever_config(), trainer.settings, source_path=None, expected_source_sha256=None,
        log=lambda _line: None,
    )  # fmt: skip
    assert resumed.replay.size == 84
    assert np.array_equal(resumed.replay.rewards[:84], trainer.replay.rewards[:84])

    # A replay saved the old way (NumPy arrays in the pickle) still loads.
    torch.save(trainer.replay.state_dict(include_data=True), trainer.root / forever.REPLAY_FILE)
    old = forever.ForeverTrainer.open(
        _forever_config(), trainer.settings, source_path=None, expected_source_sha256=None,
        log=lambda _line: None,
    )  # fmt: skip
    assert old.replay.size == 84
    assert np.array_equal(old.replay.observations[:84], trainer.replay.observations[:84])

    # A packaged champion whose replay is tensors seeds a learner as before.
    learner = SharedLearner(_forever_league_config(), OBS_DIM, tmp_path / "lg", batch_size=32,
                            capacity=500)  # fmt: skip
    assert learner.seed_replay(saved) == 84


def _forever_league_config() -> Any:
    config = _forever_config()
    return dataclasses.replace(
        config, algorithm=dataclasses.replace(config.algorithm, device="cpu")
    )


# --------------------------------------------------------------------------------------
# Item 27: fewer writes
# --------------------------------------------------------------------------------------


def _hard_links_work(folder: Path) -> bool:
    probe = folder / "probe"
    probe.write_bytes(b"x")
    try:
        os.link(probe, folder / "probe-link")
    except (OSError, NotImplementedError):
        return False
    finally:
        for name in ("probe", "probe-link"):
            (folder / name).unlink(missing_ok=True)
    return True


def test_a_cars_old_state_becomes_its_backup_without_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    if not _hard_links_work(tmp_path):
        pytest.skip("this disk has no hard links (a save copies its old state there)")

    def no_copy(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the old state was copied")

    monkeypatch.setattr(shutil, "copyfile", no_copy)
    target, backup = tmp_path / "state.pt", tmp_path / "state.bak.pt"
    forever._atomic_torch_save(target, {"n": 1}, backup=backup)
    assert not backup.exists()
    first, first_file = target.read_bytes(), os.stat(target).st_ino
    forever._atomic_torch_save(target, {"n": 2}, backup=backup)
    assert backup.read_bytes() == first and load_state(target) == {"n": 2}
    assert os.stat(backup).st_ino == first_file  # the old file by a second name
    assert not (tmp_path / "state.pt.tmp").exists()
    assert not (tmp_path / "state.bak.pt.tmp").exists()
    forever._atomic_torch_save(target, {"n": 3}, backup=backup)
    assert load_state(backup) == {"n": 2} and load_state(target) == {"n": 3}

    # A run whose newest state is missing (stopped between two renames by an earlier
    # version, or deleted) resumes from the backup.
    trainer = _seed(tmp_path / "run", [(64, 5)], [])
    trainer.save(include_replay=False)
    (trainer.root / forever.STATE_FILE).unlink()
    lines: list[str] = []
    resumed = forever.ForeverTrainer.open(
        _forever_config(), trainer.settings, source_path=None, expected_source_sha256=None,
        log=lines.append,
    )  # fmt: skip
    assert resumed.counters == trainer.counters
    assert any("using the backup copy" in line for line in lines)


@pytest.mark.parametrize("links", [True, False], ids=["hard links", "no hard links"])
@pytest.mark.parametrize("who", ["car", "learner"])
def test_a_saved_state_file_is_there_at_every_moment_of_a_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: bool, who: str
) -> None:
    # The panel, a league's start and the block step look only for the newest file.
    folder = tmp_path / "run ä"
    if who == "car":
        target = folder / forever.STATE_FILE
        backup = folder / forever.STATE_BACKUP_FILE

        def save(value: int) -> None:
            forever._atomic_torch_save(target, {"n": value}, backup=backup)
    else:
        target = folder / shared_learner.LEARNER_STATE_FILE
        backup = folder / shared_learner.LEARNER_STATE_BACKUP_FILE

        def save(value: int) -> None:
            shared_learner.write_learner_state(folder, {"n": value})

    save(1)
    real_replace, real_link = os.replace, os.link
    steps: list[str] = []

    def replace(source: Any, destination: Any) -> None:
        assert target.is_file(), "the newest state was missing during a save"
        real_replace(source, destination)
        assert target.is_file(), "the newest state was missing during a save"
        steps.append(f"replace {Path(destination).name}")

    def link(source: Any, destination: Any) -> None:
        assert target.is_file()
        if not links:
            raise OSError("no hard links on this disk")
        real_link(source, destination)
        steps.append("link")

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "link", link)
    # A staging file left by a stop half-way through an earlier save is cleared.
    (backup.parent / (backup.name + ".tmp")).write_bytes(b"left over")
    save(2)
    assert load_state(target) == {"n": 2} and load_state(backup) == {"n": 1}
    assert steps[-2:] == [f"replace {backup.name}", f"replace {target.name}"]
    assert ("link" in steps) == links
    assert sorted(path.name for path in folder.iterdir()) == sorted([target.name, backup.name])

    # The last step failing (a virus scanner holding the new file, say) leaves the newest
    # state as it was, and the backup with it.
    def failing(source: Any, destination: Any) -> None:
        if Path(destination) == target:
            raise OSError("held by another program")
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(OSError, match="held"):
        save(3)
    assert load_state(target) == {"n": 2} and load_state(backup) == {"n": 2}
    # The next save carries on as usual: the backup and the newest are one file by then.
    monkeypatch.setattr(os, "replace", replace)
    save(4)
    assert load_state(target) == {"n": 4} and load_state(backup) == {"n": 2}
    assert not (backup.parent / (backup.name + ".tmp")).exists()


def test_a_broken_champion_driver_file_is_written_again_at_the_next_start(
    tmp_path: Path,
) -> None:
    trainer = _seed(tmp_path, [(64, 5)], [])
    champion = trainer.root / forever.CHAMPION_ACTOR_FILE
    good = load_state(champion)

    def resume() -> list[str]:
        lines: list[str] = []
        forever.ForeverTrainer.open(
            _forever_config(), trainer.settings, source_path=None, expected_source_sha256=None,
            log=lines.append,
        )  # fmt: skip
        return lines

    before = champion.stat().st_mtime_ns
    assert not any("written again" in line for line in resume())  # a good file is left alone
    assert champion.stat().st_mtime_ns == before
    for broken in (b"", b"PK\x03\x04 cut off"):
        champion.write_bytes(broken)
        assert any("written again" in line for line in resume())
        again = load_state(champion)
        assert all(torch.equal(again["actor"][key], good["actor"][key]) for key in good["actor"])
    champion.unlink()
    assert any("written again" in line for line in resume()) and champion.is_file()


def test_the_learners_finished_laps_are_written_only_when_worth_it(tmp_path: Path) -> None:
    learner = SharedLearner(
        _league_config(), OBS, tmp_path, batch_size=64, capacity=500, finished_capacity=300,
    )  # fmt: skip
    writes: list[int] = []
    write = learner.save_finished
    learner.save_finished = (  # type: ignore[method-assign]
        lambda folder: (writes.append(learner.kept_laps), write(folder))[1]
    )
    learner.keep_folder = tmp_path / "kept"

    def lap(start: int) -> None:
        learner.server = _FakeServer(  # type: ignore[assignment]
            [(_packed(_rows(150, start=start), lap_ms=16_000), True)]
        )
        learner.ingest()

    learner.save()
    assert writes == []  # nothing kept yet
    lap(0)
    learner.save()
    assert writes == [1]  # a new lap, and the store has room: written at once
    learner.save()
    assert writes == [1]  # nothing new since
    lap(1000)  # the store is full now (300 rows): finishes are no longer rare
    learner.save()
    assert writes == [1]  # not again within FINISHED_SAVE_EVERY_S of the last write ...
    learner._finished_written_at -= shared_learner.FINISHED_SAVE_EVERY_S  # type: ignore[operator]
    learner.save()
    assert writes == [1, 2]  # ... but once that has passed
    lap(2000)
    learner.save()
    assert writes == [1, 2]
    learner.save(tmp_path / "cache")
    assert writes == [1, 2, 3]  # and always at the last save of a session

    # Taken back at the next start, they are not written again until a new lap comes.
    again = SharedLearner(
        _league_config(), OBS, tmp_path / "b", batch_size=64, capacity=500, finished_capacity=300,
    )  # fmt: skip
    assert again.load_finished(tmp_path / "cache") == 300
    assert not again._finished_due(final=False) and again._finished_due(final=True)


# --------------------------------------------------------------------------------------
# Item 28: the learner's state flushed, backed up, and read from the backup when needed
# --------------------------------------------------------------------------------------


def test_the_learners_state_keeps_a_backup_of_the_save_before(tmp_path: Path) -> None:
    learner = SharedLearner(_league_config(), OBS, tmp_path, batch_size=64, capacity=500)
    learner.save()
    newest = tmp_path / shared_learner.LEARNER_STATE_FILE
    backup = tmp_path / shared_learner.LEARNER_STATE_BACKUP_FILE
    assert newest.is_file() and not backup.exists()
    first_id = load_state(newest)["state_id"]
    learner.updates = 7
    learner.save()
    assert load_state(backup)["state_id"] == first_id
    assert load_state(newest)["updates"] == 7
    assert not (tmp_path / (shared_learner.LEARNER_STATE_FILE + ".tmp")).exists()

    lines: list[str] = []
    assert shared_learner.read_learner_state(tmp_path, lines.append)["updates"] == 7
    assert lines == []
    broken_file = tmp_path / shared_learner.LEARNER_STATE_BROKEN_FILE
    for broken in (b"", b"PK\x03\x04 cut off by a power cut"):
        newest.write_bytes(broken)
        lines.clear()
        state = shared_learner.read_learner_state(tmp_path, lines.append)
        assert state is not None and state["state_id"] == first_id
        assert "learner-state.bak.pt" in lines[0] and "will not load" in lines[0]
        # The broken file is kept for a look, out of the way; the backup takes its place.
        assert "kept as learner-state.broken.pt" in lines[1]
        assert broken_file.read_bytes() == broken
        assert load_state(newest)["state_id"] == first_id
        assert load_state(backup)["state_id"] == first_id
    newest.unlink()  # missing (deleted, or stopped between two renames by an earlier version)
    lines.clear()
    assert shared_learner.read_learner_state(tmp_path, lines.append)["state_id"] == first_id
    assert len(lines) == 1 and "it is missing" in lines[0]
    assert load_state(newest)["state_id"] == first_id  # put back for the other readers
    # Nothing saved: nothing to read. A broken file with no backup is an error, never a
    # silent start from an untrained driver.
    assert shared_learner.read_learner_state(tmp_path / "none", lines.append) is None
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / shared_learner.LEARNER_STATE_FILE).write_bytes(b"broken")
    with pytest.raises(shared_learner._UNREADABLE):
        shared_learner.read_learner_state(lone, lines.append)
    assert (lone / shared_learner.LEARNER_STATE_FILE).read_bytes() == b"broken"  # untouched


@pytest.mark.parametrize("error", [PermissionError, MemoryError])
def test_an_error_that_shows_no_broken_file_is_not_hidden_by_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    learner = SharedLearner(_league_config(), OBS, tmp_path, batch_size=64, capacity=500)
    learner.save()
    learner.updates = 7
    learner.save()
    newest = tmp_path / shared_learner.LEARNER_STATE_FILE
    tries: list[Path] = []
    real = shared_learner.load_state

    def load(path: Path) -> Any:
        tries.append(Path(path))
        if Path(path) == newest and len(tries) < 3:
            raise error("busy")  # held by another program, or no memory
        return real(path)

    monkeypatch.setattr(shared_learner, "load_state", load)
    if error is PermissionError:
        # Held for a moment: waited for, then the newest is read after all.
        assert shared_learner.read_learner_state(tmp_path, lambda _line: None)["updates"] == 7
        assert tries == [newest, newest, newest]
    else:
        with pytest.raises(MemoryError):
            shared_learner.read_learner_state(tmp_path, lambda _line: None)
        assert tries == [newest]
    # Held for longer than the wait: raised, not answered with the save before.
    tries.clear()
    monkeypatch.setattr(shared_learner, "retry_while_busy", lambda action, **_options: action())
    with pytest.raises(error):
        shared_learner.read_learner_state(tmp_path, lambda _line: None)
    assert tries == [newest]
    assert not (tmp_path / shared_learner.LEARNER_STATE_BROKEN_FILE).exists()


def test_the_learner_command_continues_from_the_backup(
    tmp_path: Path, started: dict[str, Any]
) -> None:
    tool = _load_tool()
    root = tmp_path / "league"
    first = _league_learner(root)
    first.updates = 11
    first.save()
    first.updates = 12
    first.save()
    (root / shared_learner.LEARNER_STATE_FILE).write_bytes(b"")  # a power cut just after
    assert tool.main(_tool_args(root)) == 0
    learner = started["learner"]
    assert learner.updates == 11
    text = (root / "learner-console.log").read_text(encoding="utf-8")
    assert "continuing from learner-state.bak.pt" in text
    assert os.path.getsize(root / shared_learner.LEARNER_STATE_BROKEN_FILE) == 0  # for a look
    # The learner's next save keeps the good save before as its backup, not the broken file:
    # a second power cut just after it still leaves a state to continue from.
    learner.updates = 13
    learner.save()
    assert load_state(root / shared_learner.LEARNER_STATE_BACKUP_FILE)["updates"] == 11
    (root / shared_learner.LEARNER_STATE_FILE).write_bytes(b"PK\x03\x04 cut off")
    assert tool.main(_tool_args(root)) == 0
    assert started["learner"].updates == 11
