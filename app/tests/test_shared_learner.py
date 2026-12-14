"""One learner for many gyms: rows out, drivers back, and the learner in between."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun import shared_learner
from tmrl_speedrun.config import load_config
from tmrl_speedrun.forever_league import LeagueSpec, SharedLearnerSpec, default_members
from tmrl_speedrun.forever_training import ReplayRow, _new_learner
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.shared_learner import (
    LearnerServer,
    RemoteLearnerLink,
    RowSpool,
    SharedLearner,
    add_chunk,
    read_chunk,
)

ROOT = Path(__file__).resolve().parents[1]
OBS = 136


def _config(hidden: tuple[int, ...] = (16, 16)) -> Any:
    config = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml")
    return dataclasses.replace(
        config,
        algorithm=dataclasses.replace(
            config.algorithm, hidden_sizes=hidden, device="cpu", warmup_steps=32
        ),
    )


def _rows(count: int, *, seed: int = 0, start: int = 0) -> list[ReplayRow]:
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(start, start + count):
        pedal = int(rng.integers(4))
        rows.append(
            ReplayRow(
                observation=rng.normal(size=OBS).astype(np.float32),
                action=(float(rng.uniform(-1, 1)), float(pedal in (1, 3)), float(pedal in (2, 3))),
                reward=float(index),
                next_observation=rng.normal(size=OBS).astype(np.float32),
                terminated=index % 50 == 49,
                truncated=False,
                components={
                    name: 0.1 * position for position, name in enumerate(REWARD_COMPONENTS)
                },
                n_steps=1 + index % 5,
            )
        )
    return rows


def _wait(condition: Any, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def test_a_cars_rows_are_packed_for_the_learners_replay() -> None:
    spool = RowSpool()
    assert spool.take() is None and len(spool) == 0  # nothing to send yet
    rows = _rows(60)
    spool.add(rows[:40])
    assert len(spool) == 40
    first = spool.take()
    spool.add(rows[40:])
    second = spool.take()
    assert first is not None and second is not None and len(spool) == 0

    replay = ReplayBuffer(100, OBS, seed=0)
    assert [add_chunk(replay, read_chunk(packed)) for packed in (first, second)] == [40, 20]
    assert (replay.size, replay.position, replay.total_inserted) == (60, 60, 60)
    assert replay.rewards[:60].tolist() == [float(index) for index in range(60)]
    assert np.array_equal(replay.observations[7], rows[7].observation)
    assert np.array_equal(replay.next_observations[59], rows[59].next_observation)
    assert replay.actions[3].tolist() == pytest.approx(list(rows[3].action))
    assert replay.n_steps[:6].tolist() == [1, 2, 3, 4, 5, 1]
    assert bool(replay.terminated[49]) and not bool(replay.terminated[48])
    assert replay.reward_components[0].tolist() == pytest.approx(
        [0.1 * position for position in range(len(REWARD_COMPONENTS))]
    )
    assert replay.sample(32).observations.shape == (32, OBS)


def test_chunks_wrap_the_ring_and_bad_rows_stay_out() -> None:
    spool = RowSpool()
    spool.add(_rows(70))
    packed = spool.take()
    assert packed is not None
    chunk = read_chunk(packed)
    replay = ReplayBuffer(50, OBS, seed=0)
    replay.position, replay.size, replay.total_inserted = 45, 45, 45
    # More rows than the ring holds: the newest 50 are kept, written round the end.
    assert add_chunk(replay, chunk) == 50
    assert (replay.size, replay.position, replay.total_inserted) == (50, 45, 95)
    assert replay.rewards[45] == 20.0 and replay.rewards[44] == 69.0

    broken = {name: value.copy() for name, value in chunk.items()}
    broken["observations"][3, 0] = np.nan
    broken["rewards"][5] = np.inf
    broken["n_steps"][7] = 0
    small = ReplayBuffer(200, OBS, seed=0)
    assert add_chunk(small, broken) == 67
    assert 3.0 not in small.rewards[:67] and 7.0 not in small.rewards[:67]
    wrong = dict(chunk, actions=chunk["actions"][:, :2])
    with pytest.raises(ValueError, match="does not match"):
        add_chunk(small, wrong)
    empty = {name: value[:0] for name, value in chunk.items()}
    assert add_chunk(small, empty) == 0
    with pytest.raises((ValueError, OSError, EOFError)):
        read_chunk(b"not a chunk")


def test_cars_and_learner_talk_over_localhost(tmp_path: Path) -> None:
    import torch

    config = _config()
    car = _new_learner(config, OBS)
    # Before the learner is up, nothing is lost: the rows wait in the car.
    early = RemoteLearnerLink(tmp_path, "lg-m01")
    early.send(_rows(10))
    assert early.flush() is False and early.sync(car) is False and early.failures == 2

    server = LearnerServer()
    try:
        assert server.host == "127.0.0.1" and server.port > 0
        (tmp_path / shared_learner.ADDRESS_FILE).write_text(
            json.dumps({"host": server.host, "port": server.port}), encoding="utf-8"
        )
        assert shared_learner.read_address(tmp_path) == (server.host, server.port)
        early.send(_rows(5, start=10))
        assert early.flush() is True and early.rows_sent == 15  # the kept rows went first
        assert _wait(lambda: len(server._chunks) == 2)
        sizes = [len(read_chunk(packed)["rewards"]) for packed, _ in server.take_chunks()]
        assert sizes == [10, 5] and server.take_chunks() == []
        # A full spool sends itself.
        early.spool.max_rows = 8
        early.send(_rows(8))
        assert _wait(lambda: len(server._chunks) == 1) and early.rows_sent == 23

        # No driver published yet, then one, then a newer one.
        assert early.sync(car) is False and early.version == 0
        learner = _new_learner(config, OBS)
        with torch.no_grad():
            for parameter in learner.actor.parameters():
                parameter.add_(0.5)

        def packed_driver(version: int) -> bytes:
            import io

            buffer = io.BytesIO()
            torch.save(
                {
                    "version": version, "actor": learner.actor.state_dict(),
                    "log_alpha": -3.0, "updates": version * 20,
                },
                buffer,
            )  # fmt: skip
            return buffer.getvalue()

        server.set_actor(4, packed_driver(4))
        assert early.sync(car) is True and (early.version, early.updates) == (4, 80)
        for ours, theirs in zip(car.actor.parameters(), learner.actor.parameters(), strict=True):
            assert torch.equal(ours, theirs)
        assert float(car.log_alpha) == pytest.approx(-3.0)
        assert early.sync(car) is False  # already the newest
        observation = np.zeros(OBS, dtype=np.float32)
        assert car.act(observation, deterministic=True).tolist() == pytest.approx(
            learner.act(observation, deterministic=True).tolist()
        )
        # Several cars at once, each on its own connection.
        second = RemoteLearnerLink(tmp_path, "lg-m02")
        second.send(_rows(3))
        assert second.flush() and second.sync(_new_learner(config, OBS)) and second.version == 4
        assert server.connections == 2
        second.close()
    finally:
        server.close()

    # The learner is gone: the car notices, keeps its rows and carries on.
    def refused() -> bool:
        early.send(_rows(1))
        return early.flush() is False

    assert _wait(refused)
    assert early.sync(car) is False


def test_the_learner_reads_learns_publishes_and_saves(tmp_path: Path) -> None:
    import torch

    lines: list[str] = []
    learner = SharedLearner(
        _config(), OBS, tmp_path, batch_size=64, capacity=500, publish_every=5, log=lines.append
    )
    assert learner.ingest() == 0 and learner.train(0.05) == 0  # not listening, nothing to learn
    # The recipe's per-step limit on the driver is off here; it froze the first GPU run.
    assert _config().algorithm.max_actor_step_kl == 0.05
    assert learner.learner.config.max_actor_step_kl is None
    server = learner.serve()
    assert shared_learner.read_address(tmp_path) == (server.host, server.port)
    car_link = RemoteLearnerLink(tmp_path, "lg-m01")
    car_link.send(_rows(40))
    assert car_link.flush() and _wait(lambda: len(server._chunks) == 1)
    assert learner.ingest() == 40 and learner.train(0.05) == 0  # under one batch
    server._chunks.append((b"not a chunk", False))
    car_link.send(_rows(200, seed=1, start=40))
    assert car_link.flush() and _wait(lambda: len(server._chunks) == 2)
    assert learner.ingest() == 200 and learner.bad_chunks == 1 and learner.rows == 240
    before = [parameter.clone() for parameter in learner.learner.actor.parameters()]
    done = 0
    while done < 10:  # each call does at least one update, however slow the machine is
        done += learner.train(0.02)
    assert learner.updates == done and learner.version == done // 5
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, learner.learner.actor.parameters(), strict=True)
    )
    car = _new_learner(_config(), OBS)
    learner.publish()  # the driver as it is now, whatever the update count
    assert car_link.sync(car) and car_link.version == learner.version == done // 5 + 1
    # The learner's numbers come along, for the charts the cars' laps feed.
    assert car_link.metrics is not None and car_link.metrics == learner.metrics()
    assert {"q_mean", "critic_loss", "policy_entropy"} <= set(car_link.metrics)
    pairs = zip(car.actor.parameters(), learner.learner.actor.parameters(), strict=True)
    assert all(torch.equal(ours, theirs.detach().cpu()) for ours, theirs in pairs)

    # Run until told to stop: it publishes first, reports, and saves at the end.
    calls = {"count": 0}

    def stop() -> bool:
        calls["count"] += 1
        return calls["count"] > 3

    saves: list[int] = []
    save = learner.save
    learner.save = (  # type: ignore[method-assign]
        lambda *where: (saves.append(learner.updates), save(*where))[1]
    )
    learner.run(stop, report_every_s=0.0, save_every_s=0.0)
    # Saved while running, not only at the end: an ended learner keeps what it learned.
    assert len(saves) >= 2 and saves == sorted(saves)
    status = shared_learner.read_learner_status(tmp_path)
    assert status is not None and status["running"] is False and status["replay_rows"] == 240
    assert status["updates"] == learner.updates and status["batch_size"] == 64
    assert status["cars_connected"] == 1 and status["dropped_chunks"] == 0
    assert status["driver_steps_undone"] == 0
    assert any(line.startswith("[learner] ") for line in lines)
    assert shared_learner.read_address(tmp_path) is None  # it no longer listens
    saved = torch.load(tmp_path / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    again = SharedLearner(_config(), OBS, tmp_path / "again", batch_size=64, capacity=500)
    again.load_weights(saved)
    for ours, theirs in zip(
        again.learner.critic.parameters(), learner.learner.critic.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    assert saved["updates"] == learner.updates and saved["observation_dim"] == OBS
    assert again.updates == learner.updates  # the count carries on across a restart


def test_a_league_records_its_shared_learner() -> None:
    spec = LeagueSpec(
        members=default_members("lg", 3), shared_learner=SharedLearnerSpec("cuda", 8192, 1)
    )
    again = LeagueSpec.from_json(json.loads(json.dumps(spec.to_json())))
    assert again == spec and again.shared_learner == SharedLearnerSpec("cuda", 8192, 1)
    plain = LeagueSpec(members=default_members("lg", 3))
    assert "shared_learner" not in plain.to_json()  # older league records stay as they were
    assert LeagueSpec.from_json(plain.to_json()).shared_learner is None
    with pytest.raises(ValueError, match="'cuda' or 'cpu'"):
        SharedLearnerSpec(device="tpu")
    with pytest.raises(ValueError, match="out of range"):
        SharedLearnerSpec(batch_size=8)


@pytest.mark.usefixtures("big_pc")
def test_the_trainer_starts_a_shared_learner_league(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location(
        "train_forever_shared", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    args = tool.build_parser().parse_args(
        [
            "train", "--run-name", "gpu", "--league-members", "6", "--backend", "tickgym",
            "--map", str(map_file), "--fresh", "--shared-learner", "cuda",
            "--learner-batch", "8192",
        ]
    )  # fmt: skip
    league = tool.create_league(runs / "gpu", args)
    # From an untrained driver, the learner explores until the league has a champion.
    assert league.shared_learner == SharedLearnerSpec("cuda", 8192, 2, None, True)
    assert league.rollback is False  # a car has no learner of its own to roll back
    assert {member.config for member in league.members} == {
        "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    }
    command = tool.shared_learner_command(runs / "gpu", league, None, None)
    if os.name == "nt":
        # The PC the trainer was built on: the GPU learner runs inside WSL.
        assert command[:5] == ["wsl.exe", "-d", tool.WSL_DISTRO, "--", "bash"]
        assert command[5].startswith("/mnt/")
        assert command[5].endswith("/tools/wsl_rocm721_exec.sh")
        assert command[6:8] == ["python", "-u"]
        assert command[8].endswith("/tools/shared_learner.py")
        run_at = command[command.index("--run") + 1]
        assert run_at.startswith("/mnt/") and run_at.endswith("/runs/gpu")
        assert "\\\\" not in run_at
    else:
        # On Linux the learner is a process next to the cars.
        assert command[0] == sys.executable and command[2].endswith("shared_learner.py")
        assert command[command.index("--run") + 1] == str(runs / "gpu")
    assert command[command.index("--batch") + 1] == "8192"
    assert command[command.index("--device") + 1] == "cuda"
    assert "--explore" in command
    if os.name == "nt":
        seen = tool.wsl_path(Path("C:/Projects/Some Folder/x.pt"))
        assert seen == "/mnt/c/Projects/Some Folder/x.pt"

    here = dataclasses.replace(league, shared_learner=SharedLearnerSpec("cpu", 256, 1))
    local = tool.shared_learner_command(runs / "gpu", here, None, map_file)
    assert "--explore" not in local  # only a league recorded as exploring asks for it
    assert local[0] == sys.executable and local[-2:] == ["--source", str(map_file)]
    assert local[local.index("--run") + 1] == str(runs / "gpu")
    assert tool.describe_learner(runs / "gpu") is None
    (runs / "gpu" / shared_learner.LEARNER_STATUS_FILE).write_text(
        json.dumps({"updates": 40, "updates_per_s": 28.5, "samples_per_s": 116736.0,
                    "rows_per_s": 7800.0, "replay_rows": 120000}),
        encoding="utf-8",
    )  # fmt: skip
    assert tool.describe_learner(runs / "gpu") == (
        "[learner] 40 updates (28.5/s, 116,736 samples/s), rows in 7,800/s, replay 120,000"
    )


def test_a_learner_continuing_from_a_champion_starts_with_its_rows(tmp_path: Path) -> None:
    source = ReplayBuffer(300, OBS, seed=0)
    for row in _rows(120):
        source.add(
            row.observation, row.action, row.reward, row.next_observation,
            row.terminated, row.truncated, row.components, n_steps=row.n_steps,
        )  # fmt: skip
    learner = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500)
    assert learner.seed_replay(source.state_dict(include_data=True)) == 120
    assert (learner.replay.size, learner.rows) == (120, 120)
    assert learner.replay.rewards[:120].tolist() == [float(index) for index in range(120)]
    assert np.array_equal(learner.replay.observations[5], source.observations[5])
    # A replay saved without its rows, or with another shape, gives nothing.
    assert learner.seed_replay(source.state_dict(include_data=False)) == 0
    other = ReplayBuffer(10, OBS + 1, seed=0)
    other.add(
        np.zeros(OBS + 1, dtype=np.float32), (0.0, 1.0, 0.0), 1.0,
        np.zeros(OBS + 1, dtype=np.float32), False, False,
        dict.fromkeys(REWARD_COMPONENTS, 0.0),
    )  # fmt: skip
    with pytest.raises(ValueError, match="different number of inputs"):
        learner.seed_replay(other.state_dict(include_data=True))
    assert learner.replay.size == 120
    # A warm start learns only once enough rows are in.
    learner.warmup_rows = 200
    assert learner.train(0.01) == 0
    learner.warmup_rows = 64
    assert learner.train(0.01) >= 1


def test_a_shared_learner_league_reports_the_learners_counts(tmp_path: Path) -> None:
    from tmrl_speedrun.forever_league import LeagueAggregator
    from tmrl_speedrun.forever_training import STATUS_FILE

    members = default_members("lg", 3)
    for member in members:  # every car shows the one learner's count and holds no rows
        folder = tmp_path / member.name
        folder.mkdir()
        (folder / STATUS_FILE).write_text(
            json.dumps({"counters": {"online_updates": 400}, "replay_rows": 0}), encoding="utf-8"
        )
    root = tmp_path / "lg"
    root.mkdir()
    (root / shared_learner.LEARNER_STATUS_FILE).write_text(
        json.dumps({"updates": 400, "replay_rows": 123_456}), encoding="utf-8"
    )

    def league_status(spec: LeagueSpec) -> dict[str, Any]:
        aggregator = LeagueAggregator(
            root, tmp_path, spec, eval_every_episodes=10, log=lambda line: None, clock=lambda: 0.0
        )
        aggregator.start_session()
        aggregator.poll(active={member.name for member in members})
        return aggregator.status(running=True, active=set())

    shared = league_status(LeagueSpec(members=members, shared_learner=SharedLearnerSpec()))
    assert shared["counters"]["online_updates"] == 400 and shared["replay_rows"] == 123_456
    # An ordinary league still adds its cars up.
    plain = league_status(LeagueSpec(members=members))
    assert plain["counters"]["online_updates"] == 1200 and plain["replay_rows"] == 0


def test_a_restarted_learner_carries_on_where_it_stopped(tmp_path: Path) -> None:
    import torch

    cache = tmp_path / "cache"
    first = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500)
    spool = RowSpool()
    spool.add(_rows(300))
    packed = spool.take()
    assert packed is not None
    first.rows += add_chunk(first.replay, read_chunk(packed))
    done = 0
    while done < 6:
        done += first.train(0.01)
    first.save(cache)
    saved = torch.load(tmp_path / shared_learner.LEARNER_STATE_FILE, weights_only=False)

    again = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500)
    exact, kept = again.restore(saved, cache)
    # The optimizers and the replay are back, not only the driver.
    assert exact and kept == 300 and again.updates == first.updates == done
    assert again.replay.size == 300 and again.rows == 300
    assert np.array_equal(again.replay.observations[:300], first.replay.observations[:300])
    assert np.array_equal(again.replay.rewards[:300], first.replay.rewards[:300])
    ours = again.learner.actor_optimizer.state_dict()["state"]
    theirs = first.learner.actor_optimizer.state_dict()["state"]
    assert len(ours) == len(theirs) > 0
    for mine, yours in zip(ours.values(), theirs.values(), strict=True):
        assert int(mine["step"]) == int(yours["step"]) > 0
        assert torch.equal(mine["exp_avg"], yours["exp_avg"])
    for mine, yours in zip(
        again.learner.actor.parameters(), first.learner.actor.parameters(), strict=True
    ):
        assert torch.equal(mine, yours)

    # A save made while running does not write the replay; the cache then belongs to an
    # older state and is left alone, as is a cache with no marker or of another shape.
    first.save()
    newer = torch.load(tmp_path / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    fresh = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500)
    assert fresh.restore(newer, cache) == (True, 0) and fresh.replay.size == 0
    assert fresh.restore(newer, tmp_path / "nothing") == (True, 0)
    assert fresh.restore(newer) == (True, 0)
    # A saved state of another recipe still gives its driver and critics.
    other = SharedLearner(_config((24, 24)), OBS, tmp_path / "x", batch_size=64, capacity=500)
    with pytest.raises((RuntimeError, ValueError)):
        other.restore(saved, cache)  # even the weights do not fit a different network
    weights_only = {key: value for key, value in saved.items() if key != "full"}
    plain = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500)
    assert plain.restore(weights_only, cache) == (False, 300)
    assert plain.updates == done and not plain.optimizers_carried

    # A changed recipe on the same network keeps the optimizers' running averages (so the
    # first updates after the change are no larger than the ones before it) and takes the
    # learning rates from the new recipe.
    changed_config = _config()
    changed_config = dataclasses.replace(
        changed_config,
        algorithm=dataclasses.replace(
            changed_config.algorithm, n_step=10, actor_lr=1e-5, critic_lr=2e-5, entropy_lr=3e-5
        ),
    )
    changed = SharedLearner(changed_config, OBS, tmp_path / "c", batch_size=64, capacity=500)
    assert changed.restore(saved, cache) == (False, 300)
    assert changed.optimizers_carried and changed.updates == done
    for name, rate in (("actor", 1e-5), ("critic", 2e-5), ("alpha", 3e-5)):
        ours_o = getattr(changed.learner, f"{name}_optimizer")
        theirs_o = getattr(first.learner, f"{name}_optimizer")
        assert [group["lr"] for group in ours_o.param_groups] == [rate]
        ours_s, theirs_s = ours_o.state_dict()["state"], theirs_o.state_dict()["state"]
        assert len(ours_s) == len(theirs_s) > 0
        for mine, yours in zip(ours_s.values(), theirs_s.values(), strict=True):
            assert int(mine["step"]) == int(yours["step"]) > 0
            assert torch.equal(mine["exp_avg_sq"], yours["exp_avg_sq"])
    for mine, yours in zip(
        changed.learner.actor.parameters(), first.learner.actor.parameters(), strict=True
    ):
        assert torch.equal(mine, yours)
    while changed.train(0.01) < 1:
        pass  # ... and it learns on from there with its new n-step limit


def test_testing_cars_can_drive_an_averaged_driver(tmp_path: Path) -> None:
    import torch

    learner = SharedLearner(
        _config(), OBS, tmp_path, batch_size=64, capacity=500, publish_every=1000,
        average_decay=0.9,
    )  # fmt: skip
    assert learner.average_actor is not None
    start = [parameter.clone() for parameter in learner.learner.actor.parameters()]
    spool = RowSpool()
    spool.add(_rows(300))
    packed = spool.take()
    assert packed is not None
    add_chunk(learner.replay, read_chunk(packed))
    done = 0
    while done < 8:
        done += learner.train(0.01)
    current = list(learner.learner.actor.parameters())
    average = list(learner.average_actor.parameters())
    # The average trails the driver: it has moved from the start, but less far.
    moved = sum(float((new - old).abs().sum()) for new, old in zip(current, start, strict=True))
    trailed = sum(float((avg - old).abs().sum()) for avg, old in zip(average, start, strict=True))
    assert 0.0 < trailed < moved

    server = learner.serve()
    learner.publish()
    address = (server.host, server.port)
    try:
        driving = RemoteLearnerLink(tmp_path, "lg-m05", address=address)
        testing = RemoteLearnerLink(tmp_path, "lg-m01", address=address, use_average=True)
        car, tester = _new_learner(_config(), OBS), _new_learner(_config(), OBS)
        assert driving.sync(car) and testing.sync(tester)
        for ours, theirs in zip(car.actor.parameters(), current, strict=True):
            assert torch.equal(ours, theirs.detach().cpu())
        for ours, theirs in zip(tester.actor.parameters(), average, strict=True):
            assert torch.equal(ours, theirs.detach().cpu())
    finally:
        server.close()
    # The average is saved and comes back; a learner without one sends only its driver.
    learner.save()
    saved = torch.load(tmp_path / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    again = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500, average_decay=0.9)
    assert again.restore(saved)[0] and again.average_actor is not None
    for ours, theirs in zip(again.average_actor.parameters(), average, strict=True):
        assert torch.equal(ours, theirs)
    plain = SharedLearner(_config(), OBS, tmp_path / "p", batch_size=64, capacity=500)
    assert plain.average_actor is None and "average_actor" not in plain.weights()
    with pytest.raises(ValueError, match="between 0 and 1"):
        SharedLearner(_config(), OBS, tmp_path / "q", average_decay=1.0)
    spec = SharedLearnerSpec("cuda", 4096, 5, 0.995)
    assert SharedLearnerSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec
    assert "average_decay" not in SharedLearnerSpec().to_json()
    with pytest.raises(ValueError, match=r"between 0\.5 and 1"):
        SharedLearnerSpec(average_decay=0.2)


@pytest.mark.usefixtures("big_pc")
def test_a_gpu_league_can_continue_another_gpu_leagues_learner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.forever_league import record_league_spec
    from tmrl_speedrun.forever_training import RUN_FILE, write_run_config

    spec = importlib.util.spec_from_file_location(
        "train_forever_shared_source", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    config = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    for name, shared in (("gpu", SharedLearnerSpec()), ("cpu", None)):
        write_run_config(runs / name, config)
        record_league_spec(
            runs / name / RUN_FILE,
            LeagueSpec(members=default_members(name, 2), shared_learner=shared),
        )
    assert tool.shared_learner_state("gpu") is None  # it has not saved a learner yet
    (runs / "gpu" / shared_learner.LEARNER_STATE_FILE).write_bytes(b"learner")
    (runs / "cpu" / shared_learner.LEARNER_STATE_FILE).write_bytes(b"stray")
    assert tool.shared_learner_state("gpu") == runs / "gpu" / shared_learner.LEARNER_STATE_FILE
    assert tool.shared_learner_state("cpu") is None  # an ordinary league has no shared learner
    assert tool.shared_learner_state("missing") is None
    # The averaged driver is asked for when the league is created and passed to the learner.
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    args = tool.build_parser().parse_args(
        [
            "train", "--run-name", "next", "--league-members", "6", "--backend", "tickgym",
            "--map", str(map_file), "--source-run", "gpu", "--shared-learner", "cuda",
            "--learner-testers", "5", "--learner-average", "0.995",
        ]
    )  # fmt: skip
    league = tool.create_league(runs / "next", args)
    assert league.shared_learner == SharedLearnerSpec("cuda", 4096, 5, 0.995)
    assert league.source_run == "gpu"
    command = tool.shared_learner_command(runs / "next", league, None, None)
    assert command[command.index("--average") + 1] == "0.995"


def test_laps_that_reached_the_finish_are_kept_apart_and_learned_from(tmp_path: Path) -> None:
    # One row of a batch for every 50 kept, and never more than a tenth of the batch.
    assert shared_learner.finished_rows_per_batch(0, 4096) == 0
    assert shared_learner.finished_rows_per_batch(49, 4096) == 0
    assert shared_learner.finished_rows_per_batch(450, 4096) == 9
    assert shared_learner.finished_rows_per_batch(1_000_000, 4096) == 409

    lines: list[str] = []
    learner = SharedLearner(
        _config(), OBS, tmp_path, batch_size=64, capacity=500, publish_every=1000,
        log=lines.append,
    )  # fmt: skip
    assert learner.finished is not None and learner.finished.size == 0
    server = learner.serve()
    try:
        car = RemoteLearnerLink(tmp_path, "lg-m01", address=(server.host, server.port))
        car.send(_rows(240))
        assert car.flush() and _wait(lambda: len(server._chunks) == 1)
        car.send(_rows(300, start=1000))  # a lap that reached the finish
        assert car.flush(finished=True) and _wait(lambda: len(server._chunks) == 2)
        assert [finished for _packed, finished in server._chunks] == [False, True]
        assert learner.ingest() == 540
    finally:
        server.close()
    # The finished lap is in the ring like any rows, and kept apart as well.
    assert learner.replay.size == 500 and learner.finished.size == 300
    assert learner.finished_laps == 1
    assert float(learner.finished.rewards[:300].min()) == 1000.0
    # A batch takes its share from the kept laps whatever the ring holds by then.
    learner.replay.rewards[:] = 0.0
    batch = learner.sample()
    assert len(batch.rewards) == 64 and int((batch.rewards >= 1000).sum()) == 6
    assert learner.train(0.01) >= 1  # and the learner learns from such a batch
    assert "finished laps 1 (300 rows kept)" in learner.describe()
    assert learner.status(running=True)["finished_rows"] == 300

    # They are written at every save and come back at the next start.
    keep = tmp_path / "kept"
    learner.keep_folder = keep
    learner.save()
    assert (keep / shared_learner.FINISHED_META).is_file()
    import torch

    saved = torch.load(tmp_path / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    again = SharedLearner(_config(), OBS, tmp_path / "again", batch_size=64, capacity=500)
    again.restore(saved, keep)
    assert again.finished is not None and again.finished.size == 300
    assert again.finished_laps == 1
    assert np.array_equal(again.finished.rewards[:300], learner.finished.rewards[:300])
    # A learner told to keep none works as before.
    plain = SharedLearner(
        _config(), OBS, tmp_path / "plain", batch_size=64, capacity=500, finished_capacity=0
    )
    assert plain.finished is None and plain.load_finished(keep) == 0
    assert "finished laps" not in plain.describe()


def test_a_fresh_league_explores_until_it_has_a_champion(tmp_path: Path) -> None:
    from tmrl_speedrun.forever_league import BOARD_RECORD_FILE

    assert shared_learner.CHAMPION_RECORD_FILE == BOARD_RECORD_FILE
    config = _config()
    auto = _new_learner(
        dataclasses.replace(
            config, algorithm=dataclasses.replace(config.algorithm, target_entropy="auto")
        ),
        OBS,
    ).target_entropy
    lines: list[str] = []
    learner = SharedLearner(
        config, OBS, tmp_path, batch_size=64, capacity=500, explore_until_champion=True,
        log=lines.append,
    )  # fmt: skip
    assert learner.calm_entropy == -2.0 and learner.explore_entropy == pytest.approx(auto)
    assert auto > -2.0
    learner.follow_champion()
    assert learner.exploring is True and learner.learner.target_entropy == pytest.approx(auto)
    learner.follow_champion()
    assert len(lines) == 1 and "more random" in lines[0]  # said once
    assert learner.status(running=True)["exploring"] is True
    # The first driver to finish every test lap is registered as the league's champion.
    (tmp_path / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    learner.follow_champion()
    assert learner.exploring is False and learner.learner.target_entropy == -2.0
    assert len(lines) == 2 and "has a champion" in lines[1]
    # Not asked for, or a recipe that is already that random: nothing changes.
    plain = SharedLearner(config, OBS, tmp_path / "plain", batch_size=64, capacity=500)
    plain.follow_champion()
    assert plain.explore_entropy is None and plain.learner.target_entropy == -2.0
    random_recipe = dataclasses.replace(
        config, algorithm=dataclasses.replace(config.algorithm, target_entropy="auto")
    )
    already = SharedLearner(
        random_recipe, OBS, tmp_path / "auto", batch_size=64, capacity=500,
        explore_until_champion=True,
    )  # fmt: skip
    assert already.explore_entropy is None
    # A league whose champion was set aside for new kill blocks has a trained driver: it
    # is not made random again while it has no champion.
    (tmp_path / "blocks" / shared_learner.SET_ASIDE_FOLDER).mkdir(parents=True)
    said: list[str] = []
    trained = SharedLearner(
        config, OBS, tmp_path / "blocks", batch_size=64, capacity=500,
        explore_until_champion=True, log=said.append,
    )  # fmt: skip
    trained.follow_champion()
    assert trained.exploring is False and trained.learner.target_entropy == -2.0
    assert len(said) == 1 and "set aside" in said[0]
    # The league's record of it, and the learner's command.
    spec = SharedLearnerSpec("cuda", 4096, 2, None, True)
    assert SharedLearnerSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec
    assert "explore_until_champion" not in SharedLearnerSpec().to_json()


def test_once_full_the_kept_laps_are_the_fastest_ones(tmp_path: Path) -> None:
    keeps = shared_learner.keeps_finished_lap
    # While the buffer has room every finished lap is kept: finishes may be rare.
    assert keeps(30_000, 16_000, buffer_full=False)
    assert keeps(None, 16_000, buffer_full=True) and keeps(16_000, None, buffer_full=True)
    # Once it is full: a faster lap, or one within a hundredth of the fastest.
    assert keeps(15_900, 16_000, buffer_full=True) and keeps(16_160, 16_000, buffer_full=True)
    assert not keeps(16_161, 16_000, buffer_full=True)

    learner = SharedLearner(
        _config(), OBS, tmp_path, batch_size=64, capacity=2000, finished_capacity=300,
        publish_every=1000,
    )  # fmt: skip
    assert learner.finished is not None
    server = learner.serve()
    try:
        car = RemoteLearnerLink(tmp_path, "lg-m09", address=(server.host, server.port))
        for start, lap_ms in ((0, 20_000), (1000, 16_000), (2000, 16_500), (3000, 15_900)):
            car.send(_rows(150, start=start))
            assert car.flush(finished=True, lap_ms=lap_ms)
        car.send(_rows(150, start=4000))
        assert car.flush(finished=True)  # a car that sends no lap time is still kept
        assert _wait(lambda: len(server._chunks) == 5)
        packed = [chunk for chunk, _finished in server._chunks]
        assert [shared_learner.chunk_lap_ms(chunk) for chunk in packed] == [
            20_000, 16_000, 16_500, 15_900, None,
        ]  # fmt: skip
        assert learner.ingest() == 750
    finally:
        server.close()
    # The first two filled the buffer. The 16.5 s lap was then too slow to go in; the
    # 15.9 s one went in and pushed the 20 s lap out; so did the one without a time.
    assert learner.finished_laps == 5 and learner.kept_laps == 4
    assert learner.fastest_lap_ms == 15_900
    kept = sorted({int(reward) // 1000 for reward in learner.finished.rewards[:300].tolist()})
    assert kept == [3, 4]
    assert "fastest 15.900 s" in learner.describe()
    assert learner.status(running=True)["fastest_lap_ms"] == 15_900
    # The fastest time comes back with the kept laps at the next start.
    learner.save_finished(tmp_path / "kept")
    again = SharedLearner(
        _config(), OBS, tmp_path / "again", batch_size=64, capacity=2000, finished_capacity=300
    )
    assert again.load_finished(tmp_path / "kept") == 300
    assert again.fastest_lap_ms == 15_900 and again.kept_laps == 4


def test_a_league_can_have_scouting_cars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = SharedLearnerSpec("cuda", 4096, 2, None, False, 3)
    assert SharedLearnerSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec
    assert "scouts" not in SharedLearnerSpec().to_json()
    with pytest.raises(ValueError, match="scout count"):
        SharedLearnerSpec(scouts=-1)
    module = importlib.util.spec_from_file_location(
        "train_forever_scouts", ROOT / "tools" / "train_forever.py"
    )
    assert module is not None and module.loader is not None
    tool = importlib.util.module_from_spec(module)
    sys.modules[module.name] = tool
    module.loader.exec_module(tool)
    monkeypatch.setattr(tool, "RUNS_ROOT", tmp_path / "runs")
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    base = [
        "train", "--run-name", "lg", "--league-members", "4", "--backend", "tickgym",
        "--map", str(map_file), "--fresh", "--shared-learner", "cuda",
    ]  # fmt: skip
    args = tool.build_parser().parse_args([*base, "--learner-scouts", "3"])
    league = tool.create_league(tmp_path / "runs" / "lg", args)
    # Never more scouts than cars that do not test.
    assert league.shared_learner is not None and league.shared_learner.scouts == 2
    assert league.shared_learner.testers == 2


def test_a_long_finished_lap_reaches_the_learner_whole_and_kept_apart(tmp_path: Path) -> None:
    # A car's spool holds a whole race: its decisions, its n-step tail and some to spare.
    rows = shared_learner.race_spool_rows(300.0, 20.0, 3, OBS)
    assert rows == 6_000 + 3 + shared_learner.SPOOL_SPARE_ROWS
    assert shared_learner.race_spool_rows(60.0, 20.0, 3, OBS) == shared_learner.SPOOL_ROWS
    # Never so many that a message comes near what the learner takes from a car.
    huge = shared_learner.race_spool_rows(36_000.0, 20.0, 3, 189)
    row_bytes = 8 * 189 + shared_learner.ROW_EXTRA_BYTES
    assert huge * row_bytes <= shared_learner.MAX_CAR_MESSAGE_BYTES // 2 < (huge + 1) * row_bytes
    # A test lap of 250 s that reached the finish (5,000 rows). With the old spool it was
    # sent in the middle as plain rows, and nothing was left to tag as a finished lap.
    lap = _rows(5_000)
    old = RemoteLearnerLink(tmp_path, "lg-m01")  # no learner yet: what is sent waits
    old.send(lap)
    old.flush(finished=True, lap_ms=250_000)
    assert [(count, tag) for count, _packed, tag in old._pending] == [
        (5_000, shared_learner.TAG_ROWS)
    ]
    # Now it goes whole, at its end, as one finished lap with its time.
    car = RemoteLearnerLink(tmp_path, "lg-m02", max_rows=rows)
    car.send(lap)
    assert len(car.spool) == 5_000 and not car._pending  # nothing sent mid-race
    car.flush(finished=True, lap_ms=250_000)
    [(count, packed, tag)] = car._pending
    assert (count, tag) == (5_000, shared_learner.TAG_FINISHED)
    assert shared_learner.chunk_lap_ms(packed) == 250_000


def test_a_replay_is_sized_to_fit_the_memory_where_the_learner_runs(tmp_path: Path) -> None:
    from tmrl_speedrun import replay_budget as budget

    gb = budget.GB
    # A row: two observations (float32 here), its action, reward and the reward's parts,
    # and three one-byte columns.
    plain, lidar = budget.replay_row_bytes(136), budget.replay_row_bytes(189)
    assert plain == 2 * 136 * 4 + 12 + 4 + 3 + 4 * len(REWARD_COMPONENTS) == 1_147
    assert lidar == 1_571 and budget.replay_row_bytes(189, "float16") == lidar - 2 * 189 * 2
    # PCs of 8, 16, 32 and 64 GB with 4, 8 and 16 cars beside the learner: the rows that fit.
    expected = {
        plain: {8: (200_000,) * 3, 16: (3_000_000, 2_748_811, 1_251_002)},
        lidar: {8: (200_000,) * 3, 16: (2_499_732, 1_952_951, 859_388)},
    }  # fmt: skip
    for row, by_ram in expected.items():
        for ram in (8, 16, 32, 64):
            rows = by_ram.get(ram, (3_000_000,) * 3)
            found = tuple(budget.replay_rows_for(ram * gb, row, cars=cars) for cars in (4, 8, 16))
            assert found == rows, (row, ram)
    # A learner in WSL counts WSL's memory, half the PC's unless .wslconfig says otherwise,
    # and the cars run outside it: a 64 GB PC keeps its 3,000,000 rows, also with lidar.
    assert budget.wsl_memory_bytes(64 * gb, tmp_path / "none") == 32 * gb
    assert budget.replay_rows_for(32 * gb, lidar, cars=8, in_wsl=True) == 3_000_000
    config = tmp_path / ".wslconfig"
    config.write_text("[wsl2]\nprocessors=8\nmemory=12GB\n", encoding="utf-8")
    assert budget.wsl_memory_bytes(64 * gb, config) == 12 * gb
    config.write_text("[other]\nmemory=4GB\n", encoding="utf-8")
    assert budget.wsl_memory_bytes(64 * gb, config) == 32 * gb
    # With the replay on the graphics card, its free memory limits it too.
    on_card = budget.replay_rows_for(64 * gb, lidar, cars=8, card_free_bytes=4 * gb)
    assert on_card == int((4 - 1.5) * gb * 0.8 // lidar) - 200_000
    # A size the person set is kept unless the PC could not hold it at all (no 3M top).
    hard = budget.replay_rows_for(64 * gb, lidar, cars=8, share=budget.HARD_SHARE, most=None)
    assert hard > 20_000_000
    assert budget.describe_rows(1_952_951, lidar) == "1,952,951 rows (about 2.9 GB)"


@pytest.mark.usefixtures("big_pc")
def test_the_learner_holds_what_fits_and_keeps_a_size_the_person_set(tmp_path: Path) -> None:
    from tmrl_speedrun import replay_budget as budget

    module = importlib.util.spec_from_file_location(
        "shared_learner_tool_budget", ROOT / "tools" / "shared_learner.py"
    )
    assert module is not None and module.loader is not None
    tool = importlib.util.module_from_spec(module)
    sys.modules[module.name] = tool
    module.loader.exec_module(tool)
    config = _config()
    lines: list[str] = []

    def capacity(asked: int | None, ram: int, **kwargs: Any) -> int:
        args = argparse.Namespace(
            capacity=asked, method="qrsac", replay_on_card=False, device="cpu", sight="rays-v1"
        )
        return tool.replay_capacity(
            args, config, tmp_path, lines.append, total_bytes=ram * budget.GB, **kwargs
        )

    row = budget.replay_row_bytes(
        shared_learner.observation_dim_for(config, "rays-v1"), config.replay.storage_dtype
    )
    fits = budget.replay_rows_for(16 * budget.GB, row, cars=10)
    assert capacity(None, 16) == fits < 3_000_000  # no league record here: 10 cars counted
    assert "holds a replay of" in lines[-1] and "exit code -9" in lines[-1]
    lines.clear()
    assert capacity(None, 64) == 3_000_000 and lines == []  # a big PC: as before
    assert capacity(1_000_000, 16) == 1_000_000 and lines == []  # set by the person: kept
    most = budget.replay_rows_for(16 * budget.GB, row, cars=10, share=budget.HARD_SHARE, most=None)
    assert capacity(20_000_000, 16) == most  # ... unless the PC could never hold it
    assert "is set to 20,000,000 rows" in lines[-1]
    # IQN keeps the size in its settings: nothing is changed for it.
    iqn = argparse.Namespace(
        capacity=None, method="iqn", replay_on_card=False, device="cpu", sight=None
    )
    assert tool.replay_capacity(iqn, config, tmp_path, lines.append, total_bytes=1) == 3_000_000


def test_a_saved_replay_larger_than_the_ring_gives_back_its_newest_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    saved = SharedLearner(config, OBS, tmp_path / "a", batch_size=64, capacity=500)
    for rows in (_rows(300), _rows(400, start=300)):  # 700 rows: the ring came round once
        spool = RowSpool()
        spool.add(rows)
        packed = spool.take()
        assert packed is not None
        add_chunk(saved.replay, read_chunk(packed))
    assert (saved.replay.size, saved.replay.position) == (500, 200)
    folder = tmp_path / "cache"
    saved.save_replay(folder, "state-1")
    meta = json.loads((folder / shared_learner.REPLAY_CACHE_META).read_text(encoding="utf-8"))
    assert (meta["position"], meta["capacity"]) == (200, 500)
    # In pieces (here of 64 rows), and only the newest 300, in the order they came in.
    monkeypatch.setattr(shared_learner, "CARD_LOAD_ROWS", 64)
    lines: list[str] = []
    small = SharedLearner(
        config, OBS, tmp_path / "b", batch_size=64, capacity=300, log=lines.append
    )
    assert small.load_replay(folder, "state-1") == 300
    assert small.replay.rewards[:300].tolist() == [float(index) for index in range(400, 700)]
    assert any("the newest 300 are taken back" in line for line in lines)
    # A save from before it said where its ring had come to: rows are still taken back.
    del meta["position"]
    (folder / shared_learner.REPLAY_CACHE_META).write_text(json.dumps(meta), encoding="utf-8")
    old = SharedLearner(config, OBS, tmp_path / "c", batch_size=64, capacity=300)
    assert old.load_replay(folder, "state-1") == 300
    # A ring large enough takes them all, as before.
    whole = SharedLearner(config, OBS, tmp_path / "d", batch_size=64, capacity=500)
    assert whole.load_replay(folder, "state-1") == 500


def test_a_replay_on_the_card_is_saved_a_piece_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.card_replay import CardReplayBuffer

    pytest.importorskip("torch")
    card = CardReplayBuffer(200, OBS, device="cpu", seed=3)
    spool = RowSpool()
    spool.add(_rows(150))
    packed = spool.take()
    assert packed is not None
    add_chunk(card, read_chunk(packed))
    monkeypatch.setattr(shared_learner, "CARD_LOAD_ROWS", 40)
    for name in shared_learner.CHUNK_FIELDS:
        path = tmp_path / f"{name}.npy"
        shared_learner.save_rows(path, card, name)
        assert np.array_equal(np.load(path), card.rows(name)), name



def test_a_practice_race_never_sets_the_fastest_lap_the_store_is_gated_by() -> None:
    def packed(lap_ms: int | None, practice: bool = False) -> bytes:
        spool = shared_learner.RowSpool(component_names=REWARD_COMPONENTS, max_rows=10)
        spool.add([
            ReplayRow(
                observation=np.zeros(3, np.float32), action=(0.0, 1.0, 0.0), reward=0.1,
                next_observation=np.zeros(3, np.float32), terminated=False, truncated=False,
                n_steps=1, components=dict.fromkeys(REWARD_COMPONENTS, 0.0),
            )
        ])  # fmt: skip
        chunk = spool.take(lap_ms, practice=practice)
        assert chunk is not None
        return chunk

    assert not shared_learner.chunk_is_practice(packed(15_000))
    assert shared_learner.chunk_is_practice(packed(12_296, practice=True))
    assert shared_learner.chunk_lap_ms(packed(12_296, practice=True)) == 12_296
    # Only a finished lap carries the mark.
    assert not shared_learner.chunk_is_practice(packed(None, practice=True))
