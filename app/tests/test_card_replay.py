"""A replay kept on the learner's device: the same rows, batches and learning as in RAM.

These run on the CPU ("the card" is whatever device the learner is on), which checks the
arithmetic and the bookkeeping. That a graphics card does the same is checked separately on
the card itself by ``tools/check_card_replay.py``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tmrl_speedrun import shared_learner  # noqa: E402
from tmrl_speedrun.card_replay import (  # noqa: E402
    FIELDS,
    CardReplayBuffer,
    join_card_batches,
    stored_rows,
)
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_league import SharedLearnerSpec  # noqa: E402
from tmrl_speedrun.lean_learner import LeanSACLearner  # noqa: E402
from tmrl_speedrun.replay import (  # noqa: E402
    ReplayBatch,
    ReplayBuffer,
    concatenate_replay_batches,
)
from tmrl_speedrun.reward import REWARD_COMPONENTS  # noqa: E402
from tmrl_speedrun.shared_learner import CHUNK_FIELDS, SharedLearner, add_chunk  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OBS = 189  # two frames and the rays, as the leagues with sight have
BATCH_FIELDS = (
    "observations", "actions", "rewards", "next_observations", "terminated", "truncated",
    "reward_components",
)  # fmt: skip


def _config() -> Any:
    config = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml")
    return dataclasses.replace(
        config,
        algorithm=dataclasses.replace(
            config.algorithm,
            hidden_sizes=(16, 16),
            device="cpu",
            warmup_steps=32,
            max_actor_step_kl=None,
        ),
    )


def _chunk(count: int, *, seed: int = 0, start: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pedals = rng.integers(4, size=count)
    index = np.arange(start, start + count)
    return {
        "observations": rng.normal(size=(count, OBS)).astype(np.float32),
        "next_observations": rng.normal(size=(count, OBS)).astype(np.float32),
        "actions": np.stack(
            [rng.uniform(-1, 1, size=count), np.isin(pedals, (1, 3)), np.isin(pedals, (2, 3))],
            axis=1,
        ).astype(np.float32),
        "rewards": index.astype(np.float32),
        "terminated": index % 50 == 49,
        "truncated": index % 70 == 69,
        "n_steps": (1 + index % 5).astype(np.uint8),
        "reward_components": rng.normal(size=(count, len(REWARD_COMPONENTS))).astype(np.float32),
    }


def _pair(capacity: int, **options: Any) -> tuple[ReplayBuffer, CardReplayBuffer]:
    return (
        ReplayBuffer(capacity, OBS, seed=11, **options),
        CardReplayBuffer(capacity, OBS, device="cpu", seed=11, **options),
    )


def _assert_same_batch(ram: ReplayBatch, card: ReplayBatch) -> None:
    for name in BATCH_FIELDS:
        ours, theirs = getattr(card, name), getattr(ram, name)
        assert isinstance(ours, torch.Tensor), name
        assert ours.numpy().dtype == theirs.dtype, name
        assert np.array_equal(ours.numpy(), theirs), name
    # The one column the learner checks with NumPy stays a NumPy array.
    assert isinstance(card.n_steps, np.ndarray) and card.n_steps.dtype == np.uint8
    assert np.array_equal(card.n_steps, ram.n_steps)


def _assert_same_rows(ram: Any, card: Any) -> None:
    assert (ram.size, ram.position, ram.total_inserted) == (
        card.size, card.position, card.total_inserted,
    )  # fmt: skip
    for name in FIELDS:
        ours, theirs = stored_rows(card, name), stored_rows(ram, name)
        assert ours.dtype == theirs.dtype and np.array_equal(ours, theirs), name


def _same(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def test_the_same_rows_and_seed_give_the_same_batches() -> None:
    ram, card = _pair(500)
    # Several chunks, written round the end of the ring more than once.
    for number, count in enumerate((170, 170, 170, 170, 300, 41)):
        chunk = _chunk(count, seed=number, start=1000 * number)
        assert add_chunk(ram, chunk) == add_chunk(card, chunk) == count
        _assert_same_rows(ram, card)
    assert card.size == 500 and card.total_inserted == 1021
    for size in (64, 1, 500, 64):
        _assert_same_batch(ram.sample(size), card.sample(size))
    assert card.allocated_bytes == ram.allocated_bytes
    with pytest.raises(ValueError, match="positive"):
        card.sample(0)
    with pytest.raises(ValueError, match="requested 501"):
        card.sample(501)
    with pytest.raises(KeyError):
        card.rows("weights")


def test_more_rows_than_the_ring_and_bad_rows_are_treated_alike() -> None:
    ram, card = _pair(50)
    for replay in (ram, card):
        replay.position, replay.size, replay.total_inserted = 45, 45, 45
    chunk = _chunk(70)
    assert add_chunk(ram, chunk) == add_chunk(card, chunk) == 50  # the newest 50 are kept
    assert (card.size, card.position, card.total_inserted) == (50, 45, 95)
    assert float(card.rewards[45]) == 20.0 and float(card.rewards[44]) == 69.0

    broken = {name: value.copy() for name, value in chunk.items()}
    broken["observations"][3, 0] = np.nan
    broken["rewards"][5] = np.inf
    broken["n_steps"][7] = 0
    ram, card = _pair(200)
    assert add_chunk(ram, broken) == add_chunk(card, broken) == 67
    _assert_same_rows(ram, card)
    _assert_same_batch(ram.sample(32), card.sample(32))
    with pytest.raises(ValueError, match="does not match"):
        add_chunk(card, dict(chunk, actions=chunk["actions"][:, :2]))
    assert add_chunk(card, {name: value[:0] for name, value in chunk.items()}) == 0
    _assert_same_rows(ram, card)


def test_half_size_storage_gives_the_same_batches_too() -> None:
    ram, card = _pair(300, storage_dtype="float16")
    assert card.observations.dtype == torch.float16
    chunk = _chunk(260, seed=4)
    assert add_chunk(ram, chunk) == add_chunk(card, chunk) == 260
    _assert_same_rows(ram, card)
    batch = card.sample(64)
    assert batch.observations.dtype == torch.float32  # handed over as ReplayBuffer does
    _assert_same_batch(ram.sample(64), batch)
    assert card.allocated_bytes == ram.allocated_bytes
    with pytest.raises(ValueError, match="float16 or float32"):
        CardReplayBuffer(10, OBS, device="cpu", storage_dtype="float64")
    with pytest.raises(ValueError, match="must be positive"):
        CardReplayBuffer(0, OBS, device="cpu")


def test_one_row_at_a_time_is_checked_as_the_ring_in_ram_checks_it() -> None:
    ram, card = _pair(5)
    rng = np.random.default_rng(2)
    components = {name: 0.25 * place for place, name in enumerate(REWARD_COMPONENTS)}
    for index in range(8):  # more than the ring holds
        row = (
            rng.normal(size=OBS).astype(np.float32), (0.5, 1.0, 0.0), float(index),
            rng.normal(size=OBS).astype(np.float32), index == 6, index == 3, components,
        )  # fmt: skip
        ram.add(*row, n_steps=1 + index % 5)
        card.add(*row, n_steps=1 + index % 5)
    _assert_same_rows(ram, card)
    _assert_same_batch(ram.sample(5), card.sample(5))

    good = np.zeros(OBS, dtype=np.float32)
    bad = good.copy()
    bad[4] = np.nan
    for replay in (ram, card):
        with pytest.raises(ValueError, match="non-finite observation"):
            replay.add(bad, (0.0, 1.0, 0.0), 1.0, good, False, False, components)
        with pytest.raises(ValueError, match="n_steps"):
            replay.add(good, (0.0, 1.0, 0.0), 1.0, good, False, False, components, n_steps=0)
        with pytest.raises(ValueError, match="schema mismatch"):
            replay.add(good, (0.0, 1.0, 0.0), 1.0, good, False, False, {"progress": 1.0})
    _assert_same_rows(ram, card)  # a refused row changes nothing


def test_rows_of_another_type_are_refused_before_anything_is_written() -> None:
    _ram, card = _pair(20)
    chunk = _chunk(10)
    assert add_chunk(card, chunk) == 10
    before = {name: stored_rows(card, name).copy() for name in FIELDS}
    rows = {name: chunk[name][:4] for name in FIELDS}
    rows["observations"] = rows["observations"].astype(np.float64)
    with pytest.raises(ValueError, match="another type or shape"):
        card.put_rows(np.arange(4), rows)
    for name in FIELDS:
        assert np.array_equal(stored_rows(card, name), before[name]), name


def test_joined_batches_match_the_ones_joined_in_ram() -> None:
    ram, card = _pair(400)
    ram_kept, card_kept = (
        ReplayBuffer(100, OBS, seed=12),
        CardReplayBuffer(100, OBS, device="cpu", seed=12),
    )
    chunk, kept = _chunk(400, seed=1), _chunk(90, seed=2, start=5000)
    for replay in (ram, card):
        add_chunk(replay, chunk)
    for replay in (ram_kept, card_kept):
        add_chunk(replay, kept)
    _assert_same_batch(
        concatenate_replay_batches(ram.sample(58), ram_kept.sample(6)),
        join_card_batches(card.sample(58), card_kept.sample(6)),
    )
    with pytest.raises(ValueError, match="at least one"):
        join_card_batches()


def test_a_learner_learns_exactly_the_same_from_either() -> None:
    config = _config()

    def learner() -> LeanSACLearner:
        return LeanSACLearner(OBS, config.algorithm, seed=7, policy_guard=config.policy_guard)

    from_ram, from_card = learner(), learner()
    ram, card = _pair(600)
    for number in range(3):
        chunk = _chunk(250, seed=number)
        add_chunk(ram, chunk)
        add_chunk(card, chunk)
    generator_a = torch.Generator(device="cpu").manual_seed(5)
    generator_b = torch.Generator(device="cpu").manual_seed(5)
    for _step in range(10):
        ram_metrics = from_ram.update(ram.sample(64), generator=generator_a)
        card_metrics = from_card.update(card.sample(64), generator=generator_b)
        assert dataclasses.asdict(ram_metrics) == dataclasses.asdict(card_metrics)
    # Bit for bit: the driver, both critics and their targets, and the temperature.
    assert _same(from_ram.actor.state_dict(), from_card.actor.state_dict())
    assert _same(from_ram.critic.state_dict(), from_card.critic.state_dict())
    assert _same(from_ram.target_critic.state_dict(), from_card.target_critic.state_dict())
    assert torch.equal(from_ram.log_alpha, from_card.log_alpha)
    # The critics-only update of a warm-up takes the same batches as well.
    ram_warm = from_ram.critic_only_update(ram.sample(64), generator=generator_a)
    card_warm = from_card.critic_only_update(card.sample(64), generator=generator_b)
    assert dataclasses.asdict(ram_warm) == dataclasses.asdict(card_warm)
    assert _same(from_ram.critic.state_dict(), from_card.critic.state_dict())


def _fed(learner: SharedLearner) -> SharedLearner:
    """A shared learner with rows in its ring and laps among its finished ones."""

    for number in range(3):
        learner.rows += add_chunk(learner.replay, _chunk(200, seed=number))
    assert learner.finished is not None
    add_chunk(learner.finished, _chunk(120, seed=9, start=7000))
    return learner


def test_a_shared_learner_learns_the_same_with_its_replay_on_the_card(tmp_path: Path) -> None:
    def make(name: str, **options: Any) -> SharedLearner:
        (tmp_path / name).mkdir()
        return SharedLearner(
            _config(), OBS, tmp_path / name, batch_size=64, capacity=500, lean_update=True,
            finished_capacity=150, **options,
        )  # fmt: skip

    ram, card = _fed(make("ram")), _fed(make("card", replay_on_card=True))
    assert not ram.replay_on_card and isinstance(ram.replay, ReplayBuffer)
    assert card.replay_on_card and isinstance(card.replay, CardReplayBuffer)
    assert isinstance(card.finished, CardReplayBuffer)
    assert card.replay.observations.device == card.learner.device
    assert ram.status(running=False)["replay_on_card"] is False
    assert card.status(running=False)["replay_on_card"] is True
    assert card.status(running=False)["finished_rows"] == 120

    generator_a = torch.Generator(device="cpu").manual_seed(5)
    generator_b = torch.Generator(device="cpu").manual_seed(5)
    for _step in range(8):
        ram_batch, card_batch = ram.sample(), card.sample()
        _assert_same_batch(ram_batch, card_batch)  # ring rows and finished rows together
        ram.learner.update(ram_batch, generator=generator_a)
        card.learner.update(card_batch, generator=generator_b)
    assert _same(ram.learner.actor.state_dict(), card.learner.actor.state_dict())
    assert _same(ram.learner.critic.state_dict(), card.learner.critic.state_dict())
    # Its own loop runs too: updates, the driver handed out, the status.
    done = 0
    while done < 3:
        done += card.train(0.01)
    assert card.updates == done and card.last_metrics is not None


def test_a_saved_replay_goes_back_onto_the_card_or_into_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def make(name: str, capacity: int = 500, **options: Any) -> SharedLearner:
        (tmp_path / name).mkdir()
        return SharedLearner(
            _config(), OBS, tmp_path / name, batch_size=64, capacity=capacity,
            finished_capacity=150, **options,
        )  # fmt: skip

    card = _fed(make("card", replay_on_card=True))
    done = 0
    while done < 4:
        done += card.train(0.01)
    cache = tmp_path / "cache"
    card.save(cache)
    saved = torch.load(card.root / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    files = {path.name for path in cache.iterdir()}
    assert {f"{name}.npy" for name in CHUNK_FIELDS} <= files
    assert {f"{shared_learner.FINISHED_PREFIX}{name}.npy" for name in CHUNK_FIELDS} <= files
    assert json.loads((cache / shared_learner.REPLAY_CACHE_META).read_text())["size"] == 500

    # Back onto a card in small pieces, and into RAM in one: the same rows in the same slots.
    monkeypatch.setattr(shared_learner, "CARD_LOAD_ROWS", 130)
    on_card = make("again-card", replay_on_card=True)
    in_ram = make("again-ram")
    assert on_card.restore(saved, cache) == (True, 500)
    assert in_ram.restore(saved, cache) == (True, 500)
    came_round = card.replay.position  # the saved ring had come round to here
    assert came_round == 100
    for restored in (on_card, in_ram):
        # Every row is back, in the order the rows came in (the ring's write position starts
        # again at the front after a restart, on a card as in RAM).
        for name in FIELDS:
            rows = card.replay.rows(name)
            in_order = np.concatenate((rows[came_round:], rows[:came_round]))
            assert np.array_equal(stored_rows(restored.replay, name), in_order)
            assert np.array_equal(stored_rows(restored.finished, name), card.finished.rows(name))
        assert restored.rows == card.rows == 600 and restored.updates == done
    _assert_same_rows(in_ram.replay, on_card.replay)
    _assert_same_rows(in_ram.finished, on_card.finished)
    _assert_same_batch(in_ram.sample(), on_card.sample())

    # A smaller ring keeps the newest rows either way.
    small_card = make("small-card", capacity=220, replay_on_card=True)
    small_ram = make("small-ram", capacity=220)
    assert small_card.restore(saved, cache) == small_ram.restore(saved, cache) == (True, 220)
    _assert_same_rows(small_ram.replay, small_card.replay)

    # And a replay saved from RAM loads onto a card.
    other = tmp_path / "cache-ram"
    in_ram.save(other)
    from_ram = torch.load(in_ram.root / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    onto = make("from-ram", replay_on_card=True)
    assert onto.restore(from_ram, other) == (True, 500)
    _assert_same_rows(in_ram.replay, onto.replay)

    # A champion's packaged rows seed a card replay as they seed one in RAM.
    package = ReplayBuffer(300, OBS, seed=1)
    add_chunk(package, _chunk(180, seed=6))
    seeded = make("seeded", replay_on_card=True)
    assert seeded.seed_replay(package.state_dict(include_data=True)) == 180
    assert np.array_equal(stored_rows(seeded.replay, "rewards"), package.rewards[:180])


def test_without_room_on_the_card_the_replay_stays_in_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[int] = []

    class NoRoom(CardReplayBuffer):
        def __init__(self, capacity: int, *args: Any, **kwargs: Any) -> None:
            built.append(capacity)
            if capacity < 400:  # the ring fits; the finished laps after it do not
                raise RuntimeError("CUDA out of memory. Tried to allocate 4.50 GiB\nmore text")
            super().__init__(capacity, *args, **kwargs)

    monkeypatch.setattr(shared_learner, "CardReplayBuffer", NoRoom)
    said: list[str] = []
    learner = SharedLearner(
        _config(), OBS, tmp_path, batch_size=64, capacity=500, finished_capacity=150,
        replay_on_card=True, log=said.append,
    )  # fmt: skip
    assert built == [500, 150]
    assert not learner.replay_on_card
    assert type(learner.replay) is ReplayBuffer and type(learner.finished) is ReplayBuffer
    assert learner.status(running=False)["replay_on_card"] is False
    assert len(said) == 1 and "keeping it in RAM" in said[0]
    assert (
        "CUDA out of memory. Tried to allocate 4.50 GiB" in said[0] and "more text" not in said[0]
    )
    _fed(learner)
    while learner.train(0.01) < 1:
        pass


def test_a_league_records_it_and_the_tools_pass_it_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = SharedLearnerSpec(replay_on_card=True)
    assert spec.to_json()["replay_on_card"] is True
    assert SharedLearnerSpec.from_json(spec.to_json()) == spec
    assert "replay_on_card" not in SharedLearnerSpec().to_json()  # older records stay as they were
    assert SharedLearnerSpec.from_json({"device": "cuda"}).replay_on_card is False

    found = importlib.util.spec_from_file_location(
        "train_forever_card", ROOT / "tools" / "train_forever.py"
    )
    assert found is not None and found.loader is not None
    tool = importlib.util.module_from_spec(found)
    sys.modules[found.name] = tool
    found.loader.exec_module(tool)
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    common = [
        "train", "--league-members", "4", "--backend", "tickgym", "--map", str(map_file),
        "--fresh", "--shared-learner", "cuda",
    ]  # fmt: skip
    parser = tool.build_parser()
    on = tool.create_league(
        runs / "on", parser.parse_args([*common, "--run-name", "on", "--learner-replay-on-card"])
    )
    off = tool.create_league(runs / "off", parser.parse_args([*common, "--run-name", "off"]))
    assert on.shared_learner is not None and on.shared_learner.replay_on_card
    assert off.shared_learner is not None and not off.shared_learner.replay_on_card
    assert "--replay-on-card" in tool.shared_learner_command(runs / "on", on, None, None)
    assert "--replay-on-card" not in tool.shared_learner_command(runs / "off", off, None, None)
