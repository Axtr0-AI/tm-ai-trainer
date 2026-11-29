"""tools/distill_driver.py on a fake simulator: the teacher's round, the student's rounds,
the files, the refusals, the whole DAgger loop with its resume and stop file, and the start
of a QR-SAC league from the student.

Ported from the dev copy runs/dev-distill. The download ships one track, TMRL-TRAIN, which
has no kill blocks: here it is read with two, so that the tests still see the track's blocks
reach the simulators. A league's name is checked against this copy's folders only (its WSL
cache is named after its whole folder in the download).

Small networks on the processor; the simulator is a stand-in and the lap check
(distill_compare.main) is stubbed."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import pickle
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tmrl_speedrun import distill, tickgym_environment, tracks  # noqa: E402
from tmrl_speedrun.algorithms.iqn import IQNLearner, IQNSettings, settings_in  # noqa: E402
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_training import _ActorDriver, _new_learner  # noqa: E402
from tmrl_speedrun.kill_blocks import kill_blocks_from_json  # noqa: E402
from tmrl_speedrun.safe_load import load_state  # noqa: E402
from tmrl_speedrun.shared_learner import SharedLearner, read_learner_state  # noqa: E402
from tmrl_speedrun.tickgym_environment import TickGymSettings  # noqa: E402
from tmrl_speedrun.tracks import apply_track  # noqa: E402
from tmrl_speedrun.types import Action  # noqa: E402
from tmrl_speedrun.wsl_replay_cache import wsl_replay_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WHOLE = 136 + 53  # the recipe's inputs and sight rays-v1's
CARS_RECIPE = "configs/iqn/cars-short-g995.toml"
RUN_RECIPE = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short-slow.toml"
TRACK = "tmrl-train"  # the one track the download ships
# Two kill blocks (Vacanza's, as the dev copy's tests had them on its track).
KILL_BLOCKS = [
    {"center": [852.0, 157.0, 888.2], "heading_deg": 90.0, "height_m": 14.0,
     "length_m": 40.0, "name": "Finish outside", "width_m": 24.0},
    {"center": [862.3, 187.4, 903.3], "heading_deg": 50.1, "height_m": 14.0,
     "length_m": 32.0, "name": "Middle outside", "width_m": 30.0},
]  # fmt: skip
RUN_BACKEND = {
    "kind": "tickgym", "map_path": "C:/maps/vacanza.Map.Gbx", "seed": 1,
    "steering": "live_gamepad_v1", "sight": "rays-v1",
}  # fmt: skip


def _load_tool() -> Any:
    found = importlib.util.spec_from_file_location(
        "distill_driver", ROOT / "tools" / "distill_driver.py"
    )
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    sys.modules[found.name] = module
    found.loader.exec_module(module)
    return module


tool = _load_tool()
compare = tool.compare
import polish_driver as polish  # noqa: E402  (on the path through the tool)


def test_this_copy_is_the_one_under_test() -> None:
    assert Path(distill.__file__).resolve().is_relative_to(ROOT / "src")
    assert Path(tool.__file__).resolve().is_relative_to(ROOT / "tools")
    assert Path(compare.__file__).resolve().is_relative_to(ROOT / "tools")


# --------------------------------------------------------------------------------------
# A fake simulator, an inline pool and a small world
# --------------------------------------------------------------------------------------


class FakeGym:
    """A simulator stand-in: what the car sees depends on where it is; its steering is
    rate-limited (so what is done differs from what is asked); it finishes 30 units on, or
    times out after 120 decisions; races can be saved and restored."""

    made: ClassVar[list[Any]] = []

    def __init__(self, config: Any, settings: Any, **options: Any) -> None:
        FakeGym.made.append((settings.sight, len(options["kill_blocks"])))
        self.saved = 0

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def _look(self) -> np.ndarray:
        key = [self.steps, int(self.distance * 1000), int((self.steer + 2.0) * 1000)]
        return np.random.default_rng(key).normal(size=WHOLE).astype(np.float32)

    def reset(self, **_options: Any) -> Any:
        self.steps, self.distance, self.clock, self.steer = 0, 0.0, 0, 0.0
        return SimpleNamespace(observation=self._look())

    def step(self, action: Action) -> Any:
        self.steer += max(-0.8, min(0.8, float(action.steering) - self.steer))
        gas, brake = float(action.throttle >= 0.5), float(action.brake >= 0.5)
        self.steps += 1
        self.clock += 50
        self.distance += 0.5 + 0.5 * gas - 0.2 * brake + 0.05 * abs(self.steer)
        finished = self.distance >= 30.0
        return SimpleNamespace(
            observation=self._look(),
            terminated=finished,
            truncated=not finished and self.steps >= 120,
            reason="finish" if finished else "timeout",
            frame=SimpleNamespace(race_time_ms=self.clock),
            info={"progress_fraction": min(1.0, self.distance / 30.0)},
            executed_action=Action(self.steer, gas, brake),
        )

    def save_point(self, last: Any) -> Any:
        self.saved += 1
        state = (self.steps, self.distance, self.clock, self.steer)
        return {"state": state, "observation": np.array(last.observation)}

    def restore_point(self, point: Any) -> Any:
        self.steps, self.distance, self.clock, self.steer = point["state"]
        return SimpleNamespace(observation=np.array(point["observation"]))

    def discard_point(self, _point: Any) -> None:
        pass


class InlinePool:
    """``multiprocessing``'s pool, run here; each job must still travel as the real one."""

    def __init__(self, _workers: int) -> None:
        pass

    def __enter__(self) -> InlinePool:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def map(self, function: Any, jobs: list[Any]) -> list[Any]:
        def travel(value: Any) -> Any:
            return pickle.loads(pickle.dumps(value))

        return [travel(function(travel(job))) for job in jobs]


def _tiny_iqn() -> IQNSettings:
    return IQNSettings(
        torso_sizes=(32, 32), embedding_dim=16, head_hidden=32, batch_size=32,
        memory_schedule=((0, 400, 64),), samples_per_row=0.0, lr_schedule=((0, 1e-3),),
        publish_every_updates=5, mini_race_steps=0,
    )  # fmt: skip


def _league(folder: Path, config: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    record = {"backend": RUN_BACKEND, "config": config, "track": TRACK}
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


@dataclasses.dataclass
class World:
    tmp: Path
    run: Path
    recipe: Path
    fixed: Path
    teacher: Path
    critics: Path
    distill: Path
    forever: Path
    other: Path
    cache: Path

    def config(self, recipe: Path | None = None) -> Any:
        return apply_track(
            load_config(recipe or self.recipe), tracks.read_track(ROOT / "tracks", TRACK)
        )

    def folder(self, name: str = "t") -> Path:
        return self.distill / name


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.chdir(ROOT)
    threads = torch.get_num_threads()
    text = (ROOT / RUN_RECIPE).read_text(encoding="utf-8")
    assert "hidden_sizes = [256, 256]" in text
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    recipe = recipes / "tiny.toml"
    recipe.write_text(text.replace("hidden_sizes = [256, 256]", "hidden_sizes = [24, 24]"), "utf-8")
    fixed = recipes / "tiny-fixed.toml"
    fixed.write_text(
        recipe.read_text(encoding="utf-8") + '\n[temperature_control]\nmode = "fixed_source_v1"\n',
        "utf-8",
    )
    run = _league(tmp_path / "copy" / "runs" / "forever" / "q-run", str(recipe))
    # The teacher: an IQN league's board, with that league's record next to it.
    learner = IQNLearner(WHOLE, _tiny_iqn(), seed=11)
    generator = torch.Generator().manual_seed(12)
    with torch.no_grad():
        for parameter in learner.actor.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.2)
    teacher = _league(tmp_path / "iqn" / "q-iqn", CARS_RECIPE) / "league-best.pt"
    torch.save({"learner": learner.state_dict(), "record": {"time_ms": 1.0}}, teacher)
    # A QR-SAC league's trained learner: its critics and temperature.
    qrsac = _new_learner(load_config(recipe), WHOLE)
    critics = tmp_path / "clean" / "learner-state.pt"
    critics.parent.mkdir()
    torch.save({
        "actor": qrsac.actor.state_dict(), "critic": qrsac.critic.state_dict(),
        "target_critic": qrsac.target_critic.state_dict(), "log_alpha": -8.5,
        "observation_dim": WHOLE, "updates": 50, "rows": 5000,
    }, critics)  # fmt: skip
    other = tmp_path / "other-copy" / "runs" / "forever"
    other.mkdir(parents=True)
    cache = tmp_path / "wsl-home" / "tmrl-runs" / "shared-learner"
    cache.mkdir(parents=True)
    here = World(
        tmp=tmp_path, run=run, recipe=recipe, fixed=fixed, teacher=teacher, critics=critics,
        distill=tmp_path / "distill", forever=tmp_path / "forever", other=other, cache=cache,
    )  # fmt: skip
    # The track as every reader reads it (they take read_track from the module when they
    # run): the download's TMRL-TRAIN, with two kill blocks.
    original = tracks.read_track
    blocks = kill_blocks_from_json(KILL_BLOCKS)

    def read_track(root: Path, track_id: str) -> Any:
        track = original(root, track_id)
        return dataclasses.replace(track, kill_blocks=blocks) if track_id == TRACK else track

    monkeypatch.setattr(tracks, "read_track", read_track)
    monkeypatch.setattr(tool, "DISTILL_ROOT", here.distill)
    monkeypatch.setattr(tool, "FOREVER_ROOT", here.forever)
    monkeypatch.setattr(tool, "wsl_cache_roots", lambda: ([here.cache], None))
    monkeypatch.setattr(tool, "MIN_FREE_BYTES", 0)
    monkeypatch.setattr(tickgym_environment, "TickGymEnvironment", FakeGym)
    monkeypatch.setattr(
        tool,
        "multiprocessing",
        SimpleNamespace(get_context=lambda _kind: SimpleNamespace(Pool=InlinePool)),
    )
    FakeGym.made = []
    yield here
    torch.set_num_threads(threads)


def _first_round(world: World, *extra: str) -> Path:
    assert tool.main([
        "collect", "--name", "t", "--run", str(world.run), "--teacher", str(world.teacher),
        "--critics-from", str(world.critics), "--teacher-laps", "10", "--workers", "2",
        "--teacher-epsilon", "0.2", *extra,
    ]) == 0  # fmt: skip
    return world.folder()


def _train(world: World, *extra: str) -> None:
    assert tool.main([
        "train", "--name", "t", "--threads", "1", "--steps", "60", "--batch", "64", *extra
    ]) == 0  # fmt: skip


def _teacher(world: World) -> Any:
    plan = json.loads((world.folder() / tool.PLAN_FILE).read_text(encoding="utf-8"))
    settings = IQNSettings.from_json(plan["teacher"]["build"]["settings"])
    return compare.iqn_driver(
        compare.actor_state(world.folder() / tool.TEACHER_FILE), settings, take=WHOLE, seen=WHOLE
    ).learner


def _student(world: World, number: int) -> Any:
    actor = _new_learner(world.config(), WHOLE).actor
    actor.load_state_dict(compare.actor_state(world.folder() / f"student-{number}.pt"))
    actor.eval()
    return actor


# --------------------------------------------------------------------------------------
# 7. Round 0: the teacher's own laps
# --------------------------------------------------------------------------------------


def test_round_zero_is_the_teachers_own_laps_labelled(world: World) -> None:
    folder = _first_round(world)
    plan = json.loads((folder / tool.PLAN_FILE).read_text(encoding="utf-8"))
    assert plan["teacher"]["sha256"] == distill.sha256_file(world.teacher)
    assert distill.sha256_file(folder / tool.TEACHER_FILE) == plan["teacher"]["sha256"]
    assert plan["critics"]["updates"] == 50 and plan["critics"]["log_alpha"] == -8.5
    assert plan["observation_dim"] == WHOLE
    record = json.loads((folder / "round-00.json").read_text(encoding="utf-8"))
    kinds = [row["kind"] for row in record["laps"]]
    assert kinds == [tool.TEACHER_GREEDY] + [tool.TEACHER_EXPLORE] * 10
    data = distill.load_round(folder / "round-00.npz")
    assert data["obs"].shape[1] == WHOLE and data["q"].shape[1] == 12
    teacher = _teacher(world)
    # Every label is the teacher's batched greedy choice on the state the car saw.
    q, labels = distill.label_states(teacher.actor, data["obs"])
    assert np.array_equal(labels, data["label"].astype(np.int64))
    # The same numbers up to float rounding: the cars label in their own batches, here all
    # at once, and on some processors (Linux builds of PyTorch) that moves the last digits.
    assert np.allclose(q, data["q"], rtol=1e-4, atol=1e-5)
    for row in record["laps"]:
        mask = data["lap"] == row["lap"]
        assert mask.sum() == row["decisions"] > 0
        assert data["step"][mask].tolist() == list(range(row["decisions"]))
        # Every command recorded is the one the teacher returned: driven again on the same
        # states with the lap's own seed, the teacher asks for exactly the same.
        if row["kind"] == tool.TEACHER_GREEDY:
            again = [teacher.act(obs, deterministic=True) for obs in data["obs"][mask]]
        else:
            teacher.set_exploration(plan["teacher_exploration"])
            tool.reseed_teacher(teacher, row["seed"])
            again = [teacher.act(obs, deterministic=False) for obs in data["obs"][mask]]
        assert np.array_equal(np.asarray(again), data["requested"][mask])
        # A race time only for a finished race from the standard start.
        assert (row["race_ms"] is not None) == row["finished"]
    # The greedy lap's labels are the teacher's own choices there (near-ties aside).
    greedy = data["lap"] == 0
    report = distill.label_mismatch(
        teacher.actions, data["q"][greedy], data["label"][greedy], data["requested"][greedy]
    )
    assert report["differ_beyond_ties"] == 0 and report["not_exact_actions"] == 0
    # The exploring laps did take some of IQN's own random moves, which are not labels.
    explore = data["lap"] > 0
    own, _exact = teacher.actions.index_of(data["requested"][explore])
    assert np.sum(own != data["label"][explore]) > 0
    # What the car did is recorded apart: the fake's steering is rate-limited.
    assert not np.array_equal(data["executed"], data["requested"])
    # One simulator per worker, with the run's sight and the track's kill blocks.
    assert FakeGym.made == [("rays-v1", 2), ("rays-v1", 2)]
    summary = record["summary"][tool.TEACHER_EXPLORE]
    assert summary["races"] == 10 and set(summary["steering"]) >= {"level_126", "straight"}
    # The steering levels are what reached the game (after the rate limit, as a league's
    # best-lap-inputs.txt has them); what the network asked for is reported apart.
    assert summary["steering"] == distill.steering_levels(
        data["executed"][explore, 0], "live_gamepad_v1"
    )
    assert summary["steering_requested"] == distill.steering_levels(
        data["requested"][explore, 0], "live_gamepad_v1"
    )
    assert summary["steering"] != summary["steering_requested"]
    assert record["student_lock"] is None  # the teacher's round
    lines = [json.loads(line) for line in (folder / tool.LOG_FILE).read_text("utf-8").splitlines()]
    assert [line["step"] for line in lines] == ["plan", "collect"]


# --------------------------------------------------------------------------------------
# 8. Round 1: the student's own laps; 5. the student's file
# --------------------------------------------------------------------------------------


def test_a_student_round_is_the_students_own_driving(world: World) -> None:
    folder = _first_round(world)
    _train(world)
    student_path = folder / "student-1.pt"
    saved = load_state(student_path)
    assert saved["kind"] == distill.STUDENT_KIND and saved["observation_dim"] == WHOLE
    numbers = saved["distill"]
    assert numbers["rounds"] == [0] and numbers["spread_mode"] == "formula"
    assert numbers["teacher_sha256"] == distill.sha256_file(world.teacher)
    assert numbers["held_out"]["states"] > 0  # lap 9 of round 0
    # The spread is one constant: the recipe's target less the pedals' entropy less a
    # Gaussian's 0.5 ln(2 pi e), and QR-SAC's own estimate of the entropy is recorded.
    expected, _held = distill.spread_for(-2.0, numbers["pedal_entropy"])
    assert numbers["log_std"] == pytest.approx(expected)
    actor = _student(world, 1)
    assert float(actor.steering_head.bias[1].detach()) == pytest.approx(expected, abs=1e-6)
    assert torch.count_nonzero(actor.steering_head.weight[1]) == 0
    assert set(numbers["realized_entropy"]) == {"total", "steering", "pedal"}
    # Fitted with the plan's pre-tanh hold, and where its full-lock mean sits is reported.
    assert numbers["hold_weight"] == distill.HOLD_WEIGHT and numbers["hold_loss"] >= 0
    assert numbers["lock"]["goal_mean"] == pytest.approx(distill.lock_edge())
    assert numbers["lock"]["states"] > 0 and "p50" in numbers["lock"]["abs_mean"]
    assert tool.main([
        "collect", "--name", "t", "--student-laps", "6", "--point-share", "0.5",
        "--point-first", "4", "--point-every", "6", "--point-decisions", "5", "--workers", "2",
    ]) == 0  # fmt: skip
    record = json.loads((folder / "round-01.json").read_text(encoding="utf-8"))
    kinds = [row["kind"] for row in record["laps"]]
    # One deterministic lap, then --student-laps 6 sampled races (half of them segments).
    assert kinds == [tool.STUDENT_TEST] + [tool.STUDENT_TRAIN] * 3 + [tool.STUDENT_POINT] * 3
    data = distill.load_round(folder / "round-01.npz")
    # Where the student's steering mean sits on the states the teacher labels full lock.
    lock = record["student_lock"]
    targets = distill.action_targets(_teacher(world).actions)
    assert lock == json.loads(json.dumps(distill.lock_report(
        actor, data["obs"], data["label"], targets, "live_gamepad_v1"
    )))  # fmt: skip
    first = distill.load_round(folder / "round-00.npz")
    teacher_lap = first["obs"][first["lap"] == 0]
    for row in record["laps"]:
        mask = data["lap"] == row["lap"]
        obs, requested = data["obs"][mask], data["requested"][mask]
        generator = None
        if row["kind"] != tool.STUDENT_TEST:
            generator = torch.Generator().manual_seed(row["seed"])
        with torch.inference_mode():
            again = [
                actor.sample(
                    torch.as_tensor(state).unsqueeze(0),
                    deterministic=row["kind"] == tool.STUDENT_TEST,
                    generator=generator,
                )[0][0].numpy()
                for state in obs
            ]
        # The student's own deterministic choice or its own seeded sampling, untouched.
        assert np.array_equal(np.asarray(again), requested), row["kind"]
        if row["kind"] == tool.STUDENT_POINT:
            # Driven on from a saved point of the teacher's greedy lap, never timed.
            assert row["race_ms"] is None and 0 < row["decisions"] <= 5
            assert row["point"] >= 4 and (row["point"] - 4) % 6 == 0
            assert data["step"][mask][0] == row["point"]
            assert np.array_equal(obs[0], teacher_lap[row["point"]])
        else:
            assert row["point"] is None and data["step"][mask][0] == 0
            assert (row["race_ms"] is not None) == row["finished"]
    # 5. The student is a QR-SAC driver to every other tool.
    assert not compare.is_iqn(saved) and settings_in(saved) is None
    plans, notes = compare.plan_drivers(
        {"b": student_path}, {}, str(world.recipe), RUN_BACKEND, TRACK
    )
    assert plans["b"]["kind"] == "qrsac" and notes == []
    backend = TickGymSettings(map_path=Path("vacanza.Map.Gbx"), sight="rays-v1")
    driver = compare.build_driver(plans["b"], world.config(), backend)
    for state in teacher_lap[:10]:
        assert driver.act(state) == _ActorDriver(actor).act(state)
    polish.refuse_iqn_driver(student_path)
    with pytest.raises(SystemExit, match="IQN driver"):
        polish.refuse_iqn_driver(world.teacher)
    _setup, _scale, source, about = polish.load_setup(
        SimpleNamespace(run=str(world.run), driver=str(student_path)), "steer"
    )
    assert source == student_path and about["observation_dim"] == WHOLE
    assert about["hybrid_mode_distribution"] == "joint_residual_v1"


def test_check_reports_agreement_on_the_students_own_states(world: World) -> None:
    folder = _first_round(world)
    _train(world)
    assert tool.main(["check", "--name", "t", "--no-laps"]) == 0
    report = json.loads((folder / "check-1.json").read_text(encoding="utf-8"))
    assert report["own"] is None  # round 1 not driven yet
    assert report["held_out"]["states"] > 0 and report["laps"] is None
    assert report["teacher_label_mismatch"]["differ_beyond_ties"] == 0
    assert report["lock"]["on"] == "held-out laps" and "abs_mean" in report["lock"]
    assert tool.main(["collect", "--name", "t", "--student-laps", "4", "--workers", "2"]) == 0
    (folder / "check-1.json").unlink()
    assert tool.main(["check", "--name", "t", "--student", "1", "--no-laps"]) == 0
    report = json.loads((folder / "check-1.json").read_text(encoding="utf-8"))
    own = report["own"]
    data = distill.load_round(folder / "round-01.npz")
    assert own["states"] == len(data["obs"])
    assert 0.0 <= own["joint"] <= min(own["steer_bin"], own["pedal"]) <= 1.0
    assert report["lock"]["on"] == "its own states (round 1)"
    steering = distill.action_targets(_teacher(world).actions).steering
    assert report["lock"]["states"] == int(np.sum(np.abs(steering[data["label"]]) == 1.0))
    assert report["own_steering"]["decisions"] == len(data["obs"])


# --------------------------------------------------------------------------------------
# 9. Refusals
# --------------------------------------------------------------------------------------


def test_only_an_iqn_driver_can_teach_and_only_trained_critics_start(world: World) -> None:
    for name, content in (("inputs.txt", b"0-100 press up\n"), ("ghost.Replay.Gbx", b"GBX\x06")):
        path = world.tmp / name
        path.write_bytes(content)
        with pytest.raises(SystemExit, match="not a saved driver"):
            tool.main(["collect", "--name", "x", "--run", str(world.run), "--teacher", str(path),
                       "--critics-from", str(world.critics)])  # fmt: skip
    with pytest.raises(SystemExit, match="not an IQN driver"):
        tool.main(["collect", "--name", "x", "--run", str(world.run), "--teacher",
                   str(world.critics), "--critics-from", str(world.critics)])  # fmt: skip
    with pytest.raises(SystemExit, match="IQN learner's file"):
        tool.main(["collect", "--name", "x", "--run", str(world.run), "--teacher",
                   str(world.teacher), "--critics-from", str(world.teacher)])  # fmt: skip
    untrained = world.tmp / "untrained.pt"
    state = load_state(world.critics)
    torch.save({**state, "updates": 0}, untrained)
    with pytest.raises(SystemExit, match="have not learned"):
        tool.main(["collect", "--name", "x", "--run", str(world.run), "--teacher",
                   str(world.teacher), "--critics-from", str(untrained)])  # fmt: skip
    with pytest.raises(SystemExit, match="needs --critics-from"):
        tool.main(["collect", "--name", "x", "--run", str(world.run), "--teacher",
                   str(world.teacher)])  # fmt: skip
    assert not (world.distill / "x").exists()


def test_a_changed_teacher_is_refused(world: World) -> None:
    folder = _first_round(world)
    other = world.tmp / "other.pt"
    learner = IQNLearner(WHOLE, _tiny_iqn(), seed=99)
    torch.save({"learner": learner.state_dict()}, other)
    with pytest.raises(SystemExit, match="another file"):
        tool.main(["collect", "--name", "t", "--teacher", str(other)])
    with (folder / tool.TEACHER_FILE).open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(SystemExit, match="not the teacher this distillation began with"):
        _train(world)
    assert not (folder / "student-1.pt").exists()


def test_a_resumed_run_keeps_round_zeros_settings(world: World) -> None:
    folder = _first_round(world)
    plan = json.loads((folder / tool.PLAN_FILE).read_text(encoding="utf-8"))
    assert plan["seed"] == tool.DEFAULT_SEED and plan["hold_weight"] == distill.HOLD_WEIGHT
    assert plan["teacher_exploration"] == {
        "epsilon": 0.2, "epsilon_boltzmann": tool.TEACHER_BOLTZMANN,
        "tau_boltzmann": tool.TEACHER_TAU,
    }  # fmt: skip
    other_run = _league(world.tmp / "copy2" / "runs" / "forever" / "q-run2", str(world.recipe))
    other_critics = world.tmp / "other-critics.pt"
    torch.save({**load_state(world.critics), "updates": 51}, other_critics)
    base = ["collect", "--name", "t", "--student-laps", "2", "--workers", "1"]
    for extra, words in (
        (["--seed", "5"], "--seed 5"),
        (["--teacher-epsilon", "0.03"], "--teacher-epsilon 0.03"),
        (["--teacher-tau", "0.5"], "--teacher-tau 0.5"),
        (["--teacher-boltzmann", "0.5"], "--teacher-boltzmann 0.5"),
        (["--run", str(other_run)], "--run"),
        (["--critics-from", str(other_critics)], "--critics-from"),
    ):
        with pytest.raises(SystemExit, match="other round-0 settings") as caught:
            tool.main([*base, *extra])
        assert words in str(caught.value)
    # The same settings given again, or none, go on as planned (round 1 needs a student).
    _train(world)
    assert tool.main([
        *base, "--seed", "1", "--teacher-epsilon", "0.2", "--run", str(world.run),
        "--critics-from", str(world.critics), "--teacher", str(world.teacher),
    ]) == 0  # fmt: skip
    assert (folder / "round-01.npz").is_file()


# --------------------------------------------------------------------------------------
# 10. The whole loop
# --------------------------------------------------------------------------------------


def _fake_laps(calls: list[list[str]], league_misses: tuple[int, ...] = ()) -> Any:
    """distill_compare.main as a stub: student-1 finishes every start 40 ms behind the
    teacher, student-2 is 5 ms behind but misses one check start, student-3 30 ms behind.
    On the league's test starts (from 0) every student finishes, except those named in
    ``league_misses``, which miss start 3."""

    def main(argv: list[str]) -> int:
        calls.append(list(argv))
        option = {argv[index]: argv[index + 1] for index in range(len(argv) - 1)
                  if argv[index].startswith("--")}  # fmt: skip
        first, count = int(option["--first"]), int(option["--starts"])
        number = int(Path(option["--b"]).stem.split("-")[1])
        starts = list(range(first, first + count))
        behind = {1: 40, 2: 5, 3: 30}[number]
        teacher = {str(s): 16_000 + s for s in starts}
        student = {str(s): 16_000 + s + behind for s in starts}
        if first == 0:
            if number in league_misses:
                student["3"] = None
        elif number == 2:
            student[str(starts[0])] = None
        Path(option["--json"]).write_text(
            json.dumps({"starts": starts, "times": {"a": teacher, "b": student}}), "utf-8"
        )
        return 0

    return main


def _dagger(world: World, rounds: int, *extra: str) -> int:
    return int(tool.main([
        "dagger", "--name", "t", "--run", str(world.run), "--teacher", str(world.teacher),
        "--critics-from", str(world.critics), "--rounds", str(rounds), "--teacher-laps", "10",
        "--student-laps", "4", "--workers", "2", "--threads", "1", "--steps", "40",
        "--batch", "64", "--laps-from", "1", "--min-gain", "0", "--check-starts", "4", *extra,
    ]))  # fmt: skip


def test_dagger_after_no_laps_times_the_students_it_did_not_time(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(compare, "main", _fake_laps(calls))
    assert _dagger(world, 2, "--no-laps") == 0
    folder = world.folder()
    assert calls == [] and not (folder / tool.BEST_FILE).exists()
    for number in (1, 2):
        report = json.loads((folder / f"check-{number}.json").read_text(encoding="utf-8"))
        assert report["laps"] is None
    # Resumed with laps: the checks made without them are timed now, not taken as done.
    assert _dagger(world, 2) == 0
    assert len(calls) == 4
    for number in (1, 2):
        report = json.loads((folder / f"check-{number}.json").read_text(encoding="utf-8"))
        assert report["laps"] and report["context"]["starts"] == 4
    best = json.loads((folder / tool.BEST_RECORD).read_text(encoding="utf-8"))
    assert best["student"] == 1
    # And a further rerun redoes nothing.
    assert _dagger(world, 2) == 0
    assert len(calls) == 4


def test_dagger_picks_the_best_student_resumes_and_stops(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(compare, "main", _fake_laps(calls))
    assert _dagger(world, 2) == 0
    folder = world.folder()
    for name in ("round-00.npz", "round-01.npz", "round-02.npz", "student-1.pt",
                 "student-2.pt", "check-1.json", "check-2.json", tool.BEST_FILE):  # fmt: skip
        assert (folder / name).is_file(), name
    # Against the ORIGINAL teacher file: real laps on the starts kept for choosing, then
    # the league's own 16 test starts (delayed, as the league tests).
    assert len(calls) == 4
    for argv in calls:
        assert argv[argv.index("--a") + 1] == str(world.teacher)
    for argv in calls[0::2]:
        assert argv[argv.index("--first") + 1] == "164" and "--nudged" in argv
    for argv in calls[1::2]:
        assert argv[argv.index("--first") + 1] == "0" and "--nudged" not in argv
        assert argv[argv.index("--starts") + 1] == str(tool.LEAGUE_TEST_STARTS) == "16"
    # Both pass the gate; then the most starts finished, then the smallest difference:
    # student-1 (all, +0.040 s) beats student-2 (one missed, +0.005 s).
    best = json.loads((folder / tool.BEST_RECORD).read_text(encoding="utf-8"))
    assert best["student"] == 1
    assert best["laps"]["difference_s"] == pytest.approx(0.040)
    assert best["laps"]["league"]["student_finished"] == 16
    assert best["gate"] == {"passed": True, "why_not": []}
    assert best["sha256"] == distill.sha256_file(folder / "student-1.pt")
    assert (folder / tool.BEST_FILE).read_bytes() == (folder / "student-1.pt").read_bytes()
    second = json.loads((folder / "check-2.json").read_text(encoding="utf-8"))
    assert second["laps"]["student_finished"] == 3 and second["gate"]["passed"]
    assert (folder / "check-2-league.json").is_file()
    # A rerun redoes nothing.
    stamps = {path.name: path.stat().st_mtime_ns for path in folder.iterdir()
              if path.suffix in (".npz", ".pt") or path.name.startswith("check-")}  # fmt: skip
    assert _dagger(world, 2) == 0
    assert len(calls) == 4
    for path in folder.iterdir():
        if path.name in stamps and path.name != tool.BEST_FILE:
            assert path.stat().st_mtime_ns == stamps[path.name], path.name
    # More rounds go on from there; a stop file stops between steps.
    original = tool.collect_round

    def collect_then_stop(folder_: Path, plan: Any, number: int, args: Any) -> Any:
        result = original(folder_, plan, number, args)
        (folder_ / tool.STOP_FILE).write_text("stop", encoding="utf-8")
        return result

    monkeypatch.setattr(tool, "collect_round", collect_then_stop)
    assert _dagger(world, 4) == 0
    assert (folder / "student-3.pt").is_file() and (folder / "round-03.npz").is_file()
    assert not (folder / "check-3.json").exists() and not (folder / "student-4.pt").exists()
    monkeypatch.setattr(tool, "collect_round", original)
    assert _dagger(world, 3) == 0  # the stop file of the last call is cleared at the start
    assert (folder / "check-3.json").is_file() and not (folder / "student-4.pt").exists()
    best = json.loads((folder / tool.BEST_RECORD).read_text(encoding="utf-8"))
    assert best["student"] == 3  # all finished, 0.030 s behind
    lines = (folder / tool.LOG_FILE).read_text(encoding="utf-8").splitlines()
    steps = [json.loads(line)["step"] for line in lines]
    assert steps.count("collect") == 4 and steps.count("train") == 3 and steps.count("check") == 3


def _league_numbers(student: int = 16, teacher: int = 16) -> dict[str, Any]:
    return {"starts": 16, "first": 0, "teacher_finished": teacher, "student_finished": student}


def test_the_gate_compares_with_the_teacher_on_the_same_starts() -> None:
    numbers = {"starts": 32, "teacher_finished": 31, "student_finished": 30,
               "difference_s": 0.049, "league": _league_numbers()}  # fmt: skip
    assert tool.gate(numbers)["passed"]
    assert not tool.gate({**numbers, "student_finished": 29})["passed"]
    assert not tool.gate({**numbers, "difference_s": 0.051})["passed"]
    assert not tool.gate({**numbers, "difference_s": None})["passed"]
    # On the league's own test starts it must finish every one: frozen through the critic
    # warm-up, a student that misses one is never promoted.
    missed = tool.gate({**numbers, "league": _league_numbers(student=15)})
    assert not missed["passed"] and "1 of the league's 16 test starts" in missed["why_not"][0]
    assert not tool.gate({**numbers, "league": _league_numbers(student=15, teacher=15)})["passed"]
    without = tool.gate({key: value for key, value in numbers.items() if key != "league"})
    assert not without["passed"] and "league's own test starts" in without["why_not"][0]
    laps = {"starts": [5, 6, 7], "times": {"a": {"5": 1000, "6": 2000, "7": None},
                                           "b": {"5": 1100, "6": 1900, "7": 3000}}}  # fmt: skip
    found = tool.lap_numbers(laps)
    assert found["teacher_finished"] == 2 and found["student_finished"] == 3
    assert found["both_finished"] == 2 and found["difference_s"] == pytest.approx(0.0)


# A plan with no track or map file: enough for what a check is made under.
_BARE_PLAN = {"teacher": {"sha256": "t" * 64}, "run": "r", "track": None, "backend": {}}


def _write_check(folder: Path, number: int, laps: dict[str, Any], **context: Any) -> None:
    path = folder / f"student-{number}.pt"
    path.write_bytes(f"student {number}".encode())
    made = {**tool.check_context(_BARE_PLAN, starts=32, nudged=True), **context}
    report = {"student": number, "sha256": distill.sha256_file(path), "laps": laps,
              "gate": tool.gate(laps), "context": made}  # fmt: skip
    distill.write_json(folder / f"check-{number}.json", report)


def test_a_student_that_passes_the_gate_is_chosen_first(tmp_path: Path) -> None:
    """The review's case: A finishes 32 of 32 but is 0.080 s slower (not passed); B misses
    one start as the teacher does and is 0.010 s slower (passed). B is the best."""

    laps = {"starts": 32, "first": 164, "teacher_finished": 31, "both_finished": 31,
            "difference_error_s": 0.01, "league": _league_numbers()}  # fmt: skip
    _write_check(tmp_path, 1, {**laps, "student_finished": 32, "difference_s": 0.080})
    _write_check(tmp_path, 2, {**laps, "student_finished": 31, "difference_s": 0.010})
    # A league-start race file and a lap file are never taken for a student's check.
    (tmp_path / "check-2-laps.json").write_text("{}", encoding="utf-8")
    (tmp_path / "check-2-league.json").write_text("{}", encoding="utf-8")
    best = tool.pick_best(tmp_path, _BARE_PLAN)
    assert best is not None and best["student"] == 2 and best["gate"]["passed"]
    assert (tmp_path / tool.BEST_FILE).read_bytes() == b"student 2"
    assert tool.student_gate(tmp_path, tmp_path / tool.BEST_FILE, _BARE_PLAN)["student"] == 2
    # A pass that no longer holds (the line or a block changed since, or delayed starts)
    # is not chosen over one that does, however good its numbers: seed-league refuses it.
    best_laps = {**laps, "student_finished": 32, "difference_s": -0.050}
    _write_check(tmp_path, 3, best_laps, track_record_sha256="0" * 64)
    _write_check(tmp_path, 4, best_laps, nudged=False)
    assert tool.gate(best_laps)["passed"]
    best = tool.pick_best(tmp_path, _BARE_PLAN)
    assert best["student"] == 2
    (tmp_path / "check-3.json").unlink()
    (tmp_path / "check-4.json").unlink()
    # With none passing, the most finished is still copied (seed-league refuses it then).
    _write_check(tmp_path, 2, {**laps, "student_finished": 29, "difference_s": 0.010})
    best = tool.pick_best(tmp_path, _BARE_PLAN)
    assert best["student"] == 1 and not best["gate"]["passed"]
    verdict = tool.student_gate(tmp_path, tmp_path / tool.BEST_FILE, _BARE_PLAN)
    assert verdict["student"] == 1 and not tool.gate_passed(verdict)
    other = tmp_path / "elsewhere.pt"
    other.write_bytes(b"never checked")
    assert tool.student_gate(tmp_path, other, _BARE_PLAN)["gate"] is None


# --------------------------------------------------------------------------------------
# 6. Starting a league from the student
# --------------------------------------------------------------------------------------


def test_seed_league_writes_a_start_the_leagues_learner_takes(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    folder = _first_round(world)
    _train(world)
    student = folder / "student-1.pt"
    with pytest.raises(SystemExit, match="student file not found"):
        tool.main(["seed-league", "--name", "t", "--league", "q-new"])  # no student-best yet
    seed = ["seed-league", "--name", "t", "--league", "q-new", "--student", str(student),
            "--recipe", str(world.fixed), "--critic-warmup", "300"]  # fmt: skip
    # Never timed: refused, unless the gate is set aside on purpose.
    with pytest.raises(SystemExit, match="has not passed the gate"):
        tool.main(seed)
    assert not (world.forever / "q-new").exists()
    # Its check passed the gate (found by the file's SHA-256), under the plan as it is now.
    plan = json.loads((folder / tool.PLAN_FILE).read_text(encoding="utf-8"))
    laps = {"starts": 32, "first": 164, "teacher_finished": 31, "student_finished": 31,
            "difference_s": 0.01, "league": _league_numbers()}  # fmt: skip
    distill.write_json(folder / "check-1.json", {
        "student": 1, "sha256": distill.sha256_file(student), "laps": laps,
        "gate": tool.gate(laps), "context": tool.check_context(plan, starts=32, nudged=True),
    })  # fmt: skip
    capsys.readouterr()
    assert tool.main(seed) == 0
    printed = capsys.readouterr().out
    command = next(line for line in printed.splitlines() if "train_forever.py train" in line)
    # Quoted where the path has a space (as on this Windows PC), as it is elsewhere.
    fixed = f'"{world.fixed}"' if " " in str(world.fixed) else str(world.fixed)
    assert f"--league-config {fixed}" in command
    assert "--learner-critic-warmup 300" in command and "--run-name q-new" in command
    assert "--fresh --no-learner-explore" in command and "--source" not in command
    assert "the temperature is fixed" in printed
    # The printed command is one the trainer takes, with the plan's sight, steering, race
    # seed and network (none here: plain layers, as the seeded state was checked with).
    import train_forever

    lexer = shlex.shlex(command.strip(), posix=True)
    lexer.whitespace_split, lexer.escape = True, ""
    tokens = list(lexer)
    assert tokens[:4] == ["&", "$PY", "-u", r"tools\train_forever.py"]
    parsed = train_forever.build_parser().parse_args(tokens[4:])
    assert parsed.command == "train" and parsed.run_name == "q-new"
    assert parsed.league_config == str(world.fixed) and parsed.track == TRACK
    assert parsed.gym_sight == "rays-v1" and parsed.gym_steering == "live_gamepad_v1"
    assert parsed.gym_seed == 1 and parsed.gym_network is None
    assert parsed.laps_per_side == tool.LEAGUE_LAPS_PER_SIDE == 8
    assert parsed.league_members == 10 and parsed.learner_critic_warmup == 300
    assert parsed.fresh and parsed.no_learner_explore and parsed.learner_start_tries == 0
    assert not parsed.gym_no_sight
    plan = json.loads((folder / tool.PLAN_FILE).read_text(encoding="utf-8"))
    other = {**plan, "backend": {**plan["backend"], "seed": 7, "steering": "direct_v1",
                                 "network": "simba-v1"}}  # fmt: skip
    parsed = train_forever.build_parser().parse_args(
        shlex.split(tool.league_command(other, "q-x", "configs/a.toml", 0), posix=False)[4:]
    )
    assert (parsed.gym_seed, parsed.gym_steering, parsed.gym_network) == (
        7,
        "direct_v1",
        "simba-v1",
    )
    # A plan without sight says so: the download's trainer would give a new run on a map
    # added with no lap lidar by itself, which the seeded driver does not take.
    blind_plan = {**plan, "backend": {k: v for k, v in plan["backend"].items() if k != "sight"}}
    parsed = train_forever.build_parser().parse_args(
        shlex.split(tool.league_command(blind_plan, "q-x", "configs/a.toml", 0), posix=False)[4:]
    )
    assert parsed.gym_no_sight and parsed.gym_sight is None
    league = world.forever / "q-new"
    state = load_state(league / "learner-state.pt")
    assert state["updates"] == 0 and state["rows"] == 0 and "full" not in state
    start = json.loads((league / tool.START_RECORD).read_text(encoding="utf-8"))
    assert start["student_sha256"] == distill.sha256_file(student)
    assert start["teacher_sha256"] == distill.sha256_file(world.teacher)
    assert start["check"]["critic_warmup_left"] == 300
    # The league's learner, built as the league builds it, starts from exactly this.
    learner = SharedLearner(
        world.config(world.fixed), WHOLE, world.tmp / "learner", device="cpu", batch_size=1024,
        capacity=4096, finished_capacity=0, average_decay=0.995, lean_update=True,
        fast_update=True, critic_warmup_updates=300, log=lambda _line: None,
    )  # fmt: skip
    exact, rows = learner.restore(state)
    assert exact is False and rows == 0 and learner.updates == 0
    assert learner.critic_warmup_left == 300
    source = load_state(world.critics)
    for module, expected in ((learner.learner.actor, compare.actor_state(student)),
                             (learner.average_actor, compare.actor_state(student)),
                             (learner.learner.critic, source["critic"]),
                             (learner.learner.target_critic, source["target_critic"])):  # fmt: skip
        for key, value in module.state_dict().items():
            assert torch.equal(value, expected[key]), key
    assert float(learner.learner.log_alpha.detach()) == pytest.approx(-8.5)
    # The download's league learner (tools/shared_learner.py) reads it as its own last save
    # and restores it with its replay cache: no replay comes back (a seeded start has no
    # state id), the warm-up is the one it was started with, the temperature the critics'.
    read = read_learner_state(league, lambda _line: None)
    assert read is not None and "state_id" not in read
    cache = world.tmp / "replay-cache"
    cache.mkdir()
    (cache / "replay.json").write_text(
        json.dumps({"state_id": "another", "observation_dim": WHOLE, "size": 9}), "utf-8"
    )
    again = SharedLearner(
        world.config(world.fixed), WHOLE, world.tmp / "learner2", device="cpu", batch_size=1024,
        capacity=4096, finished_capacity=64, average_decay=0.995, lean_update=True,
        fast_update=True, critic_warmup_updates=300, log=lambda _line: None,
    )  # fmt: skip
    exact, rows = again.restore(read, cache)
    assert exact is False and rows == 0 and again.replay.size == 0
    assert again.critic_warmup_left == 300 and again.learner.temperature_control is not None
    assert float(again.learner.log_alpha.detach()) == pytest.approx(-8.5)
    # Seeding again (the league not started yet) is allowed; a started one is not.
    assert tool.main(seed) == 0
    (league / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"already holds a league or a run \(run\.json, "):
        tool.main(seed)
    # A folder the control panel made first, holding only its own files, is seeded.
    made = world.forever / "q-panel"
    made.mkdir(parents=True)
    for name in ("stop", "console.log", "handover.json"):
        (made / name).write_text("x", encoding="utf-8")
    assert tool.main([*seed[:4], "q-panel", *seed[5:]]) == 0
    assert (made / "learner-state.pt").is_file() and (made / "handover.json").is_file()
    # A car of an earlier league of the name is refused ...
    (world.forever / "q-old-m03").mkdir()
    (world.forever / "q-old-m03" / "trainer-state.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="q-old-m03 is a car of an earlier league"):
        tool.main([*seed[:4], "q-old", *seed[5:]])
    # ... but not a league of the name in another code copy: in the download a league's WSL
    # cache is named after its whole folder, so the two keep theirs apart.
    (world.other / "q-twin").mkdir()
    (world.other / "q-twin" / "run.json").write_text("{}", encoding="utf-8")
    (world.other / "q-twin-m01").mkdir()
    assert tool.main([*seed[:4], "q-twin", *seed[5:]]) == 0
    # A cache kept in WSL under the name alone (up to version 0.5) is never read by the new
    # league's learner: nothing to say. One named after this very folder (an earlier league
    # of the name here, whose folder was deleted) would give back its finished laps: said.
    (world.cache / "q-cached").mkdir()
    capsys.readouterr()
    assert tool.main([*seed[:4], "q-cached", *seed[5:]]) == 0
    assert "WSL holds a cache" not in capsys.readouterr().out
    if os.name == "nt":  # a learner in WSL, and so its caches, is a Windows PC's
        own_cache = wsl_replay_name(train_forever.wsl_path(world.forever / "q-cached2"))
        assert own_cache.startswith("q-cached2-")
        assert len(own_cache) == len("q-cached2-") + 10
        (world.cache / own_cache).mkdir()
        assert tool.main([*seed[:4], "q-cached2", *seed[5:]]) == 0
        assert "WSL holds a cache of an earlier league of this name" in capsys.readouterr().out
    # The plan's critics file written again since (a league that ran on): refused, unless
    # it is given on purpose.
    original = world.critics.read_bytes()
    torch.save({**load_state(world.critics), "updates": 60}, world.critics)
    with pytest.raises(SystemExit, match="has changed since the plan was made"):
        tool.main([*seed[:4], "q-b", *seed[5:]])
    capsys.readouterr()
    assert tool.main([*seed[:4], "q-b", *seed[5:], "--critics-from", str(world.critics)]) == 0
    assert "not the critics' file the plan recorded" in capsys.readouterr().out
    world.critics.write_bytes(original)
    # A student whose check did not pass: refused, or started with --ignore-gate on record.
    failed = {**laps, "league": _league_numbers(student=15)}
    distill.write_json(folder / "check-1.json", {
        "student": 1, "sha256": distill.sha256_file(student), "laps": failed,
        "gate": tool.gate(failed), "context": tool.check_context(plan, starts=32, nudged=True),
    })  # fmt: skip
    with pytest.raises(SystemExit, match="league's 16 test starts"):
        tool.main([*seed[:4], "q-c", *seed[5:]])
    assert tool.main([*seed[:4], "q-c", *seed[5:], "--ignore-gate"]) == 0
    start = json.loads((world.forever / "q-c" / tool.START_RECORD).read_text(encoding="utf-8"))
    assert start["gate_ignored"] and not start["gate"]["passed"]
    # An IQN driver is no student, and an IQN learner gives no critics.
    with pytest.raises(SystemExit, match="IQN driver"):
        tool.main(["seed-league", "--name", "t", "--league", "q-a",
                   "--student", str(world.teacher)])  # fmt: skip
    with pytest.raises(SystemExit, match="IQN learner's file"):
        tool.main(["seed-league", "--name", "t", "--league", "q-a", "--student", str(student),
                   "--critics-from", str(world.teacher), "--ignore-gate"])  # fmt: skip
    # A student of another number of inputs does not fit this run's driver.
    blind = _new_learner(world.config(), 136).actor
    narrow = world.tmp / "blind.pt"
    torch.save({"actor": blind.state_dict(), "observation_dim": 136}, narrow)
    with pytest.raises(SystemExit, match="does not fit"):
        tool.main(["seed-league", "--name", "t", "--league", "q-a", "--student", str(narrow),
                   "--ignore-gate"])  # fmt: skip
    assert not (world.forever / "q-a").exists()


def test_seed_league_takes_a_pass_only_under_the_map_line_and_blocks_it_was_timed_on(
    world: World,
) -> None:
    folder = _first_round(world)
    _train(world)
    student = folder / "student-1.pt"
    plan = json.loads((folder / tool.PLAN_FILE).read_text(encoding="utf-8"))
    laps = {"starts": 32, "first": 164, "teacher_finished": 31, "student_finished": 31,
            "difference_s": 0.01, "league": _league_numbers()}  # fmt: skip
    seed = ["seed-league", "--name", "t", "--league", "q-ctx", "--student", str(student),
            "--recipe", str(world.fixed), "--critic-warmup", "0"]  # fmt: skip
    now = tool.check_context(plan, starts=32, nudged=True)

    def checked(context: dict[str, Any] | None) -> None:
        report = {"student": 1, "sha256": distill.sha256_file(student), "laps": laps,
                  "gate": tool.gate(laps)}  # fmt: skip
        if context is not None:
            report["context"] = context
        distill.write_json(folder / "check-1.json", report)

    # A passed check from before checks recorded what they were made under.
    checked(None)
    with pytest.raises(SystemExit, match="from before checks recorded"):
        tool.main(seed)
    # The track's record changed since (a renewed line, a moved kill block).
    checked({**now, "track_record_sha256": "0" * 64})
    with pytest.raises(SystemExit, match="the track's record"):
        tool.main(seed)
    # Another teacher, or a check raced from delayed starts or on fewer starts.
    checked({**now, "teacher_sha256": "1" * 64})
    with pytest.raises(SystemExit, match="the teacher file"):
        tool.main(seed)
    checked({**now, "nudged": False})
    with pytest.raises(SystemExit, match="delayed starts"):
        tool.main(seed)
    checked({**now, "starts": 16})
    with pytest.raises(SystemExit, match="fewer than 32 starts"):
        tool.main(seed)
    assert not (world.forever / "q-ctx").exists()
    # The same pass under everything as it is now starts the league.
    checked(now)
    assert tool.main(seed) == 0


# --------------------------------------------------------------------------------------
# The parts the tests above stub, tested on their own
# --------------------------------------------------------------------------------------


def test_a_league_name_is_refused_only_where_a_league_or_a_run_is(tmp_path: Path) -> None:
    """The download's rule: the league's folder may be missing, empty or hold only what the
    control panel puts into a new run's folder first; it is refused when it (or a car folder
    of the name) holds a league or a run. This tool's own seeded start is allowed."""

    root = tmp_path / "forever"
    root.mkdir()
    problem = tool.league_name_problem
    assert problem("q-a", root) is None  # not there
    folder = root / "q-a"
    folder.mkdir()
    assert problem("q-a", root) is None  # empty
    for name in ("stop", "console.log", "handover.json"):
        (folder / name).write_text("x", encoding="utf-8")
    assert {"stop", "console.log", "handover.json"} == tool.HARMLESS_FILES
    assert problem("q-a", root) is None  # the panel's own files
    # This tool's seeded start, not started yet: allowed.
    (folder / "learner-state.pt").write_bytes(b"seeded")
    (folder / tool.START_RECORD).write_text("{}", encoding="utf-8")
    assert problem("q-a", root) is None
    # A learner-state.pt this tool did not write (no start record beside it): refused.
    (folder / tool.START_RECORD).unlink()
    found = problem("q-a", root)
    assert found is not None and "already holds a league or a run (learner-state.pt)" in found
    (folder / "learner-state.pt").unlink()
    for mark in ("run.json", "league-best.pt", "trainer-state.pt", "learner-state.bak.pt"):
        (folder / mark).write_bytes(b"x")
        found = problem("q-a", root)
        assert found is not None and f"({mark})" in found, mark
        (folder / mark).unlink()
    # A started league is refused even with this tool's start still in its folder.
    (folder / "learner-state.pt").write_bytes(b"seeded")
    (folder / tool.START_RECORD).write_text("{}", encoding="utf-8")
    (folder / "run.json").write_text("{}", encoding="utf-8")
    assert "(run.json, learner-state.pt)" in (problem("q-a", root) or "")
    # A learner's replay kept in the league's folder (a learner on Windows or Linux).
    (root / "q-r" / "learner-replay").mkdir(parents=True)
    assert "(learner-replay)" in (problem("q-r", root) or "")
    # Car folders: empty or with only the panel's files, fine; with anything else, refused.
    car = root / "q-c-m32"
    car.mkdir()
    (car / "stop").write_text("x", encoding="utf-8")
    assert problem("q-c", root) is None
    (car / "stderr.log").write_text("x", encoding="utf-8")
    found = problem("q-c", root)
    assert found is not None and "q-c-m32 is a car of an earlier league" in found
    assert "stderr.log" in found
    # A file where the league's folder would be, and names that are no names.
    (root / "q-f").write_text("x", encoding="utf-8")
    assert "is a file" in (problem("q-f", root) or "")
    for bad in ("", "a b", "..", "x/y"):
        with pytest.raises(SystemExit, match="invalid league name"):
            problem(bad, root)


@pytest.mark.skipif(os.name != "nt", reason="a learner in WSL is a Windows PC's")
def test_a_cache_of_this_very_league_folder_in_wsl_is_noted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import train_forever

    root = tmp_path / "forever"
    caches = tmp_path / "home" / "user" / "tmrl-runs" / "shared-learner"
    caches.mkdir(parents=True)
    assert tool.league_cache_note("q-a", [caches], root) is None
    (caches / "q-a").mkdir()  # kept under the name alone (up to version 0.5): never read
    assert tool.league_cache_note("q-a", [caches], root) is None
    # Another copy's league of the name: a cache named after that other folder.
    other = wsl_replay_name(train_forever.wsl_path(tmp_path / "copy" / "runs" / "forever" / "q-a"))
    (caches / other).mkdir()
    assert tool.league_cache_note("q-a", [caches], root) is None
    # This copy's own folder of the name: the learner would take its finished laps back.
    own = wsl_replay_name(train_forever.wsl_path(root / "q-a"))
    assert own != other
    (caches / own).mkdir()
    note = tool.league_cache_note("q-a", [caches], root)
    assert note is not None and own in note and "finished laps" in note

    # Not on a lettered drive: no learner in WSL could have kept one.
    def no_drive(_path: Path) -> str:
        raise SystemExit("not on a lettered drive")

    monkeypatch.setattr(train_forever, "wsl_path", no_drive)
    assert tool.league_cache_note("q-a", [caches], root) is None


def test_wsl_cache_roots_list_the_learners_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    homes = tmp_path / "home"
    cache = homes / "user" / "tmrl-runs" / "shared-learner"
    cache.mkdir(parents=True)
    (homes / "nobody").mkdir()
    assert tool.wsl_cache_roots(homes) == ([cache], None)
    found, note = tool.wsl_cache_roots(tmp_path / "unreachable")
    assert found == [] and "could not look in WSL's league caches" in note
    # A PC whose learner does not run in WSL keeps no cache there; nothing is looked at.
    import train_forever

    monkeypatch.setattr(train_forever, "THIS_PC", SimpleNamespace(gpu_learner="here"))
    assert tool.wsl_cache_roots() == ([], None)


def test_relative_paths_are_taken_from_where_the_tool_was_started(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def here(path: Path) -> str:
        return os.path.relpath(path, world.tmp)

    monkeypatch.chdir(world.tmp)
    assert tool.main([
        "collect", "--name", "t", "--run", here(world.run), "--teacher", here(world.teacher),
        "--critics-from", here(world.critics), "--teacher-laps", "2", "--workers", "1",
    ]) == 0  # fmt: skip
    assert Path.cwd().resolve() == tool.PROJECT_ROOT.resolve()  # it works from the copy
    plan = json.loads((world.folder() / tool.PLAN_FILE).read_text(encoding="utf-8"))
    assert Path(plan["run"]).resolve() == world.run.resolve()
    assert plan["teacher"]["source"] == str(world.teacher.resolve())
    assert plan["critics"]["path"] == str(world.critics.resolve())
    _train(world)
    monkeypatch.chdir(world.tmp)
    student = world.folder() / "student-1.pt"
    assert tool.main([
        "seed-league", "--name", "t", "--league", "q-rel", "--student", here(student),
        "--recipe", here(world.fixed), "--critic-warmup", "0", "--ignore-gate",
    ]) == 0  # fmt: skip
    start = json.loads((world.forever / "q-rel" / tool.START_RECORD).read_text("utf-8"))
    assert start["student"] == str(student.resolve())
    assert start["recipe"] == str(world.fixed.resolve())


def test_the_lap_check_reads_distill_compares_own_output(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """distill_compare.main itself, with only its simulator part (drive_starts) stubbed:
    the check's numbers come from the file it really writes."""

    folder = _first_round(world)
    _train(world)
    seen: list[tuple[list[int], bool]] = []

    def drive(job: dict[str, Any]) -> list[tuple[int, str, int | None, str]]:
        seen.append((list(job["starts"]), bool(job["nudged"])))
        laps: list[tuple[int, str, int | None, str]] = []
        for start in job["starts"]:
            laps.append((start, "a", 16_000 + start, "finish"))
            missed = start == 3 and not job["nudged"]
            laps.append((start, "b", None if missed else 16_010 + start,
                         "timeout" if missed else "finish"))  # fmt: skip
        return laps

    monkeypatch.setattr(compare, "drive_starts", drive)
    monkeypatch.setattr(
        compare,
        "multiprocessing",
        SimpleNamespace(get_context=lambda _kind: SimpleNamespace(Pool=InlinePool)),
    )
    plan = json.loads((folder / tool.PLAN_FILE).read_text(encoding="utf-8"))
    numbers = tool.run_lap_check(
        folder, plan, 1, SimpleNamespace(check_starts=4, delayed=False, workers=2)
    )
    assert sorted((tuple(starts), nudged) for starts, nudged in seen) == [
        ((0, 2, 4, 6, 8, 10, 12, 14), False), ((1, 3, 5, 7, 9, 11, 13, 15), False),
        ((164, 166), True), ((165, 167), True),
    ]  # fmt: skip
    assert numbers["starts"] == 4 and numbers["first"] == 164
    assert numbers["teacher_finished"] == numbers["student_finished"] == 4
    assert numbers["difference_s"] == pytest.approx(0.010)
    assert numbers["kind"] == "real laps (nudged starts)"
    league = numbers["league"]
    assert (league["starts"], league["first"]) == (16, 0)
    assert (league["teacher_finished"], league["student_finished"]) == (16, 15)
    verdict = tool.gate(numbers)
    assert not verdict["passed"] and "league's 16 test starts" in verdict["why_not"][0]
    written = json.loads((folder / "check-1-league.json").read_text("utf-8"))
    assert written["times"]["b"]["3"] is None
