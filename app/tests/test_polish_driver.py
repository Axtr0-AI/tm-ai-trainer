"""The lap-time polish: the parts that need no simulator."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tmrl_speedrun.types import Action

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import polish_driver as polish


def driver_state() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    shapes = {
        "trunk.0.weight": (6, 5), "trunk.0.bias": (6,),
        "trunk.2.weight": (6, 6), "trunk.2.bias": (6,),
        "steering_head.weight": (2, 6), "steering_head.bias": (2,),
        "pedal_logits.weight": (4, 6), "pedal_logits.bias": (4,),
        "joint_head.weight": (1, 6), "joint_head.bias": (1,),
    }  # fmt: skip
    return {key: torch.randn(shape, generator=generator) for key, shape in shapes.items()}


def test_weights_survive_the_round_trip() -> None:
    state = driver_state()
    layout = polish.layout_of(state)
    flat = polish.flatten(state, layout)
    assert flat.dtype == np.float32 and flat.size == sum(value.numel() for value in state.values())
    back = polish.unflatten(flat, layout)
    assert list(back) == list(state)
    for key, value in state.items():
        assert torch.equal(back[key], value)
    with pytest.raises(ValueError):
        polish.unflatten(flat[:-1], layout)


def test_the_steering_part_is_the_mean_row_and_its_bias_only() -> None:
    state = driver_state()
    layout = polish.layout_of(state)
    flat = polish.flatten(state, layout)
    indices, scale = polish.search_space(flat, layout, "steer")
    assert indices.size == 7 and scale.size == 7
    changed = flat.copy()
    changed[indices] += 1.0
    back = polish.unflatten(changed, layout)
    assert torch.allclose(back["steering_head.weight"][0], state["steering_head.weight"][0] + 1.0)
    assert torch.allclose(back["steering_head.bias"][0], state["steering_head.bias"][0] + 1.0)
    # The steering spread's row, and everything else, is untouched.
    assert torch.equal(back["steering_head.weight"][1], state["steering_head.weight"][1])
    assert torch.equal(back["steering_head.bias"][1], state["steering_head.bias"][1])
    for key in ("trunk.0.weight", "trunk.2.bias", "pedal_logits.weight", "joint_head.bias"):
        assert torch.equal(back[key], state[key])
    typical = float(state["steering_head.weight"][0].square().mean().sqrt())
    assert np.allclose(scale, typical)


def test_every_part_leaves_the_steering_spread_alone() -> None:
    state = driver_state()
    layout = polish.layout_of(state)
    flat = polish.flatten(state, layout)
    sizes = {}
    for part in polish.PARTS:
        indices, scale = polish.search_space(flat, layout, part)
        assert indices.size == scale.size == np.unique(indices).size
        changed = flat.copy()
        changed[indices] += 1.0
        back = polish.unflatten(changed, layout)
        assert torch.equal(back["steering_head.weight"][1], state["steering_head.weight"][1])
        assert torch.equal(back["steering_head.bias"][1], state["steering_head.bias"][1])
        sizes[part] = indices.size
    assert sizes == {
        "steer": 7, "biases": 6 + 6 + 7, "heads": 7 + 28 + 7, "top": 42 + 7,
        "all": 36 + 42 + 7 + 28 + 7,
    }  # fmt: skip
    with pytest.raises(ValueError):
        polish.search_space(flat, layout, "everything")


def test_recombination_moves_toward_the_faster_copies() -> None:
    weights = polish.recombination_weights(8)
    assert weights.size == 4 and weights.sum() == pytest.approx(1.0)
    assert all(np.diff(weights) < 0)
    with pytest.raises(ValueError):
        polish.recombination_weights(5)
    # Lap time falls along the first weight: the copies with more of it are faster.
    rng = np.random.default_rng(1)
    half = rng.standard_normal((4, 3), dtype=np.float32)
    noise = np.concatenate([half, -half])
    scores = [15_600.0 - 10.0 * float(row[0]) for row in noise]
    step = polish.recombine(noise, scores, weights)
    assert step.shape == (3,) and step[0] > 0
    assert abs(step[0]) > abs(step[1]) and abs(step[0]) > abs(step[2])


def test_an_unfinished_lap_counts_as_worse_than_any_finished_one() -> None:
    finished = polish.lap_score([(116, 15_600, 1.0), (117, 15_700, 1.0)])
    assert finished == pytest.approx(15_650.0)
    near = polish.lap_score([(116, 15_600, 1.0), (117, None, 0.9)])
    far = polish.lap_score([(116, 15_600, 1.0), (117, None, 0.1)])
    assert finished < near < far
    # On a long map too: a crash near the end is not a fast lap (it once counted as 21 s).
    long_laps = [(start, 47_000, 1.0) for start in range(116, 132)]
    one_crash = [*long_laps[:-1], (131, None, 0.999)]
    assert polish.lap_score(long_laps) < polish.lap_score(one_crash)
    # One more unfinished lap is always worse, however fast the other laps are.
    for crashes in range(1, 16):
        fewer = [(s, None, 0.0) for s in range(crashes - 1)] + [
            (s, 120_000, 1.0) for s in range(crashes - 1, 16)
        ]
        more = [(s, None, 0.999) for s in range(crashes)] + [
            (s, 10_000, 1.0) for s in range(crashes, 16)
        ]
        assert polish.lap_score(fewer) < polish.lap_score(more)


def test_a_round_in_which_every_copy_ties_moves_nothing() -> None:
    weights = polish.recombination_weights(8)
    noise = np.arange(8 * 5, dtype=np.float32).reshape(8, 5) + 1.0
    assert not polish.recombine(noise, [20_000.0] * 8, weights).any()
    # With any difference the better half's changes count as before.
    step = polish.recombine(noise, [20_000.0] * 7 + [19_990.0], weights)
    assert step.any() and step.shape == (5,)


def test_the_three_sets_of_starts_do_not_overlap() -> None:
    held_out = set(range(16, 116))  # what compare_drivers.py uses by default
    assert not set(polish.VALIDATION_NUMBERS) & set(polish.SEARCH_NUMBERS)
    assert not held_out & set(polish.VALIDATION_NUMBERS)
    assert not held_out & set(polish.SEARCH_NUMBERS)
    assert polish.starts_of("delayed", (0, 5)) == (0, 5)
    assert polish.starts_of("nudged", (0, 5)) == (polish.NUDGED, polish.NUDGED + 5)
    with pytest.raises(ValueError):
        polish.starts_of("rolling", (0,))


def test_every_nudged_start_is_a_different_small_nudge() -> None:
    assert polish.start_nudges(polish.NUDGED) == ()  # the standard start itself
    assert polish.start_nudges(7) == ()  # a delayed start is not nudged
    nudges = [polish.start_nudges(polish.NUDGED + number) for number in range(1, 164)]
    assert len(set(nudges)) == len(nudges)
    # The first two decisions are never touched; something later always is.
    assert all(nudge[:2] == (0, 0) and any(nudge[2:]) for nudge in nudges)
    assert all(len(nudge) == 5 and max(map(abs, nudge)) <= 15 for nudge in nudges)


class FakeCar:
    """Finishes after six decisions; the clock reads -10 ms after a reset, as a gym's does."""

    tick_ms = 10

    def __init__(self) -> None:
        self.steering: list[float] = []
        self.clock = -10

    def _seen(self, done: bool = False) -> SimpleNamespace:
        return SimpleNamespace(
            observation=np.zeros(3), terminated=done, truncated=False,
            reason="finish" if done else None, info={},
            frame=SimpleNamespace(race_time_ms=self.clock),
        )  # fmt: skip

    def reset(self) -> SimpleNamespace:
        self.steering, self.clock = [], -10
        return self._seen()

    def delay_start(self, ticks: int) -> SimpleNamespace:
        self.clock += ticks * self.tick_ms
        return self._seen()

    def step(self, action: Action) -> SimpleNamespace:
        self.steering.append(action.steering)
        self.clock += 50
        return self._seen(done=len(self.steering) == 6)


class SteadyDriver:
    def act(self, _observation: object) -> Action:
        return Action(0.25, 1.0, 0.0)


def test_a_nudged_start_is_a_real_lap_and_a_delayed_one_has_its_wait_taken_off() -> None:
    car, driver = FakeCar(), SteadyDriver()
    lap_ms, progress, _result = polish.drive_lap(car, driver, 0)
    assert (lap_ms, progress) == (290, 1.0) and car.steering == [0.25] * 6
    lap_ms, _progress, _result = polish.drive_lap(car, driver, 3)
    assert lap_ms == 290 and car.clock == 320 and car.steering == [0.25] * 6
    lap_ms, _progress, _result = polish.drive_lap(car, driver, polish.NUDGED)
    assert lap_ms == 290 and car.steering == [0.25] * 6
    lap_ms, _progress, _result = polish.drive_lap(car, driver, polish.NUDGED + 5)
    assert polish.start_nudges(polish.NUDGED + 5) == (0, 0, -11, 12, 8)
    assert lap_ms == 290 and car.clock == 290
    assert car.steering == pytest.approx(
        [0.25, 0.25, 0.25 - 11 / 127, 0.25 + 12 / 127, 0.25 + 8 / 127, 0.25]
    )


# --------------------------------------------------------------------------------------
# The saved search and the lap of a driver whose copies all failed
# --------------------------------------------------------------------------------------


def _search_fields() -> dict[str, object]:
    return {
        "center": np.arange(4, dtype=np.float32), "best": np.ones(4, dtype=np.float32),
        "best_ms": 15_500.0, "size": 0.01, "round": 7, "laps": 448, "part": "steer",
        "kind": "nudged",
    }  # fmt: skip


def test_the_saved_search_is_put_in_place_whole_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / polish.STATE_FILE
    polish.save_search(path, **_search_fields())
    assert sorted(p.name for p in tmp_path.iterdir()) == [polish.STATE_FILE]  # no .tmp left
    kept = polish.read_search(path)
    assert int(kept["round"]) == 7 and str(kept["part"]) == "steer" and "kind" in kept
    assert np.array_equal(kept["center"], np.arange(4, dtype=np.float32))
    # A save cut off half way (the old in-place write could leave one) stops the run with
    # words, instead of crashing or starting the search again over a better best.pt.
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(SystemExit, match=r"cannot be read.*Move it aside"):
        polish.read_search(path)
    path.write_bytes(b"")
    with pytest.raises(SystemExit, match="cannot be read"):
        polish.read_search(path)
    fields = _search_fields()
    del fields["best_ms"]
    polish.save_search(path, **fields)
    with pytest.raises(SystemExit, match="lacks best_ms"):
        polish.read_search(path)


def test_the_lap_is_kept_when_only_the_driver_itself_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import compare_drivers

    state = driver_state()
    monkeypatch.setattr(compare_drivers, "run_setup", lambda run: (tmp_path, {}, {"seed": 1}, None))
    monkeypatch.setattr(compare_drivers, "actor_state", lambda path: state)
    if hasattr(polish, "refuse_iqn_driver"):
        monkeypatch.setattr(polish, "refuse_iqn_driver", lambda path: None)

    class Copies:
        def __init__(self, setup: object, workers: int) -> None:
            pass

        def time(self, jobs: list[tuple[object, object, tuple[int, ...]]]) -> dict[object, object]:
            # The driver itself finishes; not one of its changed copies does.
            return {tag: [(0, 15_900 if tag == "own" else None)] for tag, _values, _ in jobs}

        def close(self) -> None:
            pass

    class Car:
        def export_lap(self, path: Path) -> int:
            path.write_text("inputs", encoding="utf-8")
            return 15_900

        def close(self) -> None:
            pass

    class Actor:
        def load_state_dict(self, weights: object) -> None:
            self.weights = weights

    monkeypatch.setattr(polish, "Simulators", Copies)
    monkeypatch.setattr(polish, "build_car", lambda setup: (Car(), Actor(), None))
    monkeypatch.setattr(polish, "drive_lap", lambda car, driver, start: (15_900, 1.0, None))
    out = tmp_path / "out"
    args = SimpleNamespace(run="r", driver=str(tmp_path / "d.pt"), out=str(out), copies=3,
                           seed=1, size=0.003, workers=1)  # fmt: skip
    assert polish.lap(args) == 0
    printed = capsys.readouterr().out
    assert "15.900 s; 0 of 3 copies finished: none to compare" in printed
    assert (out / "lap-driver.pt").is_file() and (out / "lap.json").is_file()
    kept = torch.load(out / "lap-driver.pt", weights_only=False)
    layout = polish.layout_of(state)
    assert np.array_equal(polish.flatten(kept["actor"], layout), polish.flatten(state, layout))
