from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from tmrl_speedrun.config import ObservationConfig, config_summary, load_config
from tmrl_speedrun.lap_inputs import lap_layout, lap_recipe
from tmrl_speedrun.observation import ObservationBuilder
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.types import Action

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RADIUS = 100.0
LAP_M = 2 * math.pi * RADIUS


def _race(laps: int = 3, *, marked: bool = True) -> Centerline:
    """A race of ``laps`` laps around a circle, whose start lies 60 m before the lap line
    on the way in: the start passes the lap line's spot at once (as on G - Sanded Scree),
    and only at the end of lap 1 does a lap end there. Two checkpoints a lap and the lap
    line count, as the simulator counts them; labels step 8 m after each (strict marks)."""

    lead = [(RADIUS, 0.0, z) for z in np.arange(-60.0, 0.0, 4.0)]
    steps = int(LAP_M // 4.0)
    angles = np.linspace(0.0, 2 * math.pi * laps, steps * laps + 1)
    circle = [(RADIUS * math.cos(a), 0.0, RADIUS * math.sin(a)) for a in angles]
    points = np.asarray(lead + circle, dtype=np.float64)
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    labels = np.ones(len(points), dtype=np.int64)
    if marked:
        start = 60.0  # where the circle begins
        marks = [
            start + LAP_M * (lap + share) + 8.0
            for lap in range(laps)
            for share in (1 / 3, 2 / 3, 1.0)
        ][:-1]  # the race's end (the finish) is no step of the line's numbers
        for mark in marks:
            labels[along >= mark] += 1
    else:
        labels[:] = 0
    return Centerline(points, labels)


def test_a_multi_lap_line_is_split_at_the_lap_line_not_where_the_start_passes_it() -> None:
    line = _race(3)
    layout = lap_layout(line)

    assert layout.laps == 3
    assert layout.checkpoints_per_lap == 3
    # Within the line's 4 m point spacing of the lap line.
    assert layout.ends_m[0] == pytest.approx(60.0 + LAP_M, abs=5.0)
    assert layout.lap_length_m == pytest.approx(LAP_M, abs=1.0)
    assert layout.ends_m[-1] == pytest.approx(60.0 + 3 * LAP_M, abs=5.0)


def test_a_line_with_no_checkpoint_numbers_is_split_by_its_passes_alone() -> None:
    layout = lap_layout(_race(3, marked=False))

    assert layout.laps == 3
    assert layout.checkpoints_per_lap == 0
    assert layout.ends_m[0] == pytest.approx(60.0 + LAP_M, abs=4.0)


def test_one_spot_of_the_road_reads_the_same_on_every_lap() -> None:
    layout = lap_layout(_race(3))
    spot = 60.0 + 0.4 * LAP_M  # 40 % into the circle

    lap1 = layout.inputs(spot, 1)
    lap2 = layout.inputs(spot + LAP_M, 4)
    lap3 = layout.inputs(spot + 2 * LAP_M, 7)

    assert lap1[:3] == pytest.approx(lap2[:3], abs=0.01)
    assert lap2[:3] == pytest.approx(lap3[:3], abs=0.01)
    assert lap1[0] == pytest.approx(0.4, abs=0.01)
    assert lap1[2] == pytest.approx(1 / 3)
    # Only the last lap says that the line ends the race there.
    assert (lap1[3], lap2[3], lap3[3]) == (0.0, 0.0, 1.0)
    # The start, 60 m before the lap line, lies further from the line than a lap's length.
    assert layout.inputs(0.0, 0)[0] < 0.0


@pytest.mark.parametrize("track", ["2-vacanza", "5-mania-plastic-park-cp"])
def test_a_one_lap_map_is_one_lap(track: str) -> None:
    path = PROJECT_ROOT / "tracks" / track / "centerline.csv"
    if not path.is_file():
        pytest.skip("the map's line is not in this copy")
    line = Centerline.from_csv(path)
    layout = lap_layout(line)

    assert layout.laps == 1
    assert layout.ends_m == (pytest.approx(line.total_length_m),)


def test_g_sanded_scree_is_ten_laps_of_ten_checkpoints() -> None:
    path = PROJECT_ROOT / "tracks" / "g-sanded-scree" / "centerline.csv"
    if not path.is_file():
        pytest.skip("the map's line is not in this copy")
    layout = lap_layout(Centerline.from_csv(path))

    assert layout.laps == 10
    assert layout.checkpoints_per_lap == 10
    assert layout.lap_length_m == pytest.approx(2775.2, abs=1.0)


def _frame(position: tuple[float, float, float], *, race_ms: int, count: int, lap: int):  # type: ignore[no-untyped-def]
    from tmrl_speedrun.types import TelemetryFrame

    fields = {name: 0 for name in TelemetryFrame.__dataclass_fields__}
    fields.update(
        protocol="v1", valid=True, race_time_ms=race_ms, position=position,
        velocity=(0.0, 0.0, 20.0), left=(1.0, 0.0, 0.0), up=(0.0, 1.0, 0.0),
        forward=(0.0, 0.0, 1.0), speed_mps=20.0, checkpoint_count=count, lap=lap,
        finished=False, is_touching_ground=True, is_in_air=False, is_in_water=False,
        is_in_offzone=False, received_monotonic_ns=race_ms * 1_000_000,
        map_uid_fingerprint=1, session_id="s", sequence=1,
    )  # fmt: skip
    return TelemetryFrame(**fields)


def _config(race_inputs: str) -> ObservationConfig:
    return ObservationConfig(
        include_kinematics=False, include_orientation=False, include_dynamics=False,
        include_progress=True, include_race=True, include_previous_actions=False,
        lookahead_m=(), history_length=1, race_inputs=race_inputs,  # type: ignore[arg-type]
    )  # fmt: skip


def test_the_driver_sees_its_lap_and_keeps_the_race_clock_for_moving_obstacles() -> None:
    from tmrl_speedrun.progress import Projection

    line = _race(3)
    builder = ObservationBuilder(_config("lap_v1"), line)
    names = [name.removeprefix("now/") for name in builder.spec.names]
    old = ObservationBuilder(_config("race_v1"), line)
    assert [name.removeprefix("now/") for name in old.spec.names] == names  # same inputs

    def look(arc: float, race_ms: int, count: int) -> dict[str, float]:
        point, tangent, label = line.sample(arc)
        projection = Projection(
            segment_index=0, segment_fraction=0.0, arc_length_m=arc,
            progress_fraction=arc / line.total_length_m, delta_m=0.0, max_arc_length_m=arc,
            point=tuple(point), tangent=tuple(tangent), lateral_distance_m=0.0,
            signed_lateral_m=0.0, vertical_offset_m=0.0, off_track=False,
            jump_rejected=False, checkpoint=label,
        )  # fmt: skip
        builder.reset()
        frame = _frame(tuple(point), race_ms=race_ms, count=count, lap=count // 3)
        values = builder.build(frame, projection, Action(0.0, 0.0, 0.0))
        return dict(zip(names, values.tolist(), strict=True))

    spot = 60.0 + 0.4 * LAP_M
    lap2 = look(spot + LAP_M, 40_000, 4)
    lap3 = look(spot + 2 * LAP_M, 70_000, 7)
    for name in ("progress", "remaining", "checkpoint"):
        assert lap2[name] == pytest.approx(lap3[name], abs=0.01)
    assert lap2["lap"] == 0.0 and lap3["lap"] == 1.0
    # The race clock still tells the two apart: obstacles move with it.
    assert lap2["race_time"] == pytest.approx(40_000 / 120_000)
    assert lap3["race_time"] == pytest.approx(70_000 / 120_000)


def test_runs_made_before_lap_inputs_keep_their_identity() -> None:
    recipe = PROJECT_ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
    twin = PROJECT_ROOT / "configs" / lap_recipe(recipe.name)
    race, lap = load_config(recipe), load_config(twin)

    assert "race_inputs" not in config_summary(race)["observation"]
    assert config_summary(lap)["observation"]["race_inputs"] == "lap_v1"
    # The twin differs from its recipe in that input setting and two reward fixes only:
    # the rest of the line paid at the finish, and 25 m of line a step.
    a, b = config_summary(race), config_summary(lap)
    b["observation"].pop("race_inputs")
    assert "finish_rest_of_line" not in a["reward"]
    assert b["reward"].pop("finish_rest_of_line") == 1.0
    assert (a["reward"].pop("max_progress_delta_m"), b["reward"].pop("max_progress_delta_m")) == (
        12.0,
        25.0,
    )
    a.pop("source_path"), b.pop("source_path")
    assert a == b
    with pytest.raises(ValueError):
        _config("lap_v9")


def _trainer():  # type: ignore[no-untyped-def]
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
    import train_forever

    return train_forever


def test_a_new_league_on_a_multi_lap_map_takes_the_lap_recipe() -> None:
    trainer = _trainer()
    from tmrl_speedrun.tracks import TrackError, read_track

    def find_track(track_id: str):  # type: ignore[no-untyped-def]
        try:
            return read_track(PROJECT_ROOT / "tracks", track_id)
        except (OSError, TrackError):
            return None

    short = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
    twin = lap_recipe(short)
    multi, single = find_track("g-sanded-scree"), find_track("2-vacanza")
    if multi is None or single is None:
        pytest.skip("the maps are not in this copy")

    def args(**kw: object) -> argparse.Namespace:
        return argparse.Namespace(**{"fresh": True, "race_inputs": "auto", **kw})

    assert trainer.lap_twin(short, args(), multi) == twin
    assert trainer.lap_twin(short, args(), single) == short
    assert trainer.lap_twin(short, args(race_inputs="race"), multi) == short
    assert trainer.lap_twin(short, args(race_inputs="lap"), single) == twin
    # A league that carries on a driver trained with race-wide inputs keeps them.
    assert trainer.lap_twin(short, args(fresh=False), multi) == short
    # A recipe with no twin (IQN's cars) is kept; asked for by name, that stops the start.
    iqn = "configs/iqn/cars-short-g995.toml"
    assert trainer.lap_twin(iqn, args(), multi) == iqn
    with pytest.raises(SystemExit):
        trainer.lap_twin(iqn, args(race_inputs="lap"), multi)
