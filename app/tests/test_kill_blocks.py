"""Kill blocks: boxes the player places where the AI must not drive."""

from __future__ import annotations

import json
from dataclasses import replace as dataclasses_replace
from pathlib import Path

import pytest

from tmrl_speedrun import kill_blocks
from tmrl_speedrun.kill_blocks import KillBlock, KillBlockError
from tmrl_speedrun.tracks import Track, TrackError, read_track, write_track


def test_a_block_is_a_box_that_can_lie_at_any_angle() -> None:
    block = KillBlock("Lower road", (100.0, 40.0, 200.0), length_m=40.0, width_m=10.0, height_m=8.0)
    # Its length points along +z: 20 m either way along z, 5 m either way along x.
    assert block.contains((100.0, 40.0, 200.0))
    assert block.contains((104.9, 40.0, 219.9)) and block.contains((95.1, 36.1, 180.1))
    assert not block.contains((105.1, 40.0, 200.0))
    assert not block.contains((100.0, 40.0, 220.1))
    assert not block.contains((100.0, 44.1, 200.0)) and not block.contains((100.0, 35.9, 200.0))
    # Turned a quarter: the length now points along +x.
    turned = KillBlock("Turned", (100.0, 40.0, 200.0), 40.0, 10.0, 8.0, heading_deg=90.0)
    assert turned.contains((119.9, 40.0, 204.9)) and not turned.contains((104.9, 40.0, 219.9))
    # At 45 degrees it reaches along the diagonal and not across it.
    diagonal = KillBlock("Diagonal", (0.0, 0.0, 0.0), 40.0, 10.0, 8.0, heading_deg=45.0)
    assert diagonal.contains((13.0, 0.0, 13.0)) and not diagonal.contains((13.0, 0.0, -13.0))
    assert diagonal.contains((3.0, 0.0, -3.0)) and not diagonal.contains((5.0, 0.0, -5.0))
    # The first block a point is inside is the one reported.
    assert kill_blocks.block_entered([block, turned], (119.0, 40.0, 201.0)) is turned
    assert kill_blocks.block_entered([block, turned], (100.0, 40.0, 200.0)) is block
    assert kill_blocks.block_entered([block, turned], (300.0, 40.0, 200.0)) is None
    assert kill_blocks.block_entered([], (0.0, 0.0, 0.0)) is None


def test_a_block_placed_at_the_car_lies_along_the_way_it_faces() -> None:
    # A car at (500, 42, 800) facing +x.
    block = kill_blocks.block_at_car("Block 1", (500.0, 42.0, 800.0), (1.0, 0.0, 0.0))
    assert block.heading_deg == 90.0
    assert (block.length_m, block.width_m, block.height_m) == (32.0, 32.0, 16.0)
    # The car and the road under it are inside; the block reaches up, not far down.
    assert block.contains((500.0, 42.0, 800.0)) and block.contains((500.0, 39.5, 800.0))
    assert not block.contains((500.0, 38.5, 800.0)) and block.contains((500.0, 54.5, 800.0))
    long = kill_blocks.block_at_car(
        "Long", (0.0, 10.0, 0.0), (0.0, 0.0, -1.0), length_m=100.0, width_m=8.0
    )
    assert long.heading_deg == 180.0
    assert long.contains((3.9, 10.0, -49.0)) and not long.contains((4.1, 10.0, 0.0))
    assert kill_blocks.heading_of((0.0, 0.0, 1.0)) == 0.0
    assert kill_blocks.heading_of((-1.0, 0.0, 0.0)) == pytest.approx(270.0)
    assert kill_blocks.heading_of((1.0, 0.3, 1.0)) == pytest.approx(45.0)
    assert kill_blocks.next_block_name([]) == "Block 1"
    assert kill_blocks.next_block_name([block, long]) == "Block 2"
    # How much of a line lies inside: the reward line must not run through a block.
    line = [(500.0 + step, 42.0, 800.0) for step in range(-40, 41, 4)]
    assert kill_blocks.line_inside(block, line) == 9
    assert kill_blocks.line_inside(long, line) == 0


def test_blocks_are_checked_when_read() -> None:
    block = KillBlock("Wall side", (1.0, 2.0, 3.0), 30.0, 12.5, 16.0, heading_deg=33.3)
    assert KillBlock.from_json(json.loads(json.dumps(block.to_json()))) == block
    assert kill_blocks.kill_blocks_from_json(None) == ()
    assert kill_blocks.kill_blocks_from_json([block.to_json()]) == (block,)
    record = block.to_json()
    for change, message in (
        ({"name": "  "}, "needs a name"),
        ({"length_m": 1.0}, "length"),
        ({"width_m": 5000.0}, "width"),
        ({"height_m": "tall"}, "not a number"),
        ({"center": [1.0, 2.0]}, "three numbers"),
        ({"center": [1.0, float("nan"), 2.0]}, "not a number"),
        ({"heading_deg": True}, "not a number"),
    ):
        with pytest.raises(KillBlockError, match=message):
            KillBlock.from_json({**record, **change})
    with pytest.raises(KillBlockError, match="no 'width_m'"):
        KillBlock.from_json({key: value for key, value in record.items() if key != "width_m"})
    with pytest.raises(KillBlockError, match="same name"):
        kill_blocks.kill_blocks_from_json([record, record])
    with pytest.raises(KillBlockError, match="at most"):
        kill_blocks.kill_blocks_from_json(
            [{**record, "name": f"Block {index}"} for index in range(40)]
        )
    with pytest.raises(KillBlockError, match="must be a list"):
        kill_blocks.kill_blocks_from_json({"blocks": []})


def test_a_track_keeps_its_kill_blocks(tmp_path: Path) -> None:
    blocks = (
        KillBlock("Lower road", (950.0, 44.0, 816.0), 60.0, 30.0, 16.0, heading_deg=90.0),
        KillBlock("Short cut", (700.0, 20.0, 300.0), 20.0, 20.0, 10.0),
    )
    track = Track(
        id="two-taps",
        name="Two Taps",
        map_path=tmp_path / "map.Map.Gbx",
        map_uid="ydHaoKk4H0nZNMRD8nHa8OqubVe",
        centerline="tracks/two-taps/centerline.csv",
        kill_blocks=blocks,
    )
    path = write_track(tmp_path, track)
    saved = json.loads(path.read_text(encoding="utf-8"))["kill_blocks"]
    assert [entry["name"] for entry in saved] == ["Lower road", "Short cut"]
    assert read_track(tmp_path, "two-taps").kill_blocks == blocks
    # A track without blocks has no entry, as before there were any.
    plain = Track(
        id="plain",
        name="Plain",
        map_path=tmp_path / "map.Map.Gbx",
        map_uid="ydHaoKk4H0nZNMRD8nHa8OqubVe",
        centerline="tracks/plain/centerline.csv",
    )
    assert "kill_blocks" not in json.loads(write_track(tmp_path, plain).read_text(encoding="utf-8"))
    assert read_track(tmp_path, "plain").kill_blocks == ()
    # A record with an unusable block is refused with the reason.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["kill_blocks"][0]["length_m"] = 0.5
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(TrackError, match=r"kill blocks.*length"):
        read_track(tmp_path, "two-taps")


def test_the_editor_reads_what_was_typed_and_says_what_is_wrong() -> None:
    block = KillBlock("Lower road", (950.25, 44.0, 816.0), 60.0, 30.0, 16.0, heading_deg=90.0)
    values = kill_blocks.form_values(block)
    assert values == {
        "name": "Lower road", "x": "950.2", "y": "44.0", "z": "816.0",
        "length": "60", "width": "30", "height": "16", "heading": "90",
    }  # fmt: skip
    assert [field for field, _label in kill_blocks.FORM_FIELDS] == list(values)
    typed = {**values, "x": " 950,25 ", "width": "42.5", "heading": "450", "name": " Left side "}
    read = kill_blocks.block_from_form(typed)
    assert read == KillBlock("Left side", (950.25, 44.0, 816.0), 60.0, 42.5, 16.0, 90.0)
    with pytest.raises(KillBlockError, match=r"Width \(m\): 'wide' is not a number"):
        kill_blocks.block_from_form({**values, "width": "wide"})
    with pytest.raises(KillBlockError, match="Centre X: '' is not a number"):
        kill_blocks.block_from_form({**values, "x": ""})
    with pytest.raises(KillBlockError, match="length must be from 2 to 2000 m"):
        kill_blocks.block_from_form({**values, "length": "0"})
    with pytest.raises(KillBlockError, match="needs a name"):
        kill_blocks.block_from_form({**values, "name": ""})


def test_a_block_over_the_maps_own_line_is_warned_about(tmp_path: Path) -> None:
    file = tmp_path / "centerline.csv"
    file.write_text(
        "# format=tmrl-centerline-v1\n# x,y,z,checkpoint\n"
        + "".join(f"{100.0 + 4 * step:.6f},40.000000,200.000000,0\n" for step in range(50))
        + "not,a,point\n",
        encoding="utf-8",
    )
    line = kill_blocks.read_line_points(file)
    assert len(line) == 50 and line[0] == (100.0, 40.0, 200.0) and line[-1][0] == 296.0
    assert kill_blocks.read_line_points(tmp_path / "missing.csv") == []
    beside = KillBlock("Beside", (200.0, 40.0, 240.0), 40.0, 40.0, 16.0)
    across = KillBlock("Across", (200.0, 40.0, 200.0), 20.0, 40.0, 16.0, heading_deg=90.0)
    assert kill_blocks.line_warnings([beside], line) == []
    (warning,) = kill_blocks.line_warnings([beside, across], line)
    assert "'Across' covers about 20 m of the map's own line" in warning
    # Seen from above, a block's corners turn with its direction.
    corners = kill_blocks.block_corners(across)
    assert sorted((round(x), round(z)) for x, z in corners) == [
        (190, 180), (190, 220), (210, 180), (210, 220),
    ]  # fmt: skip
    # The picture keeps the same scale both ways and stays inside its frame.
    view = kill_blocks.PlanView.fit([(100.0, 180.0), (296.0, 240.0)], 400, 300)
    left, top = view.place(100.0, 180.0)
    right, bottom = view.place(296.0, 240.0)
    assert (right - left) / 196.0 == pytest.approx((bottom - top) / 60.0)
    assert 20 <= left < right <= 380 and 20 <= top < bottom <= 280
    assert kill_blocks.PlanView.fit([], 400, 300).place(0.0, 0.0) == (74.0, 24.0)  # no points


class _Telemetry:
    def __init__(self, frames: list[object], *, connects: bool = True) -> None:
        self.frames, self.connects, self.closed = frames, connects, False

    def connect(self) -> None:
        from tmrl_speedrun.bridge.client import TelemetryDisconnected

        if not self.connects:
            raise TelemetryDisconnected("no plugin")

    def read(self) -> object:
        if not self.frames:
            raise TimeoutError
        frame = self.frames.pop(0)
        if isinstance(frame, Exception):
            raise frame
        return frame

    def close(self) -> None:
        self.closed = True


def test_the_cars_position_is_read_from_the_game() -> None:
    from types import SimpleNamespace

    def frame(valid: bool) -> object:
        return SimpleNamespace(
            valid=valid, position=(950.0, 42.5, 816.0), forward=(1.0, 0.0, 0.0),
            map_uid_fingerprint=1733934,
        )  # fmt: skip

    # Packets from a menu carry no car; the first one from a race is used.
    client = _Telemetry([frame(False), TimeoutError(), frame(True)])
    pose = kill_blocks.read_car_pose(client=client)
    assert pose == kill_blocks.CarPose((950.0, 42.5, 816.0), (1.0, 0.0, 0.0), 1733934)
    assert client.closed
    silent = _Telemetry([frame(False)])
    with pytest.raises(kill_blocks.CarPoseError, match="be in a race"):
        kill_blocks.read_car_pose(client=silent, timeout_s=0.05)
    assert silent.closed
    absent = _Telemetry([], connects=False)
    with pytest.raises(kill_blocks.CarPoseError, match="not answering"):
        kill_blocks.read_car_pose(client=absent)
    assert absent.closed


def test_blocks_moved_in_the_game_and_blocks_changed_here_stay_the_same(tmp_path: Path) -> None:
    import os

    uid = "ydHaoKk4H0nZNMRD8nHa8OqubVe"
    file = kill_blocks.game_file(uid, tmp_path / "storage")
    assert file == tmp_path / "storage" / f"{uid}.json"
    assert kill_blocks.game_file(uid).parent.name == "TMRLKillBlocks"
    mine = (KillBlock("Lower road", (950.0, 44.0, 816.0), 60.0, 30.0, 16.0, heading_deg=90.0),)
    # Nothing in the game yet: with no blocks nothing is written, with blocks the file is.
    assert kill_blocks.sync_with_game((), 100.0, file, uid) == ("same", ())
    assert not file.exists() and kill_blocks.read_game_blocks(file) is None
    assert kill_blocks.sync_with_game(mine, 100.0, file, uid) == ("to_game", mine)
    assert kill_blocks.read_game_blocks(file) == mine
    assert kill_blocks.sync_with_game(mine, 100.0, file, uid) == ("same", mine)
    # The game keeps numbers a little less exactly: that is not a change.
    raw = json.loads(file.read_text(encoding="utf-8"))
    assert raw["map_uid"] == uid and raw["blocks"][0]["x"] == 950.0
    raw["blocks"][0]["x"] = 950.0049
    file.write_text(json.dumps(raw), encoding="utf-8")
    os.utime(file, (500.0, 500.0))
    assert kill_blocks.sync_with_game(mine, 100.0, file, uid) == ("same", mine)
    # The player drags the block in the game and adds one: the file is newer and wins.
    raw["blocks"][0]["z"] = 830.5
    raw["blocks"].append(
        {"name": "Lower road", "x": 1.0, "y": 2.0, "z": 3.0, "length_m": 10.0, "width_m": 8.0,
         "height_m": 6.0, "heading_deg": 725.0}
    )  # fmt: skip
    raw["blocks"].append({"name": "Too small", "x": 1, "y": 2, "z": 3, "length_m": 0.5,
                          "width_m": 8, "height_m": 6})  # fmt: skip
    raw["blocks"].append("not a block")
    file.write_text(json.dumps(raw), encoding="utf-8")
    os.utime(file, (500.0, 500.0))
    what, blocks = kill_blocks.sync_with_game(mine, 100.0, file, uid)
    assert what == "from_game" and [block.name for block in blocks] == [
        "Lower road",
        "Lower road (2)",
    ]
    assert blocks[0].center == (950.0049, 44.0, 830.5) and blocks[1].heading_deg == 5.0
    # The player then changes the blocks in the panel: the record is newer and is written out.
    edited = (dataclasses_replace(blocks[0], width_m=44.0),)
    assert kill_blocks.sync_with_game(edited, 900.0, file, uid) == ("to_game", edited)
    assert kill_blocks.same_blocks(kill_blocks.read_game_blocks(file), edited)
    # Removing every block here empties the file too, so the game stops showing them.
    assert kill_blocks.sync_with_game((), 2e10, file, uid) == ("to_game", ())
    assert kill_blocks.read_game_blocks(file) == ()
    # A file that is not the plugin's is left alone.
    file.write_text("{broken", encoding="utf-8")
    assert kill_blocks.read_game_blocks(file) is None
    assert not kill_blocks.same_blocks(mine, ()) and kill_blocks.same_blocks((), ())


def test_a_cars_body_counts_and_a_block_cannot_be_cut_through_between_two_looks() -> None:
    block = KillBlock("Corner", (100.0, 40.0, 200.0), length_m=20.0, width_m=20.0, height_m=8.0)
    reach = kill_blocks.CAR_REACH_M
    # The car's middle is a metre outside: its body touches the block.
    beside = (111.0, 40.0, 200.0)
    assert not block.contains(beside) and block.contains(beside, reach)
    assert kill_blocks.block_entered([block], beside) is None
    assert kill_blocks.block_entered([block], beside, margin=reach) is block
    assert kill_blocks.block_entered([block], (111.5, 40.0, 200.0), margin=reach) is None
    # The reach is sideways and lengthways only: a block that ends under a road does not
    # reach the cars on it.
    assert not block.contains((100.0, 44.5, 200.0), reach)
    # A fast car cuts the corner between two looks: both ends are outside, the stretch
    # between them is not.
    before, after = (107.0, 40.0, 188.0), (112.0, 40.0, 193.0)
    assert not block.contains(before) and not block.contains(after)
    assert kill_blocks.block_entered([block], after) is None
    assert kill_blocks.block_entered([block], after, previous=before) is block
    # A stretch that passes well clear of the block is left alone.
    clear = ((120.0, 40.0, 185.0), (125.0, 40.0, 190.0))
    assert kill_blocks.block_entered([block], clear[1], previous=clear[0], margin=reach) is None
    # Of two blocks along the stretch, the one reached first is the one reported.
    far = KillBlock("Further", (160.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    near = KillBlock("Nearer", (130.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    through = kill_blocks.block_entered(
        [far, near], (170.0, 40.0, 200.0), previous=(110.5, 40.0, 200.0)
    )
    assert through is near
    # A car that did not move, and no blocks at all.
    assert kill_blocks.block_entered([block], beside, previous=beside) is None
    assert kill_blocks.block_entered([], beside, previous=before, margin=reach) is None


def test_which_old_laps_a_changed_set_of_blocks_still_allows() -> None:
    first = KillBlock("Block 1", (100.0, 40.0, 200.0), 20.0, 10.0, 8.0, 30.0)
    second = KillBlock("Block 2", (300.0, 40.0, 200.0), 20.0, 10.0, 8.0)
    allowed = kill_blocks.laps_still_allowed
    assert allowed([], []) and allowed([first], []) and allowed([first, second], [second])
    # A new block, or one that was moved or resized, may lie on a lap driven before.
    assert not allowed([], [first]) and not allowed([first], [first, second])
    assert not allowed([first], [dataclasses_replace(first, center=(100.0, 40.0, 203.0))])
    assert not allowed([first], [dataclasses_replace(first, width_m=12.0)])
    # Its name and the order do not matter, nor the last centimetre the game rounds away.
    renamed = dataclasses_replace(first, name="Wide entry", center=(100.01, 40.0, 200.0))
    assert allowed([second, first], [renamed, second])

    # A driven path: through the block between two looks, beside it within the car's
    # body, and clear of it.
    block = KillBlock("Wall", (120.0, 40.0, 200.0), 2.0, 40.0, 8.0, 90.0)
    through = [(100.0, 40.0, 200.0), (110.0, 40.0, 200.0), (130.0, 40.0, 200.0)]
    assert kill_blocks.block_on_path([second, block], through) is block
    grazing = [(100.0, 40.0, 221.0), (140.0, 40.0, 221.0)]  # 1 m outside its 40 m width
    assert kill_blocks.block_on_path([block], grazing) is block
    clear = [(100.0, 40.0, 223.0), (140.0, 40.0, 223.0)]
    assert kill_blocks.block_on_path([block], clear) is None
    assert kill_blocks.block_on_path([block], []) is None
    assert kill_blocks.block_on_path([], through) is None


def test_a_block_can_be_put_on_the_map_with_no_car_to_read() -> None:
    # A click on the picture is turned back into the map's own place.
    view = kill_blocks.PlanView.fit([(0.0, 0.0), (200.0, 100.0)], 440, 440)
    for x, z in ((0.0, 0.0), (37.5, 80.25), (200.0, 100.0)):
        back = view.unplace(*view.place(x, z))
        assert back == pytest.approx((x, z))
    # The block takes its height and way from the nearest point of the line: a road going
    # along +x at 30 m up, then turning to +z at 50 m up.
    line = [(0.0, 30.0, 0.0), (50.0, 30.0, 0.0), (100.0, 30.0, 0.0), (100.0, 50.0, 50.0),
            (100.0, 50.0, 100.0)]  # fmt: skip
    along_x = kill_blocks.block_on_map("Block 1", 48.0, 3.0, line)
    assert along_x is not None and along_x.heading_deg == pytest.approx(90.0)
    on_road = kill_blocks.block_at_car("x", (48.0, 30.0, 3.0), (1.0, 0.0, 0.0))
    assert along_x.center == pytest.approx(on_road.center)  # on the road there, not above it
    along_z = kill_blocks.block_on_map("Block 2", 97.0, 99.0, line, length_m=12.0)
    assert along_z is not None and along_z.heading_deg == pytest.approx(0.0)
    assert along_z.length_m == 12.0 and along_z.center[1] > along_x.center[1]
    # Without a line there is nothing to place it by.
    assert kill_blocks.block_on_map("Block 3", 0.0, 0.0, [(0.0, 0.0, 0.0)]) is None
