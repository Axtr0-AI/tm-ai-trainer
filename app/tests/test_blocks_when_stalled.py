"""A stalled league and the block step: when it is due, and what the trainer does after it."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import forever_league as league
from tmrl_speedrun.forever_training import SESSION_LIMITS_FILE, SessionLimits

ROOT = Path(__file__).resolve().parents[1]


class _Awake:
    """Stands in for the trainer's keep-awake lock: a test leaves this PC's sleep alone."""

    def start(self) -> str:
        return "Kept awake (test)."

    def stop(self) -> None:
        pass


def _load_trainer_tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "train_forever_blocks", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    # A league started here neither keeps this PC awake nor depends on its free disk space
    # (a fresh copy of the module each time, so nothing else sees these).
    module.KeepAwake = _Awake
    module.lowest_free_space = lambda folders: None
    return module


def test_the_limits_keep_the_block_step_and_stall_at_the_sooner_of_the_two(
    tmp_path: Path,
) -> None:
    file = tmp_path / SESSION_LIMITS_FILE
    assert SessionLimits().stall_minutes() is None
    # Without the step the file is as it always was.
    assert SessionLimits(polish_after_stall_minutes=120.0).to_json() == {
        "max_training_laps": None, "max_minutes": None, "stop_below_ms": None,
        "polish_after_stall_minutes": 120.0,
    }  # fmt: skip
    assert SessionLimits(blocks_after_stall_minutes=60.0).to_json()["blocks_after_stall_minutes"]
    limits = SessionLimits(polish_after_stall_minutes=120.0, blocks_after_stall_minutes=60.0)
    limits.write(file)
    assert SessionLimits.load(file) == limits and limits.stall_minutes() == 60.0
    assert "try a kill block after 60 minutes" in limits.describe()
    assert SessionLimits(blocks_after_stall_minutes=30.0).stall_minutes() == 30.0
    assert SessionLimits(polish_after_stall_minutes=120.0).stall_minutes() == 120.0
    # A limits file from before the step, or a bad value, is the step switched off.
    file.write_text(json.dumps({"polish_after_stall_minutes": 120}), encoding="utf-8")
    assert SessionLimits.load(file).blocks_after_stall_minutes is None
    file.write_text(json.dumps({"blocks_after_stall_minutes": -5}), encoding="utf-8")
    assert SessionLimits.load(file).blocks_after_stall_minutes is None


def test_a_league_stalls_for_the_block_step_alone(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    clock, lines = [0.0], []
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    root = tmp_path / "lg"
    root.mkdir()
    aggregator = league.LeagueAggregator(
        root, tmp_path, spec, eval_every_episodes=10, log=lines.append, clock=lambda: clock[0]
    )
    aggregator.start_session()
    limits_file = root / SESSION_LIMITS_FILE
    SessionLimits(blocks_after_stall_minutes=10.0).write(limits_file)
    board = league.FileChampionBoard(root)
    # Without a champion there is no lap to put a block on.
    clock[0] = 3_600.0
    assert aggregator.limit_reached(limits_file) is None
    assert aggregator.stalled_minutes() is None
    assert board.publish(
        member="lg-m01", time_ms=53_000.0, learner={}, actor_payload={}, protocol="p"
    )
    aggregator.poll(active={"lg-m01", "lg-m02"})
    clock[0] += 9 * 60.0
    assert aggregator.limit_reached(limits_file) is None
    assert aggregator.stalled_minutes() == pytest.approx(9.0)
    clock[0] += 61.0
    reason = aggregator.limit_reached(limits_file) or ""
    assert reason.startswith(league.STALL_REASON) and "10 min" in reason
    # With the fine-tuning asked for later, the league still stops at the sooner one.
    SessionLimits(polish_after_stall_minutes=120.0, blocks_after_stall_minutes=10.0).write(
        limits_file
    )
    assert (aggregator.limit_reached(limits_file) or "").startswith(league.STALL_REASON)
    SessionLimits(polish_after_stall_minutes=120.0).write(limits_file)
    assert aggregator.limit_reached(limits_file) is None


def test_the_block_step_runs_as_the_leagues_own_tool_and_its_result_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    sys.path.insert(0, str(ROOT / "tools"))
    import auto_detour

    monkeypatch.setattr(auto_detour, "AUTO_ROOT", tmp_path / "auto")
    fake = tmp_path / "fake_detour.py"
    fake.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "run = args[args.index('--run') + 1]\n"
        "stop = Path(args[args.index('--stop-file') + 1])\n"
        "print('fake block step of', run, 'stop file there:', stop.exists(), flush=True)\n"
        "if run.endswith('fail'):\n"
        "    sys.exit(3)\n"
        "if run.endswith('stop'):\n"
        "    stop.write_text('stop\\n', encoding='utf-8')\n"
        "    sys.exit(0)\n"
        f"folder = Path(r'{tmp_path}') / 'auto' / run / 'champion-0'\n"
        "folder.mkdir(parents=True)\n"
        "(folder / 'result.json').write_text(json.dumps({'kept': run.endswith('kept')}))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tool, "AUTO_DETOUR_SCRIPT", fake)

    def step(name: str) -> tuple[str, str]:
        root = tmp_path / name
        root.mkdir()
        # A stop request left over from the league's own stop must not end the step.
        (root / tool.STOP_FILE).write_text("left over\n", encoding="utf-8")
        assert tool.blocks_tried(root) is False
        outcome = tool.try_blocks(root)
        assert not (root / tool.STOP_FILE).exists()
        return outcome, (root / "console.log").read_text(encoding="utf-8")

    outcome, text = step("lg-kept")
    assert outcome == "kept" and "a kill block is tried" in text
    assert "fake block step of lg-kept stop file there: False" in text
    assert tool.blocks_tried(tmp_path / "lg-kept") is True
    assert step("lg-plain")[0] == "not kept"
    outcome, text = step("lg-fail")
    assert outcome == "error" and "exit code 3" in text
    assert step("lg-stop")[0] == "stopped"
    assert tool.blocks_tried(tmp_path / "lg-stop") is False
    parser = tool.build_parser()
    assert parser.parse_args(["train"]).blocks_when_stalled is None
    assert parser.parse_args(["train", "--blocks-when-stalled", "90"]).blocks_when_stalled == 90.0


def test_the_block_step_is_given_what_is_left_of_the_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    sys.path.insert(0, str(ROOT / "tools"))
    import auto_detour

    monkeypatch.setattr(auto_detour, "AUTO_ROOT", tmp_path / "auto")
    fake = tmp_path / "fake_detour.py"
    fake.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "run = args[args.index('--run') + 1]\n"
        f"folder = Path(r'{tmp_path}') / 'auto' / run / 'champion-0'\n"
        "folder.mkdir(parents=True)\n"
        "(folder / 'argv.json').write_text(json.dumps(args))\n"
        "if '--max-minutes' in args and float(args[args.index('--max-minutes') + 1]) < 9:\n"
        "    (folder / 'status.json').write_text(json.dumps({'state': 'out of time'}))\n"
        "else:\n"
        "    (folder / 'result.json').write_text(json.dumps({'kept': False}))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tool, "AUTO_DETOUR_SCRIPT", fake)

    def argv(name: str) -> list[str]:
        file = tmp_path / "auto" / name / "champion-0" / "argv.json"
        return list(json.loads(file.read_text(encoding="utf-8")))

    for name in ("lg-none", "lg-long", "lg-short"):
        (tmp_path / name).mkdir()
    assert tool.try_blocks(tmp_path / "lg-none") == "not kept"
    assert "--max-minutes" not in argv("lg-none")
    assert tool.try_blocks(tmp_path / "lg-long", minutes_left=42.34) == "not kept"
    assert argv("lg-long")[-2:] == ["--max-minutes", "42.3"]
    # Too little left for a trial: nothing was tried and nothing written down.
    assert tool.try_blocks(tmp_path / "lg-short", minutes_left=5.0) == "out of time"
    assert tool.blocks_tried(tmp_path / "lg-short") is False


def test_after_the_block_step_the_league_trains_on_or_is_fine_tuned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    sessions: list[Any] = []
    fine_tuned: list[str] = []
    script: list[dict[str, bool]] = []
    steps: list[str] = []
    given: list[float | None] = []  # what each step was told is left of the time limit

    def session(args: argparse.Namespace, spec: Any, after: dict[str, bool]) -> int:
        sessions.append((spec, args.max_minutes))
        after.update(script.pop(0))
        return 0

    def step(_root: Path, minutes_left: float | None = None) -> str:
        given.append(minutes_left)
        return steps.pop(0)

    monkeypatch.setattr(tool, "league_session", session)
    monkeypatch.setattr(tool, "try_blocks", step)
    monkeypatch.setattr(tool, "fine_tune_champion", lambda root: fine_tuned.append(root.name) or 0)
    monkeypatch.setattr(tool, "read_league_spec", lambda _file: "as recorded")
    monkeypatch.setattr(tool, "run_root", lambda name: tmp_path / name)

    def league_run(minutes: float | None = None) -> int:
        sessions.clear()
        fine_tuned.clear()
        return tool.command_league(argparse.Namespace(run_name="lg", max_minutes=minutes), None)

    # A kept driver: the league trains on from it, and a later stall is handled as usual.
    script[:], steps[:] = [{"blocks": True, "polish": True}, {"polish": True}], ["kept"]
    assert league_run() == 0
    assert [spec for spec, _minutes in sessions] == [None, "as recorded"]
    assert fine_tuned == ["lg"] and script == [] and steps == []
    # No block helped and the fine-tuning is due: it follows at once.
    script[:], steps[:] = [{"blocks": True, "polish": True}], ["not kept"]
    assert league_run() == 0 and len(sessions) == 1 and fine_tuned == ["lg"]
    # No block helped and nothing else is due: training goes on.
    script[:], steps[:] = [{"blocks": True, "polish": False}, {}], ["not kept"]
    assert league_run() == 0 and len(sessions) == 2 and fine_tuned == []
    # A step that failed leaves the league as it was: training goes on.
    script[:], steps[:] = [{"blocks": True}, {}], ["error"]
    assert league_run() == 0 and len(sessions) == 2 and fine_tuned == []
    # Stopped during the step: the session ends there.
    script[:], steps[:] = [{"blocks": True, "polish": True}], ["stopped"]
    assert league_run() == 0 and len(sessions) == 1 and fine_tuned == []
    # A time limit counts over the whole run, the step included.
    script[:], steps[:] = [{"blocks": True}], ["kept"]
    assert league_run(minutes=0.5) == 0 and len(sessions) == 1
    script[:], steps[:] = [{"blocks": True}, {}], ["kept"]
    given.clear()
    assert league_run(minutes=600.0) == 0 and len(sessions) == 2
    assert sessions[0][1] == 600.0 and 599.0 < sessions[1][1] <= 600.0
    # The step itself is told what is left of it, and with no limit, nothing.
    assert len(given) == 1 and given[0] is not None and 599.0 < given[0] <= 600.0
    given.clear()
    script[:], steps[:] = [{"blocks": True}, {}], ["not kept"]
    assert league_run() == 0 and given == [None]
    # A step with no room for a trial tried nothing: training goes on, as after "not kept".
    script[:], steps[:] = [{"blocks": True}, {}], ["out of time"]
    assert league_run(minutes=600.0) == 0 and len(sessions) == 2 and fine_tuned == []
    # Without the step everything is as before.
    script[:] = [{"polish": True}]
    assert league_run() == 0 and len(sessions) == 1 and fine_tuned == ["lg"]
    script[:] = [{}]
    assert league_run() == 0 and fine_tuned == []


def test_the_panel_has_the_step_off_until_it_is_switched_on() -> None:
    pytest.importorskip("tkinter")
    spec = importlib.util.spec_from_file_location(
        "forever_control_panel_blocks", ROOT / "tools" / "forever_control_panel.py"
    )
    assert spec is not None and spec.loader is not None
    panel = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = panel
    spec.loader.exec_module(panel)
    # As it was: only the fine-tuning is asked for.
    assert panel.PanelSettings().limits() == SessionLimits(polish_after_stall_minutes=120.0)
    assert panel.PanelSettings().kill_blocks_when_stalled is None
    on = panel.PanelSettings(kill_blocks_when_stalled=90)
    assert on.limits() == SessionLimits(
        polish_after_stall_minutes=120.0, blocks_after_stall_minutes=90.0
    )
    saved = panel.PanelSettings.from_json({"kill_blocks_when_stalled": 5})
    assert saved.kill_blocks_when_stalled is None  # 5 minutes is too few
    assert panel.PanelSettings.from_json({"kill_blocks_when_stalled": 45}).limits() == (
        SessionLimits(polish_after_stall_minutes=120.0, blocks_after_stall_minutes=45.0)
    )
    # Settings saved before the step was there load with it off.
    before = panel.PanelSettings.from_json({"polish_stall_minutes": 60})
    assert before.kill_blocks_when_stalled is None


def test_a_block_trials_copy_of_a_track_is_never_listed(tmp_path: Path) -> None:
    import shutil

    from tmrl_speedrun import tracks

    root = tmp_path / "tracks"
    shutil.copytree(ROOT / "tracks" / "tmrl-train", root / "tmrl-train")
    record = json.loads((root / "tmrl-train" / "track.json").read_text(encoding="utf-8"))
    copy = root / "tmrl-train-blk-lg-d1"
    shutil.copytree(root / "tmrl-train", copy)
    record["id"] = copy.name
    record["centerline"] = f"tracks/{copy.name}/centerline.csv"
    (copy / "track.json").write_text(json.dumps(record), encoding="utf-8")
    assert [track.id for track in tracks.list_tracks(root)] == [
        "tmrl-train",
        "tmrl-train-blk-lg-d1",
    ]
    (copy / tracks.TRIAL_TRACK_MARKER).write_text("block trial of league lg\n", encoding="utf-8")
    # Not in a list, so it cannot be chosen in the panel; a trial's league still loads it.
    assert [track.id for track in tracks.list_tracks(root)] == ["tmrl-train"]
    assert tracks.read_track(root, copy.name).id == copy.name


def test_the_step_and_the_record_board_are_refused_where_they_cannot_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun import tracks, trail

    tool = _load_trainer_tool()
    # The game's own kill-block file is never read or written by a test.
    monkeypatch.setenv(tool.NO_GAME_KILL_BLOCKS_ENV, "1")
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    monkeypatch.setattr(tool, "TRACKS_ROOT", tmp_path / "tracks")
    map_file = tmp_path / "m.Map.Gbx"
    map_file.write_bytes(b"map")
    parser = tool.build_parser()

    def train(name: str, *words: str) -> int:
        return int(tool.command_train(parser.parse_args(["train", "--run-name", name, *words])))

    # A single run has no league to try a block in, keep a record for, or put scouts in.
    for words, message in (
        (["--blocks-when-stalled", "60"], "--blocks-when-stalled is for a league with one"),
        (["--record-board"], "--record-board is for a league with one learner"),
        (["--learner-noise-scouts", "2"], "noise scouts .* are cars of a league with one"),
    ):
        with pytest.raises(SystemExit, match=message):
            train("solo", *words)
    assert not (runs / "solo").exists()
    # A league whose cars each learn for themselves, new or made before.
    gym = ["--backend", "tickgym", "--map", str(map_file), "--fresh", "--league-members", "3"]
    with pytest.raises(SystemExit, match="--blocks-when-stalled and --record-board need a league"):
        train("cpu", *gym, "--blocks-when-stalled", "60", "--record-board")
    assert not (runs / "cpu").exists()
    tool.create_league(runs / "old", parser.parse_args(["train", "--run-name", "old", *gym]))
    with pytest.raises(SystemExit, match="each learn for themselves"):
        train("old", "--record-board")
    # A league made before keeps its noise scouts: asked for others, it is not started.
    with pytest.raises(SystemExit, match="was made with 0 noise scout"):
        train("old", "--learner-noise-scouts", "2")
    made = parser.parse_args(["train", "--run-name", "ns", "--learner-noise-scouts", "2"])
    spec = league.LeagueSpec(
        members=league.default_members("ns", 4),
        shared_learner=league.SharedLearnerSpec(noise_scouts=2),
    )
    assert tool.one_learner_refusal(made, runs / "ns", spec) is None  # the same: as made
    # A map added with no lap: no line from a driven lap to judge a box by. (The record
    # board needs no line.)
    no_lap = tracks.Track(
        id="no-lap", name="No lap", map_path=map_file, map_uid="uid_1",
        centerline="tracks/no-lap/centerline.csv", fall_below_m=15.0,
        source=trail.EXPLORE_SOURCE,
    )  # fmt: skip
    tracks.write_track(tmp_path / "tracks", no_lap)
    with pytest.raises(SystemExit, match="a map added with no lap has none"):
        train("nl", "--track", "no-lap", "--fresh", "--league-members", "3",
              "--shared-learner", "cuda", "--blocks-when-stalled", "60")  # fmt: skip
    assert not (runs / "nl").exists()
    args = parser.parse_args(["train", "--run-name", "nl", "--track", "no-lap", "--fresh",
                              "--league-members", "3", "--shared-learner", "cuda",
                              "--record-board"])  # fmt: skip
    assert tool.one_learner_refusal(args, runs / "nl", None) is None
    # Nothing asked for: nothing to refuse, whatever the league.
    plain = parser.parse_args(["train", "--run-name", "old"])
    assert tool.one_learner_refusal(plain, runs / "old", None) is None
    assert tool.single_run_refusal(plain) is None
    # A league's own car is given the record board by its league.
    car = parser.parse_args(["train", "--run-name", "lg-m01", "--league", "lg", "--record-board"])
    assert tool.single_run_refusal(car) is None
