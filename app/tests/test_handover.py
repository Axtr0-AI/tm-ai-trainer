"""IQN + SAC in one go (tools/handover.py): the steps' commands, their order, a stop and a
carry-on, what happens without an IQN lap or past the gate, and the panel's choice."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str, file: str) -> Any:
    found = importlib.util.spec_from_file_location(name, ROOT / "tools" / file)
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    sys.modules[found.name] = module
    found.loader.exec_module(module)
    return module


handover = _load_tool("handover_under_test", "handover.py")

RUN = "wk1"
MAP = "C:/maps/wk1.Map.Gbx"
NEW_LEAGUE = [
    "--eval-every", "10", "--laps-per-side", "8", "--promote-margin-ms", "10",
    "--rollback-after", "3", "--track", "wk1", "--gym-sight", "rays-v1",
    "--league-members", "10", "--shared-learner", "cuda", "--learner-lean",
    "--learner-replay-on-card", "--learner-fast", "--learner-batch", "1024",
    "--no-learner-explore",
]  # fmt: skip
HANDOVER = [
    "--handover", "--handover-sac-minutes", "105", "--handover-iqn-minutes", "90",
    "--handover-iqn-config", "configs/iqn/linesight-v2-g995.toml",
    "--handover-iqn-cars", "configs/iqn/cars-short-g995.toml",
]  # fmt: skip
LIMITS = ["--max-minutes", "600", "--polish-when-stalled", "30"]
FINAL_ONLY = ["--record-board"]
STANDARD = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
FIXED = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-slow-fixedtemp.toml"


def words(*extra: str) -> list[str]:
    return ["train", "--run-name", RUN, *NEW_LEAGUE, *LIMITS, *FINAL_ONLY, *HANDOVER,
            "--fresh", *extra]  # fmt: skip


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The tool's folders under a temporary project, with the fixed-temperature recipe."""

    monkeypatch.setattr(handover, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(handover, "RUNS_ROOT", tmp_path / "runs" / "forever")
    monkeypatch.setattr(handover, "HANDOVER_ROOT", tmp_path / "runs" / "handover")
    monkeypatch.setattr(handover, "DISTILL_ROOT", tmp_path / "runs" / "distill")
    monkeypatch.setattr(handover, "CONFIGS_DIR", tmp_path / "configs")
    (tmp_path / "configs").mkdir()
    (tmp_path / FIXED).write_text("# fixed\n", encoding="utf-8")
    return tmp_path


class FakeSteps:
    """Stands in for the steps' processes: records each command and does what the real one
    would leave behind (a league's record and champion, the copy's file)."""

    def __init__(self, root: Path, *, iqn_lap: bool = True, copy_ok: bool = True,
                 gate: bool = True, stop_in: str | None = None,
                 sac_lap: bool = True) -> None:  # fmt: skip
        self.root = root
        self.commands: list[list[str]] = []
        self.iqn_lap, self.copy_ok, self.gate, self.stop_in = iqn_lap, copy_ok, gate, stop_in
        self.sac_lap = sac_lap

    def __call__(self, command: list[str], **_kwargs: Any) -> tuple[int, float, bool]:
        self.commands.append(command)
        forever = self.root / "runs" / "forever"
        if "train" in command:
            run = command[command.index("--run-name") + 1]
            folder = forever / run
            folder.mkdir(parents=True, exist_ok=True)
            record = {"config": STANDARD, "backend": {"kind": "tickgym", "sight": "rays-v1"}}
            (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
            (folder / "learner-state.pt").write_bytes(b"state")
            lap = {f"{RUN}-iqn": self.iqn_lap, f"{RUN}-sac": self.sac_lap}.get(run, True)
            if lap:
                (folder / "league-best.pt").write_bytes(b"best")
            if self.stop_in == run:
                self.stop_in = None
                return 75, 12.0, True
            return 0, 60.0, False
        if "dagger" in command:
            if self.copy_ok:
                folder = self.root / "runs" / "distill" / RUN
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "student-best.pt").write_bytes(b"student")
                return 0, 30.0, False
            return 1, 3.0, False
        if "seed-league" in command:
            return (0 if self.gate or "--ignore-gate" in command else 1), 0.5, False
        raise AssertionError(command)


def run_tool(root: Path, steps: FakeSteps, said: list[str] | None = None) -> int:
    plan = handover.plan_from(RUN, handover.split_options(words()[1:], ("--run-name",))[0])
    say = said.append if said is not None else (lambda _text: None)
    return handover.Handover(plan, say=say, runner=steps).run()


def option(command: list[str], name: str) -> str | None:
    return handover.option_value(command, name)


def test_the_plan_takes_the_panels_command_apart() -> None:
    plan = handover.plan_from(RUN, handover.split_options(words()[1:], ("--run-name",))[0])
    assert plan.new_league == NEW_LEAGUE
    assert plan.limits == LIMITS and plan.final_only == FINAL_ONLY
    assert plan.common == [
        "--eval-every", "10", "--laps-per-side", "8", "--promote-margin-ms", "10",
        "--rollback-after", "3",
    ]  # fmt: skip
    assert (plan.sac_minutes, plan.iqn_minutes, plan.cars) == (105.0, 90.0, 10)
    assert (plan.sac_run, plan.iqn_run) == ("wk1-sac", "wk1-iqn")
    with pytest.raises(handover.HandoverError, match="from scratch"):
        handover.plan_from(RUN, [*NEW_LEAGUE, "--source-run", "other"])
    with pytest.raises(handover.HandoverError, match="GPU learner"):
        handover.plan_from(RUN, ["--league-members", "10"])
    with pytest.raises(handover.HandoverError, match="more than 0"):
        handover.plan_from(RUN, [*NEW_LEAGUE, "--handover-iqn-minutes", "0"])
    # Both ways of giving a value are understood; the trainer takes the last one.
    assert handover.split_options(["--a=1", "--b", "--a", "2"], ("--a",)) == (
        ["--b"], ["--a=1", "--a", "2"]
    )  # fmt: skip
    assert handover.option_value(["--a=1", "--a", "2"], "--a") == "2"


def test_each_step_is_started_as_tested(places: Path) -> None:
    steps = FakeSteps(places)
    said: list[str] = []
    assert run_tool(places, steps, said) == 0
    sac, iqn, dagger, seed, final = steps.commands
    # 1: QR-SAC with the panel's own settings, from scratch, for its minutes; no limits.
    assert sac[sac.index("--run-name") + 1] == "wk1-sac"
    assert sac[sac.index("train") + 3 :] == [*NEW_LEAGUE, "--fresh", "--max-minutes", "105"]
    # 2: IQN with the same cars and sight, IQN's settings and cars' recipe, without what IQN
    # does not take (its samples per update are in its settings).
    assert iqn[iqn.index("--run-name") + 1] == "wk1-iqn"
    assert option(iqn, "--learner-method") == "iqn"
    assert option(iqn, "--iqn-config") == "configs/iqn/linesight-v2-g995.toml"
    assert option(iqn, "--league-config") == "configs/iqn/cars-short-g995.toml"
    assert option(iqn, "--learner-batch") is None and option(iqn, "--max-minutes") == "90"
    assert option(iqn, "--gym-sight") == "rays-v1" and "--fresh" in iqn
    # 3: the copy, from IQN's champion with QR-SAC's critics, as tested.
    assert "dagger" in dagger and option(dagger, "--run") == "wk1-sac"
    assert option(dagger, "--teacher").endswith(str(Path("wk1-iqn") / "league-best.pt"))
    assert option(dagger, "--critics-from").endswith(str(Path("wk1-sac") / "learner-state.pt"))
    assert [option(dagger, name) for name in ("--rounds", "--teacher-laps", "--student-laps",
            "--workers", "--min-gain")] == ["7", "300", "200", "10", "0"]  # fmt: skip
    # 4: the league from the copy: the slow fixed-temperature version of step 1's recipe,
    # the critics' warm-up, the averaged driver, then the session's limits and choices.
    assert "seed-league" in seed and option(seed, "--league") == RUN
    assert option(seed, "--recipe") == FIXED and "--ignore-gate" not in seed
    assert final[final.index("--run-name") + 1] == RUN
    assert option(final, "--league-config") == FIXED
    assert option(final, "--learner-critic-warmup") == "25000"
    assert option(final, "--learner-average") == "0.995" and "--fresh" in final
    assert option(final, "--max-minutes") == "600"
    assert option(final, "--polish-when-stalled") == "30"
    assert "--record-board" in final and "--handover" not in final
    assert final.count("--no-learner-explore") == 1
    # The copy takes step 1's inputs: its lidar is given in so many words, once.
    assert final.count("--gym-sight") == 1 and option(final, "--gym-sight") == "rays-v1"
    plan = handover.plan_from(RUN, NEW_LEAGUE)
    blind = handover.final_options(plan, FIXED, None)
    assert "--gym-no-sight" in blind and "--gym-sight" not in blind
    state = json.loads((places / "runs" / "handover" / RUN / "handover.json").read_text())
    assert all(state["steps"][step]["done"] for step in ("sac", "iqn", "copy"))
    assert state["steps"]["final"] == {"minutes": 0.0, "done": False, "started": True,
                                       "from_copy": True}  # fmt: skip
    assert not handover.in_progress(RUN)
    assert any("step 4 of 4" in line for line in said)


def test_a_stop_ends_the_step_and_start_carries_it_on_with_the_minutes_left(
    places: Path,
) -> None:
    steps = FakeSteps(places, stop_in="wk1-iqn")
    assert run_tool(places, steps) == 75
    assert [option(command, "--run-name") for command in steps.commands] == ["wk1-sac", "wk1-iqn"]
    assert handover.in_progress(RUN)
    again = FakeSteps(places)
    assert run_tool(places, again) == 0
    iqn = again.commands[0]
    # Step 1 is not run again; step 2 goes on as the league it is, for what is left of it.
    assert option(iqn, "--run-name") == "wk1-iqn" and "--fresh" not in iqn
    assert option(iqn, "--max-minutes") == "78"
    assert option(iqn, "--learner-method") is None  # a league keeps its own method
    assert ["dagger" in c or "seed-league" in c for c in again.commands[1:3]] == [True, True]


def test_without_an_iqn_lap_the_league_starts_from_qrsacs_champion(places: Path) -> None:
    steps = FakeSteps(places, iqn_lap=False)
    said: list[str] = []
    assert run_tool(places, steps, said) == 0
    assert not any("dagger" in command for command in steps.commands)
    final = steps.commands[-1]
    assert option(final, "--source-run") == "wk1-sac" and "--fresh" not in final
    assert "--no-learner-explore" not in final and option(final, "--league-config") is None
    assert option(final, "--max-minutes") == "600"
    assert any("IQN found no lap" in line for line in said)


def test_with_no_lap_from_either_step_the_league_starts_from_scratch(places: Path) -> None:
    # A short step 1 may end before QR-SAC finds a lap: with no IQN lap either, the league
    # is a plain QR-SAC league from scratch (there is no champion to start from).
    steps = FakeSteps(places, iqn_lap=False, sac_lap=False)
    said: list[str] = []
    assert run_tool(places, steps, said) == 0
    final = steps.commands[-1]
    assert option(final, "--source-run") is None and "--fresh" in final
    assert final[final.index("--run-name") + 1] == RUN
    assert option(final, "--max-minutes") == "600"
    assert any("from scratch, as plain QR-SAC" in line for line in said)


def test_a_copy_that_misses_the_gate_still_starts_the_league(places: Path) -> None:
    steps = FakeSteps(places, gate=False)
    said: list[str] = []
    assert run_tool(places, steps, said) == 0
    seeds = [command for command in steps.commands if "seed-league" in command]
    assert len(seeds) == 2 and "--ignore-gate" in seeds[1]
    assert option(steps.commands[-1], "--league-config") == FIXED
    assert any("missed the gate" in line for line in said)


def test_a_failed_copy_falls_back_to_qrsacs_champion(places: Path) -> None:
    steps = FakeSteps(places, copy_ok=False)
    assert run_tool(places, steps) == 0
    assert not any("seed-league" in command for command in steps.commands)
    assert option(steps.commands[-1], "--source-run") == "wk1-sac"


def test_a_league_that_exists_is_not_made_again(places: Path) -> None:
    folder = places / "runs" / "forever" / RUN
    folder.mkdir(parents=True)
    (folder / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(handover.HandoverError, match="already a league"):
        run_tool(places, FakeSteps(places))


def test_only_the_two_rewards_have_a_fixed_temperature_recipe(places: Path) -> None:
    assert handover.fixed_temperature_recipe(STANDARD) == FIXED
    slow = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-slow.toml"
    assert handover.fixed_temperature_recipe(slow) == FIXED
    with pytest.raises(handover.HandoverError, match="Standard and the Short"):
        handover.fixed_temperature_recipe("configs/my-own.toml")


def test_the_shipped_fixed_temperature_recipes_exist_for_both_rewards() -> None:
    for recipe in (
        "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml",
        "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml",
    ):
        fixed = handover.fixed_temperature_recipe(recipe)
        text = (ROOT / fixed).read_text(encoding="utf-8")
        assert 'mode = "fixed_source_v1"' in text, fixed


def test_a_step_passes_its_output_and_a_stop_on(tmp_path: Path) -> None:
    stop = tmp_path / "stop"
    passed: list[str] = []
    said: list[str] = []
    script = (
        "import sys, time, pathlib\n"
        "print('one', flush=True)\n"
        f"pathlib.Path({str(stop)!r}).write_text('x')\n"
        "time.sleep(3)\n"
        "print('two', flush=True)\n"
        "sys.exit(75)\n"
    )
    code, minutes, stopped = handover.run_step(
        [sys.executable, "-c", script], mark="[step]", stop_file=stop,
        pass_stop=lambda: passed.append("stop"), say=said.append,
    )  # fmt: skip
    assert (code, stopped, passed) == (75, True, ["stop"])
    assert "[step] one" in said and "[step] two" in said and minutes > 0


# --------------------------------------------------------------------------------------
# the panel
# --------------------------------------------------------------------------------------


@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("tkinter")
    module = _load_tool("forever_control_panel_handover", "forever_control_panel.py")
    monkeypatch.setattr(module, "RUNS_ROOT", tmp_path)
    map_file = tmp_path / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    monkeypatch.setattr(module, "default_gym_map", lambda: map_file)
    return module


def test_the_panel_offers_iqn_plus_sac_for_a_new_gpu_league_and_starts_it(panel: Any) -> None:
    assert panel.METHOD_HANDOVER in panel.methods_for(panel.BACKEND_GPU_LEAGUE)
    for backend in (panel.BACKEND_LIVE, panel.BACKEND_TICKGYM, panel.BACKEND_LEAGUE):
        assert panel.METHOD_HANDOVER not in panel.methods_for(backend), backend
    settings = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_method="handover"
    )
    assert panel.chosen_method(settings) == "handover"
    command = panel.new_run_arguments(settings, "tmrl-train-qrsac-forever-v2.toml")
    tail = ["--fresh", *panel.handover_arguments()]
    assert command[-len(tail) :] == tail
    assert "--learner-method" not in command  # the steps choose their own
    # The trainer's own words for it, and the panel's command makes a plan.
    plan = handover.plan_from("wk1", command)
    assert (plan.sac_minutes, plan.iqn_minutes) == (
        panel.HANDOVER_SAC_MINUTES, panel.HANDOVER_IQN_MINUTES
    )  # fmt: skip
    assert plan.iqn_config.endswith("linesight-v2-g995.toml")
    trainer = _load_tool("train_forever_handover", "train_forever.py")
    parsed = trainer.build_parser().parse_args(["train", "--run-name", "wk1", *command])
    assert parsed.handover and parsed.handover_sac_minutes == panel.HANDOVER_SAC_MINUTES


def test_what_iqn_plus_sac_cannot_do_is_refused_in_words(panel: Any) -> None:
    good = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_method="handover"
    )
    panel.check_advanced_choices(good)
    for changed, words in (
        ({"new_run_backend": "league"}, "one GPU learner"),
        ({"new_run_fresh": False, "new_run_source": "big"}, "from scratch"),
        ({"learner_start_tries": 0.2}, "forced random start pedals"),
        ({"new_run_recipe": "tmrl-train-qrsac-forever-tickgym-big-d.toml"}, "recipe of your own"),
    ):
        with pytest.raises(ValueError, match=words):
            panel.check_advanced_choices(dataclasses.replace(good, **changed))


def test_the_dashboard_follows_the_running_step_and_stop_acts_on_the_whole_run(
    panel: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    sys.path.insert(0, str(ROOT / "tools"))
    import handover as plain  # the module the panel imports

    monkeypatch.setattr(plain, "HANDOVER_ROOT", tmp_path / "handover")
    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    shown: list[str] = []
    said: list[str] = []
    view = types.SimpleNamespace(
        child_run="wk1", _outside=None, run_name="wk1",
        _switch_run=lambda run: (shown.append(run), setattr(view, "run_name", run)),
        _refresh_tiles=lambda: None, _append_log=lambda text, **_how: said.append(text),
    )  # fmt: skip
    # No record yet (or not an IQN + SAC run): the run itself.
    assert panel.handover_step_to_show("wk1") is None
    panel.ControlPanel._follow_handover_step(view)
    assert shown == []
    # Step 1 under way, its league made: shown.
    state = {"run": "wk1", "steps": {"sac": {"minutes": 2.0, "done": False}}}
    plain.write_state("wk1", state)
    (tmp_path / "wk1-sac").mkdir()
    panel.ControlPanel._follow_handover_step(view)
    assert shown == ["wk1-sac"] and "Stop stops run 'wk1' as a whole" in said[-1]
    # Steps 2 and 3: the IQN league.
    state["steps"]["sac"]["done"] = True
    plain.write_state("wk1", state)
    (tmp_path / "wk1-iqn").mkdir()
    panel.ControlPanel._follow_handover_step(view)
    state["steps"]["iqn"] = {"minutes": 30.0, "done": True}
    plain.write_state("wk1", state)
    panel.ControlPanel._follow_handover_step(view)  # the copy: still the IQN league
    assert shown == ["wk1-sac", "wk1-iqn"]
    # The last step: the run itself again.
    state["steps"]["copy"] = {"minutes": 9.0, "done": True}
    state["steps"]["final"] = {"minutes": 0.0, "done": False, "started": True}
    plain.write_state("wk1", state)
    panel.ControlPanel._follow_handover_step(view)
    assert shown[-1] == "wk1" and "last step" in said[-1]
    # Stop and the running state name the run the child was started for.
    busy = types.SimpleNamespace(
        child=types.SimpleNamespace(poll=lambda: None), child_kind="train",
        child_run="wk1", run_name="wk1-iqn", external=[],
    )  # fmt: skip
    assert panel.ControlPanel._running(busy) == (True, "train", "wk1")
    # IQN + SAC's own lines are not errors in the log.
    assert "IQN + SAC, step 2 of 4".startswith(panel.HANDOVER_LINE_MARKS)
    assert "[step 3 copy] round 1".startswith(panel.HANDOVER_LINE_MARKS)


def test_the_steps_of_a_run_started_outside_the_panel_are_followed_too(
    panel: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    sys.path.insert(0, str(ROOT / "tools"))
    import handover as plain  # the module the panel imports

    monkeypatch.setattr(plain, "HANDOVER_ROOT", tmp_path / "handover")
    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)

    def made(run: str) -> None:
        (tmp_path / run).mkdir(exist_ok=True)
        (tmp_path / run / panel.RUN_FILE).write_text("{}", encoding="utf-8")

    show, whole = panel.outside_run_to_show, panel.whole_run_of
    # Step 1, with the run itself chosen in the panel: its folder is empty, its step is shown.
    state = {"run": "wk1", "steps": {"sac": {"minutes": 2.0, "done": False}}}
    plain.write_state("wk1", state)
    made("wk1-sac")
    running = [(1, "train", "wk1"), (2, "train", "wk1-sac")]
    assert show(running, "wk1") == "wk1-sac" and show(running, "mine") == "wk1-sac"
    assert show(running, "wk1-sac") is None
    # Stop on that view is for the whole run.
    view = types.SimpleNamespace(child=None, external=running, run_name="wk1-sac")
    assert panel.ControlPanel._running(view) == (True, "train", "wk1")
    assert whole(running, "wk1") is None and whole([], "wk1-sac") is None
    # Step 2, then the copy, which has no session of its own: the IQN league stays on screen.
    state["steps"]["sac"]["done"] = True
    plain.write_state("wk1", state)
    made("wk1-iqn")
    running = [(1, "train", "wk1"), (9, "train", "wk1-iqn")]
    assert show(running, "wk1-sac") == "wk1-iqn"
    state["steps"]["iqn"] = {"minutes": 30.0, "done": True}
    plain.write_state("wk1", state)
    assert show([(1, "train", "wk1")], "wk1-iqn") is None
    assert whole([(1, "train", "wk1")], "wk1-iqn") == "wk1"
    # The last step: the run itself, once its folder is made.
    state["steps"]["copy"] = {"minutes": 9.0, "done": True}
    state["steps"]["final"] = {"minutes": 0.0, "done": False, "started": True}
    plain.write_state("wk1", state)
    assert show([(1, "train", "wk1")], "wk1-iqn") is None
    made("wk1")
    assert show([(1, "train", "wk1")], "wk1-iqn") == "wk1"
    assert show([(1, "train", "wk1")], "wk1") is None


def test_a_league_steps_output_is_kept_in_a_file_not_passed_on(tmp_path: Path) -> None:
    said: list[str] = []
    kept = tmp_path / "out" / "wk1-sac.out"
    script = "print('one', flush=True); print('two', flush=True)"
    code, _minutes, _stopped = handover.run_step(
        [sys.executable, "-c", script], mark="[step]", stop_file=None,
        pass_stop=lambda: None, say=said.append, keep_in=kept,
    )  # fmt: skip
    assert code == 0 and said == []
    assert kept.read_text(encoding="utf-8").splitlines() == ["one", "two"]


def test_a_step_is_on_record_as_soon_as_it_begins(places: Path) -> None:
    # The panel shows the league of the step under way from the record, so the record must
    # name the step while it runs, not only after it.
    seen: list[dict[str, Any]] = []

    class Watching(FakeSteps):
        def __call__(self, command: list[str], **how: Any) -> tuple[int, float, bool]:
            if "train" in command:
                seen.append(json.loads(handover.state_path(RUN).read_text(encoding="utf-8")))
            return super().__call__(command, **how)

    assert run_tool(places, Watching(places)) == 0
    assert "sac" in seen[0]["steps"] and not seen[0]["steps"]["sac"]["done"]
    assert seen[1]["steps"]["sac"]["done"] and "iqn" in seen[1]["steps"]
