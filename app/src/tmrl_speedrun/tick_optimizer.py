"""TICK's own bruteforce (tickgym 1.2's ``Gym.optimize``, TICK 3.5 or newer) for the panel's
Brute force: a schedule of TICK runs over the inputs of a lap.

TICK scores every attempt at the real finish, to fractions of a millisecond, and runs its
attempts in native threads (about a million simulated ticks a second on 16 threads here). On
another player's Hilly lap (2026-12-03) it took 17.956 to 17.954 s where the project's own search
(brute_force.BruteForce) had found nothing in 20 minutes.

The schedule: windows that end at the best lap's finish and reach further back each time
(the last 3, 6, 12 and 24 s, then the whole lap), one TICK run each, from the best so far,
until it finds nothing new for ``stall_s`` (or has run ``stage_s``); round after round,
until a whole round gains less than ``round_gain_ms`` or the owner stops it. Every better lap
TICK hands back is played again from the race start in the gym before it is kept.

Checkpoint by checkpoint (the owner's ask, 2026-12-07: "i never really see it able to improve
things before the ending"). A try judged at the finish almost never wins early in the lap: a
change there moves the car a little for the rest of the lap, which the later inputs were not
made for. So each round first takes the checkpoints in turn. For checkpoint N, one TICK run
takes it sooner, changing only the inputs since checkpoint N-1, with the car there at least
as fast and where it was (``cp_speed_drop_kmh``, ``cp_position_m``); the inputs after it move
up by the whole ticks won, and a second run fits the rest of the lap to the finish
(``refit_*``). Only a lap faster at the finish is kept, as always.

OFF BY DEFAULT since 2026-12-07 evening (the owner: "take it out"): it found nothing on Jingle
or on map 5 (5 - A very ricey christmas), where it took the first 11 minutes; the windows
then took 9.622 to 9.335 s within 15 s. ``checkpoints=True`` still turns it on.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .brute_force import (
    KINDS,
    TICK_MS,
    BruteForceError,
    CarState,
    Find,
    LapInputs,
    Progress,
    TickDriver,
    fit_to_finish,
    input_text,
    lap_from_actions,
    shift_from,
)

# A probe run's attempts: enough for TICK to score the start lap.
PROBE_ATTEMPTS = 1
PROBE_TIMEOUT_S = 120.0


class TickUnavailable(RuntimeError):
    """TICK's own brute force cannot run here: tickgym before 1.2, or a TICK that does not
    know it (before 3.5)."""


def tick_optimizer_available() -> bool:
    """Whether the installed tickgym has TICK's bruteforce (1.2 or newer)."""

    try:
        import tickgym
    except ImportError:
        return False
    return callable(getattr(getattr(tickgym, "Gym", None), "optimize", None))


@dataclass(frozen=True, slots=True)
class PassStyle:
    """How TICK changes the inputs in one round: its steering, accelerator and brake passes
    (tickgym's SteeringPass, AccelerationPass and BrakePass; TICK's own defaults here)."""

    name: str = "small"
    steer_changes: int = 3  # changes an attempt, at most
    steer_shift_ticks: int = 10
    steer_percent: float = 10.0  # of full lock, a change at most
    steer_filling_hz: float | None = None  # held steering repeated so each repeat can change
    steer_add_percent: float = 0.0
    steer_remove_percent: float = 0.0
    pedal_changes: int = 3
    pedal_shift_ticks: int = 10


@dataclass(frozen=True, slots=True)
class TickSearchSettings:
    # Windows end at the best lap's finish and start this many seconds before it, in turn;
    # the whole lap comes last.
    back_s: tuple[float, ...] = (3.0, 6.0, 12.0, 24.0)
    # A window's run ends after this long without a better lap, or this long in all.
    stall_s: float = 90.0
    stage_s: float = 600.0
    # The search ends once a whole round (of every style) gains less than this.
    round_gain_ms: float = 0.5
    workers: int | None = None  # TICK's searching threads (None: one per core)
    poll_s: float = 1.0
    styles: tuple[PassStyle, ...] = (PassStyle(),)
    # Checkpoint by checkpoint, before the windows of each round (see the module's words):
    # off unless asked for, as it found nothing on two maps and held up the windows.
    checkpoints: bool = False
    # Taking a checkpoint sooner: a run ends after this long without TICK finding better.
    cp_stall_s: float = 45.0
    cp_stage_s: float = 240.0
    # A checkpoint taken at least this much sooner is carried on to the finish.
    cp_min_gain_ms: float = 0.5
    # The car at the checkpoint: at most this much slower than before, and on each axis at
    # most this far from where it was (one tick is about 0.8 m at 300 km/h).
    cp_speed_drop_kmh: float = 0.5
    cp_position_m: float = 1.5
    # Fitting the rest of the lap to the finish after a checkpoint taken sooner.
    refit_stall_s: float = 60.0
    refit_stage_s: float = 300.0
    # Laps finishing up to this long after the best still count in that run, so that TICK
    # can bring a lap that starts slower at the finish down to under the best.
    refit_late_ticks: int = 300


class TickSearch:
    """The schedule of TICK runs on one gym of the map. ``progress`` and the ``on_*`` calls
    are the same as the project's own search (brute_force.BruteForce), so the tool keeps its
    records the same way; a find also carries TICK's exact finish (``Find.score_ms``)."""

    def __init__(
        self,
        gym: Any,
        lap: LapInputs,
        settings: TickSearchSettings | None = None,
        *,
        should_stop: Callable[[], bool] = lambda: False,
        on_find: Callable[[Find], None] = lambda find: None,
        on_progress: Callable[[Progress], None] = lambda progress: None,
        on_note: Callable[[str], None] = lambda note: None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.gym = gym
        self.driver = TickDriver(gym)
        self.settings = settings or TickSearchSettings()
        self.should_stop = should_stop
        self.on_find = on_find
        self.on_progress = on_progress
        self.on_note = on_note
        self.clock = clock
        self.sleep = sleep
        self.best = lap.copy()
        self.best_actions: tuple[Any, ...] = ()
        self.start_score: float | None = None  # TICK's exact finish of the start lap, in ms
        self.best_score: float | None = None
        self.rounds = 0
        self.progress = Progress(start_ms=0, best_ms=0, mode="tick")
        self._attempts_before = 0  # attempts of the runs that ended
        self._run: Any | None = None
        # Checkpoints a race passes, the finish included, over every lap: the finish's number.
        self.finish_checkpoint = int(gym.map.checkpoint_count)
        self._noted: set[str] = set()  # notes said once only, not every round

    # ------------------------------------------------------------ the start

    def check_start(self) -> int:
        """Drive the lap from the race start (its time, which the search must beat), then
        have TICK score it: its exact finish, and a check that TICK times the same finish.

        Raises TickUnavailable when TICK refuses the run itself (too old), BruteForceError
        when the lap does not finish or TICK times it differently."""

        finish = self.driver.drive(self.best, None, self.best.ticks - 1)
        if finish is None:
            raise BruteForceError(
                "the lap does not finish when it is played in the simulator (is it of this "
                "map, and driven with this seed?)"
            )
        self.best = fit_to_finish(self.best, finish)
        self.progress = Progress(start_ms=finish, best_ms=finish, mode="tick")
        from tickgym import optimization as opt

        high = self._high()
        source = self._actions(self.best)
        # The probe's window must hold a steering input, or TICK refuses it (BAD_ENTRY): a lap
        # that holds its wheel through its last half second (2026-12-07, a joined lap) gets a
        # window back to its last steering input.
        low = max(0, high - 50)
        steering = [
            int(action.tick)
            for action in source
            if str(getattr(action.kind, "name", action.kind)).upper() == "STEER"
            and int(action.tick) <= high
        ]
        if steering and steering[-1] < low:
            low = steering[-1]
        try:
            run = self.gym.optimize(
                opt.MinimizeCheckpointTime(self.finish_checkpoint),
                [opt.SteeringPass(low, high)],
                workers=1,
                stop=opt.StopLimits(attempts=PROBE_ATTEMPTS),
                source=source,
            )
            state = run.wait(timeout=PROBE_TIMEOUT_S)
        except TimeoutError as exc:
            raise BruteForceError("TICK did not score the start lap in two minutes") from exc
        except Exception as exc:  # tickgym's errors: TICK refused the run
            if isinstance(exc, BruteForceError):
                raise
            raise TickUnavailable(f"TICK refused its brute force ({exc})") from exc
        initial = state.initial
        if initial is None or not initial.qualified:
            why = state.failure or "no time"
            raise BruteForceError(f"TICK's brute force did not see the start lap finish ({why})")
        if int(initial.race_time_ms) != finish:
            raise BruteForceError(
                f"TICK's brute force times the start lap at {initial.race_time_ms} ms where the "
                f"gym finishes it at {finish} ms"
            )
        self.start_score = self.best_score = float(initial.score)
        self.best_actions = self._actions(self.best)
        return finish

    # ------------------------------------------------------------ the search

    def run(self) -> str:
        """Search until stopped ("stopped") or until a whole round of every style gains
        less than ``round_gain_ms`` ("done")."""

        if self.best_score is None:
            self.check_start()
        settings = self.settings
        dry = 0
        while not self.should_stop():
            style = settings.styles[self.rounds % len(settings.styles)]
            before = self.best_score
            if settings.checkpoints:
                for checkpoint in range(1, self.finish_checkpoint):
                    self._checkpoint_step(checkpoint, style)
                    if self.should_stop():
                        return "stopped"
            self.progress.stage = "windows ending at the finish"
            for low in self._starts():
                self._stage(low, self._high(), style)
                if self.should_stop():
                    return "stopped"
            self.rounds += 1
            self.progress.passes = self.rounds
            gained = (before or 0.0) - (self.best_score or 0.0)
            dry = dry + 1 if gained < settings.round_gain_ms else 0
            if dry >= len(settings.styles):
                return "done"
        return "stopped"

    def close(self) -> None:
        """Stop a run still searching (closing the gym would too)."""

        run, self._run = self._run, None
        if run is not None:
            with contextlib.suppress(Exception):
                if run.state.running:
                    run.stop()

    def _high(self) -> int:
        """The windows' last tick: the best lap's finish tick (inputs later change nothing)."""

        return self.progress.best_ms // TICK_MS + 1

    def _starts(self) -> list[int]:
        """Where the windows of a round start, the latest first: so many seconds before the
        finish, then the race start."""

        finish = self.progress.best_ms // TICK_MS
        starts: list[int] = []
        for back in self.settings.back_s:
            start = max(0, finish - round(back * 1000 / TICK_MS))
            if start not in starts:
                starts.append(start)
        if 0 not in starts:
            starts.append(0)
        return starts

    def _actions(self, lap: LapInputs, last_tick: int | None = None) -> tuple[Any, ...]:
        import tickgym

        last = self._high() if last_tick is None else last_tick
        return tuple(tickgym.InputText.parse(input_text(lap, last)))

    def _passes(
        self, low: int, high: int, style: PassStyle, source: Sequence[Any] | None = None
    ) -> list[Any]:
        """TICK's passes over ticks [low, high]. With ``source``, only those that have
        inputs of their kind there to change: TICK refuses a run whose pass has fewer of its
        inputs in its window than it must change (BAD_ENTRY, seen 2026-12-07 on a stretch
        with no brake input)."""

        passes = self._all_passes(low, high, style)
        if source is None:
            return passes
        counts: dict[str, int] = {}
        for action in source:
            name = str(getattr(action.kind, "name", action.kind)).upper()
            if low <= int(action.tick) <= high:
                counts[name] = counts.get(name, 0) + 1
        kinds = ("STEER", "ACCELERATE", "BRAKE")
        return [
            one
            for one, kind in zip(passes, kinds, strict=True)
            if counts.get(kind, 0) >= int(getattr(one, "min_changes", 1))
        ]

    def _all_passes(self, low: int, high: int, style: PassStyle) -> list[Any]:
        from tickgym import optimization as opt

        return [
            opt.SteeringPass(
                low, high, max_changes=style.steer_changes, shift_ticks=style.steer_shift_ticks,
                steer_percent=style.steer_percent, filling_hz=style.steer_filling_hz,
                add_percent=style.steer_add_percent, remove_percent=style.steer_remove_percent,
            ),
            opt.AccelerationPass(
                low, high, max_changes=style.pedal_changes, shift_ticks=style.pedal_shift_ticks
            ),
            opt.BrakePass(
                low, high, max_changes=style.pedal_changes, shift_ticks=style.pedal_shift_ticks
            ),
        ]  # fmt: skip

    def _stage(self, low: int, high: int, style: PassStyle) -> None:
        """One TICK run over ticks [low, high] from the best so far."""

        from tickgym import optimization as opt

        settings = self.settings
        self.progress.window = (low, high)
        source = self._actions(self.best)
        passes = self._passes(low, high, style, source)
        if not passes:
            return
        run = self.gym.optimize(
            opt.MinimizeCheckpointTime(self.finish_checkpoint),
            passes,
            workers=settings.workers,
            stop=opt.StopLimits(seconds=max(1, int(settings.stage_s))),
            source=source,
        )
        self._run = run
        state = run.state
        seen = 0
        last_gain = self.clock()
        try:
            while True:
                state = run.poll()
                best = state.best
                metrics = best.metrics
                if best.revision > seen:
                    seen = best.revision
                    if (
                        metrics is not None
                        and metrics.qualified
                        and self.best_score is not None
                        and metrics.score < self.best_score
                        and self._take(best.actions, metrics, (low, high), state.attempts)
                    ):
                        last_gain = self.clock()
                self.progress.tries = self._attempts_before + state.attempts
                self.on_progress(self.progress)
                if not state.running:
                    if state.failure:
                        raise BruteForceError(f"TICK's brute force failed: {state.failure}")
                    return
                if self.should_stop() or self.clock() - last_gain > settings.stall_s:
                    state = run.stop()
                    return
                self.sleep(settings.poll_s)
        finally:
            self._attempts_before += state.attempts
            self.progress.tries = self._attempts_before
            self._run = None
            if state.running:
                with contextlib.suppress(Exception):
                    run.stop()

    def _take(
        self, actions: Sequence[Any], metrics: Any, window: tuple[int, int], attempts: int
    ) -> bool:
        """Keep TICK's better lap if it plays the same from the race start in the gym."""

        try:
            lap = lap_from_actions(actions)
        except BruteForceError as exc:
            self.progress.mismatches += 1
            self.on_note(f"a better lap from TICK could not be read ({exc})")
            return False
        finish = self.driver.drive(lap, None, lap.ticks - 1)
        if finish is None or finish != int(metrics.race_time_ms):
            self.progress.mismatches += 1
            return False
        self.best = fit_to_finish(lap, finish)
        self.best_actions = tuple(actions)
        self.best_score = float(metrics.score)
        self.progress.best_ms = finish
        self.progress.finds += 1
        tries = self._attempts_before + attempts
        self.on_find(Find(self.best, finish, window, tries, score_ms=self.best_score))
        return True

    # ------------------------------------------------------------ checkpoint by checkpoint

    def _passages(self) -> list[tuple[int, CarState]]:
        """Where the best lap takes each checkpoint before the finish: the first tick at
        which it has taken that many, and the car then."""

        wanted = self.finish_checkpoint - 1
        found: list[tuple[int, CarState]] = []
        if wanted <= 0:
            return found
        for tick, state in enumerate(self.driver.trace(self.best, self._high())):
            while len(found) < wanted and state.taken > len(found):
                found.append((tick, state))
            if len(found) >= wanted:
                break
        return found

    def _score_source(self, target: Any, low: int, high: int, source: Sequence[Any]) -> Any:
        """TICK's score of ``source`` itself for ``target`` (one attempt): its Metrics, or
        None when TICK did not score it."""

        from tickgym import optimization as opt

        passes = self._passes(low, high, self.settings.styles[0], source)
        if not passes:
            return None
        run = self.gym.optimize(
            target, passes[:1], workers=1,
            stop=opt.StopLimits(attempts=PROBE_ATTEMPTS), source=source,
        )  # fmt: skip
        self._run = run
        try:
            state = run.wait(timeout=PROBE_TIMEOUT_S)
        except TimeoutError:
            return None
        finally:
            self._run = None
        return state.initial

    def _keep_state(self, speed_kmh: float, position: tuple[float, float, float]) -> list[Any]:
        """The car at the checkpoint as the conditions of a run: at least about as fast,
        and about where it was."""

        from tickgym import optimization as opt

        settings = self.settings
        reach = settings.cp_position_m
        rows = [opt.SPEED.at_least(speed_kmh - settings.cp_speed_drop_kmh)]
        for variable, value in zip((opt.X, opt.Y, opt.Z), position, strict=True):
            rows += [variable.at_least(value - reach), variable.at_most(value + reach)]
        return [opt.AtTarget(*rows)]

    def _goal_run(
        self,
        target: Any,
        low: int,
        high: int,
        style: PassStyle,
        *,
        source: Sequence[Any],
        conditions: Sequence[Any] = (),
        stall_s: float,
        stage_s: float,
        on_better: Callable[[Any, int], None],
    ) -> Any | None:
        """One TICK run for ``target`` changing ticks [low, high] of ``source``; each better
        result TICK finds goes to ``on_better`` (its Best, the run's attempts). It ends after
        ``stall_s`` without one, ``stage_s`` in all, or on Stop: its last state (None when
        no input in the window can be changed)."""

        from tickgym import optimization as opt

        self.progress.window = (low, high)
        passes = self._passes(low, high, style, source)
        if not passes:
            return None
        run = self.gym.optimize(
            target, passes, conditions=list(conditions),
            workers=self.settings.workers, stop=opt.StopLimits(seconds=max(1, int(stage_s))),
            source=source,
        )  # fmt: skip
        self._run = run
        state = run.state
        seen = 0
        last_gain = self.clock()
        try:
            while True:
                state = run.poll()
                best = state.best
                if best.revision > seen:
                    seen = best.revision
                    last_gain = self.clock()
                    if best.metrics is not None and best.metrics.qualified:
                        on_better(best, state.attempts)
                self.progress.tries = self._attempts_before + state.attempts
                self.on_progress(self.progress)
                if not state.running:
                    if state.failure:
                        raise BruteForceError(f"TICK's brute force failed: {state.failure}")
                    return state
                if self.should_stop() or self.clock() - last_gain > stall_s:
                    state = run.stop()
                    return state
                self.sleep(self.settings.poll_s)
        finally:
            self._attempts_before += state.attempts
            self.progress.tries = self._attempts_before
            self._run = None
            if state.running:
                with contextlib.suppress(Exception):
                    run.stop()

    def _checkpoint_step(self, checkpoint: int, style: PassStyle) -> None:
        """Take ``checkpoint`` sooner, then fit the rest of the lap to the finish."""

        from tickgym import optimization as opt

        settings = self.settings
        count = self.finish_checkpoint - 1
        passages = self._passages()
        if len(passages) < checkpoint:
            self._note_once(
                f"the best lap's checkpoint {checkpoint} was not found, so it is skipped"
            )
            return
        tick, state = passages[checkpoint - 1]
        low = passages[checkpoint - 2][0] if checkpoint >= 2 else 0
        target = opt.MinimizeCheckpointTime(checkpoint, stop_tick=tick + 2)
        source = self._actions(self.best)
        self.progress.stage = f"checkpoint {checkpoint} of {count}: taking it sooner"
        self.progress.window = (low, tick)
        initial = self._score_source(target, low, tick, source)
        if initial is None or not initial.qualified or self.should_stop():
            return
        conditions = self._keep_state(float(initial.speed_kmh), state.position)
        found: list[Any] = []
        end = self._goal_run(
            target, low, tick, style, source=source, conditions=conditions,
            stall_s=settings.cp_stall_s, stage_s=settings.cp_stage_s,
            on_better=lambda best, attempts: found.append(best),
        )  # fmt: skip
        if end is None:
            return
        if end.initial is None or not end.initial.qualified:
            self._note_once(
                f"the best lap does not meet its own conditions at checkpoint {checkpoint}, "
                "so that checkpoint is skipped"
            )
            return
        if not found or self.should_stop():
            return
        better = found[-1]
        if float(initial.score) - float(better.metrics.score) < settings.cp_min_gain_ms:
            return
        won = max(0, (int(initial.race_time_ms) - int(better.metrics.race_time_ms)) // TICK_MS)
        candidate = self._carried_on(better.actions, tick, won)
        if candidate is None:
            return
        self._refit(candidate, tick - won + 1, checkpoint, count, style)

    def _note_once(self, note: str) -> None:
        if note not in self._noted:
            self._noted.add(note)
            self.on_note(note)

    def _carried_on(self, actions: Sequence[Any], tick: int, won: int) -> LapInputs | None:
        """The lap TICK found up to the checkpoint, then the best lap's inputs from just
        after the checkpoint on, moved up by the ``won`` ticks it now takes it sooner."""

        try:
            found = lap_from_actions(actions)
        except BruteForceError as exc:
            self.progress.mismatches += 1
            self.on_note(f"a lap from TICK could not be read ({exc})")
            return None
        cut = tick - won + 1  # the first tick after the passage, as it is now
        moved = shift_from(self.best, cut, -won) if won > 0 else self.best
        lap = self.best.copy()
        for kind in KINDS:
            values, head = lap.array(kind), found.array(kind)
            n = min(cut, len(head), lap.ticks)
            values[:n] = head[:n]
            if n < cut:
                values[n:cut] = head[-1]
            values[cut:] = moved.array(kind)[cut:]
        return lap

    def _refit(
        self, candidate: LapInputs, cut: int, checkpoint: int, count: int, style: PassStyle
    ) -> None:
        """Fit the inputs after the checkpoint to the finish; keep a lap that beats the best."""

        from tickgym import optimization as opt

        settings = self.settings
        self.progress.stage = (
            f"checkpoint {checkpoint} of {count}: fitting the rest of the lap to the finish"
        )
        deadline = self._high() + settings.refit_late_ticks
        source = self._actions(candidate, deadline)
        window = (cut, deadline)

        def better(best: Any, attempts: int) -> None:
            if self.best_score is not None and float(best.metrics.score) < self.best_score:
                self._take(best.actions, best.metrics, window, attempts)

        end = self._goal_run(
            opt.MinimizeCheckpointTime(self.finish_checkpoint, stop_tick=deadline), cut,
            deadline, style, source=source, stall_s=settings.refit_stall_s,
            stage_s=settings.refit_stage_s, on_better=better,
        )  # fmt: skip
        if end is None:
            return
        initial = end.initial
        if (
            initial is not None
            and initial.qualified
            and self.best_score is not None
            and float(initial.score) < self.best_score
        ):
            # The lap as carried on was already faster, and TICK found nothing better.
            self._take(source, initial, window, end.attempts)
