"""Contract tests for the wave-2 integration seam.

Exercises the MissionRunner FSM extensions (IDLE / BATTLE / RECOVER_DOOR /
RESET), the anomaly-detector and state-handler protocols, the TaskProvider
protocol, controls gating, and BotStatus -- all with fake detectors/handlers.
The existing pure-state-machine tests in test_navigate_mission.py cover
byte-for-byte backward compatibility; here we add the new machinery and a
guard proving detectors stay dormant without a snapshot.
"""

from __future__ import annotations

import unittest

from tests.fake_input import FakeInput, installed

from ttbot.paths import GRAPHS_JSON
from unittest import mock

from ttbot.navigation.navigation import ControlCommand
from ttbot.mission.mission_contracts import (
    AnomalyEvent,
    AnomalyKind,
    ANOMALY_TARGET_STATE,
    BaseStateHandler,
    BotStatus,
    EscalateHandler,
    HandlerResult,
    StopHandler,
    TickSnapshot,
    summarize_task,
)
from ttbot.tasks.task_provider import NullTaskProvider, StaticTaskProvider
from ttbot.tasks.task_reader import Task
from ttbot.mission.navigate_mission import (
    Leg,
    LabelTarget,
    AdjacentTarget,
    Mission,
    MissionRunner,
    Observation,
    loopylane_loop,
)
from ttbot.mission.street_runtime import KeyController


def obs(
    now: float,
    *,
    ready: bool = False,
    arrived: bool = False,
    distance: float | None = None,
    black: bool = False,
    battle: bool = False,
) -> Observation:
    return Observation(
        now=now,
        coordinates_ready=ready,
        arrived=arrived,
        distance_to_target=distance,
        black_screen=black,
        battle=battle,
    )


def snap(
    now: float,
    *,
    state: str = "DRIVING",
    ready: bool = False,
    black: bool = False,
    battle: bool = False,
) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=0,
        leg_description="leg",
        coordinates_ready=ready,
        black_screen=black,
        battle=battle,
    )


def two_leg_mission() -> Mission:
    return Mission(
        name="street-only",
        legs=(
            Leg("loopylane", AdjacentTarget("mml-tunnel")),
            Leg("loopylane", AdjacentTarget("ttc-tunnel")),
        ),
    )


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class OneShotDetector:
    """Fires a single AnomalyEvent the first time it is polled."""

    def __init__(self, kind: AnomalyKind) -> None:
        self.kind = kind
        self.calls = 0
        self._fired = False

    def check(self, snapshot: TickSnapshot):
        self.calls += 1
        if self._fired:
            return None
        self._fired = True
        return AnomalyEvent(self.kind, detail=f"test:{self.kind.value}")


class ScriptedHandler(BaseStateHandler):
    """Returns a scripted sequence of HandlerResults; records lifecycle."""

    def __init__(self, results: list[HandlerResult]) -> None:
        self.results = list(results)
        self.entered = 0
        self.exited = 0
        self.steps = 0

    def enter(self, snapshot: TickSnapshot) -> None:
        self.entered += 1

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        self.steps += 1
        if self.results:
            return self.results.pop(0)
        return HandlerResult.busy()

    def exit(self, snapshot: TickSnapshot) -> None:
        self.exited += 1


# ---------------------------------------------------------------------------
# Contract shape tests
# ---------------------------------------------------------------------------

class ContractShapeTests(unittest.TestCase):
    def test_anomaly_target_state_mapping_is_complete(self) -> None:
        for kind in AnomalyKind:
            self.assertIn(kind, ANOMALY_TARGET_STATE)
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.BATTLE_ENTERED],
            MissionRunner.BATTLE,
        )
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.WRONG_INTERIOR],
            MissionRunner.RECOVER_DOOR,
        )
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.COORDS_LOST], MissionRunner.RESET
        )
        # Not RESET: a book teleport heals nobody (FM-34), and a wedged toon is
        # usually one jump away from free (unstick_recovery). Both still REACH
        # the reset -- their stubs escalate into it -- one tick later.
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.LOW_LAFF],
            MissionRunner.RECOVER_LAFF,
        )
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.STALLED],
            MissionRunner.RECOVER_STUCK,
        )
        # Every target must be a state the runner actually dispatches on --
        # a hand-written tuple is how RECOVER_LOCALIZATION was first added and
        # silently never ticked.
        for state in ANOMALY_TARGET_STATE.values():
            self.assertIn(state, MissionRunner.HANDLER_STATES)

    def test_anomaly_event_target_state_property(self) -> None:
        event = AnomalyEvent(AnomalyKind.COORDS_LOST)
        self.assertEqual(event.target_state, MissionRunner.RESET)

    def test_handler_result_constructors(self) -> None:
        self.assertEqual(HandlerResult.busy().status, HandlerResult.BUSY)
        self.assertEqual(HandlerResult.done().status, HandlerResult.DONE)
        self.assertEqual(
            HandlerResult.escalate().status, HandlerResult.ESCALATE
        )

    def test_default_stub_handlers(self) -> None:
        s = snap(0.0)
        self.assertEqual(EscalateHandler().step(s).status, HandlerResult.ESCALATE)
        self.assertEqual(StopHandler().step(s).status, HandlerResult.DONE)

    def test_summarize_task(self) -> None:
        self.assertIsNone(summarize_task(None))
        task = Task(kind="DEFEAT_COG", cog="Cold Caller", count=5)
        summary = summarize_task(task)
        self.assertIn("DEFEAT_COG", summary)
        self.assertIn("5", summary)
        self.assertIn("Cold Caller", summary)


# ---------------------------------------------------------------------------
# Backward compatibility: no snapshot => detectors dormant
# ---------------------------------------------------------------------------

class BackwardCompatibilityTests(unittest.TestCase):
    def test_new_directive_fields_default_safely(self) -> None:
        runner = MissionRunner(loopylane_loop())
        directive = runner.update(obs(0.0, ready=True))
        self.assertTrue(directive.controls_enabled)
        self.assertIsNone(directive.handler_command)

    def test_detectors_not_polled_without_a_snapshot(self) -> None:
        detector = OneShotDetector(AnomalyKind.STALLED)
        runner = MissionRunner(loopylane_loop(), detectors=[detector])
        runner.update(obs(0.0, ready=True))  # DRIVING, no snapshot
        runner.update(obs(1.0, ready=True, distance=50.0))
        self.assertEqual(detector.calls, 0)
        self.assertEqual(runner.state, MissionRunner.DRIVING)


# ---------------------------------------------------------------------------
# DRIVING -> BATTLE (via handler) -> resume
# ---------------------------------------------------------------------------

class BattleHandlerTests(unittest.TestCase):
    def driving(self, handler) -> MissionRunner:
        runner = MissionRunner(
            loopylane_loop(), handlers={MissionRunner.BATTLE: handler}
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        return runner

    def test_battle_delegates_then_resumes_the_leg(self) -> None:
        handler = ScriptedHandler(
            [HandlerResult.busy(release_keys=True), HandlerResult.done()]
        )
        runner = self.driving(handler)
        runner.update(obs(1.0), snap(1.0))  # coordinates lost
        runner.update(obs(2.6, battle=True), snap(2.6, battle=True))
        directive = runner.update(obs(2.7, battle=True), snap(2.7, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        self.assertEqual(handler.entered, 1)
        self.assertEqual(handler.steps, 0)  # enter tick does not step
        self.assertTrue(directive.release_keys)

        # Busy tick: stays in BATTLE, handler stepped once.
        directive = runner.update(
            obs(2.8, battle=True), snap(2.8, state="BATTLE", battle=True)
        )
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        self.assertEqual(handler.steps, 1)

        # Done tick: resume the leg via ACQUIRING + replan.
        directive = runner.update(obs(2.9), snap(2.9, state="BATTLE"))
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertEqual(handler.exited, 1)
        self.assertTrue(directive.needs_replan)
        self.assertEqual(directive.leg_index, 0)

    def test_no_battle_handler_keeps_inline_behavior(self) -> None:
        # With nothing registered the built-in inline BATTLE runs: relock
        # without the panel returns to ACQUIRING (as the legacy tests assert).
        runner = MissionRunner(loopylane_loop())
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0), snap(1.0))
        runner.update(obs(2.6, battle=True), snap(2.6, battle=True))
        runner.update(obs(2.7, battle=True), snap(2.7, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        directive = runner.update(obs(3.0, ready=True), snap(3.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.ACQUIRING)


# ---------------------------------------------------------------------------
# DRIVING -> RECOVER_DOOR -> escalate -> RESET -> IDLE
# ---------------------------------------------------------------------------

class DoorRecoveryEscalationTests(unittest.TestCase):
    def test_wrong_interior_escalates_through_reset_to_idle(self) -> None:
        detector = OneShotDetector(AnomalyKind.WRONG_INTERIOR)
        runner = MissionRunner(loopylane_loop(), detectors=[detector])
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)

        # Detector fires -> RECOVER_DOOR (default EscalateHandler).
        directive = runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RECOVER_DOOR)
        self.assertTrue(directive.release_keys)
        self.assertEqual(runner._last_anomaly.kind, AnomalyKind.WRONG_INTERIOR)

        # RECOVER_DOOR default handler escalates -> RESET.
        runner.update(obs(2.0), snap(2.0, state="RECOVER DOOR"))
        self.assertEqual(runner.state, MissionRunner.RESET)

        # RESET default StopHandler -> DONE -> IDLE with controls off.
        directive = runner.update(obs(3.0), snap(3.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)

    def test_detector_polled_once_per_driving_tick(self) -> None:
        detector = OneShotDetector(AnomalyKind.COORDS_LOST)
        runner = MissionRunner(loopylane_loop(), detectors=[detector])
        # Tick 0 enters DRIVING from ACQUIRING (branch dispatched while still
        # ACQUIRING), so the detector is first polled on tick 1.
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))  # fires
        self.assertEqual(detector.calls, 1)
        self.assertEqual(runner.state, MissionRunner.RESET)


# ---------------------------------------------------------------------------
# RESET handler outcomes
# ---------------------------------------------------------------------------

class ResetHandlerTests(unittest.TestCase):
    def _reach_reset(self, handler) -> MissionRunner:
        # COORDS_LOST rather than STALLED: it is the anomaly that still maps
        # STRAIGHT to RESET, so these tests exercise the reset handler without
        # also travelling through unstick recovery's escalation.
        detector = OneShotDetector(AnomalyKind.COORDS_LOST)
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[detector],
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET)
        return runner

    def test_reset_escalation_fails_the_mission(self) -> None:
        handler = ScriptedHandler([HandlerResult.escalate("book missing")])
        runner = self._reach_reset(handler)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)
        self.assertIn("reset failed", directive.failure)

    def test_reset_busy_command_steers_and_suppresses_loss(self) -> None:
        cmd = ControlCommand(
            forward=True,
            left=True,
            right=False,
            arrived=False,
            heading_error=180.0,
            lookahead_point=(0.0, 0.0),
            distance_to_target=0.0,
            segment_index=0,
        )
        handler = ScriptedHandler(
            [HandlerResult.busy(release_keys=False, hold_forward=True, command=cmd)]
        )
        runner = self._reach_reset(handler)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertIs(directive.handler_command, cmd)
        self.assertTrue(directive.hold_forward)
        self.assertTrue(directive.suppress_coordinate_loss)
        self.assertFalse(directive.release_keys)


class DeferredRecoveryTests(unittest.TestCase):
    """HandlerResult.DEFER: the recovery could not start and changed nothing.

    A recovery whose only tool is blocked by its own trigger must hand the
    tick back rather than wait inside a state that polls no detectors and
    cannot enter BATTLE.  The book reset is the case that forced it: the game
    hides the Shticker book icon exactly while a battle is forming, so a fight
    that started during the old indefinite hold was never fought.
    """

    def _reach_reset(self, handler, *, detector=None) -> MissionRunner:
        detector = detector or OneShotDetector(AnomalyKind.COORDS_LOST)
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[detector],
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET)
        return runner

    def test_defer_returns_to_the_state_the_anomaly_fired_from(self) -> None:
        handler = ScriptedHandler([HandlerResult.defer("no book icon")])
        runner = self._reach_reset(handler)
        runner.update(obs(2.0, ready=True), snap(2.0, state="RESET", ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self.assertEqual(handler.exited, 1, "the handler was never exited")

    def test_defer_does_not_restamp_the_progress_clocks(self) -> None:
        # The whole hazard of handing the tick back: if _enter re-stamped
        # state_entered / _last_progress, a wedged toon would re-earn the
        # stall window every lap and the watchdog that fired could never fire
        # again -- the deferral would eat the detector it came from.
        handler = ScriptedHandler([HandlerResult.defer("no book icon")])
        detector = OneShotDetector(AnomalyKind.COORDS_LOST)
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[detector],
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        entered, progress = runner.state_entered, runner._last_progress
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertNotEqual(runner.state_entered, entered)
        runner.update(obs(9.0, ready=True), snap(9.0, state="RESET", ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        # The DRIVING baselines, not the RESET entry's and not a fresh `now`:
        # eight seconds of deferral must count against the stall window.
        self.assertEqual(runner.state_entered, entered)
        self.assertEqual(runner._last_progress, progress)

    def test_defer_is_not_an_attempt(self) -> None:
        # No handler_outcome and no reset event: every budget keyed on those
        # (max_resets, the executor's reset accounting) must be untouched by a
        # recovery that never ran.
        from ttbot.mission import navigate_mission as nm
        events: list = []
        original = nm.emit_event
        nm.emit_event = lambda name, data=None: events.append((name, data))
        try:
            handler = ScriptedHandler([HandlerResult.defer("no book icon")])
            runner = self._reach_reset(handler)
            runner.update(obs(2.0, ready=True),
                          snap(2.0, state="RESET", ready=True))
        finally:
            nm.emit_event = original
        names = [name for name, _ in events]
        self.assertNotIn("handler_outcome", names)
        self.assertNotIn("reset", names)
        self.assertIn("handler_defer", names)

    def test_every_defer_is_reported_so_the_bounce_can_be_bounded(self) -> None:
        """FM-87: the bounce has no end of its own, so somebody must count it.

        LAG blanks the coordinate panel AND hides the Shticker book icon, so
        the watchdog escalates into a reset the game will not serve and the two
        bounce off each other for as long as the stall lasts. The live loop
        parks the run after `--lag-hold` seconds of it, and this callback is
        the only thing that tells it a lap happened.
        """
        seen: list = []
        handler = ScriptedHandler([HandlerResult.defer("no book icon")])
        runner = self._reach_reset(handler)
        runner.on_defer = lambda kind, detail: seen.append((kind, detail))
        runner.update(obs(2.0, ready=True), snap(2.0, state="RESET", ready=True))
        self.assertEqual(seen, [("COORDS_LOST", "no book icon")])

    def test_a_watcher_that_parks_the_run_is_obeyed(self) -> None:
        """The callback may PARK, so it runs LAST -- after the hand-back has
        finished writing the state it is parking out of."""
        handler = ScriptedHandler([HandlerResult.defer("no book icon")])
        runner = self._reach_reset(handler)
        runner.on_defer = lambda kind, detail: runner.park()
        runner.update(obs(2.0, ready=True), snap(2.0, state="RESET", ready=True))
        self.assertEqual(runner.state, MissionRunner.IDLE)

    def test_a_raising_watcher_cannot_break_the_run(self) -> None:
        handler = ScriptedHandler([HandlerResult.defer("no book icon")])
        runner = self._reach_reset(handler)

        def boom(kind, detail):
            raise RuntimeError("nope")

        runner.on_defer = boom
        runner.update(obs(2.0, ready=True), snap(2.0, state="RESET", ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)

    def test_a_HOLD_is_reported_too_and_it_is_the_worse_case(self) -> None:
        """FM-87, found live: the unwatched branch was the one that wedges.

        A reset with no deferral origin -- `request_reset`, or RETURNING --
        cannot hand the tick back, so it HOLDS. That branch was left out of
        `on_defer` on the reasoning that a hold is "a wait somebody is
        running". Live 2026-08-08 a requested reset held there for **256
        seconds** with the give-up armed at 1 s and never fired it, because
        nothing counted the laps. A bounce at least keeps driving; a hold
        stands still until a human arrives.
        """
        seen: list = []
        handler = ScriptedHandler([HandlerResult.defer("no book icon")] * 4)
        runner = MissionRunner(
            loopylane_loop(), handlers={MissionRunner.RESET: handler})
        runner.on_defer = lambda kind, detail: seen.append((kind, detail))
        runner.request_reset("survey named no graphed playground")
        self.assertEqual(runner.state, MissionRunner.RESET)
        for t in (1.0, 2.0, 3.0):
            runner.update(obs(t, ready=True), snap(t, state="RESET", ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET, "should be holding")
        self.assertEqual(len(seen), 3, f"the hold went uncounted: {seen}")
        self.assertEqual(seen[0], ("RESET", "no book icon"))

    def test_a_battle_confirmed_during_the_churn_is_entered(self) -> None:
        # The question the whole design turns on: the blind window ends in the
        # good state the run was waiting to be able to see.  _battle_ticks is
        # counted above the state dispatch and is not cleared by
        # _trigger_anomaly, so the fight is entered on the first tick back in
        # DRIVING -- no ticks lost to re-confirmation.
        handler = ScriptedHandler(
            [HandlerResult.defer("no book icon")] * 5
        )
        runner = self._reach_reset(handler)
        # The fight forms while the reset is bouncing off the hidden icon.
        for tick in range(2, 2 + runner.battle_confirm_ticks):
            runner.update(
                obs(float(tick), battle=True),
                snap(float(tick), state=runner.state, battle=True),
            )
        self.assertEqual(runner.state, MissionRunner.BATTLE)

    def test_a_still_true_anomaly_does_not_re_enter_every_tick(self) -> None:
        """FM-63: a permanent anomaly + a deferring recovery = a frame-rate spin.

        An off-graph position is true on every tick, forever, so the defer
        handed the tick back to DRIVING and DRIVING handed it straight back --
        live 2026-08-05, 16 full RECOVER_LOCALIZATION -> ESCALATE -> RESET ->
        DEFER laps in 1.5 s, each one spending an escalation.  The retry is
        throttled to DEFER_RETRY_S instead; nothing is lost by waiting, because
        the states that hide the book icon are the ones that clear on their own.
        """
        from ttbot.mission.navigate_mission import DEFER_RETRY_S

        class AlwaysDetector:
            def check(self, snapshot):
                return AnomalyEvent(AnomalyKind.COORDS_LOST, detail="off-graph")

        handler = ScriptedHandler([HandlerResult.defer("no book icon")] * 50)
        runner = self._reach_reset(handler, detector=AlwaysDetector())
        entries_after_first = 0
        t = 2.0
        # Half the throttle window at 30 fps: the recovery must be entered
        # exactly once more, at the far end of it.
        while t < 2.0 + DEFER_RETRY_S * 1.5:
            runner.update(obs(t, ready=True),
                          snap(t, state=runner.state, ready=True))
            t += 1.0 / 30.0
        entries_after_first = handler.entered - 1
        self.assertLessEqual(
            entries_after_first, 2,
            f"the recovery was re-entered {entries_after_first} times inside "
            f"{DEFER_RETRY_S * 1.5:.1f}s -- the throttle is not holding",
        )
        self.assertGreaterEqual(
            entries_after_first, 1,
            "the recovery was never retried at all",
        )

    def test_no_origin_holds_exactly_as_before(self) -> None:
        # RETURNING is a planned mission step, not a recovery: nothing recorded
        # an origin for it, so a DEFER degrades to the pre-DEFER hold rather
        # than dropping the run somewhere arbitrary.
        handler = ScriptedHandler([HandlerResult.defer("no book icon")] * 3)
        runner = MissionRunner(
            going_home_mission(),
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RETURNING)
        runner.update(obs(1.0), snap(1.0, state="RETURNING"))
        self.assertEqual(runner.state, MissionRunner.RETURNING)


# ---------------------------------------------------------------------------
# RETURNING: the planned book teleport (Leg.teleport_to)
# ---------------------------------------------------------------------------

def going_home_mission() -> Mission:
    """Off a street into the playground, then to a door in the playground."""
    return Mission(
        name="hq-visit",
        legs=(
            Leg("loopylane", AdjacentTarget("ttc-tunnel"),
                drive_through=True, teleport_to="ttc"),
            Leg("ttc", LabelTarget("hq"), drive_through=True),
        ),
    )


class ResetContextStampTests(unittest.TestCase):
    """``reset_context`` names WHY a RESET/RETURNING is running.

    The book-reset handler reads it (reset_context_fn) to decide whether an
    already-in-playground read may finish the reset in place: only causes
    where the game itself relocated the toon qualify -- a battle RUN, a
    return leg -- while a wedge or lost coordinates still get the physical
    teleport (book_reset.BookResetHandler.IN_PLACE_CONTEXTS).
    """

    def test_anomaly_reset_stamps_anomaly_context(self) -> None:
        detector = OneShotDetector(AnomalyKind.COORDS_LOST)
        runner = MissionRunner(loopylane_loop(), detectors=[detector])
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertEqual(
            runner.reset_context, f"anomaly:{AnomalyKind.COORDS_LOST.value}"
        )

    def test_battle_escalation_stamps_escalated_battle(self) -> None:
        handler = ScriptedHandler(
            [HandlerResult.escalate("2 cogs, ran away")]
        )
        runner = MissionRunner(
            loopylane_loop(), handlers={MissionRunner.BATTLE: handler}
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0), snap(1.0))
        runner.update(obs(2.6, battle=True), snap(2.6, battle=True))
        runner.update(obs(2.7, battle=True), snap(2.7, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        runner.update(
            obs(2.8, battle=True), snap(2.8, state="BATTLE", battle=True)
        )
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertEqual(runner.reset_context, "escalated:BATTLE")

    def test_request_reset_stamps_requested(self) -> None:
        runner = MissionRunner(loopylane_loop())
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.request_reset("indoor recovery", snap(1.0))
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertEqual(runner.reset_context, "requested:indoor recovery")

    def test_returning_stamps_returning(self) -> None:
        handler = ScriptedHandler([HandlerResult.busy()])
        runner = MissionRunner(
            going_home_mission(), handlers={MissionRunner.RESET: handler}
        )
        runner.update(obs(0.0), snap(0.0, state="ACQUIRING"))
        self.assertEqual(runner.state, MissionRunner.RETURNING)
        self.assertEqual(runner.reset_context, "returning")


class TeleportLegTests(unittest.TestCase):
    """A leg whose whole job is "get back to the playground" is one click."""

    def _runner(self, handler=None, mission=None) -> MissionRunner:
        handlers = {} if handler is None else {MissionRunner.RESET: handler}
        return MissionRunner(mission or going_home_mission(), handlers=handlers)

    def test_a_teleport_leg_needs_no_coordinates_to_start(self) -> None:
        handler = ScriptedHandler([HandlerResult.busy()])
        runner = self._runner(handler)
        directive = runner.update(obs(0.0), snap(0.0, state="ACQUIRING"))
        self.assertEqual(runner.state, MissionRunner.RETURNING)
        self.assertEqual(handler.entered, 1)
        self.assertTrue(directive.release_keys)

    def test_the_landed_teleport_advances_the_leg_like_a_tunnel(self) -> None:
        handler = ScriptedHandler(
            [HandlerResult.busy(), HandlerResult.done(reset_graph="ttc")]
        )
        runner = self._runner(handler)
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))   # -> RETURNING
        runner.update(obs(1.0), snap(1.0, state="RETURNING"))        # busy
        self.assertEqual(runner.state, MissionRunner.RETURNING)
        directive = runner.update(obs(2.0), snap(2.0, state="RETURNING"))
        # A landed teleport is an arrival, not a recovery: the mission carries
        # on at the next leg (in the playground's own coordinate frame).
        self.assertEqual(runner.state, MissionRunner.TRANSITION)
        self.assertEqual(runner.leg_index, 1)
        self.assertTrue(directive.reset_coordinates)
        self.assertTrue(directive.graph_changed)
        self.assertTrue(directive.needs_replan)
        self.assertTrue(directive.controls_enabled)
        self.assertEqual(runner.current_area.graph_key, "ttc")
        self.assertEqual(handler.exited, 1)

    def test_it_drives_the_next_leg_once_coordinates_relock(self) -> None:
        handler = ScriptedHandler([HandlerResult.done(reset_graph="ttc")])
        runner = self._runner(handler)
        runner.update(obs(0.0), snap(0.0))                     # -> RETURNING
        runner.update(obs(1.0), snap(1.0, state="RETURNING"))  # -> TRANSITION
        runner.update(obs(2.0, ready=True), snap(2.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self.assertEqual(runner.leg_index, 1)

    def test_the_book_reading_beats_the_leg_when_they_disagree(self) -> None:
        # A teleport that lands somewhere the mission does not run must be
        # believed: the ACQUIRING reconciliation then parks cleanly instead of
        # planning ttc routes against another playground's coordinates.
        handler = ScriptedHandler([HandlerResult.done(reset_graph="dd")])
        runner = self._runner(handler)
        runner.update(obs(0.0), snap(0.0))
        runner.update(obs(1.0), snap(1.0, state="RETURNING"))
        self.assertEqual(runner.current_area.graph_key, "dd")
        directive = runner.update(obs(2.0, ready=True), snap(2.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)

    def test_a_failed_teleport_escalates_to_reset(self) -> None:
        handler = ScriptedHandler(
            [HandlerResult.escalate("book would not open"),
             HandlerResult.done(reset_graph="ttc")]
        )
        runner = self._runner(handler)
        runner.update(obs(0.0), snap(0.0))                     # -> RETURNING
        runner.update(obs(1.0), snap(1.0, state="RETURNING"))  # -> RESET
        self.assertEqual(runner.state, MissionRunner.RESET)
        # ...and the RESET goes on to park in IDLE, from the playground, where
        # the executor re-plans the task.
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)

    def test_without_a_handler_the_leg_is_driven_on_foot(self) -> None:
        runner = self._runner()          # nothing registered for RESET
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self.assertEqual(runner.leg_index, 0)
        # The stub RESET handler must NOT stand in: it reports DONE without
        # touching the book, which would advance the leg with the toon still
        # standing on the street.
        self.assertIsNone(runner._active_handler(MissionRunner.RETURNING))

    def test_a_toon_already_in_the_playground_is_not_sent_to_the_book(self) -> None:
        # The map page has no "Back to Playground" button when you are already
        # there, so the click would land on nothing and time out. Skipping the
        # shortcut also hands the tick back to ACQUIRING, whose reconciliation
        # moves the leg pointer onto the playground leg.
        handler = ScriptedHandler([HandlerResult.busy()])
        runner = self._runner(handler)
        runner.adopt_area("ttc", "Toontown Central")
        directive = runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(handler.entered, 0)
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 1)     # the playground door leg

    def test_a_teleport_leg_must_be_followed_by_its_playground(self) -> None:
        with self.assertRaises(ValueError):
            Mission(
                name="nowhere",
                legs=(
                    Leg("loopylane", AdjacentTarget("ttc-tunnel"),
                        teleport_to="ttc"),
                    Leg("loopylane", AdjacentTarget("mml-tunnel")),
                ),
            )
        with self.assertRaises(ValueError):
            Mission(
                name="dangling",
                legs=(
                    Leg("loopylane", AdjacentTarget("ttc-tunnel"),
                        teleport_to="ttc"),
                ),
            )


# ---------------------------------------------------------------------------
# LOW_LAFF -> RECOVER_LAFF -> (no handler) RESET -> IDLE-with-controls-off
# ---------------------------------------------------------------------------

class LowLaffFlowTests(unittest.TestCase):
    def test_low_laff_enters_the_healing_state(self) -> None:
        detector = OneShotDetector(AnomalyKind.LOW_LAFF)
        runner = MissionRunner(loopylane_loop(), detectors=[detector])
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RECOVER_LAFF)

    def test_low_laff_resets_then_parks_idle_controls_off(self) -> None:
        # Nothing registered for RECOVER_LAFF: the default stub escalates, so
        # the run still ends up parked exactly as it did before FM-34.
        detector = OneShotDetector(AnomalyKind.LOW_LAFF)
        runner = MissionRunner(loopylane_loop(), detectors=[detector])
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        runner.update(obs(1.5), snap(1.5, state=MissionRunner.RECOVER_LAFF))
        self.assertEqual(runner.state, MissionRunner.RESET)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)


# ---------------------------------------------------------------------------
# FM-10: a completed reset swaps the active leg onto the playground graph
# ---------------------------------------------------------------------------

class PlaygroundResetLocalizationTests(unittest.TestCase):
    """A book reset returns to the playground; the runner must re-localize
    against the playground graph, not the stale street graph it was driving."""

    def _reset_from_a_street_leg(self, handler) -> MissionRunner:
        # loopylane_loop: leg 0 is the ttc playground approach; legs 1-2 are
        # loopylane street legs. The live failure resets from a street leg.
        # COORDS_LOST is the anomaly that still targets RESET directly (STALLED
        # now detours through unstick recovery first).
        detector = OneShotDetector(AnomalyKind.COORDS_LOST)
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[detector],
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))  # -> DRIVING
        runner.leg_index = 1                       # now on a loopylane leg
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))  # -> RESET
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertEqual(runner.leg_index, 1)
        return runner

    def test_reset_switches_active_leg_to_the_playground_graph(self) -> None:
        handler = ScriptedHandler(
            [HandlerResult.done("returned", reset_graph="ttc")]
        )
        runner = self._reset_from_a_street_leg(handler)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        # Still parks in IDLE with controls off (unchanged) and never fails.
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)
        self.assertIsNone(directive.failure)
        # ...but the active leg is now the ttc playground leg, and the same
        # transition edges a tunnel raises are set so the live loop reloads the
        # graph and drops the stale street-frame samples.
        self.assertEqual(runner.leg_index, 0)
        self.assertEqual(runner.leg.graph_name, "ttc")
        self.assertTrue(directive.graph_changed)
        self.assertTrue(directive.reset_coordinates)
        self.assertTrue(directive.needs_replan)

    def test_playground_position_is_accepted_by_the_swapped_graph(self) -> None:
        # The concrete FM-10 symptom: a playground-frame position reads as far
        # off the street graph (the ~200-unit false MISSION FAILED) yet sits on
        # the playground graph the reset swaps to.
        from pathlib import Path

        from ttbot.navigation.graph_io import load_graph
        from ttbot.navigation.navigation import GraphPlanner

        graphs_path = GRAPHS_JSON
        ttc = load_graph(graphs_path, "ttc")
        street = load_graph(graphs_path, "loopylane")
        ttc_node = next(iter(ttc.nodes))
        street_node = next(iter(street.nodes))
        pg_pos = tuple(ttc.nodes[ttc_node]["pos"])
        # Stale street graph rejects it (this is the false failure)...
        with self.assertRaises(ValueError) as caught:
            GraphPlanner(street).plan(pg_pos, target_id=street_node)
        self.assertIn("from the navigation graph", str(caught.exception))
        # ...but the swapped-to playground graph accepts it.
        route = GraphPlanner(ttc).plan(pg_pos, target_id=ttc_node)
        self.assertLessEqual(route.start_distance, 45.0)

    def test_missing_playground_graph_parks_idle_without_swapping(self) -> None:
        # The reset handler could not resolve a graph (ungraphed playground or
        # no location reading): reset_graph=None. The bot parks in IDLE with
        # controls off, leaves the leg pointer alone, and does NOT fail.
        handler = ScriptedHandler([HandlerResult.done("returned", reset_graph=None)])
        runner = self._reset_from_a_street_leg(handler)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)
        self.assertIsNone(directive.failure)
        self.assertEqual(runner.leg_index, 1)      # unchanged
        self.assertFalse(directive.graph_changed)

    def test_unread_location_falls_back_to_the_streets_playground(self) -> None:
        """FM-63: a DONE reset landed in a playground whether it read one or not.

        Back to Playground was clicked, so the toon is in the playground the
        street it was driving hangs off.  Keeping the street graph is not a
        degraded answer, it is a broken one: the playground-frame position
        reads ~100-200 units off the street graph and PLAN_FAILED fires forever.
        """
        handler = ScriptedHandler([HandlerResult.done("returned", reset_graph=None)])
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[OneShotDetector(AnomalyKind.COORDS_LOST)],
            handlers={MissionRunner.RESET: handler},
            playground_of=lambda key: "ttc" if key == "loopylane" else None,
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.leg_index = 1                       # a loopylane leg
        runner._set_current_area("loopylane", source="transition", now=1.0)
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertIsNone(directive.failure)
        self.assertEqual(runner.current_area.graph_key, "ttc")
        self.assertEqual(runner.leg.graph_name, "ttc")
        self.assertTrue(directive.graph_changed)

    def test_a_reset_inside_the_playground_keeps_the_playground(self) -> None:
        """The 49-reset wipe: a DONE reset must never blank a good area.

        Measured over ``recordings/`` on 2026-08-06: 49 completed resets left
        ``current_area.graph`` None.  Every one fired while the toon was
        ALREADY in ``ttc``, so ``playground_of('ttc')`` returned ``'ttc'`` --
        equal to the current key, which ``_reset_landing_fallback`` answers
        with None meaning "nothing to swap".  The caller wrote that None
        straight over the area, and the run then read as ungraphed: ``survey
        named no graphed playground`` and ``START refused: the toon is in no
        graphed area (unknown)``, which never recovers because the next reset
        starts from None too.
        """
        handler = ScriptedHandler([HandlerResult.done("returned", reset_graph=None)])
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[OneShotDetector(AnomalyKind.COORDS_LOST)],
            handlers={MissionRunner.RESET: handler},
            playground_of=lambda key: "ttc" if key in ("ttc", "loopylane") else None,
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner._set_current_area("ttc", source="transition", now=0.5)
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertIsNone(directive.failure)
        self.assertEqual(runner.current_area.graph_key, "ttc")

    def test_a_named_but_ungraphed_landing_still_clears_the_graph(self) -> None:
        # The other half: the book POSITIVELY read a place the graph cannot
        # key. That is evidence, not silence, so the stale key must go and the
        # name must carry the display -- otherwise the runner claims to be in
        # a playground the toon has left.
        handler = ScriptedHandler(
            [HandlerResult.done("returned", reset_graph=None,
                                reset_area="Donald's Dock")]
        )
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[OneShotDetector(AnomalyKind.COORDS_LOST)],
            handlers={MissionRunner.RESET: handler},
            playground_of=lambda key: "ttc" if key in ("ttc", "loopylane") else None,
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner._set_current_area("ttc", source="transition", now=0.5)
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertIsNone(runner.current_area.graph_key)
        self.assertEqual(runner.current_area.name, "Donald's Dock")

    def test_the_fallback_never_overrides_a_location_that_did_read(self) -> None:
        handler = ScriptedHandler(
            [HandlerResult.done("returned", reset_graph="ttc")]
        )
        seen: list = []
        runner = MissionRunner(
            loopylane_loop(),
            detectors=[OneShotDetector(AnomalyKind.COORDS_LOST)],
            handlers={MissionRunner.RESET: handler},
            playground_of=lambda key: seen.append(key) or "daisygardens",
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.leg_index = 1
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.current_area.graph_key, "ttc")
        self.assertEqual(seen, [], "the fallback ran despite a real reading")

    def test_reset_graph_not_in_mission_parks_idle_without_swapping(self) -> None:
        # A resolvable-but-absent graph (no leg in this mission drives it, e.g.
        # a pure street shuttle) is treated the same: park, don't swap, no fail.
        handler = ScriptedHandler(
            [HandlerResult.done("returned", reset_graph="daisygardens")]
        )
        runner = self._reset_from_a_street_leg(handler)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertIsNone(directive.failure)
        self.assertEqual(runner.leg_index, 1)
        self.assertFalse(directive.graph_changed)

    def test_street_to_street_tunnel_transition_is_unaffected(self) -> None:
        # A normal street<->street cycle transition must not raise the graph
        # edge (both legs are loopylane) and must not touch the reset path.
        runner = MissionRunner(loopylane_loop())
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))  # DRIVING leg0
        runner.leg_index = 1                       # loopylane leg 1
        runner._enter(MissionRunner.DRIVING, 1.0)
        # Arrive at leg 1's normal (non-drive-through) target -> advance to
        # leg 2, still loopylane: no graph change, no coordinate reset.
        directive = runner.update(
            obs(2.0, ready=True, arrived=True), snap(2.0, ready=True)
        )
        self.assertEqual(runner.leg_index, 2)
        self.assertEqual(runner.leg.graph_name, "loopylane")
        self.assertFalse(directive.graph_changed)
        self.assertFalse(directive.reset_coordinates)


# ---------------------------------------------------------------------------
# IDLE / start / stop / controls gating
# ---------------------------------------------------------------------------

class IdleStartStopTests(unittest.TestCase):
    def test_start_idle_parks_with_controls_off(self) -> None:
        runner = MissionRunner(loopylane_loop(), start_idle=True)
        directive = runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)
        self.assertTrue(directive.release_keys)

    def test_start_begins_the_mission(self) -> None:
        runner = MissionRunner(loopylane_loop(), start_idle=True)
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.start()
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertTrue(runner._controls_enabled)
        directive = runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertTrue(directive.controls_enabled)

    def test_stop_parks_from_driving(self) -> None:
        runner = MissionRunner(loopylane_loop())
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        runner.stop()
        self.assertEqual(runner.state, MissionRunner.IDLE)
        directive = runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)

    def test_default_runner_starts_driving_not_idle(self) -> None:
        runner = MissionRunner(loopylane_loop())
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertTrue(runner._controls_enabled)


# ---------------------------------------------------------------------------
# TaskProvider polling
# ---------------------------------------------------------------------------

class TaskProviderTests(unittest.TestCase):
    def test_null_provider_yields_nothing(self) -> None:
        provider = NullTaskProvider()
        self.assertIsNone(provider.poll())

    def test_static_provider_poll_and_ack(self) -> None:
        a = Task(kind="VISIT", npc="Flippy")
        b = Task(kind="RECOVER", item="Jellybeans")
        provider = StaticTaskProvider([a, b])
        self.assertIs(provider.poll(), a)
        self.assertIs(provider.poll(), a)  # idempotent until acked
        provider.ack(a)
        self.assertIs(provider.poll(), b)
        provider.ack(b)
        self.assertIsNone(provider.poll())

    def test_idle_polls_and_stores_the_task(self) -> None:
        task = Task(kind="VISIT", npc="Flippy")
        provider = StaticTaskProvider([task])
        runner = MissionRunner(
            loopylane_loop(), start_idle=True, task_provider=provider
        )
        runner.update(obs(0.0), snap(0.0, state="IDLE"))
        self.assertIs(runner.current_task, task)
        # Not acked: resolution is wave-1, so the provider still holds it.
        self.assertEqual(len(provider), 1)


# ---------------------------------------------------------------------------
# BotStatus
# ---------------------------------------------------------------------------

class BotStatusTests(unittest.TestCase):
    def test_status_while_driving(self) -> None:
        runner = MissionRunner(loopylane_loop())
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        status = runner.status()
        self.assertIsInstance(status, BotStatus)
        self.assertEqual(status.state, MissionRunner.DRIVING)
        self.assertTrue(status.controls_enabled)
        self.assertIsNone(status.task_summary)
        self.assertIsNotNone(status.target_description)
        self.assertIsNone(status.laff)
        self.assertEqual(status.leg_count, 3)

    def test_status_in_idle_with_a_task(self) -> None:
        task = Task(kind="VISIT", npc="Flippy")
        provider = StaticTaskProvider([task])
        runner = MissionRunner(
            loopylane_loop(), start_idle=True, task_provider=provider
        )
        runner.update(obs(0.0), snap(0.0, state="IDLE"))
        status = runner.status()
        self.assertEqual(status.state, MissionRunner.IDLE)
        self.assertFalse(status.controls_enabled)
        self.assertIsNotNone(status.task_summary)
        self.assertIsNone(status.target_description)

    def test_status_reports_last_anomaly(self) -> None:
        detector = OneShotDetector(AnomalyKind.WRONG_INTERIOR)
        runner = MissionRunner(loopylane_loop(), detectors=[detector])
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(
            runner.status().last_anomaly, AnomalyKind.WRONG_INTERIOR.value
        )


# ---------------------------------------------------------------------------
# KeyController controls gating
# ---------------------------------------------------------------------------

class KeyControllerGatingTests(unittest.TestCase):
    def test_set_enabled_releases_on_disable(self) -> None:
        with installed() as keys:
            controller = KeyController(enabled=True)
            controller.apply(
                ControlCommand(
                    forward=True,
                    left=False,
                    right=False,
                    arrived=False,
                    heading_error=0.0,
                    lookahead_point=(0.0, 0.0),
                    distance_to_target=0.0,
                    segment_index=0,
                )
            )
            self.assertTrue(controller.state["up"])
            controller.set_enabled(False)
            self.assertFalse(controller.enabled)
            self.assertFalse(controller.state["up"])
            self.assertIn(("up", "up"), keys.events)

    def test_set_enabled_is_idempotent(self) -> None:
        controller = KeyController(enabled=False)
        controller.set_enabled(False)
        self.assertFalse(controller.enabled)
        controller.set_enabled(True)
        self.assertTrue(controller.enabled)


class RequestResetTests(unittest.TestCase):
    """The executor's escape hatch: divert into the RESET chain on request.

    Callable from the terminal states -- that is where the executor stands
    when it decides (a FAILED mission, the DONE an indoor approach parked on).
    """

    def _failed_runner(self, handler) -> MissionRunner:
        runner = MissionRunner(
            two_leg_mission(), handlers={MissionRunner.RESET: handler}
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))  # DRIVING
        runner.update(obs(1.0, black=True), snap(1.0, black=True))  # FAILED
        self.assertEqual(runner.state, MissionRunner.FAILED)
        return runner

    def test_a_request_from_failed_runs_the_reset_handler(self) -> None:
        handler = ScriptedHandler([
            HandlerResult.busy(),
            HandlerResult.done("teleported"),
        ])
        runner = self._failed_runner(handler)
        runner.request_reset("indoor visit stuck", snap(2.0))
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertIsNone(runner.failure)          # an unhandled failure tick
        self.assertEqual(handler.entered, 1)       # exits the live loop
        directive = runner.update(obs(3.0), snap(3.0))
        self.assertEqual(directive.state, MissionRunner.RESET)
        directive = runner.update(obs(4.0), snap(4.0))
        # The completed reset parks in IDLE with controls off, exactly as a
        # watchdog-fired reset does -- the executor's resume takes it there.
        self.assertEqual(directive.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)

    def test_a_request_from_done_runs_the_reset_handler(self) -> None:
        handler = ScriptedHandler([HandlerResult.done("teleported")])
        runner = MissionRunner(
            Mission(name="one", legs=(
                Leg("loopylane", AdjacentTarget("mml-tunnel")),
            )),
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))
        runner.update(
            obs(1.0, ready=True, arrived=True), snap(1.0, ready=True)
        )
        self.assertEqual(runner.state, MissionRunner.DONE)
        runner.request_reset("expected UI never appeared", snap(2.0))
        self.assertEqual(runner.state, MissionRunner.RESET)
        directive = runner.update(obs(3.0), snap(3.0))
        self.assertEqual(directive.state, MissionRunner.IDLE)

    def test_a_request_never_stomps_a_running_recovery(self) -> None:
        handler = ScriptedHandler([HandlerResult.busy(), HandlerResult.busy()])
        runner = self._failed_runner(handler)
        runner.request_reset("first", snap(2.0))
        runner.update(obs(3.0), snap(3.0))
        runner.request_reset("second", snap(3.5))  # ignored: RESET is running
        self.assertEqual(handler.entered, 1)
        self.assertEqual(runner.state, MissionRunner.RESET)


if __name__ == "__main__":
    unittest.main()
