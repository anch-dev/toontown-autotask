"""Tests for the off-graph localization recovery and the seams it needed.

Four things are under test here, in the order the tick sees them:

1. ``navigation.OffGraphError`` -- the planner's refusal, carrying the numbers
   a recovery needs, while staying a ``ValueError`` for every existing caller.
2. ``mission_contracts.wiggle_pulse`` / ``wiggle_sweep`` -- the motor primitive
   MissionRunner and any handler now share.
3. ``MissionRunner``'s handling of ``Observation.plan_failure``: fail exactly
   as before when nothing claims it, divert when a detector does.
4. ``localization_recovery`` itself -- the detector's filter and the handler's
   wiggle/retry/escalate budget.
"""

from __future__ import annotations

import unittest

import networkx as nx

from ttbot.recovery.localization_recovery import LocalizationRecovery, PlanFailedDetector
from ttbot.mission.mission_contracts import (
    AnomalyEvent,
    AnomalyKind,
    ANOMALY_TARGET_STATE,
    HandlerResult,
    PlanFailure,
    RECOVER_LOCALIZATION,
    TickSnapshot,
    wiggle_pulse,
    wiggle_sweep,
)
from ttbot.navigation.navigation import GraphPlanner, OffGraphError
from ttbot.mission.navigate_mission import (
    AdjacentTarget,
    CurrentArea,
    Leg,
    Mission,
    MissionRunner,
    Observation,
    area_contradicts_graph,
)


def a_mission() -> Mission:
    return Mission(
        name="street-only",
        legs=(
            Leg("loopylane", AdjacentTarget("mml-tunnel")),
            Leg("loopylane", AdjacentTarget("ttc-tunnel")),
        ),
    )


def failure(
    *, distance: float | None = 400.0, maximum: float | None = 45.0
) -> PlanFailure:
    return PlanFailure(
        message="Position is 400.0 units from the navigation graph "
        "(maximum 45.0)",
        graph="loopylane",
        leg_index=0,
        position=(500.0, 500.0),
        distance=distance,
        maximum=maximum,
    )


def snap(
    now: float,
    *,
    state: str = RECOVER_LOCALIZATION,
    position=(500.0, 500.0),
    plan_failure: PlanFailure | None = None,
) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=0,
        leg_description="leg",
        position=position,
        coordinates_ready=True,
        plan_failure=plan_failure,
    )


def driving_runner(**kwargs) -> MissionRunner:
    """A runner parked in DRIVING on leg 0, ready to be handed a tick."""
    runner = MissionRunner(a_mission(), **kwargs)
    runner.update(Observation(now=0.0, coordinates_ready=True))
    assert runner.state == MissionRunner.DRIVING
    return runner


# ---------------------------------------------------------------------------
# 1. The planner's refusal
# ---------------------------------------------------------------------------

class OffGraphErrorTests(unittest.TestCase):
    def _planner(self) -> GraphPlanner:
        graph = nx.Graph()
        graph.add_node("a", pos=(0.0, 0.0), label="a")
        graph.add_node("b", pos=(10.0, 0.0), label="b")
        graph.add_edge("a", "b", weight=10.0)
        return GraphPlanner(graph, maximum_start_distance=45.0)

    def test_far_position_raises_off_graph_error_with_the_numbers(self) -> None:
        with self.assertRaises(OffGraphError) as caught:
            self._planner().plan((0.0, 500.0), target_id="b")
        self.assertAlmostEqual(caught.exception.distance, 500.0, places=1)
        self.assertAlmostEqual(caught.exception.maximum, 45.0, places=1)

    def test_it_stays_a_value_error_for_existing_callers(self) -> None:
        # Every live-loop and task_executor call site catches ValueError; the
        # richer type must not slip past them.
        self.assertTrue(issubclass(OffGraphError, ValueError))
        with self.assertRaises(ValueError):
            self._planner().plan((0.0, 500.0), target_id="b")

    def test_a_near_position_still_plans(self) -> None:
        route = self._planner().plan((5.0, 3.0), target_id="b")
        self.assertEqual(route.node_ids[-1], "b")


# ---------------------------------------------------------------------------
# 2. The shared motor primitive
# ---------------------------------------------------------------------------

class WigglePrimitiveTests(unittest.TestCase):
    def test_pulse_is_on_then_off_across_the_period(self) -> None:
        self.assertTrue(wiggle_pulse(0.0, on=0.3, off=0.2))
        self.assertTrue(wiggle_pulse(0.29, on=0.3, off=0.2))
        self.assertFalse(wiggle_pulse(0.3, on=0.3, off=0.2))
        self.assertFalse(wiggle_pulse(0.49, on=0.3, off=0.2))
        # ... and repeats.
        self.assertTrue(wiggle_pulse(0.5, on=0.3, off=0.2))

    def test_pulse_is_off_before_it_is_due(self) -> None:
        self.assertFalse(wiggle_pulse(-0.1, on=0.3, off=0.2))

    def test_pulse_survives_a_zeroed_period(self) -> None:
        # Guard against a config that would otherwise divide by zero.
        self.assertFalse(wiggle_pulse(1.0, on=0.0, off=0.0))

    def test_sweep_flips_every_half_period(self) -> None:
        self.assertEqual(wiggle_sweep(0.0, period=2.0), 1)
        self.assertEqual(wiggle_sweep(0.6, period=2.0), -1)
        self.assertEqual(wiggle_sweep(1.6, period=2.0), 1)

    def test_sweep_is_zero_without_a_period(self) -> None:
        self.assertEqual(wiggle_sweep(1.0, period=0.0), 0)

    def test_runner_wiggle_matches_the_shared_primitive(self) -> None:
        # The FM-3 wiggle was reimplemented in terms of these helpers; its
        # turn direction must still be the plain cosine sweep.
        runner = MissionRunner(a_mission())
        self.assertEqual(
            runner._wiggle_turn(Observation(now=0.0)),
            wiggle_sweep(0.0, period=runner.wiggle_turn_period),
        )


# ---------------------------------------------------------------------------
# 3. The runner's handling of a reported plan failure
# ---------------------------------------------------------------------------

class PlanFailureRoutingTests(unittest.TestCase):
    def test_unclaimed_failure_fails_the_mission_with_the_old_message(
        self,
    ) -> None:
        # This is the pre-seam behaviour, preserved exactly: with no detector
        # registered the run ends, and the live loop's banner formats the same
        # string it used to build at the plan site.
        runner = driving_runner()
        runner.update(
            Observation(
                now=1.0, coordinates_ready=True, plan_failure=failure()
            )
        )
        self.assertEqual(runner.state, MissionRunner.FAILED)
        self.assertEqual(
            runner.failure,
            "cannot plan loopylane -> waypoint beside mml-tunnel: Position is "
            "400.0 units from the navigation graph (maximum 45.0)",
        )

    def test_a_registered_detector_diverts_into_recovery_instead(self) -> None:
        runner = driving_runner(
            detectors=[PlanFailedDetector()],
            handlers={RECOVER_LOCALIZATION: LocalizationRecovery(log=lambda *_: None)},
        )
        runner.update(
            Observation(
                now=1.0, coordinates_ready=True, plan_failure=failure()
            ),
            snap(1.0, state=MissionRunner.DRIVING, plan_failure=failure()),
        )
        self.assertEqual(runner.state, MissionRunner.RECOVER_LOCALIZATION)
        self.assertIsNone(runner.failure)

    def test_no_failure_reported_drives_as_normal(self) -> None:
        runner = driving_runner(detectors=[PlanFailedDetector()])
        runner.update(
            Observation(now=1.0, coordinates_ready=True),
            snap(1.0, state=MissionRunner.DRIVING),
        )
        self.assertEqual(runner.state, MissionRunner.DRIVING)

    def test_the_anomaly_maps_to_the_recovery_state(self) -> None:
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.PLAN_FAILED],
            RECOVER_LOCALIZATION,
        )


# ---------------------------------------------------------------------------
# 4a. The detector's filter
# ---------------------------------------------------------------------------

class PlanFailedDetectorTests(unittest.TestCase):
    def test_it_reports_an_off_graph_refusal(self) -> None:
        event = PlanFailedDetector().check(
            snap(1.0, plan_failure=failure())
        )
        self.assertIsInstance(event, AnomalyEvent)
        self.assertEqual(event.kind, AnomalyKind.PLAN_FAILED)
        self.assertEqual(event.data["distance"], 400.0)
        self.assertEqual(event.data["graph"], "loopylane")

    def test_it_stays_silent_without_a_refusal(self) -> None:
        self.assertIsNone(PlanFailedDetector().check(snap(1.0)))

    def test_it_stays_silent_for_a_refusal_wiggling_cannot_fix(self) -> None:
        # "no route to target" is a graph/mission bug: no amount of moving the
        # toon creates the missing edge, so it must fall through to the
        # runner's hard failure rather than burn two wiggle rounds first.
        no_route = PlanFailure(
            message="No route to mml-tunnel: every path crosses an avoided node",
            graph="loopylane",
            leg_index=0,
        )
        self.assertFalse(no_route.off_graph)
        self.assertIsNone(PlanFailedDetector().check(snap(1.0, plan_failure=no_route)))


# ---------------------------------------------------------------------------
# 4b. The handler
# ---------------------------------------------------------------------------

class LocalizationRecoveryTests(unittest.TestCase):
    def handler(self, **kwargs) -> LocalizationRecovery:
        kwargs.setdefault("log", lambda *_: None)
        return LocalizationRecovery(**kwargs)

    def test_it_wiggles_during_the_round_then_finishes(self) -> None:
        handler = self.handler(round_seconds=1.0, wiggle_on=0.3, wiggle_off=0.2)
        handler.enter(snap(0.0, plan_failure=failure()))

        on = handler.step(snap(0.1))
        self.assertEqual(on.status, HandlerResult.BUSY)
        self.assertTrue(on.wiggle_forward)
        self.assertIn(on.wiggle_turn, (-1, 1))
        # The ON phase must not release the keys, or the pulse never lands.
        self.assertFalse(on.release_keys)

        off = handler.step(snap(0.4))
        self.assertEqual(off.status, HandlerResult.BUSY)
        self.assertFalse(off.wiggle_forward)
        self.assertEqual(off.wiggle_turn, 0)
        self.assertTrue(off.release_keys)

        finished = handler.step(snap(1.1))
        self.assertEqual(finished.status, HandlerResult.DONE)

    def test_done_reports_whether_the_reading_moved(self) -> None:
        handler = self.handler(round_seconds=1.0)
        handler.enter(snap(0.0, position=(500.0, 500.0), plan_failure=failure()))
        moved = handler.step(snap(1.1, position=(12.0, 3.0)))
        self.assertIn("reading moved", moved.detail)

        handler = self.handler(round_seconds=1.0)
        handler.enter(snap(0.0, position=(500.0, 500.0), plan_failure=failure()))
        stuck = handler.step(snap(1.1, position=(500.0, 500.0)))
        self.assertIn("reading unchanged", stuck.detail)

    def test_it_escalates_once_the_attempt_budget_is_spent(self) -> None:
        # Being re-entered IS the failure signal: the runner re-planned after
        # each DONE and the planner refused again.
        handler = self.handler(round_seconds=1.0, max_attempts=2)
        now = 0.0
        for _ in range(2):
            handler.enter(snap(now, plan_failure=failure()))
            self.assertEqual(handler.step(snap(now + 1.1)).status, HandlerResult.DONE)
            handler.exit(snap(now + 1.1))
            now += 2.0
        handler.enter(snap(now, plan_failure=failure()))
        escalated = handler.step(snap(now + 0.1))
        self.assertEqual(escalated.status, HandlerResult.ESCALATE)
        self.assertIn("still off-graph", escalated.detail)

    def test_a_long_gap_of_normal_driving_restores_the_budget(self) -> None:
        # Otherwise one bad reading early in a run leaves a spent budget, and
        # an unrelated refusal an hour later escalates straight to a reset.
        handler = self.handler(
            round_seconds=1.0, max_attempts=2, budget_reset_after=60.0
        )
        handler.enter(snap(0.0, plan_failure=failure()))
        handler.step(snap(1.1))
        handler.exit(snap(1.1))
        self.assertEqual(handler.attempt, 1)

        handler.enter(snap(500.0, plan_failure=failure()))
        self.assertEqual(handler.attempt, 1)

    def test_a_short_gap_keeps_counting(self) -> None:
        handler = self.handler(
            round_seconds=1.0, max_attempts=2, budget_reset_after=60.0
        )
        handler.enter(snap(0.0, plan_failure=failure()))
        handler.step(snap(1.1))
        handler.exit(snap(1.1))
        handler.enter(snap(5.0, plan_failure=failure()))
        self.assertEqual(handler.attempt, 2)


# ---------------------------------------------------------------------------
# 4c. End to end through the runner
# ---------------------------------------------------------------------------

class RecoveryThroughTheRunnerTests(unittest.TestCase):
    def test_wiggle_reaches_the_directive_and_survives_key_release(
        self,
    ) -> None:
        runner = driving_runner(
            detectors=[PlanFailedDetector()],
            handlers={
                RECOVER_LOCALIZATION: LocalizationRecovery(
                    round_seconds=1.0, wiggle_on=0.3, wiggle_off=0.2,
                    log=lambda *_: None,
                )
            },
        )
        runner.update(
            Observation(now=1.0, coordinates_ready=True, plan_failure=failure()),
            snap(1.0, state=MissionRunner.DRIVING, plan_failure=failure()),
        )
        directive = runner.update(
            Observation(now=1.1, coordinates_ready=True),
            snap(1.1),
        )
        self.assertTrue(directive.wiggle_forward)
        self.assertIn(directive.wiggle_turn, (-1, 1))
        self.assertFalse(directive.release_keys)
        # The live loop must not stop the keys out from under the pulse.
        self.assertTrue(directive.suppress_coordinate_loss)

    def test_a_finished_recovery_resumes_the_leg(self) -> None:
        runner = driving_runner(
            detectors=[PlanFailedDetector()],
            handlers={
                RECOVER_LOCALIZATION: LocalizationRecovery(
                    round_seconds=0.5, log=lambda *_: None
                )
            },
        )
        runner.update(
            Observation(now=1.0, coordinates_ready=True, plan_failure=failure()),
            snap(1.0, state=MissionRunner.DRIVING, plan_failure=failure()),
        )
        directive = runner.update(
            Observation(now=2.0, coordinates_ready=True), snap(2.0)
        )
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        # Fresh route, fresh samples -- the whole point is to re-read and
        # re-plan from wherever the wiggle left the toon.
        self.assertTrue(directive.needs_replan)
        self.assertTrue(directive.reset_coordinates)
        self.assertEqual(runner.leg_index, 0)

    def test_a_spent_budget_escalates_to_reset(self) -> None:
        handler = LocalizationRecovery(
            round_seconds=0.5, max_attempts=1, log=lambda *_: None
        )
        runner = driving_runner(
            detectors=[PlanFailedDetector()],
            handlers={RECOVER_LOCALIZATION: handler},
        )
        now = 1.0
        for _ in range(2):
            runner.update(
                Observation(
                    now=now, coordinates_ready=True, plan_failure=failure()
                ),
                snap(now, state=MissionRunner.DRIVING, plan_failure=failure()),
            )
            now += 1.0
            runner.update(Observation(now=now, coordinates_ready=True), snap(now))
            now += 1.0
            if runner.state == MissionRunner.ACQUIRING:
                runner.update(
                    Observation(now=now, coordinates_ready=True), snap(now)
                )
        self.assertEqual(runner.state, MissionRunner.RESET)


class RelocatedToonTests(unittest.TestCase):
    """A KNOWN relocation refutes the premise, so there is nothing to wiggle at.

    Live 2026-08-07 (`recordings/20260807-183913-flight`): the toon tunnelled
    from Punchline Place to Barnacle Boulevard, door recovery read the book and
    said so, and three wiggle rounds then walked it from 56.6 to 100.8 units
    off the punchlineplace graph before escalating to the reset it should have
    gone to at once.
    """

    def _snap(self, now=0.0):
        return TickSnapshot(now=now, state="RECOVER LOCALIZATION",
                            leg_index=0, leg_description="leg",
                            position=(1.0, 2.0), coordinates_ready=True)

    def test_a_known_relocation_escalates_on_the_first_tick(self) -> None:
        handler = LocalizationRecovery(
            relocated_fn=lambda: "the book put the toon in Donald's Dock",
            log=lambda *a: None)
        handler.enter(self._snap())
        result = handler.step(self._snap(0.1))
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("Donald's Dock", result.detail)
        self.assertEqual(handler.attempt, 1, "the budget must not be spent")

    def test_nothing_known_still_wiggles(self) -> None:
        for fn in (None, lambda: None, lambda: ""):
            with self.subTest(fn=fn):
                handler = LocalizationRecovery(relocated_fn=fn,
                                               log=lambda *a: None)
                handler.enter(self._snap())
                self.assertEqual(handler.step(self._snap(0.1)).status,
                                 HandlerResult.BUSY)

    def test_a_raising_callback_still_wiggles(self) -> None:
        # This module's job is the wiggle; failing to ask must never cost it.
        def boom():
            raise RuntimeError("no runner")

        handler = LocalizationRecovery(relocated_fn=boom, log=lambda *a: None)
        handler.enter(self._snap())
        self.assertEqual(handler.step(self._snap(0.1)).status,
                         HandlerResult.BUSY)


class AreaContradictsGraphTests(unittest.TestCase):
    """Which beliefs are allowed to contradict the leg being planned."""

    def _area(self, graph=None, name=None, source="reset"):
        return CurrentArea(graph_key=graph, name=name, source=source)

    def test_an_observed_ungraphed_area_contradicts(self) -> None:
        # The live shape: the book named a real place with no graph, so "which
        # graph" is unanswerable and "not this one" is not in doubt.
        why = area_contradicts_graph(
            self._area(None, "Donald's Dock / Barnacle Boulevard"),
            "punchlineplace")
        self.assertIsNotNone(why)
        self.assertIn("Donald's Dock", why)

    def test_an_observed_different_graph_contradicts(self) -> None:
        self.assertIsNotNone(
            area_contradicts_graph(self._area("sillystreet"), "loopylane"))

    def test_the_same_graph_does_not(self) -> None:
        self.assertIsNone(
            area_contradicts_graph(self._area("loopylane"), "loopylane"))

    def test_a_transition_or_a_guess_never_contradicts(self) -> None:
        # SOURCE_TRANSITION is the leg's own expectation written back and
        # SOURCE_START is seeded from mission structure: letting either
        # contradict the leg would be the mission arguing with itself.
        for source in (CurrentArea.SOURCE_TRANSITION, CurrentArea.SOURCE_START,
                       CurrentArea.SOURCE_UNKNOWN):
            with self.subTest(source=source):
                self.assertIsNone(area_contradicts_graph(
                    self._area(None, "somewhere", source), "punchlineplace"))

    def test_nothing_to_compare_against_is_nothing_known(self) -> None:
        self.assertIsNone(area_contradicts_graph(None, "loopylane"))
        self.assertIsNone(area_contradicts_graph(self._area("ttc"), None))


if __name__ == "__main__":
    unittest.main()
