"""Tests for the RECOVER_LAFF handler (laff_recovery.py) and its FSM wiring.

Synthetic snapshots and a fake dial reader, so nothing here needs the game, a
GPU or cv2.  The end-to-end case drives a real MissionRunner from a LOW_LAFF
anomaly into the healing state and back out on foot -- which is the whole point
of FM-34: the run resumes by itself, with no START button and no book reset.
"""

from __future__ import annotations

import types
import unittest

from ttbot.recovery.laff_recovery import LaffRecovery, LaffWatch, heals_at
from ttbot.mission.mission_contracts import (
    DRIVING,
    RECOVER_LAFF,
    AnomalyEvent,
    AnomalyKind,
    HandlerResult,
    TickSnapshot,
)


def snap(now: float, *, state: str = RECOVER_LAFF, frame="frame") -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=0,
        leg_description="leg",
        frame=frame,
        position=(0.0, 0.0),
        heading=0.0,
        coordinates_ready=True,
    )


def reading(current, maximum=40):
    return types.SimpleNamespace(current=current, maximum=maximum)


class Dial:
    """A scriptable laff dial: a list of readings, last one repeats."""

    def __init__(self, *values) -> None:
        self.values = list(values)
        self.reads = 0

    def __call__(self, frame):
        self.reads += 1
        if not self.values:
            return None
        value = self.values[0]
        if len(self.values) > 1:
            self.values.pop(0)
        return value


def handler(dial, *, heals=True, **kwargs) -> LaffRecovery:
    return LaffRecovery(
        laff_floor=10,
        resume_margin=5,
        reader=dial,
        heals_here=(lambda: heals),
        log=lambda *a, **k: None,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Where a toon heals
# ---------------------------------------------------------------------------

class HealsAtTests(unittest.TestCase):
    def test_the_playground_heals(self) -> None:
        self.assertIs(heals_at("ttc"), True)

    def test_a_street_does_not(self) -> None:
        self.assertIs(heals_at("loopylane"), False)

    def test_an_interior_does_not(self) -> None:
        self.assertIs(heals_at("gagshop"), False)

    def test_every_playground_graph_heals(self) -> None:
        """HEALING_GRAPHS mirrors task_missions.PLAYGROUND_GRAPHS by hand
        (this module stays stdlib-only), so a new playground must not silently
        become a place the bot believes it cannot heal."""
        from ttbot.mission import task_missions
        for key in task_missions.PLAYGROUND_GRAPHS:
            self.assertIs(heals_at(key), True, key)

    def test_an_unknown_area_is_unknown_not_false(self) -> None:
        # The caller treats None as "not here" -- but it is a different fact,
        # and the distinction is why the name is never consulted: CurrentArea
        # calls a TTC street "Toontown Central" too.
        self.assertIsNone(heals_at(None))


# ---------------------------------------------------------------------------
# LaffWatch
# ---------------------------------------------------------------------------

class LaffWatchTests(unittest.TestCase):
    def test_throttles_to_the_interval(self) -> None:
        dial = Dial(reading(5))
        watch = LaffWatch(interval_s=1.0, reader=dial)
        self.assertIsNotNone(watch.read("f", 0.0))
        self.assertIsNone(watch.read("f", 0.5))
        self.assertEqual(dial.reads, 1)
        self.assertIsNotNone(watch.read("f", 1.0))
        self.assertEqual(dial.reads, 2)

    def test_an_unreadable_dial_is_not_a_reading(self) -> None:
        watch = LaffWatch(interval_s=1.0, reader=Dial(None))
        self.assertIsNone(watch.read("f", 0.0))
        self.assertIsNone(watch.last_reading)
        self.assertIsNone(watch.last_reading_at)

    def test_keeps_the_last_good_reading_and_its_stamp(self) -> None:
        watch = LaffWatch(interval_s=1.0, reader=Dial(reading(7), None))
        watch.read("f", 0.0)
        watch.read("f", 1.0)          # unreadable now
        self.assertEqual(watch.current, 7)
        self.assertEqual(watch.last_reading_at, 0.0)

    def test_no_frame_is_no_read(self) -> None:
        dial = Dial(reading(5))
        watch = LaffWatch(interval_s=1.0, reader=dial)
        self.assertIsNone(watch.read(None, 0.0))
        self.assertEqual(dial.reads, 0)


# ---------------------------------------------------------------------------
# The handler
# ---------------------------------------------------------------------------

class LaffRecoveryTests(unittest.TestCase):
    def test_waits_in_a_playground_instead_of_resetting(self) -> None:
        """The reported bug: a low-laff toon in the playground stands still."""
        h = handler(Dial(reading(4)))
        h.enter(snap(0.0))
        for tick in range(10):
            result = h.step(snap(float(tick)))
            self.assertEqual(result.status, HandlerResult.BUSY)
            self.assertTrue(result.release_keys)
        self.assertEqual(h.trips, 0)

    def test_resumes_once_healed_past_the_margin(self) -> None:
        h = handler(Dial(reading(4), reading(12), reading(15)))
        h.enter(snap(0.0))
        self.assertEqual(h.step(snap(0.0)).status, HandlerResult.BUSY)
        # 12 clears the floor but not floor+margin: still healing.
        self.assertEqual(h.step(snap(1.0)).status, HandlerResult.BUSY)
        result = h.step(snap(2.0))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIn("15/15", result.detail)

    def test_the_target_is_capped_by_the_toons_maximum(self) -> None:
        """A 12-laff starter toon can never reach floor+margin=15."""
        h = handler(Dial(reading(4, maximum=12), reading(12, maximum=12)))
        h.enter(snap(0.0))
        h.step(snap(0.0))
        self.assertEqual(h.target, 12)
        self.assertEqual(h.step(snap(1.0)).status, HandlerResult.DONE)

    def test_a_street_escalates_once_to_reach_a_playground(self) -> None:
        h = handler(Dial(reading(4)), heals=False)
        h.enter(snap(0.0))
        result = h.step(snap(0.0))
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("does not heal here", result.detail)
        self.assertEqual(h.trips, 1)

    def test_the_second_low_reading_can_only_wait(self) -> None:
        """FM-34: the budget is what turns a loop into a single trip.

        The escalation is a book reset, which parks in IDLE and lets the task
        resume -- so the detector fires again seconds later.  If that re-entry
        refilled the budget the bot would drive the book sequence forever.
        """
        h = handler(Dial(reading(4)), heals=False)
        h.enter(snap(0.0))
        self.assertEqual(h.step(snap(0.0)).status, HandlerResult.ESCALATE)
        h.exit(snap(1.0))
        h.enter(snap(30.0))                       # re-fired after the reset
        self.assertEqual(h.step(snap(30.0)).status, HandlerResult.BUSY)
        self.assertEqual(h.trips, 1)

    def test_a_recovery_refills_the_trip_budget(self) -> None:
        h = handler(Dial(reading(4), reading(20)), heals=False)
        h.enter(snap(0.0))
        self.assertEqual(h.step(snap(0.0)).status, HandlerResult.ESCALATE)
        h.exit(snap(1.0))
        h.enter(snap(30.0))
        self.assertEqual(h.step(snap(30.0)).status, HandlerResult.DONE)
        self.assertEqual(h.trips, 0)

    def test_a_long_quiet_gap_also_refills_it(self) -> None:
        h = handler(Dial(reading(4)), heals=False, budget_reset_after=300.0)
        h.enter(snap(0.0))
        h.step(snap(0.0))
        h.exit(snap(1.0))
        h.enter(snap(400.0))                      # a whole new episode
        self.assertEqual(h.trips, 0)
        self.assertEqual(h.step(snap(400.0)).status, HandlerResult.ESCALATE)

    def test_believing_it_heals_here_and_never_healing_spends_the_trip(self) -> None:
        h = handler(Dial(reading(4)), heal_timeout_s=60.0)
        h.enter(snap(0.0))
        self.assertEqual(h.step(snap(0.0)).status, HandlerResult.BUSY)
        self.assertEqual(h.step(snap(59.0)).status, HandlerResult.BUSY)
        result = h.step(snap(61.0))
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("no recovery", result.detail)

    def test_an_unreadable_dial_just_keeps_waiting(self) -> None:
        h = handler(Dial(None), heal_timeout_s=1000.0)
        h.enter(snap(0.0))
        for tick in range(5):
            self.assertEqual(
                h.step(snap(float(tick))).status, HandlerResult.BUSY
            )
        self.assertIsNone(h.watch.current)

    def test_a_broken_area_lookup_does_not_crash_the_tick(self) -> None:
        def boom():
            raise RuntimeError("no runner")

        h = LaffRecovery(
            laff_floor=10, reader=Dial(reading(4)), heals_here=boom,
            log=lambda *a, **k: None,
        )
        h.enter(snap(0.0))
        # Unknown where it is -> treated as "not here" -> one trip, no crash.
        self.assertEqual(h.step(snap(0.0)).status, HandlerResult.ESCALATE)

    def test_the_dial_reading_is_published_for_the_dashboard(self) -> None:
        h = handler(Dial(reading(6)))
        h.enter(snap(0.0))
        h.step(snap(0.0))
        self.assertEqual(h.last_reading.current, 6)
        self.assertEqual(h.last_reading_at, 0.0)


# ---------------------------------------------------------------------------
# End-to-end through the real MissionRunner
# ---------------------------------------------------------------------------

class _OneShotLowLaff:
    """Fires LOW_LAFF once, the tick after the runner starts driving."""

    def __init__(self) -> None:
        self.fired = False

    def check(self, snapshot):
        if self.fired or snapshot.state != DRIVING:
            return None
        self.fired = True
        return AnomalyEvent(AnomalyKind.LOW_LAFF, detail="laff 4 below floor 10")


class HealingFlowTests(unittest.TestCase):
    def _runner(self, dial):
        from ttbot.mission.navigate_mission import (
            LabelTarget,
            Leg,
            Mission,
            MissionRunner,
            Observation,
        )

        mission = Mission(
            name="t", legs=(Leg("loopylane", LabelTarget("mml-tunnel")),)
        )
        runner = MissionRunner(
            mission,
            detectors=[_OneShotLowLaff()],
            handlers={
                MissionRunner.RECOVER_LAFF: handler(dial),
            },
        )
        return runner, MissionRunner, Observation

    def test_the_state_is_dispatched_and_has_a_status_line(self) -> None:
        from ttbot.mission.navigate_mission import MissionRunner

        self.assertIn(MissionRunner.RECOVER_LAFF, MissionRunner.HANDLER_STATES)
        self.assertIn(MissionRunner.RECOVER_LAFF, MissionRunner.STATUS)

    def test_low_laff_heals_in_place_and_resumes_without_a_reset(self) -> None:
        dial = Dial(reading(4), reading(4), reading(18))
        runner, MissionRunner, Observation = self._runner(dial)

        def tick(now):
            return runner.update(
                Observation(now=now, coordinates_ready=True),
                TickSnapshot(
                    now=now,
                    state=runner.state,
                    leg_index=runner.leg_index,
                    leg_description="leg",
                    frame="frame",
                    position=(0.0, 0.0),
                    heading=0.0,
                    coordinates_ready=True,
                ),
            )

        tick(0.0)
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        tick(1.0)
        self.assertEqual(runner.state, MissionRunner.RECOVER_LAFF)
        # Standing still while the dial climbs -- and never in RESET.
        directive = tick(2.0)
        self.assertEqual(runner.state, MissionRunner.RECOVER_LAFF)
        self.assertIn("HEALING", directive.status)
        tick(3.0)
        self.assertEqual(runner.state, MissionRunner.RECOVER_LAFF)
        # Healed: the runner re-acquires and drives the same leg on its own,
        # with controls still enabled (no START button in an unattended run).
        directive = tick(4.0)
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertTrue(directive.controls_enabled)
        self.assertIsNone(directive.failure)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
