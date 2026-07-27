"""Tests for the START gate, the gag sufficiency rule and the shop-exit watcher."""

from __future__ import annotations

import unittest

import preflight
from gag_stock import SQUIRT, THROW, GagStock, stock_from_pairs
from preflight import (
    GAG_SHOP,
    GO,
    REFUSE,
    RestockTrip,
    ShopExitWatcher,
    evaluate,
    plan_gag_shop,
)


class FakeLaff:
    def __init__(self, current=42, maximum=45):
        self.current = current
        self.maximum = maximum


class FakeOption:
    def __init__(self, runnable=True, reason=""):
        self._runnable = runnable
        self.destination = type("D", (), {"reason": reason})()

    @property
    def runnable(self):
        return self._runnable


# ---------------------------------------------------------------------------
# The gag sufficiency rule
# ---------------------------------------------------------------------------

class GagStockTests(unittest.TestCase):
    def test_both_level_3_spent_is_insufficient(self):
        stock = stock_from_pairs(throw={3: 1}, squirt={3: 0})
        self.assertFalse(stock.sufficient)
        self.assertEqual(set(stock.low_tracks), {THROW, SQUIRT})

    def test_both_level_3_at_zero_is_insufficient(self):
        self.assertFalse(stock_from_pairs(throw={3: 0}, squirt={3: 0}).sufficient)

    def test_one_track_stocked_is_sufficient(self):
        stock = stock_from_pairs(throw={3: 5}, squirt={3: 0})
        self.assertTrue(stock.sufficient)
        self.assertEqual(stock.low_tracks, [SQUIRT])

    def test_two_of_each_is_sufficient(self):
        self.assertTrue(stock_from_pairs(throw={3: 2}, squirt={3: 2}).sufficient)

    def test_stock_at_other_levels_does_not_rescue_the_fight_level(self):
        stock = stock_from_pairs(throw={1: 9, 2: 9, 3: 0}, squirt={1: 9, 3: 1})
        self.assertFalse(stock.sufficient)

    def test_missing_track_reads_as_zero(self):
        stock = stock_from_pairs(throw={3: 4})
        self.assertEqual(stock.count(SQUIRT, 3), 0)
        self.assertTrue(stock.is_track_low(SQUIRT))

    def test_empty_stock_is_insufficient(self):
        self.assertFalse(GagStock().sufficient)

    def test_describe_shows_the_two_deciding_numbers(self):
        self.assertEqual(stock_from_pairs(throw={3: 2}, squirt={3: 0}).describe(),
                         "T3:2 S3:0")

    def test_describe_full_lists_every_level(self):
        text = stock_from_pairs(throw={1: 5, 3: 2}, squirt={3: 0}).describe_full()
        self.assertIn("THROW 1:5 3:2", text)
        self.assertIn("SQUIRT 3:0", text)

    def test_totals(self):
        stock = stock_from_pairs(throw={1: 5, 3: 2}, squirt={3: 1})
        self.assertEqual(stock.track_total(THROW), 7)
        self.assertEqual(stock.total, 8)


# ---------------------------------------------------------------------------
# The START gate
# ---------------------------------------------------------------------------

class EvaluateTests(unittest.TestCase):
    def test_healthy_toon_with_gags_may_go(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, GO)
        self.assertTrue(result.may_start)
        self.assertFalse(result.needs_gags)

    def test_laff_below_floor_refuses(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(9),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, REFUSE)
        self.assertFalse(result.may_start)
        self.assertIn("below the floor", result.reason)

    def test_laff_exactly_at_floor_is_allowed(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(10),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, GO)

    def test_low_gags_defer_to_the_shop_rather_than_refusing(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 1}, squirt={3: 0}))
        self.assertEqual(result.verdict, GAG_SHOP)
        self.assertTrue(result.may_start)
        self.assertTrue(result.needs_gags)
        self.assertIn("restock", result.reason)

    def test_laff_floor_beats_a_gag_detour(self):
        """A toon too hurt to fight must not be sent shopping first."""
        result = evaluate(option=FakeOption(), laff=FakeLaff(3),
                          gags=stock_from_pairs(throw={3: 0}, squirt={3: 0}))
        self.assertEqual(result.verdict, REFUSE)

    def test_unrunnable_task_refuses_with_the_resolver_reason(self):
        result = evaluate(option=FakeOption(False, "Silly Street ungraphed"),
                          laff=FakeLaff(42))
        self.assertEqual(result.verdict, REFUSE)
        self.assertIn("Silly Street ungraphed", result.reason)

    def test_no_task_selected_refuses(self):
        self.assertEqual(evaluate(option=None).verdict, REFUSE)

    def test_unknown_gags_warn_but_do_not_block(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42), gags=None)
        self.assertEqual(result.verdict, GO)
        self.assertTrue(any("gag stock unknown" in w for w in result.warnings))

    def test_unknown_laff_warns_but_does_not_block(self):
        result = evaluate(option=FakeOption(), laff=None,
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, GO)
        self.assertTrue(any("laff unreadable" in w for w in result.warnings))

    def test_require_gags_false_skips_the_detour(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 0}, squirt={3: 0}),
                          require_gags=False)
        self.assertEqual(result.verdict, GO)

    def test_custom_floor_is_honoured(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(25), laff_floor=30)
        self.assertEqual(result.verdict, REFUSE)


# ---------------------------------------------------------------------------
# Gag-shop routing
# ---------------------------------------------------------------------------

class PlanGagShopTests(unittest.TestCase):
    def test_unknown_playground_is_unavailable(self):
        plan = plan_gag_shop(None, "graphs.json")
        self.assertFalse(plan.available)
        self.assertIn("unknown", plan.reason)

    def test_ttc_gag_shop_is_routable(self):
        """The TTC playground graph now carries a 'Gag Shop' door."""
        plan = plan_gag_shop("ttc", "graphs.json")
        self.assertTrue(plan.available, plan.reason)
        self.assertEqual(plan.graph_key, "ttc")
        self.assertEqual(plan.building, "Gag Shop")
        self.assertIsNotNone(plan.door_node)

    def test_a_graph_without_the_door_explains_how_to_fix_it(self):
        """Street graphs have no gag shop; the reason must be actionable."""
        plan = plan_gag_shop("loopylane", "graphs.json")
        self.assertFalse(plan.available)
        self.assertIn("Graph Studio", plan.reason)

    def test_finds_a_graphed_door_by_building_name(self):
        plan = plan_gag_shop("ttc", "graphs.json", building="Toon HQ")
        self.assertTrue(plan.available)
        self.assertEqual(plan.door_node, 11)


# The shop-exit watcher itself lives in building_exit.py (the task executor's
# building visits share it) and is tested in test_building_exit.py.

# ---------------------------------------------------------------------------
# The whole restock trip
# ---------------------------------------------------------------------------

STOCKED = stock_from_pairs(throw={3: 5}, squirt={3: 5})
SPENT = stock_from_pairs(throw={3: 0}, squirt={3: 0})


class RestockTripTests(unittest.TestCase):
    def _trip(self):
        return RestockTrip("option", "plan", confirm_s=1.0)

    def _walk_in_and_out(self, trip, t0=0.0):
        """The door blackout in, time inside, the door blackout back out."""
        trip.update(t0, True)                     # entry blackout (or the way in)
        trip.update(t0 + 1.0, False)              # loading screen ends
        trip.update(t0 + 2.0, False)              # inside the shop, shopping
        trip.update(t0 + 30.0, True)              # exit blackout
        trip.update(t0 + 31.0, False)             # loading screen ends
        return trip.update(t0 + 33.0, False)

    def test_drive_there_does_not_watch_for_an_exit(self):
        """The tunnel back into the playground is not a shop visit.

        Feeding the watcher from START is what let a blackout en route -- the
        tunnel, a teleport -- 'confirm' an exit from a shop nobody had entered,
        abandoning the detour mid-drive.
        """
        trip = self._trip()
        self.assertFalse(self._walk_in_and_out(trip))
        self.assertEqual(trip.phase, preflight.DRIVING)

    def test_exit_after_arriving_asks_for_a_re_read(self):
        trip = self._trip()
        trip.arrive()
        self.assertTrue(trip.waiting)
        self.assertTrue(self._walk_in_and_out(trip))
        self.assertEqual(trip.phase, preflight.CHECKING)

    def test_a_stocked_re_read_resumes_the_task(self):
        trip = self._trip()
        trip.arrive()
        self._walk_in_and_out(trip)
        self.assertTrue(trip.restocked(STOCKED))
        self.assertEqual(trip.phase, preflight.READY)
        self.assertEqual(trip.rounds, 1)

    def test_a_still_short_re_read_goes_back_to_waiting(self):
        """Coming back out is not coming back stocked."""
        trip = self._trip()
        trip.arrive()
        self._walk_in_and_out(trip)
        self.assertFalse(trip.restocked(SPENT))
        self.assertTrue(trip.waiting)
        self.assertIn("T3:0", trip.gag_summary)

    def test_a_second_trip_is_watched_from_scratch(self):
        """Standing outside after a still-short read is not an exit."""
        trip = self._trip()
        trip.arrive()
        self._walk_in_and_out(trip)
        trip.restocked(SPENT)
        for t in (40.0, 45.0, 90.0):
            self.assertFalse(trip.update(t, False))
        # Only a real second visit counts.
        self.assertTrue(self._walk_in_and_out(trip, t0=100.0))
        self.assertTrue(trip.restocked(STOCKED))
        self.assertEqual(trip.rounds, 2)

    def test_an_unreadable_gag_page_does_not_strand_the_trip(self):
        """Unknown stock never blocks -- the same rule evaluate() applies."""
        trip = self._trip()
        trip.arrive()
        self._walk_in_and_out(trip)
        self.assertTrue(trip.restocked(None))

    def test_the_gag_read_itself_is_not_an_exit(self):
        """CHECKING is inert: a read in flight must not re-trigger a read."""
        trip = self._trip()
        trip.arrive()
        self._walk_in_and_out(trip)
        self.assertEqual(trip.phase, preflight.CHECKING)
        self.assertFalse(self._walk_in_and_out(trip, t0=50.0))

    def test_wait_again_rearms_after_an_aborted_check(self):
        trip = self._trip()
        trip.arrive()
        self._walk_in_and_out(trip)
        trip.wait_again()
        self.assertTrue(trip.waiting)
        self.assertFalse(trip.update(40.0, False))
        self.assertTrue(self._walk_in_and_out(trip, t0=50.0))

    def test_arrive_is_latched(self):
        trip = self._trip()
        trip.arrive()
        self._walk_in_and_out(trip)
        trip.arrive()                       # a second DONE tick
        self.assertEqual(trip.phase, preflight.CHECKING)

    def test_the_option_is_carried_to_the_resume(self):
        trip = RestockTrip("the-task-option", "the-plan")
        self.assertEqual(trip.option, "the-task-option")
        self.assertEqual(trip.plan, "the-plan")


# ---------------------------------------------------------------------------
# The per-tick decision the live loop applies
# ---------------------------------------------------------------------------

class RestockTickTests(unittest.TestCase):
    """The loop wiring, which is where this feature has actually broken."""

    def setUp(self):
        self.trip = RestockTrip("option", "plan", confirm_s=1.0)

    def _tick(self, state, t, black=False, failure=None):
        return preflight.restock_tick(
            self.trip, state=state, failure=failure, now=t, black_screen=black,
        )

    def test_driving_there_is_a_no_op(self):
        self.assertEqual(self._tick("DRIVING", 0.0), preflight.CONTINUE)
        self.assertEqual(self.trip.phase, preflight.DRIVING)

    def test_arrival_is_announced_once_then_the_exit_is_watched_for(self):
        """DONE is TERMINAL: every parked tick reports it, not just the first.

        The first wiring chained the arrival and the watcher as `if DONE ...
        elif watcher`, so the watcher was never fed and the toon could stand in
        the shop forever.
        """
        # The mission reaches DONE on the entry blackout's first frame.
        self.assertEqual(self._tick("DONE", 0.0, black=True), preflight.ARRIVED)
        self.assertEqual(self._tick("DONE", 0.5, black=True), preflight.CONTINUE)
        self._tick("DONE", 2.0)                       # loading screen ends
        for t in (3.0, 10.0, 60.0):                   # inside, shopping
            self.assertEqual(self._tick("DONE", t), preflight.CONTINUE)
        # The user walks out: the second blackout, then a settled clear screen.
        self._tick("DONE", 70.0, black=True)
        self._tick("DONE", 71.0)
        self.assertEqual(self._tick("DONE", 73.0), preflight.RECHECK)
        self.assertEqual(self.trip.phase, preflight.CHECKING)

    def test_the_re_read_does_not_wait_for_a_coordinate_lock(self):
        """Issue 1: it deadlocked. The panel needs the wiggle recovery, which
        needs the run to resume, which was waiting on the panel."""
        self._tick("DONE", 0.0, black=True)           # in
        self._tick("DONE", 2.0)
        self._tick("DONE", 3.0)                       # settled inside
        self._tick("DONE", 30.0, black=True)          # out
        self._tick("DONE", 31.0)
        # No coordinates anywhere in this test -- and it still re-reads.
        self.assertEqual(self._tick("DONE", 33.0), preflight.RECHECK)

    def test_a_reset_or_stop_cancels_the_trip(self):
        self._tick("DONE", 0.0, black=True)
        self.assertEqual(self._tick("IDLE", 5.0), preflight.CANCEL)

    def test_a_failed_drive_aborts_rather_than_ending_the_run(self):
        self.assertEqual(
            self._tick("DRIVING", 1.0, failure="cannot plan leg 1"),
            preflight.ABORT,
        )


if __name__ == "__main__":
    unittest.main()
