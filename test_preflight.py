"""Tests for the START gate, the gag sufficiency rule and the shop-exit watcher."""

from __future__ import annotations

import unittest

import preflight
from gag_stock import SQUIRT, THROW, GagStock, stock_from_pairs
from preflight import (
    GAG_SHOP,
    GO,
    REFUSE,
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


# ---------------------------------------------------------------------------
# Coming back out of the shop
# ---------------------------------------------------------------------------

class ShopExitWatcherTests(unittest.TestCase):
    def test_lock_before_entering_is_not_an_exit(self):
        watcher = ShopExitWatcher(confirm_s=1.0)
        for t in range(5):
            self.assertFalse(watcher.update(float(t), True))

    def test_exit_confirmed_after_a_stable_lock(self):
        watcher = ShopExitWatcher(confirm_s=1.0)
        self.assertFalse(watcher.update(0.0, False))     # inside
        self.assertFalse(watcher.update(1.0, True))      # lock returns
        self.assertFalse(watcher.update(1.5, True))      # not yet stable
        self.assertTrue(watcher.update(2.1, True))       # stable long enough

    def test_flickering_lock_does_not_count_as_an_exit(self):
        watcher = ShopExitWatcher(confirm_s=1.0)
        watcher.update(0.0, False)
        watcher.update(1.0, True)
        watcher.update(1.4, False)                       # flicker back to lost
        self.assertFalse(watcher.update(1.9, True))      # clock restarted
        self.assertTrue(watcher.update(3.0, True))

    def test_stays_exited_once_confirmed(self):
        watcher = ShopExitWatcher(confirm_s=1.0)
        watcher.update(0.0, False)
        watcher.update(1.0, True)
        self.assertTrue(watcher.update(2.5, True))
        self.assertTrue(watcher.update(3.0, False))      # latched

    def test_reset_rearms(self):
        watcher = ShopExitWatcher(confirm_s=1.0)
        watcher.update(0.0, False)
        watcher.update(1.0, True)
        watcher.update(2.5, True)
        watcher.reset()
        self.assertFalse(watcher.exited)
        self.assertFalse(watcher.update(3.0, True))


if __name__ == "__main__":
    unittest.main()
