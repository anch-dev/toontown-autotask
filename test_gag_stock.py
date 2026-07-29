"""Tests for the gag inventory model and the sufficiency rule (`gag_stock`).

Pure data plus policy -- no reader, no captures, no game.

The cases that matter are the ones a flat level-3 rule got wrong.  A toon whose
tracks only go up to level 1 has no level-3 gags and never can, so the old rule
called it under-gagged forever: the preflight gate sent it to the shop, the
shop had every level-3 cell greyed out, and the trip went round again.  Live,
2026-07-29, on a new toon carrying 10 level-1 throws and 10 level-1 squirts.
"""

import unittest

import indoor_ui_actions as actions
from gag_stock import SQUIRT, THROW, GagStock, stock_from_pairs


class StockLevelTests(unittest.TestCase):
    """Which level each track is judged and restocked at."""

    def test_a_new_toon_is_judged_on_the_level_it_actually_has(self) -> None:
        stock = stock_from_pairs(throw={1: 10}, squirt={1: 10})
        self.assertEqual(stock.stock_level_for(THROW), 1)
        self.assertEqual(stock.stock_level_for(SQUIRT), 1)

    def test_the_level_is_capped_at_the_fight_level(self) -> None:
        """A developed toon is not judged on level 7.

        Level 6 and 7 gags cost thousands of jellybeans, and
        `combat_policy.ThrowSquirtPolicy` would never reach for one anyway -- it
        matches the gag to the COG's level, and TTC cogs are 1-3.
        """
        every = {level: 0 for level in range(1, 8)}
        stock = stock_from_pairs(throw=dict(every), squirt=dict(every))
        self.assertEqual(stock.stock_level_for(THROW), 3)

    def test_the_cap_is_a_keyword_for_harder_streets(self) -> None:
        every = {level: 2 for level in range(1, 8)}
        stock = GagStock(counts={THROW: every, SQUIRT: dict(every)},
                         fight_level=5)
        self.assertEqual(stock.stock_level_for(THROW), 5)

    def test_the_two_tracks_are_judged_independently(self) -> None:
        stock = stock_from_pairs(throw={1: 3, 2: 2}, squirt={1: 4})
        self.assertEqual(stock.stock_level_for(THROW), 2)
        self.assertEqual(stock.stock_level_for(SQUIRT), 1)

    def test_a_track_nothing_is_known_about_falls_back_to_the_cap(self) -> None:
        """Which is exactly what the rule did for every track before this."""
        stock = stock_from_pairs(throw={}, squirt={})
        self.assertEqual(stock.stock_level_for(THROW), 3)
        self.assertIsNone(stock.top_unlocked_level(THROW))


class UnreadTrackTests(unittest.TestCase):
    """An unread track is not evidence of an empty one.

    `gag_reader.read_cell_count` matches the badge against whole numbers 0-9,
    so a cell holding TEN of something abstains -- and ten level-1 gags is an
    ordinary new toon.  Every level then drops out of ``counts``, and a rule
    that reads the resulting silence as zero drives that toon to a shop which,
    with its pouch full, can sell it nothing.  Live 2026-07-29.
    """

    def test_a_zero_reads_so_an_empty_dict_means_unread(self) -> None:
        """The distinction the whole rule rests on.

        A cell holding zero produces a perfectly legible ``0``, so a missing
        level is a READING failure, never an empty pouch.
        """
        empty_bag = stock_from_pairs(throw={1: 0}, squirt={1: 0})
        self.assertTrue(empty_bag.track_read(THROW))
        self.assertFalse(empty_bag.sufficient)

        unread = stock_from_pairs(throw={}, squirt={})
        self.assertFalse(unread.track_read(THROW))
        self.assertFalse(unread.readable)

    def test_an_unread_bag_is_not_called_low(self) -> None:
        stock = stock_from_pairs(throw={}, squirt={})
        self.assertFalse(stock.is_track_low(THROW))
        self.assertTrue(stock.sufficient)
        self.assertEqual(stock.low_tracks, [])

    def test_an_unread_track_says_so_rather_than_printing_a_zero(self) -> None:
        """'T3:0' on a toon whose gags stop at level 1 is a confident lie.

        It is what put "expects level 3" on the dashboard, and it is how the
        reading failure stayed invisible.
        """
        self.assertEqual(stock_from_pairs(throw={}, squirt={}).describe(),
                         "T?:? S?:?")

    def test_one_unread_track_does_not_hide_the_other(self) -> None:
        stock = stock_from_pairs(throw={}, squirt={1: 0})
        self.assertFalse(stock.is_track_low(THROW))
        self.assertTrue(stock.is_track_low(SQUIRT))
        self.assertEqual(stock.describe(), "T?:? S1:0")


class SufficiencyTests(unittest.TestCase):

    def test_a_stocked_new_toon_is_not_sent_shopping(self) -> None:
        """The bug, at its source.

        Ten level-1 throws and ten level-1 squirts is a *full* starter pouch.
        The old rule read T3:0 S3:0 and sent it to a shop that could sell it
        nothing.
        """
        stock = stock_from_pairs(throw={1: 10}, squirt={1: 10})
        self.assertTrue(stock.sufficient)
        self.assertEqual(stock.low_tracks, [])

    def test_a_spent_new_toon_is_still_sent_shopping(self) -> None:
        stock = stock_from_pairs(throw={1: 1}, squirt={1: 0})
        self.assertFalse(stock.sufficient)

    def test_one_low_track_is_survivable(self) -> None:
        """The policy falls back to the other track for that round."""
        stock = stock_from_pairs(throw={1: 0}, squirt={1: 8})
        self.assertTrue(stock.sufficient)
        self.assertEqual(stock.low_tracks, [THROW])

    def test_a_developed_toon_is_unaffected(self) -> None:
        stock = stock_from_pairs(throw={1: 5, 2: 5, 3: 4},
                                 squirt={1: 5, 2: 5, 3: 0})
        self.assertTrue(stock.sufficient)
        self.assertEqual(stock.describe(), "T3:4 S3:0")

    def test_the_level_it_judged_on_is_visible(self) -> None:
        """It is no longer a constant, so it has to be printed."""
        stock = stock_from_pairs(throw={1: 10}, squirt={1: 10})
        self.assertEqual(stock.describe(), "T1:10 S1:10")


class OrderTests(unittest.TestCase):
    """The order has to name a level the toon can actually buy."""

    def test_a_new_toon_is_topped_up_at_level_one(self) -> None:
        stock = stock_from_pairs(throw={1: 1}, squirt={1: 0})
        self.assertEqual(actions.restock_order(stock, target=5),
                         {(THROW, 1): 4, (SQUIRT, 1): 5})

    def test_a_stocked_new_toon_orders_nothing(self) -> None:
        stock = stock_from_pairs(throw={1: 10}, squirt={1: 10})
        self.assertEqual(actions.restock_order(stock, target=5), {})

    def test_the_order_matches_the_level_the_rule_complained_about(self) -> None:
        """The two disagreeing is how a trip comes back still short.

        `gag_stock` decides the toon is short at a level; this goes and fixes
        it.  If they name different levels the bot buys gags that do not answer
        the complaint and walks straight back to the shop.
        """
        for throw, squirt in (({1: 0}, {1: 0}),
                              ({1: 9, 2: 0}, {1: 9, 2: 0}),
                              ({1: 5, 2: 5, 3: 0}, {1: 5, 2: 5, 3: 0}),
                              ({}, {})):
            stock = stock_from_pairs(throw=throw, squirt=squirt)
            with self.subTest(stock.describe()):
                order = actions.restock_order(stock, target=5)
                for track in (THROW, SQUIRT):
                    if track in stock.low_tracks:
                        self.assertIn((track, stock.stock_level_for(track)),
                                      order)

    def test_an_explicit_level_still_overrides(self) -> None:
        stock = stock_from_pairs(throw={1: 10}, squirt={1: 10})
        self.assertEqual(actions.restock_order(stock, level=3, target=5),
                         {(THROW, 3): 5, (SQUIRT, 3): 5})

    def test_a_stock_that_cannot_name_a_level_falls_back(self) -> None:
        """Anything with ``count()`` is accepted -- the seam is duck-typed."""
        class _Bare:
            def count(self, track, level):
                return 0

        self.assertEqual(actions.restock_order(_Bare(), target=5),
                         {(THROW, 3): 5, (SQUIRT, 3): 5})


if __name__ == "__main__":
    unittest.main()
