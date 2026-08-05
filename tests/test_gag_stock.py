"""Tests for the gag inventory model and the sufficiency rule (`gag_stock`).

Pure data plus policy -- no reader, no captures, no game.

The cases that matter are the ones a flat level-3 rule got wrong.  A toon whose
tracks only go up to level 1 has no level-3 gags and never can, so the old rule
called it under-gagged forever: the preflight gate sent it to the shop, the
shop had every level-3 cell greyed out, and the trip went round again.  Live,
2026-07-29, on a new toon carrying 10 level-1 throws and 10 level-1 squirts.
"""

import unittest

from ttbot.indoor import indoor_ui_actions as actions
from ttbot.tasks.gag_stock import SQUIRT, THROW, GagStock, stock_from_pairs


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


class UnlockedNotCountedTests(unittest.TestCase):
    """Which levels the toon HAS is a separate question from what read.

    Live 2026-07-29, the second report of the day: the toon unlocked level 2 in
    both attack tracks and bought ONE of each.  The dashboard went on judging it
    on its level-1 stock -- of which a new toon has plenty -- and START said GO.

    `top_unlocked_level` used to read the keys of ``counts``, i.e. the levels
    whose badge digit parsed.  A lone "1" is the hardest glyph on the page (it
    scored 0.35-0.37 as a whole number, under the floor), so level 2 abstained,
    vanished from ``counts``, and took the toon's real fighting level with it.
    Occupancy now travels in ``unlocked``, filled from
    `gag_reader.is_cell_unlocked` -- a blue-fraction test with a 0.66-0.85
    against ~0 margin, which no 6 px digit will ever match.
    """

    def test_a_freshly_unlocked_level_is_what_the_toon_is_judged_on(self):
        stock = stock_from_pairs(
            throw={1: 10, 2: 1}, squirt={1: 10, 2: 1},
            unlocked={THROW: (1, 2), SQUIRT: (1, 2)},
        )
        self.assertEqual(stock.stock_level_for(THROW), 2)
        self.assertEqual(stock.describe(), "T2:1 S2:1")
        self.assertEqual(set(stock.low_tracks), {THROW, SQUIRT})
        self.assertFalse(stock.sufficient)

    def test_an_unlocked_level_counts_even_when_its_badge_did_not_read(self):
        """The exact shape of the bug: level 2 open, its count unreadable.

        The old code judged this toon at level 1 and called it stocked.  It is
        now judged at level 2 and, having no evidence there, says so instead --
        `preflight` turns that into a warning.
        """
        stock = stock_from_pairs(
            throw={1: 10}, squirt={1: 10},
            unlocked={THROW: (1, 2), SQUIRT: (1, 2)},
        )
        self.assertEqual(stock.stock_level_for(THROW), 2)
        self.assertEqual(stock.describe(), "T2:? S2:?")
        self.assertEqual(stock.unread_tracks, [THROW, SQUIRT])
        self.assertFalse(stock.is_track_low(THROW))

    def test_a_level_one_count_is_no_evidence_about_a_level_two_toon(self):
        """`track_read` was the wrong question; the deciding CELL is the right one."""
        stock = stock_from_pairs(
            throw={1: 10}, squirt={1: 10},
            unlocked={THROW: (1, 2), SQUIRT: (1, 2)},
        )
        self.assertTrue(stock.track_read(THROW))       # level 1 did read
        self.assertFalse(stock.level_read(THROW, 2))   # the deciding cell did not

    def test_counts_are_still_the_fallback(self):
        """Hand-built stocks (tests, injected fixtures) carry no occupancy map."""
        stock = stock_from_pairs(throw={1: 3, 2: 2}, squirt={1: 4})
        self.assertEqual(stock.top_unlocked_level(THROW), 2)
        self.assertEqual(stock.top_unlocked_level(SQUIRT), 1)

    def test_a_post_fight_bag_inherits_the_book_s_occupancy_map(self):
        """The live loop swaps `battle_report`'s bag over the book survey's.

        The battle grid shows what the toon is CARRYING, so a freshly unlocked
        level holding zero can read as nothing at all -- and one fight would
        otherwise drop the rule back to level 1.
        """
        book = stock_from_pairs(throw={1: 10, 2: 1}, squirt={1: 10, 2: 1},
                                unlocked={THROW: (1, 2), SQUIRT: (1, 2)})
        after = stock_from_pairs(throw={1: 9}, squirt={1: 10})
        after.inherit_unlocked(book)
        self.assertEqual(after.stock_level_for(THROW), 2)
        self.assertEqual(after.describe(), "T2:? S2:?")

    def test_inheriting_never_loses_a_level_the_newer_read_found(self):
        """A toon can unlock a level at a reward screen; the union covers both."""
        book = stock_from_pairs(throw={1: 10}, squirt={1: 10},
                                unlocked={THROW: (1,), SQUIRT: (1,)})
        after = stock_from_pairs(throw={1: 9, 2: 4}, squirt={1: 10})
        after.inherit_unlocked(book)
        self.assertEqual(after.unlocked[THROW], (1, 2))
        self.assertEqual(after.stock_level_for(THROW), 2)
        self.assertEqual(after.stock_level_for(SQUIRT), 1)

    def test_inheriting_from_nothing_is_harmless(self):
        after = stock_from_pairs(throw={1: 9}, squirt={1: 10})
        after.inherit_unlocked(None)
        self.assertEqual(after.stock_level_for(THROW), 1)

    def test_the_cap_still_applies_to_the_unlocked_map(self):
        stock = stock_from_pairs(
            throw={7: 0}, squirt={7: 0},
            unlocked={THROW: tuple(range(1, 8)), SQUIRT: tuple(range(1, 8))},
        )
        self.assertEqual(stock.stock_level_for(THROW), 3)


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
