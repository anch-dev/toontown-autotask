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

    def test_the_pouch_crosses_the_same_seam(self):
        """Only the BOOK prints the pouch, so a fight must not throw it away.

        The live loop folds the post-fight bag over the book survey's, and a
        battle panel has no sticky note of its own -- without this the next
        shop order loses its ceiling for the rest of the session.
        """
        survey = stock_from_pairs(throw={1: 9}, squirt={1: 9}, pouch=25)
        after_fight = stock_from_pairs(throw={1: 4}, squirt={1: 5})
        after_fight.inherit_unlocked(survey)
        self.assertEqual(after_fight.pouch, 25)

    def test_a_fresher_pouch_reading_wins(self):
        survey = stock_from_pairs(throw={1: 9}, squirt={1: 9}, pouch=20)
        newer = stock_from_pairs(throw={1: 4}, squirt={1: 5}, pouch=25)
        newer.inherit_unlocked(survey)
        self.assertEqual(newer.pouch, 25)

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
    """The restock policy: the best gags first, and let the shop say when.

    *Collect the highest level of each track, then distribute the remaining
    pouch among the second highest level, then the third, and so on.*  The
    order carries the SEQUENCE; how many actually fit is the grey-out's answer
    at the counter (`indoor_ui_actions.buy`), so these tests are about which
    cells are named and in what order far more than about the quantities.
    """

    def test_the_order_runs_top_down_one_rank_at_a_time(self) -> None:
        stock = GagStock(counts={THROW: {}, SQUIRT: {}},
                         unlocked={THROW: (1, 2, 3, 4), SQUIRT: (1, 2, 3, 4)},
                         pouch=25)
        self.assertEqual(list(actions.restock_order(stock)),
                         [(THROW, 4), (SQUIRT, 4),
                          (THROW, 3), (SQUIRT, 3),
                          (THROW, 2), (SQUIRT, 2),
                          (THROW, 1), (SQUIRT, 1)])

    def test_sound_is_a_track_and_its_best_is_a_rank_0_gag(self) -> None:
        """Live 2026-08-07: a toon whose best SOUND was level 1 never got any.

        It bought THROW 4, SQUIRT 4, then THROW 3, SQUIRT 3 -- because SOUND
        was not in ``tracks`` at all, so "the highest level of each track" only
        ever meant two of them.
        """
        stock = GagStock(
            counts={THROW: {}, SQUIRT: {}, "SOUND": {}},
            unlocked={THROW: (1, 2, 3, 4), SQUIRT: (1, 2, 3, 4), "SOUND": (1,)},
            pouch=25)
        order = list(actions.restock_order(stock))
        self.assertEqual(order[:3],
                         [(THROW, 4), (SQUIRT, 4), ("SOUND", 1)])
        # ...and SOUND's only gag is bought BEFORE the level-3 throws, because
        # rank 0 of every track outranks rank 1 of any of them.
        self.assertLess(order.index(("SOUND", 1)), order.index((THROW, 3)))
        groups = actions.IndoorUiActions._rank_groups(order)
        self.assertEqual(groups[0], [(THROW, 4), (SQUIRT, 4), ("SOUND", 1)])

    def test_a_track_the_toon_has_not_unlocked_is_absent(self) -> None:
        """All seven tracks are offered; only the unlocked ones are ordered."""
        stock = GagStock(counts={THROW: {}, SQUIRT: {}},
                         unlocked={THROW: (1,), SQUIRT: (1,)}, pouch=20)
        self.assertEqual(sorted(actions.restock_order(stock)),
                         [(SQUIRT, 1), (THROW, 1)])

    def test_rank_is_per_track_not_absolute_level(self) -> None:
        """THROW's best and SQUIRT's best belong together at 4 and 3.

        Grouping by absolute level would put SQUIRT's top gag in the second
        group, behind a THROW level the toon may not even be able to afford.
        """
        stock = GagStock(counts={THROW: {}, SQUIRT: {}},
                         unlocked={THROW: (1, 2, 3, 4), SQUIRT: (1, 2, 3)},
                         pouch=25)
        self.assertEqual(list(actions.restock_order(stock))[:2],
                         [(THROW, 4), (SQUIRT, 3)])
        # ...and `buy` reads that pair back as ONE rank group.
        groups = actions.IndoorUiActions._rank_groups(
            list(actions.restock_order(stock)))
        self.assertEqual(groups[0], [(THROW, 4), (SQUIRT, 3)])
        self.assertEqual(groups[1], [(THROW, 3), (SQUIRT, 2)])

    def test_the_ask_is_more_than_can_fit_so_the_screen_decides(self) -> None:
        """The pouch bounds one cell; nothing here knows the carry limits."""
        stock = GagStock(counts={THROW: {}, SQUIRT: {}},
                         unlocked={THROW: (3,), SQUIRT: (3,)}, pouch=25)
        self.assertEqual(actions.restock_order(stock),
                         {(THROW, 3): 25, (SQUIRT, 3): 25})

    def test_an_unread_pouch_falls_back_to_a_bound(self) -> None:
        stock = GagStock(counts={THROW: {}, SQUIRT: {}},
                         unlocked={THROW: (3,), SQUIRT: (3,)})
        self.assertIsNone(stock.pouch)
        self.assertEqual(actions.restock_order(stock),
                         {(THROW, 3): actions.MAX_PER_CELL,
                          (SQUIRT, 3): actions.MAX_PER_CELL})

    def test_what_the_toon_already_carries_is_subtracted(self) -> None:
        """A click ADDS one, and the shop badge is what the toon HAS."""
        stock = GagStock(counts={THROW: {3: 5}, SQUIRT: {3: 0}},
                         unlocked={THROW: (3,), SQUIRT: (3,)}, pouch=20)
        self.assertEqual(actions.restock_order(stock),
                         {(THROW, 3): 15, (SQUIRT, 3): 20})

    def test_throw_takes_the_first_click_of_every_rank(self) -> None:
        stock = GagStock(counts={THROW: {}, SQUIRT: {}},
                         unlocked={THROW: (1, 2), SQUIRT: (1, 2)}, pouch=20)
        self.assertEqual([t for t, _ in actions.restock_order(stock)],
                         [THROW, SQUIRT, THROW, SQUIRT])

    def test_a_level_the_toon_has_not_unlocked_is_never_named(self) -> None:
        stock = GagStock(counts={THROW: {}, SQUIRT: {}},
                         unlocked={THROW: (1, 2), SQUIRT: (1,)}, pouch=20)
        self.assertEqual(sorted(actions.restock_order(stock)),
                         [(SQUIRT, 1), (THROW, 1), (THROW, 2)])

    def test_a_full_pouch_is_never_sent_shopping_at_all(self) -> None:
        """The real gag page of ``gag_page_schticker_book``: 25 gags, pouch 25.

        The order would be generous and every cell would be greyed, so the trip
        would buy nothing and come home -- for ever, since nothing about it
        changes. The gate is what stops it (`GagStock.sufficient`), which is
        why the order itself no longer does pouch arithmetic.
        """
        stock = GagStock(counts={THROW: {1: 0, 2: 8, 3: 5},
                                 SQUIRT: {1: 0, 2: 7, 3: 5}},
                         unlocked={THROW: (1, 2, 3), SQUIRT: (1, 2, 3)},
                         pouch=25)
        self.assertEqual(stock.total, 25)
        self.assertTrue(stock.pouch_full)
        self.assertTrue(stock.sufficient)

    def test_the_fill_can_be_turned_off(self) -> None:
        """``fill=False`` is the single-cell order the old policy built."""
        stock = GagStock(counts={THROW: {3: 4}, SQUIRT: {3: 0}},
                         unlocked={THROW: (1, 2, 3), SQUIRT: (1, 2, 3)})
        self.assertEqual(actions.restock_order(stock, target=5, fill=False),
                         {(THROW, 3): 1, (SQUIRT, 3): 5})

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
