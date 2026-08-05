"""Tests for the combat -> task/toon seam (battle_report).

Deliberately built on hand-rolled stand-ins rather than the real
``combat_vision`` dataclasses: the whole point of the module is that the seam
is pure, so it must test with no cv2, no torch, no capture and no game.  If an
import of combat_vision ever becomes necessary here, the module has grown a
dependency it was written to avoid.
"""

import unittest

from ttbot.combat.battle_report import (
    CONF_CONTRADICTED,
    CONF_CORROBORATED,
    CONF_UNCHECKED,
    MIN_PUBLISH_CONFIDENCE,
    TRACK_NAMES,
    BattleReport,
    better_snapshot,
    grid_confidence,
    hunt_verdict,
    report_from_summary,
    stock_from_state,
)

THROW, SQUIRT = 4, 5        # combat_policy's track indexes, as the panel rows

# A cell that is plainly unlocked (blue backing) whose 6 px badge did NOT
# parse -- `combat_vision` reports that as ``occupied=True, count=None``, and it
# is a different thing from an empty cell (which prints a legible ``0``).
OPEN = "unlocked, badge unread"


# --- stand-ins for the combat_vision shapes --------------------------------

class _Slot:
    def __init__(self, count=None):
        self.count = None if count is OPEN else count
        self.occupied = count is not None
        self.clickable = self.occupied and count not in (0, OPEN)
        self.confidence = 0.9 if self.occupied else 0.0


class _Track:
    def __init__(self, name, counts=None):
        self.name = name
        self.unlocked = counts is not None
        self.slots = [
            _Slot(counts[k] if counts and k < len(counts) else None)
            for k in range(7)
        ]


class _Cog:
    def __init__(self, index=0, level=1):
        self.index = index
        self.level = level


class _State:
    """A battle frame: ``spec`` is {track index: [counts left to right]}."""

    def __init__(self, spec=None, cogs=(), total_gags=None, panel=True):
        self.panel_bbox = (54, 133, 694, 312) if panel else None
        self.tracks = [
            _Track(name, (spec or {}).get(r)) for r, name in enumerate(TRACK_NAMES)
        ]
        self.cogs = list(cogs)
        self.total_gags = total_gags


class _Debug:
    def __init__(self, last_parsed=None):
        self.last_parsed = last_parsed


class _Summary:
    def __init__(self, **kw):
        self.rounds = kw.get("rounds", 0)
        self.outcome = kw.get("outcome", "exited")
        self.last_state = kw.get("last_state")
        self.debug = kw.get("debug")
        self.spent_gags = kw.get("spent_gags", [])
        self.last_grid_state = kw.get("last_grid_state")
        self.last_grid_spent = kw.get("last_grid_spent", 0)


# --- reading the bag off a battle frame ------------------------------------

class StockFromStateTests(unittest.TestCase):
    def test_grid_columns_are_gag_levels(self) -> None:
        """Column k is gag level k+1 -- the mapping the whole rule turns on."""
        stock, conf, _ = stock_from_state(_State({THROW: [4, 3, 2]}))
        self.assertEqual(stock.count("THROW", 1), 4)
        self.assertEqual(stock.count("THROW", 2), 3)
        self.assertEqual(stock.count("THROW", 3), 2)
        self.assertEqual(conf, CONF_UNCHECKED)

    def test_no_panel_reads_nothing(self) -> None:
        stock, conf, note = stock_from_state(_State({THROW: [4]}, panel=False))
        self.assertIsNone(stock)
        self.assertEqual(conf, CONF_CONTRADICTED)
        self.assertIn("no legible gag panel", note)

    def test_unread_badge_is_absent_not_zero(self) -> None:
        """A slot whose badge did not parse must not masquerade as empty."""
        stock, _, _ = stock_from_state(_State({THROW: [4, None, 2]}))
        self.assertEqual(stock.counts["THROW"], {1: 4, 3: 2})

    def test_spent_gags_are_subtracted(self) -> None:
        """The panel is gone by the time the fight ends -- so decrement it.

        The last legible frame showed two level-3 throws; the toon then threw
        one of them and one level-3 squirt.  Believing the frame would leave the
        preflight thinking a spent bag was still stocked.
        """
        state = _State({THROW: [0, 0, 2], SQUIRT: [0, 0, 1]})
        stock, _, _ = stock_from_state(
            state, spent=[(THROW, 2), (SQUIRT, 2)]
        )
        self.assertEqual(stock.count("THROW", 3), 1)
        self.assertEqual(stock.count("SQUIRT", 3), 0)

    def test_spending_never_goes_negative(self) -> None:
        stock, _, _ = stock_from_state(
            _State({THROW: [0, 0, 1]}), spent=[(THROW, 2), (THROW, 2)]
        )
        self.assertEqual(stock.count("THROW", 3), 0)

    def test_spend_against_an_unread_level_is_dropped(self) -> None:
        """Never invent a starting count just to decrement it."""
        stock, _, _ = stock_from_state(
            _State({THROW: [3]}), spent=[(SQUIRT, 2)]
        )
        self.assertEqual(stock.counts, {"THROW": {1: 3}})

    def test_bag_total_corroborates_a_complete_read(self) -> None:
        state = _State({THROW: [2, 1], SQUIRT: [3]}, total_gags=(6, 20))
        stock, conf, note = stock_from_state(state)
        self.assertEqual(conf, CONF_CORROBORATED)
        self.assertGreaterEqual(conf, MIN_PUBLISH_CONFIDENCE)
        self.assertIn("matches the bag total", note)

    def test_bag_total_is_decremented_by_the_spends_too(self) -> None:
        """Note and grid were read off the SAME frame, so both are stale."""
        state = _State({THROW: [2, 1], SQUIRT: [3]}, total_gags=(6, 20))
        stock, conf, _ = stock_from_state(state, spent=[(THROW, 0)])
        self.assertEqual(conf, CONF_CORROBORATED)
        self.assertEqual(stock.count("THROW", 1), 1)

    def test_a_contradicted_read_publishes_nothing(self) -> None:
        """A partial read looks like a poor toon -- refuse it outright.

        The bag says 9 gags, the grid found 3: two tracks did not parse.  Handing
        that back as a GagStock would read as "low" and route a stocked toon to
        the gag shop, where the bot parks waiting for a user.
        """
        state = _State({THROW: [3]}, total_gags=(9, 20))
        stock, conf, note = stock_from_state(state)
        self.assertIsNone(stock)
        self.assertLess(conf, MIN_PUBLISH_CONFIDENCE)
        self.assertIn("partial grid read", note)

    def test_an_empty_bag_is_a_legible_grid(self) -> None:
        """A cell holding nothing prints a legible ``0``.

        The 2026-07-29 "the gag pouch is wrong after a fight" report, at its
        source: ``_grid_legible`` tested the count for TRUTH, so a grid of
        zeros -- which is what an emptied bag looks like -- answered "no legible
        gag panel", the fight published no stock at all, and the live loop went
        on showing (and gating START on) the book survey taken before the toon
        threw its last gag.  Measured in ``recordings/20260729-113514``: 1 116
        of 1 145 panel frames read exactly this and every one was discarded.
        """
        stock, conf, _ = stock_from_state(
            _State({THROW: [0, 0], SQUIRT: [0, 0]}, total_gags=(0, 20))
        )
        self.assertIsNotNone(stock)
        self.assertEqual(stock.counts,
                         {"THROW": {1: 0, 2: 0}, "SQUIRT": {1: 0, 2: 0}})
        self.assertGreaterEqual(conf, MIN_PUBLISH_CONFIDENCE)
        self.assertFalse(stock.sufficient)

    def test_an_empty_bag_publishes_even_with_no_bag_total(self) -> None:
        """The sticky note parses on a minority of frames; zeros still count."""
        stock, conf, _ = stock_from_state(_State({THROW: [0], SQUIRT: [0]}))
        self.assertIsNotNone(stock)
        self.assertEqual(conf, CONF_UNCHECKED)
        self.assertFalse(stock.sufficient)

    def test_a_panel_with_no_badges_at_all_still_reads_nothing(self) -> None:
        """The zero fix must not turn "unreadable" into "empty"."""
        stock, conf, note = stock_from_state(_State({THROW: [OPEN, OPEN]}))
        self.assertIsNone(stock)
        self.assertEqual(conf, CONF_CONTRADICTED)
        self.assertIn("no legible gag panel", note)

    def test_occupancy_comes_off_the_panel_not_off_the_counts(self) -> None:
        """`gag_stock.top_unlocked_level`'s rule, applied at this seam too.

        Level 2 is open and its badge abstained; level 1 read 0.  Deriving
        occupancy from the counts calls this a level-1 toon and judges it on a
        cell it does not fight with -- the exact shape of the second FM-35
        report, arriving through the battle panel instead of the book.
        """
        stock, _, _ = stock_from_state(_State({THROW: [0, OPEN]}))
        self.assertEqual(stock.unlocked["THROW"], (1, 2))
        self.assertEqual(stock.top_unlocked_level("THROW"), 2)
        # Level 2 is what it is judged at, and level 2 did not read -> unknown,
        # never "empty" (CLAUDE.md: do not flip this).
        self.assertFalse(stock.is_track_low("THROW"))
        self.assertIn("THROW", stock.unread_tracks)

    def test_a_clamped_spend_does_not_fake_a_partial_read(self) -> None:
        """Coherence is judged on the RAW frame, before the arithmetic.

        The grid and the note agree (4 gags).  A spend is then billed against a
        cell already showing zero, so nothing comes off the grid -- but the old
        rule decremented the NOTE by ``len(spent)`` regardless, invented a
        one-gag disagreement and published nothing for the fight.
        """
        state = _State({THROW: [0, 0, 0], SQUIRT: [0, 0, 4]}, total_gags=(4, 20))
        stock, conf, _ = stock_from_state(state, spent=[(THROW, 2)])
        self.assertEqual(conf, CONF_CORROBORATED)
        self.assertEqual(stock.count("SQUIRT", 3), 4)

    def test_a_dropped_spend_does_not_fake_a_partial_read(self) -> None:
        """Same asymmetry through the other hole: a spend on an unread level."""
        state = _State({THROW: [2, 1]}, total_gags=(3, 20))
        stock, conf, _ = stock_from_state(state, spent=[(SQUIRT, 2)])
        self.assertEqual(conf, CONF_CORROBORATED)
        self.assertEqual(stock.counts, {"THROW": {1: 2, 2: 1}})

    def test_the_sufficiency_rule_reads_off_the_result(self) -> None:
        """End to end: what the bot actually asks the stock afterwards."""
        spent_out = _State({THROW: [0, 0, 1], SQUIRT: [0, 0, 1]})
        stock, _, _ = stock_from_state(
            spent_out, spent=[(THROW, 2), (SQUIRT, 2)]
        )
        self.assertFalse(stock.sufficient)          # both level-3s gone
        still_ok, _, _ = stock_from_state(_State({THROW: [0, 0, 4]}))
        self.assertTrue(still_ok.sufficient)        # one good track is enough


# --- the report ------------------------------------------------------------

class ReportFromSummaryTests(unittest.TestCase):
    def test_levels_come_from_the_sticky_parsed_roster(self) -> None:
        """last_state at the exit has no plates on it -- that IS the exit."""
        summary = _Summary(
            outcome="exited", rounds=2,
            last_state=_State(panel=False),
            debug=_Debug(last_parsed=_State(cogs=[_Cog(level=4)])),
        )
        report = report_from_summary(summary)
        self.assertEqual(report.cog_levels, (4,))
        self.assertEqual(report.levels_read, (4,))
        self.assertTrue(report.won)

    def test_falls_back_to_last_state_when_it_still_has_cogs(self) -> None:
        summary = _Summary(last_state=_State(cogs=[_Cog(level=7)]))
        self.assertEqual(report_from_summary(summary).cog_levels, (7,))

    def test_names_are_present_but_empty_until_the_info_panel_click(self) -> None:
        summary = _Summary(debug=_Debug(last_parsed=_State(cogs=[_Cog(level=3)])))
        report = report_from_summary(summary)
        self.assertEqual(report.cog_names, (None,))

    def test_only_the_spends_since_the_snapshot_are_subtracted(self) -> None:
        """Two gags were thrown before the last legible frame, one after.

        The grid already had the first two taken out of it by the game; billing
        them again would under-report the bag by two.
        """
        summary = _Summary(
            last_grid_state=_State({THROW: [0, 0, 3]}),
            spent_gags=[(THROW, 2), (THROW, 2), (THROW, 2)],
            last_grid_spent=2,
        )
        report = report_from_summary(summary)
        self.assertEqual(report.gags.count("THROW", 3), 2)

    def test_ran_away_is_not_a_win(self) -> None:
        report = report_from_summary(_Summary(outcome="exited"), ran_away=True)
        self.assertTrue(report.ran_away)
        self.assertFalse(report.won)

    def test_an_unresolved_battle_is_not_a_win(self) -> None:
        self.assertFalse(report_from_summary(_Summary(outcome="stalled")).won)

    def test_a_summary_without_the_new_fields_still_reports(self) -> None:
        """Old fakes and old recordings must not raise, just report no stock."""
        class _Old:
            outcome = "exited"
            rounds = 1
            last_state = None
            debug = None

        report = report_from_summary(_Old())
        self.assertIsNone(report.gags)
        self.assertTrue(report.won)

    def test_none_summary_is_survivable(self) -> None:
        self.assertFalse(report_from_summary(None).won)


# --- which frame the fight remembers ---------------------------------------

class SnapshotChoiceTests(unittest.TestCase):
    """``better_snapshot``: the machine's rule for what to keep, not the newest.

    A grid read can come back coherent or SHORT, and a short one is a
    plausible-looking wrong bag.  Over ``recordings/20260727-020833`` one fight
    read eleven gags on 390 straight panel frames while the sticky note, on the
    41 where it parsed, said thirteen.
    """

    def test_the_first_legible_frame_is_taken(self) -> None:
        self.assertTrue(better_snapshot(None, _State({THROW: [3]})))

    def test_an_illegible_frame_never_replaces_anything(self) -> None:
        kept = _State({THROW: [3]})
        self.assertFalse(better_snapshot(kept, _State(panel=False)))
        self.assertFalse(better_snapshot(kept, _State({THROW: [OPEN]})))
        self.assertFalse(better_snapshot(None, _State(panel=False)))

    def test_a_fresher_unchecked_frame_wins_when_nothing_is_corroborated(self) -> None:
        older, newer = _State({THROW: [3]}), _State({THROW: [2]})
        self.assertEqual(grid_confidence(newer), CONF_UNCHECKED)
        self.assertTrue(better_snapshot(older, newer))

    def test_a_corroborated_frame_survives_a_short_read(self) -> None:
        """Stale-but-true beats fresh-but-wrong -- the fold's own words."""
        corroborated = _State({THROW: [0, 0, 3], SQUIRT: [0, 5, 5]},
                              total_gags=(13, 25))
        short = _State({THROW: [0, 0, 1], SQUIRT: [0, 5, 5]})
        self.assertEqual(grid_confidence(corroborated), CONF_CORROBORATED)
        self.assertFalse(better_snapshot(corroborated, short))

    def test_a_corroborated_frame_is_replaced_by_a_newer_corroborated_one(self) -> None:
        first = _State({THROW: [0, 0, 3]}, total_gags=(3, 25))
        later = _State({THROW: [0, 0, 2]}, total_gags=(2, 25))
        self.assertTrue(better_snapshot(first, later))

    def test_a_frame_its_own_note_contradicts_is_never_remembered(self) -> None:
        """It would only be thrown away later; keep the good one instead."""
        good = _State({THROW: [3]}, total_gags=(3, 20))
        self.assertEqual(grid_confidence(_State({THROW: [1]}, total_gags=(9, 20))),
                         CONF_CONTRADICTED)
        self.assertFalse(
            better_snapshot(good, _State({THROW: [1]}, total_gags=(9, 20)))
        )

    def test_an_all_zero_grid_is_a_candidate(self) -> None:
        """The empty bag has to be able to become the remembered frame."""
        self.assertTrue(better_snapshot(_State({THROW: [1]}),
                                        _State({THROW: [0], SQUIRT: [0]})))


# --- the judgment ----------------------------------------------------------

def _won(levels=(), names=()):
    return BattleReport(
        outcome="exited", cog_levels=tuple(levels), cog_names=tuple(names)
    )


class HuntVerdictTests(unittest.TestCase):
    def test_a_battle_that_was_not_won_never_counts(self) -> None:
        self.assertFalse(hunt_verdict(BattleReport(outcome="stalled")))

    def test_no_spec_counts_every_win(self) -> None:
        self.assertTrue(hunt_verdict(_won(levels=(1,))))

    def test_a_cog_below_the_level_floor_is_rejected(self) -> None:
        """FM-20: 'defeat 3 level 3+ Cogs' used to bank a level 2."""
        verdict = hunt_verdict(_won(levels=(2,)), min_level=3)
        self.assertFalse(verdict.counts)
        self.assertIn("below the task's level 3", verdict.reason)

    def test_a_cog_at_or_above_the_floor_counts(self) -> None:
        self.assertTrue(hunt_verdict(_won(levels=(3,)), min_level=3))
        self.assertTrue(hunt_verdict(_won(levels=(9,)), min_level=3))

    def test_an_unread_level_counts(self) -> None:
        """Lenient, like the homing lock: only evidence READ may reject.

        A plate that failed to parse is not evidence of the wrong cog, and
        rejecting on it would stall a hunt on an OCR hiccup -- while VERIFY is
        already there to catch a real systematic overcount.
        """
        self.assertTrue(hunt_verdict(_won(levels=(None,)), min_level=5))
        self.assertTrue(hunt_verdict(_won(levels=()), min_level=5))

    def test_any_cog_in_the_roster_satisfying_the_floor_counts(self) -> None:
        self.assertTrue(hunt_verdict(_won(levels=(1, 6)), min_level=3))

    def test_a_name_off_the_allow_list_is_rejected(self) -> None:
        """Dormant today (nothing reads a name), wired for the panel click."""
        verdict = hunt_verdict(
            _won(levels=(5,), names=("Flunky",)),
            allowed_names=("Bloodsucker", "Big Wig"),
        )
        self.assertFalse(verdict.counts)
        self.assertIn("not one of the cogs", verdict.reason)

    def test_an_unread_name_counts_even_with_an_allow_list(self) -> None:
        self.assertTrue(
            hunt_verdict(_won(levels=(5,), names=(None,)),
                         allowed_names=("Bloodsucker",))
        )

    def test_a_name_on_the_allow_list_counts(self) -> None:
        self.assertTrue(
            hunt_verdict(_won(levels=(5,), names=("Bloodsucker",)),
                         allowed_names=("Bloodsucker", "Big Wig"))
        )


if __name__ == "__main__":
    unittest.main()
