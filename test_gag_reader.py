"""Golden tests for the Shticker-book gag-page reader.

Ground truth read off ``reference_ui/gag_page_schticker_book.png`` by eye:
THROW levels 1/2/3 = 0/8/5, SQUIRT levels 1/2/3 = 0/7/5, nothing above level 3
unlocked in either track, and the sticky note agrees (13 + 12 = 25 = "25 / 25").
"""

from __future__ import annotations

import unittest
from pathlib import Path

import gag_reader
from gag_stock import SQUIRT, THROW

_REF_DIR = Path(__file__).with_name("reference_ui")
REFERENCE = _REF_DIR / "gag_page_schticker_book.png"
REFERENCE_2 = _REF_DIR / "return_to_pg" / "map_button_highlighted.png"
MAP_PAGE = (
    _REF_DIR / "return_to_pg"
    / "ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png"
)

# Ground truth per capture: (THROW levels, SQUIRT levels, sticky-note total).
GOLDENS = {
    REFERENCE: ({1: 0, 2: 8, 3: 5}, {1: 0, 2: 7, 3: 5}, 25),
    REFERENCE_2: ({1: 0, 2: 6, 3: 5}, {1: 0, 2: 7, 3: 4}, 22),
}
TRUTH = {THROW: GOLDENS[REFERENCE][0], SQUIRT: GOLDENS[REFERENCE][1]}

# Counts this reader abstains on at 800x600: the badge glyph is ~6 px, so the
# level-2 digit (8 / 6) and one of the level-1 zeros fall below the confidence
# floor and are dropped rather than guessed. Tracked so a resolution or atlas
# improvement flips them visibly.
KNOWN_ABSTENTIONS = {(THROW, 2), (SQUIRT, 1)}


def _load(path=None):
    import cv2 as cv

    return cv.imread(str(path or REFERENCE))


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class GagPageGeometryTests(unittest.TestCase):
    def setUp(self):
        self.frame = _load()
        self.assertIsNotNone(self.frame, "reference capture failed to load")

    def test_reference_is_the_calibration_resolution(self):
        h, w = self.frame.shape[:2]
        self.assertEqual((w, h), (gag_reader.REF_W, gag_reader.REF_H))

    def test_unlocked_cells_are_exactly_levels_1_to_3(self):
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            unlocked = [
                level
                for level in range(1, gag_reader.GRID_LEVELS + 1)
                if gag_reader.is_cell_unlocked(self.frame, row, level)
            ]
            self.assertEqual(unlocked, [1, 2, 3], track)

    def test_locked_cells_are_not_mistaken_for_unlocked(self):
        row = gag_reader.TRACK_ROWS.index(THROW)
        for level in (4, 5, 6, 7):
            self.assertFalse(gag_reader.is_cell_unlocked(self.frame, row, level))

    def test_a_fully_locked_track_reads_as_empty(self):
        """TOON-UP has no gags on this toon; no cell should read unlocked."""
        row = gag_reader.TRACK_ROWS.index("TOON-UP")
        unlocked = [
            level
            for level in range(1, gag_reader.GRID_LEVELS + 1)
            if gag_reader.is_cell_unlocked(self.frame, row, level)
        ]
        self.assertEqual(unlocked, [])


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class GagCountTests(unittest.TestCase):
    def setUp(self):
        self.frame = _load()
        self.stock = gag_reader.read_gag_stock_from_frame(self.frame)

    def test_returns_a_stock(self):
        self.assertIsNotNone(self.stock)

    def test_every_read_count_is_correct_on_both_captures(self):
        """No wrong numbers anywhere: a cell either reads right or abstains."""
        wrong = []
        for path, (throw, squirt, _total) in GOLDENS.items():
            if not path.exists():
                continue
            stock = gag_reader.read_gag_stock_from_frame(_load(path))
            for track, levels in ((THROW, throw), (SQUIRT, squirt)):
                for level, want in levels.items():
                    got = stock.counts.get(track, {}).get(level)
                    if got is not None and got != want:
                        wrong.append(
                            f"{path.name} {track} L{level}: read {got}, want {want}"
                        )
        self.assertEqual(wrong, [], "reader invented a wrong count")

    def test_the_level_3_counts_the_rule_depends_on_are_exact(self):
        """The sufficiency rule only consults level 3 -- it must be right.

        Checked on BOTH captures, which between them cover level-3 values 4
        and 5 in each attack track.
        """
        for path, (throw, squirt, _total) in GOLDENS.items():
            if not path.exists():
                continue
            stock = gag_reader.read_gag_stock_from_frame(_load(path))
            for track, levels in ((THROW, throw), (SQUIRT, squirt)):
                self.assertEqual(
                    stock.count(track, 3), levels[3], f"{path.name} {track}"
                )

    def test_known_abstentions_are_still_abstentions(self):
        for track, level in KNOWN_ABSTENTIONS:
            self.assertIsNone(
                self.stock.counts.get(track, {}).get(level),
                f"{track} L{level} now reads -- update KNOWN_ABSTENTIONS",
            )

    def test_this_toon_is_judged_sufficiently_gagged(self):
        """T3=5 and S3=5, so the preflight must not route to the gag shop."""
        self.assertTrue(self.stock.sufficient)
        self.assertEqual(self.stock.low_tracks, [])

    def test_confidence_is_reported(self):
        self.assertGreater(self.stock.confidence, 0.0)

    def test_no_frame_returns_none(self):
        self.assertIsNone(gag_reader.read_gag_stock_from_frame(None))


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class GagPageDetectionTests(unittest.TestCase):
    """`is_gag_page` gates the tab click, so it must not confuse pages."""

    def test_both_gag_captures_are_recognised(self):
        for path in GOLDENS:
            if path.exists():
                self.assertTrue(gag_reader.is_gag_page(_load(path)), path.name)

    @unittest.skipUnless(MAP_PAGE.exists(), "map page capture missing")
    def test_the_map_page_is_not_a_gag_page(self):
        self.assertFalse(gag_reader.is_gag_page(_load(MAP_PAGE)))

    def test_none_and_empty_are_not_gag_pages(self):
        import numpy as np

        self.assertFalse(gag_reader.is_gag_page(None))
        self.assertFalse(gag_reader.is_gag_page(np.zeros((600, 800, 3), np.uint8)))

    def test_the_gag_tab_is_the_fourth_in_the_strip(self):
        import book_reset

        self.assertEqual(gag_reader.GAG_TAB_FRAC, book_reset._tab_frac(4))


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class SufficiencyIntegrationTests(unittest.TestCase):
    """The reader feeding the real preflight gate."""

    def test_preflight_lets_this_toon_start(self):
        import preflight

        stock = gag_reader.read_gag_stock_from_frame(_load())
        option = type("O", (), {"runnable": True, "destination": None})()
        laff = type("L", (), {"current": 42, "maximum": 45})()
        result = preflight.evaluate(option=option, laff=laff, gags=stock)
        self.assertEqual(result.verdict, preflight.GO)

    def test_one_unread_cell_still_degrades_toward_restocking(self):
        """A cell that cannot be read counts as 0, i.e. 'low', never 'fine'."""
        from gag_stock import GagStock

        stock = GagStock(counts={THROW: {1: 5, 3: 0}, SQUIRT: {1: 5, 3: 0}})
        self.assertFalse(stock.sufficient)

    def test_a_track_that_read_NOTHING_does_not_degrade_that_way(self):
        """Reversed 2026-07-29 -- see the module docstring.

        The whole-track case is not abstention noise, it is a systematic
        failure with a known cause: this reader matches the badge against 0-9,
        so ten of anything abstains.  A genuinely empty cell prints a legible
        ``0``, so a track with nothing readable in it is evidence of a FULL
        pouch far more often than an empty one -- and calling it low sends a
        stocked toon shopping in a loop.
        """
        from gag_stock import GagStock

        stock = GagStock(counts={THROW: {}, SQUIRT: {}})
        self.assertTrue(stock.sufficient)
        self.assertFalse(stock.readable)


if __name__ == "__main__":
    unittest.main()


class TwoDigitCountTests(unittest.TestCase):
    """``gag_page_10_gags.png`` -- a new toon, THROW 1 = 10, SQUIRT 1 = 10.

    The capture that exposed the whole chain, 2026-07-29.  Nothing above level 1
    is unlocked in either track, and both hold ten, which is a FULL 20/20 pouch
    (the sticky note says so).

    The old reader could not represent it twice over: the badge window started
    at +11 and clipped the "1" off the "10", and the matcher only knew whole
    numbers 0-9.  SQUIRT read a **confident 0 at 0.54** off the leftover glyph
    and THROW abstained, so the bag looked spent, the START gate sent the toon
    to a shop where a full pouch greys out every cell, and -- now that the bot
    works the counter itself -- it did that on a loop.
    """

    CAPTURE = _REF_DIR / "gag_page_10_gags.png"

    def setUp(self):
        if not self.CAPTURE.is_file():
            self.skipTest(f"missing reference capture: {self.CAPTURE}")
        self.frame = _load(self.CAPTURE)

    def test_only_level_one_is_unlocked(self):
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            self.assertTrue(gag_reader.is_cell_unlocked(self.frame, row, 1))
            for level in range(2, 8):
                with self.subTest(track=track, level=level):
                    self.assertFalse(
                        gag_reader.is_cell_unlocked(self.frame, row, level))

    def test_a_count_of_ten_is_read_not_misread_as_zero(self):
        row = gag_reader.TRACK_ROWS.index(THROW)
        value, score = gag_reader.read_cell_count(self.frame, row, 1)
        self.assertEqual(value, 10)
        self.assertGreaterEqual(score, gag_reader.MIN_DIGIT_CONFIDENCE)

    def test_no_cell_reads_a_confident_wrong_number(self):
        """The failure that mattered: not abstention, but a confident 0.

        SQUIRT level 1 still abstains here (0.30) -- which is safe, because a
        track with nothing readable in it is treated as UNKNOWN.  What must
        never come back is a high-confidence value that is not 10.
        """
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            value, score = gag_reader.read_cell_count(self.frame, row, 1)
            with self.subTest(track=track):
                if score >= gag_reader.MIN_DIGIT_CONFIDENCE:
                    self.assertEqual(value, 10)

    def test_this_toon_is_not_sent_to_the_gag_shop(self):
        import preflight

        stock = gag_reader.read_gag_stock_from_frame(self.frame)
        option = type("O", (), {"runnable": True, "destination": None})()
        laff = type("L", (), {"current": 42, "maximum": 45})()
        result = preflight.evaluate(option=option, laff=laff, gags=stock)
        self.assertEqual(result.verdict, preflight.GO, result.reason)

    def test_the_rule_judges_it_on_level_one(self):
        stock = gag_reader.read_gag_stock_from_frame(self.frame)
        self.assertEqual(stock.stock_level_for(THROW), 1)
        self.assertFalse(stock.is_track_low(THROW))
