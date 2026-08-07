"""Golden tests for the Shticker-book gag-page reader.

Ground truth read off ``reference_ui/gag_page_schticker_book.png`` by eye:
THROW levels 1/2/3 = 0/8/5, SQUIRT levels 1/2/3 = 0/7/5, nothing above level 3
unlocked in either track, and the sticky note agrees (13 + 12 = 25 = "25 / 25").
"""

from __future__ import annotations

import unittest

from ttbot.paths import REFERENCE_UI
from pathlib import Path

from ttbot.perception import gag_reader
from ttbot.tasks.gag_stock import SQUIRT, THROW

_REF_DIR = REFERENCE_UI
REFERENCE = _REF_DIR / "gag_page_schticker_book.png"
REFERENCE_2 = _REF_DIR / "return_to_pg" / "map_button_highlighted.png"
MAP_PAGE = (
    _REF_DIR / "return_to_pg"
    / "ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png"
)
TEN_GAGS = _REF_DIR / "gag_page_10_gags.png"
NO_GAGS = _REF_DIR / "gag_page_no_gags.png"
LEVEL_2 = _REF_DIR / "gag_page_level2_unlocked.png"

# Ground truth per capture: (THROW levels, SQUIRT levels, sticky-note total).
GOLDENS = {
    REFERENCE: ({1: 0, 2: 8, 3: 5}, {1: 0, 2: 7, 3: 5}, 25),
    REFERENCE_2: ({1: 0, 2: 6, 3: 5}, {1: 0, 2: 7, 3: 4}, 22),
    TEN_GAGS: ({1: 10}, {1: 10}, 20),
    NO_GAGS: ({1: 0}, {1: 0}, 0),
    LEVEL_2: ({1: 7, 2: 1}, {1: 7, 2: 1}, 16),
}
TRUTH = {THROW: GOLDENS[REFERENCE][0], SQUIRT: GOLDENS[REFERENCE][1]}

# Counts this reader abstains on at 800x600. Empty since 2026-07-29: the badge
# digit is pale blue on blue, so saturation is the entire signal, and widening
# the mask (`gag_reader.DIGIT_MAX_SAT` 90 -> 110) took all sixteen known counts
# across the four captures from 11 right to 16. Kept as a named set so a
# regression names the cell rather than failing a bare count.
KNOWN_ABSTENTIONS: set[tuple[str, int]] = set()


def _load(path=None):
    import cv2 as cv

    return cv.imread(str(path or REFERENCE))


def _badge_mask(frame, row, level):
    """The thresholded count badge of one cell, as the reader sees it."""
    import cv2 as cv

    h, w = frame.shape[:2]
    cx, cy = gag_reader._cell_centre(w, h, row, level)
    crop = frame[cy + int(gag_reader.BADGE_Y0_FRAC * h):
                 cy + int(gag_reader.BADGE_Y1_FRAC * h),
                 cx + int(gag_reader.BADGE_X0_FRAC * w):
                 cx + int(gag_reader.BADGE_X1_FRAC * w)]
    hsv = cv.cvtColor(crop, cv.COLOR_BGR2HSV)
    return ((hsv[:, :, 1] < gag_reader.DIGIT_MAX_SAT)
            & (hsv[:, :, 2] > gag_reader.DIGIT_MIN_VAL))


def _badge_glyphs(frame, row, level):
    return gag_reader._glyph_columns(_badge_mask(frame, row, level))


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

    def test_every_read_count_is_correct_on_every_capture(self):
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

    def test_the_counts_the_rule_depends_on_are_exact(self):
        """The rule consults ONE cell per track, and it must be right.

        Which cell is `stock_level_for` -- level 3 on the two developed toons,
        level 1 on the two new ones, which is the whole point of that method.
        Between them the captures cover level-3 values 4 and 5 and level-1
        values 0 and 10 in each attack track.
        """
        for path, (throw, squirt, _total) in GOLDENS.items():
            if not path.exists():
                continue
            stock = gag_reader.read_gag_stock_from_frame(_load(path))
            for track, levels in ((THROW, throw), (SQUIRT, squirt)):
                level = stock.stock_level_for(track)
                self.assertEqual(
                    stock.count(track, level),
                    levels.get(level, 0),
                    f"{path.name} {track} L{level}",
                )

    def test_no_unlocked_cell_abstains_on_any_capture(self):
        """Every known count reads; :data:`KNOWN_ABSTENTIONS` is empty.

        The zero-gag toon of 2026-07-29 was let through the START gate by a
        SINGLE abstention -- SQUIRT's level-1 zero at 0.37 -- because a track
        with nothing readable in it is UNKNOWN, and an unknown track can never
        be low. So an abstention is not the cheap safe outcome it looks like
        here, and this test is what says a new one has appeared.
        """
        missed = []
        for path, (throw, squirt, _total) in GOLDENS.items():
            if not path.exists():
                continue
            stock = gag_reader.read_gag_stock_from_frame(_load(path))
            for track, levels in ((THROW, throw), (SQUIRT, squirt)):
                for level in levels:
                    if (track, level) in KNOWN_ABSTENTIONS:
                        continue
                    if stock.counts.get(track, {}).get(level) is None:
                        missed.append(f"{path.name} {track} L{level}")
        self.assertEqual(missed, [], "reader abstained on a known count")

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
        from ttbot.recovery import book_reset
        self.assertEqual(gag_reader.GAG_TAB_FRAC, book_reset._tab_frac(4))


LEVEL_3 = _REF_DIR / "gag_page_level3_no_gags.png"

# The sticky note's right-hand number, per capture, read off the page by eye.
# Not derivable from GOLDENS: that carries what the toon is CARRYING, and the
# pouch is the other half of the same line.
POUCHES = {
    REFERENCE: 25,        # "25 / 25"
    REFERENCE_2: 25,      # "22 / 25"
    TEN_GAGS: 20,         # "20 / 20"
    NO_GAGS: 20,          # "0 / 20"
    LEVEL_2: 20,          # "16 / 20"
    LEVEL_3: 25,          # "0 / 25"
}


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class LockedSoundTests(unittest.TestCase):
    """A LOCKED cell is not "not blue" -- and SOUND's bar IS blue.

    Latent for as long as only THROW and SQUIRT were read; reading every track
    for the restock policy tripped it at once, and every gag page on disk came
    back claiming SOUND 1-7 were unlocked. `indoor_ui` had already learned this
    (its own docstring says so); this is the same fix on the book page.
    """

    def test_no_page_claims_a_locked_sound_track(self):
        for path in GOLDENS:
            if not path.exists():
                continue
            stock = gag_reader.read_gag_stock_from_frame(_load(path))
            with self.subTest(path.name):
                self.assertEqual(stock.unlocked_levels("SOUND"), ())

    def test_the_tile_and_the_bar_are_far_apart_when_a_cell_is_real(self):
        """The measurement: an open tile reads hue 102 on every track.

        A locked SOUND cell reads 117, which is its bar's own hue exactly -- so
        the gap is 0.0 where an open cell's would be 15, against a tolerance of
        8. Two-to-one either way; it is not a knife edge.
        """
        frame = _load(REFERENCE)
        sound = gag_reader.TRACK_ROWS.index("SOUND")
        throw = gag_reader.TRACK_ROWS.index(THROW)
        self.assertAlmostEqual(gag_reader._bar_hue(frame, sound), 117.0, delta=2)
        self.assertFalse(gag_reader.is_cell_unlocked(frame, sound, 1))
        self.assertTrue(gag_reader.is_cell_unlocked(frame, throw, 1))

    def test_the_attack_tracks_are_unchanged_by_the_fix(self):
        """The whole point: the goldens must not move."""
        for path, (throw, squirt, _total) in GOLDENS.items():
            if not path.exists():
                continue
            stock = gag_reader.read_gag_stock_from_frame(_load(path))
            with self.subTest(path.name):
                self.assertEqual(stock.unlocked_levels(THROW),
                                 tuple(sorted(throw)))
                self.assertEqual(stock.unlocked_levels(SQUIRT),
                                 tuple(sorted(squirt)))


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class PouchCapacityTests(unittest.TestCase):
    """The pouch size, off the note that prints "Total gags N / M".

    Only the RIGHT-hand number is read, and only against a closed vocabulary --
    see `gag_reader`'s module docstring for what was measured and why the
    obvious generalisations are worse than useless at this glyph size.
    """

    def test_every_gag_page_on_disk_reads_its_pouch(self):
        for path, pouch in POUCHES.items():
            if not path.exists():
                continue
            with self.subTest(path.name):
                self.assertEqual(
                    gag_reader.read_pouch_capacity(_load(path)), pouch)

    def test_the_pouch_rides_on_the_stock(self):
        stock = gag_reader.read_gag_stock_from_frame(_load(REFERENCE))
        self.assertEqual(stock.pouch, POUCHES[REFERENCE])
        self.assertIn("pouch 25", stock.describe_full())

    def test_a_page_with_no_note_abstains(self):
        """Never a guess: the pouch is a CEILING on what the bot buys."""
        import numpy as np

        self.assertIsNone(gag_reader.read_pouch_capacity(None))
        self.assertIsNone(
            gag_reader.read_pouch_capacity(np.zeros((600, 800, 3), np.uint8)))

    @unittest.skipUnless(MAP_PAGE.exists(), "map page capture missing")
    def test_another_book_page_is_not_a_pouch(self):
        self.assertIsNone(gag_reader.read_pouch_capacity(_load(MAP_PAGE)))

    def test_the_vocabulary_is_multiples_of_five_up_to_the_game_cap(self):
        """``ToontownGlobals.MaxCarryLimit`` is 80; the starter pouch is 20."""
        self.assertEqual(gag_reader.POUCH_SIZES[0], 20)
        self.assertEqual(gag_reader.POUCH_SIZES[-1], 80)
        self.assertTrue(all(s % 5 == 0 for s in gag_reader.POUCH_SIZES))


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class SufficiencyIntegrationTests(unittest.TestCase):
    """The reader feeding the real preflight gate."""

    def test_preflight_lets_this_toon_start(self):
        from ttbot.tasks import preflight
        stock = gag_reader.read_gag_stock_from_frame(_load())
        option = type("O", (), {"runnable": True, "destination": None})()
        laff = type("L", (), {"current": 42, "maximum": 45})()
        result = preflight.evaluate(option=option, laff=laff, gags=stock)
        self.assertEqual(result.verdict, preflight.GO)

    def test_one_unread_cell_still_degrades_toward_restocking(self):
        """A cell that cannot be read counts as 0, i.e. 'low', never 'fine'."""
        from ttbot.tasks.gag_stock import GagStock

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
        from ttbot.tasks.gag_stock import GagStock

        stock = GagStock(counts={THROW: {}, SQUIRT: {}})
        self.assertTrue(stock.sufficient)
        self.assertFalse(stock.readable)


@unittest.skipUnless(REFERENCE.exists(), "gag page reference capture missing")
class PerDigitMatchingTests(unittest.TestCase):
    """The badge is read one DIGIT at a time (2026-07-29, second live report).

    Whole-number correlation cannot see a lone "1": the count is 1-2 glyphs of
    ~6 px, so the strip's aspect ratio carries most of the signal and a 3x8 bar
    correlates at 0.35-0.37 against everything.  That cost a toon who had just
    unlocked level 2 and held one of it the entire level -- the cell abstained,
    dropped out of `counts`, and `top_unlocked_level` (then derived from
    `counts`) fell back to level 1.
    """

    def test_a_glyph_that_breaks_in_two_is_still_one_digit(self):
        """The "5" on both developed-toon captures loses its top bar.

        Components of one glyph stack VERTICALLY; two digits never share a
        column.  So x-overlap is the join rule -- without it this read as 54.
        """
        import cv2 as cv
        import numpy as np

        frame = _load(REFERENCE)
        row = gag_reader.TRACK_ROWS.index(THROW)
        mask = _badge_mask(frame, row, 3)
        blobs = cv.connectedComponents(mask.astype(np.uint8), 8)[0] - 1
        self.assertGreater(blobs, 1, "capture no longer splits this glyph")
        self.assertEqual(len(gag_reader._glyph_columns(mask)), 1)
        self.assertEqual(gag_reader.read_cell_count(frame, row, 3)[0], 5)

    def test_only_a_one_is_a_bare_bar(self):
        """The measurement `NARROW_GLYPH_ASPECT` rests on, over every capture.

        Every "1" is 0.25-0.38 wide-over-tall; every other digit 0.62-0.88.  A
        1.6x gap with no overlap, across 0, 1, 4, 5, 6, 7 and 8 -- which is why
        the aspect DECIDES and the template only corroborates.
        """
        ones, others = [], []
        for path, (throw, squirt, _total) in GOLDENS.items():
            if not path.exists():
                continue
            frame = _load(path)
            for track, levels in ((THROW, throw), (SQUIRT, squirt)):
                row = gag_reader.TRACK_ROWS.index(track)
                for level, want in levels.items():
                    glyphs = _badge_glyphs(frame, row, level)
                    self.assertEqual(len(glyphs), len(str(want)), f"{path.name}")
                    for char, glyph in zip(str(want), glyphs):
                        height, width = glyph.shape
                        (ones if char == "1" else others).append(width / height)
        self.assertTrue(ones and others, "captures no longer cover both")
        self.assertLess(max(ones), gag_reader.NARROW_GLYPH_ASPECT)
        self.assertGreater(min(others), gag_reader.NARROW_GLYPH_ASPECT)

    def test_a_lone_one_is_readable_as_a_digit(self):
        """Taken from the "1" of a "10" -- the glyph no capture has alone yet.

        It scores 0.52 per digit against 0.37 as a whole number, which is the
        difference between reading a freshly unlocked level and losing it.
        """
        from ttbot.perception.laff_reader import _Atlas

        frame = _load(TEN_GAGS)
        if frame is None:
            self.skipTest("missing reference capture")
        glyphs = _badge_glyphs(frame, gag_reader.TRACK_ROWS.index(THROW), 1)
        self.assertEqual(len(glyphs), 2)
        char, score = _Atlas.get().match_digit(glyphs[0])
        self.assertEqual(char, "1")
        self.assertGreaterEqual(score, gag_reader.MIN_DIGIT_CONFIDENCE)

    def test_a_multi_digit_read_is_only_as_good_as_its_worst_digit(self):
        value, score = gag_reader.read_cell_count(
            _load(TEN_GAGS), gag_reader.TRACK_ROWS.index(THROW), 1)
        self.assertEqual(value, 10)
        self.assertLess(score, 0.6, "confidence should be the weak '1', not the '0'")

    def test_the_unlocked_map_survives_a_cell_that_will_not_read(self):
        """Occupancy must not depend on the badge -- the whole second fix.

        `is_cell_unlocked` is a blue-fraction test with a 0.66-0.85 vs ~0
        margin; the badge is a 6 px glyph.  Blinding the digit reader here
        stands in for the level-2 "1" no capture holds yet.
        """
        frame = _load(REFERENCE)
        original = gag_reader.read_cell_count
        gag_reader.read_cell_count = lambda f, row, level: (
            original(f, row, level) if level < 3 else (None, 0.0))
        try:
            stock = gag_reader.read_gag_stock_from_frame(frame)
        finally:
            gag_reader.read_cell_count = original
        for track in (THROW, SQUIRT):
            with self.subTest(track=track):
                self.assertEqual(stock.unlocked[track], (1, 2, 3))
                self.assertNotIn(3, stock.counts[track])
                self.assertEqual(stock.stock_level_for(track), 3)
                self.assertFalse(stock.is_track_low(track))
        self.assertEqual(stock.describe(), "T3:? S3:?")
        self.assertEqual(stock.unread_tracks, [THROW, SQUIRT])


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

    CAPTURE = TEN_GAGS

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

    def test_both_tens_read(self):
        """SQUIRT's 10 used to abstain at 0.30; since the mask fix both read.

        Worth asserting on the value and not merely on "nothing wrong came
        back": a track that abstains is UNKNOWN, and an unknown track cannot be
        low, so an abstention here is the same silent GO that let a zero-gag
        toon out of the playground.
        """
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            value, score = gag_reader.read_cell_count(self.frame, row, 1)
            with self.subTest(track=track):
                self.assertEqual(value, 10)
                self.assertGreaterEqual(score, gag_reader.MIN_DIGIT_CONFIDENCE)

    def test_this_toon_is_not_sent_to_the_gag_shop(self):
        from ttbot.tasks import preflight
        stock = gag_reader.read_gag_stock_from_frame(self.frame)
        option = type("O", (), {"runnable": True, "destination": None})()
        laff = type("L", (), {"current": 42, "maximum": 45})()
        result = preflight.evaluate(option=option, laff=laff, gags=stock)
        self.assertEqual(result.verdict, preflight.GO, result.reason)

    def test_the_rule_judges_it_on_level_one(self):
        stock = gag_reader.read_gag_stock_from_frame(self.frame)
        self.assertEqual(stock.stock_level_for(THROW), 1)
        self.assertFalse(stock.is_track_low(THROW))


class EmptyBagTests(unittest.TestCase):
    """``gag_page_no_gags.png`` -- the same new toon, now spent: 0 and 0.

    The live failure of 2026-07-29, and the mirror image of the capture above:
    the sticky note says "0 / 20" and both attack tracks show a level-1 badge
    reading zero, so this toon must be sent to the gag shop.  It was not.

    One cell is the whole story.  THROW's zero matched at 0.49 and SQUIRT's --
    the same glyph, one row down -- at 0.37, under the 0.46 floor.  SQUIRT then
    had nothing readable in it, and `GagStock` treats an unread track as
    UNKNOWN rather than empty (deliberately: see the module docstrings).  An
    unknown track is never LOW, ``sufficient`` needs BOTH tracks low, so a bag
    with nothing in it reported fine and the START gate said GO.

    The cause was the mask, not the glyph: the badge digit is pale blue on the
    cell's blue tile, so `DIGIT_MAX_SAT` -- not value -- is what isolates it,
    and at 90 it kept only the stroke cores.
    """

    CAPTURE = NO_GAGS

    def setUp(self):
        if not self.CAPTURE.is_file():
            self.skipTest(f"missing reference capture: {self.CAPTURE}")
        self.frame = _load(self.CAPTURE)
        self.stock = gag_reader.read_gag_stock_from_frame(self.frame)

    def test_only_level_one_is_unlocked(self):
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            self.assertTrue(gag_reader.is_cell_unlocked(self.frame, row, 1))
            for level in range(2, 8):
                with self.subTest(track=track, level=level):
                    self.assertFalse(
                        gag_reader.is_cell_unlocked(self.frame, row, level))

    def test_both_zeros_read(self):
        """Neither track may be silent -- silence is what caused the bug."""
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            value, score = gag_reader.read_cell_count(self.frame, row, 1)
            with self.subTest(track=track):
                self.assertEqual(value, 0)
                self.assertGreaterEqual(score, gag_reader.MIN_DIGIT_CONFIDENCE)

    def test_both_attack_tracks_read_and_are_low(self):
        self.assertEqual(self.stock.unread_tracks, [])
        self.assertEqual(set(self.stock.low_tracks), {THROW, SQUIRT})
        self.assertFalse(self.stock.sufficient)

    def test_the_rule_judges_it_on_level_one(self):
        for track in (THROW, SQUIRT):
            self.assertEqual(self.stock.stock_level_for(track), 1)

    def test_the_preflight_sends_this_toon_to_the_gag_shop(self):
        """The end of the chain, and the thing the user actually saw fail."""
        from ttbot.tasks import preflight
        option = type("O", (), {"runnable": True, "destination": None})()
        laff = type("L", (), {"current": 42, "maximum": 45})()
        result = preflight.evaluate(option=option, laff=laff, gags=self.stock)
        self.assertEqual(result.verdict, preflight.GAG_SHOP, result.reason)


class FreshlyUnlockedLevelTests(unittest.TestCase):
    """``gag_page_level2_unlocked.png`` -- level 2 open, holding ONE of each.

    The third live report of 2026-07-29, and the one that showed the aspect
    rule was needed.  THROW 1/2 = 7/1, SQUIRT 1/2 = 7/1, sticky note 16/20.

    Two identical level-2 "1"s, and the template matcher scored them 0.51 and
    0.44 against a 0.46 floor: THROW's read, SQUIRT's did not, the dashboard
    said ``T2:1 S2:?``, and with SQUIRT undecided the LOW check could not fire
    (it needs BOTH tracks).  The toon went to the task on two gags.

    That spread is the matcher having no opinion about a featureless bar, not
    the digit being unclear -- so the aspect ratio decides now and the template
    only corroborates (`NARROW_GLYPH_ASPECT`, `MIN_BAR_CONFIDENCE`).
    """

    CAPTURE = LEVEL_2

    def setUp(self):
        if not self.CAPTURE.is_file():
            self.skipTest(f"missing reference capture: {self.CAPTURE}")
        self.frame = _load(self.CAPTURE)
        self.stock = gag_reader.read_gag_stock_from_frame(self.frame)

    def test_levels_one_and_two_are_unlocked_and_nothing_above(self):
        for track in (THROW, SQUIRT):
            with self.subTest(track=track):
                self.assertEqual(self.stock.unlocked[track], (1, 2))

    def test_both_level_two_ones_read(self):
        """The regression, at the cell.  Neither track may be silent."""
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            value, score = gag_reader.read_cell_count(self.frame, row, 2)
            with self.subTest(track=track):
                self.assertEqual(value, 1)
                self.assertGreaterEqual(score, gag_reader.MIN_BAR_CONFIDENCE)

    def test_the_squirt_one_still_scores_under_the_general_floor(self):
        """Guard the reason the bar floor exists, not just its effect.

        If a matcher change lifts this above `MIN_DIGIT_CONFIDENCE` the special
        case has stopped doing anything and can go -- but it should be a
        deliberate removal, not a silent one.
        """
        glyphs = _badge_glyphs(self.frame, gag_reader.TRACK_ROWS.index(SQUIRT), 2)
        self.assertEqual(len(glyphs), 1)
        from ttbot.perception.laff_reader import _Atlas
        _char, score = _Atlas.get().match_digit(glyphs[0])
        self.assertLess(score, gag_reader.MIN_DIGIT_CONFIDENCE)

    def test_the_rule_judges_this_toon_on_level_two(self):
        for track in (THROW, SQUIRT):
            self.assertEqual(self.stock.stock_level_for(track), 2)
        self.assertEqual(self.stock.describe(), "T2:1 S2:1")
        self.assertEqual(self.stock.unread_tracks, [])

    def test_the_preflight_sends_this_toon_to_the_gag_shop(self):
        from ttbot.tasks import preflight
        option = type("O", (), {"runnable": True, "destination": None})()
        laff = type("L", (), {"current": 42, "maximum": 45})()
        result = preflight.evaluate(option=option, laff=laff, gags=self.stock)
        self.assertEqual(result.verdict, preflight.GAG_SHOP, result.reason)
        self.assertEqual(result.warnings, [])


class NearTieAbstainsTests(unittest.TestCase):
    """``gag_page_level3_no_gags.png`` -- levels 1-3 unlocked, every count 0.

    FM-50 (2026-08-03, user report): THROW level 3 read **6** while SQUIRT
    level 3 -- the identical on-screen zero one row down -- read 0.  The two
    badge windows sit one row-pitch apart, so their sub-pixel phase differs
    and the anti-aliased skirt crosses the saturation mask differently; at
    ~6x8 px the rendered "0", "6" and "9" are the same ring give or take a
    pixel, and the IoU argmax flipped on that phase alone: 6:0.650 over
    9:0.643 over 0:0.634 in one cell, 0:0.594 over 9:0.584 in the other.
    One wrong, one lucky, both coin flips -- and the wrong 6 is not "low",
    so a toon with 0/25 gags passed the START gate silently.

    The fix is `MIN_DIGIT_MARGIN`: a win by hundredths is rasterisation
    phase, not evidence, so BOTH level-3 cells now abstain -- which lands the
    tracks in ``unread_tracks``, the loud FM-35 degradation preflight warns
    about, where the wrong count was silent everywhere.  Measured over all 28
    known glyphs on the six captures: every correct read wins by >= 0.042,
    these two by 0.007 and 0.010.
    """

    CAPTURE = _REF_DIR / "gag_page_level3_no_gags.png"

    def setUp(self):
        if not self.CAPTURE.is_file():
            self.skipTest(f"missing reference capture: {self.CAPTURE}")
        self.frame = _load(self.CAPTURE)
        self.stock = gag_reader.read_gag_stock_from_frame(self.frame)

    def test_levels_one_to_three_are_unlocked(self):
        for track in (THROW, SQUIRT):
            with self.subTest(track=track):
                self.assertEqual(self.stock.unlocked[track], (1, 2, 3))

    def test_levels_one_and_two_read_zero(self):
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            for level in (1, 2):
                value, score = gag_reader.read_cell_count(
                    self.frame, row, level)
                with self.subTest(track=track, level=level):
                    self.assertEqual(value, 0)
                    self.assertGreaterEqual(
                        score, gag_reader.MIN_DIGIT_CONFIDENCE)

    def test_the_level_three_coin_flips_abstain(self):
        """The regression: THROW L3 must never read 6 again.

        Both cells abstain rather than one reading right by luck -- the
        SQUIRT zero won its argmax by 0.010, the same coin flip landing
        heads, and a rule that only killed the wrong one would be fitting
        the noise.
        """
        for track in (THROW, SQUIRT):
            row = gag_reader.TRACK_ROWS.index(track)
            value, _score = gag_reader.read_cell_count(self.frame, row, 3)
            with self.subTest(track=track):
                self.assertIsNone(value)

    def test_the_abstention_is_loud_not_silent(self):
        """The deciding cells are unread, so preflight WARNS (FM-35)."""
        self.assertEqual(self.stock.unread_tracks, [THROW, SQUIRT])
        self.assertEqual(self.stock.describe(), "T3:? S3:?")
        from ttbot.tasks import preflight
        option = type("O", (), {"runnable": True, "destination": None})()
        laff = type("L", (), {"current": 26, "maximum": 26})()
        result = preflight.evaluate(option=option, laff=laff, gags=self.stock)
        self.assertTrue(
            any("did not read" in w for w in result.warnings), result.warnings
        )

    def test_every_other_golden_still_reads(self):
        """The margin floor must cost nothing on the known-correct corpus.

        Worst correct winning margin measured 0.042 (the schticker capture's
        SQUIRT L3 "5" over "8"); the floor is 0.025.  If a template or mask
        change compresses that gap, this is the test that says so before a
        live toon does.
        """
        for capture, (throw, squirt, _total) in GOLDENS.items():
            if not capture.is_file():
                continue
            frame = _load(capture)
            for track, truth in ((THROW, throw), (SQUIRT, squirt)):
                row = gag_reader.TRACK_ROWS.index(track)
                for level, want in truth.items():
                    value, _ = gag_reader.read_cell_count(frame, row, level)
                    with self.subTest(capture=capture.name, track=track,
                                      level=level):
                        self.assertEqual(value, want)


if __name__ == "__main__":
    unittest.main()
