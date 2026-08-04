"""Golden tests for `fishing_vision` against the reference fishing captures.

Every number in :data:`GROUND_TRUTH` was hand-read off the capture at 4-12x
zoom before the reader was written; the fish rows were hand-checked one blob at
a time against contrast-stretched overlays of the pond.  They are the tests'
truth, not the reader's output, which is the only way a golden test is worth
anything.

Two halves, and the second is the one that matters:

* the **positive** half asserts the readers get the eight dock captures right;
* the **negative** half runs them over every other capture in ``reference_ui``
  -- streets, Shticker book pages, the Settings panel, the gag shop, NPC task
  panels, dialogue balloons -- because for this module a false positive is the
  expensive failure.  A cast at a phantom fish costs a jellybean; a phantom
  "Sell All" click is a click somewhere unknown; a jar balance read wrong is
  money spent that cannot be got back.
"""

import unittest
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().parent / "reference_ui"
FISHING = REF / "fishing"

_HAVE_CV = True
try:
    import cv2 as cv
except Exception:                                        # pragma: no cover
    _HAVE_CV = False

if _HAVE_CV:
    import fishing_vision as fv


needs_refs = unittest.skipUnless(
    _HAVE_CV and FISHING.is_dir(), "reference captures / cv2 unavailable")


def _load(path: Path):
    frame = cv.imread(str(path))
    if frame is None:
        raise unittest.SkipTest(f"missing reference capture: {path}")
    return frame


# ---------------------------------------------------------------------------
# Hand-read ground truth
# ---------------------------------------------------------------------------

# name -> dict:
#   cast    : is the RED Cast disc drawn (False on the three mid-drag frames,
#             where the button renders green)
#   bucket  : the plaque's (caught, capacity)
#   jar     : the jellybean balance
#   fish    : every shadow visible in open water, as (x, y) centres
#   card    : the catch card's blue tick, if the card is up
#   sell    : the fisherman's Sell All tick, if the panel is up
GROUND_TRUTH = {
    "ui": dict(cast=True, bucket=(0, 20), jar=50,
               fish=[(599, 139)], card=None, sell=None),
    "arrow0": dict(cast=False, bucket=(0, 20), jar=50,
                   fish=[(612, 180)], card=None, sell=None),
    "point0": dict(cast=True, bucket=(0, 20), jar=49,
                   fish=[(629, 282)], card=None, sell=None),
    "arrow1": dict(cast=False, bucket=(1, 20), jar=49,
                   fish=[(243, 210)], card=None, sell=None),
    "point1": dict(cast=True, bucket=(1, 20), jar=48,
                   fish=[(243, 211), (583, 202)], card=None, sell=None),
    "arrow2": dict(cast=False, bucket=(2, 20), jar=47,
                   fish=[(365, 220), (374, 61)], card=None, sell=None),
    "caught": dict(cast=True, bucket=(2, 20), jar=47,
                   fish=[], card=(482, 265), sell=None),
    "point2": dict(cast=True, bucket=(3, 20), jar=46,
                   fish=[(367, 223), (509, 136)], card=None, sell=None),
    "fisherman_dialogue": dict(cast=False, bucket=None, jar=None,
                               fish=[], card=None, sell=(579, 474)),
}

# The Cast disc, hand-measured on the six captures that draw it.
CAST_CENTER = (400, 440)
CAST_TOLERANCE = 3

# Fish centres are hand-read to about half a shadow's width.
FISH_TOLERANCE = 10
CLICK_TOLERANCE = 6

# Every other capture the repo ships. None of them is a fishing dock, and
# nothing here may read anything off them.
NEGATIVES = sorted([p for p in REF.glob("*.png")]
                   + [p for p in (REF / "indoor_ui").glob("*.png")]) \
    if REF.is_dir() else []


@needs_refs
class CastButtonTests(unittest.TestCase):
    """`ui_present` is a POSITIVE match on the red disc, and nothing else."""

    def test_the_disc_is_found_where_it_was_measured(self) -> None:
        for name, truth in GROUND_TRUTH.items():
            if not truth["cast"]:
                continue
            with self.subTest(name):
                found = fv.detect_cast_button(_load(FISHING / f"{name}.png"))
                self.assertIsNotNone(found)
                self.assertLessEqual(abs(found[0] - CAST_CENTER[0]),
                                     CAST_TOLERANCE)
                self.assertLessEqual(abs(found[1] - CAST_CENTER[1]),
                                     CAST_TOLERANCE)

    def test_a_mid_drag_frame_has_no_red_disc(self) -> None:
        """The button renders GREEN while the mouse is held; documented."""
        for name in ("arrow0", "arrow1", "arrow2"):
            with self.subTest(name):
                self.assertIsNone(
                    fv.detect_cast_button(_load(FISHING / f"{name}.png")))

    def test_the_catch_card_does_not_hide_the_disc(self) -> None:
        reading = fv.read_fishing(_load(FISHING / "caught.png"))
        self.assertTrue(reading.ui_present)

    def test_the_sell_panel_is_not_the_fishing_ui(self) -> None:
        frame = _load(FISHING / "fisherman_dialogue.png")
        self.assertFalse(fv.read_fishing(frame).ui_present)

    def test_no_disc_anywhere_off_the_dock(self) -> None:
        for path in NEGATIVES:
            with self.subTest(path.name):
                self.assertIsNone(fv.detect_cast_button(_load(path)))


@needs_refs
class FishTests(unittest.TestCase):
    """Shadows in open water, and nothing that merely looks dark."""

    def test_every_hand_read_shadow_is_found(self) -> None:
        for name, truth in GROUND_TRUTH.items():
            expected = truth["fish"]
            with self.subTest(name):
                found = fv.find_fish(_load(FISHING / f"{name}.png"))
                self.assertEqual(len(found), len(expected),
                                 f"{name}: {[b.center for b in found]}")
                for want in expected:
                    match = [b for b in found
                             if abs(b.center[0] - want[0]) <= FISH_TOLERANCE
                             and abs(b.center[1] - want[1]) <= FISH_TOLERANCE]
                    self.assertEqual(len(match), 1,
                                     f"{name}: no blob near {want} in "
                                     f"{[b.center for b in found]}")

    def test_the_catch_card_hides_the_pond_rather_than_faking_a_fish(self) -> None:
        """The card's own drop shadow is 205x44 at aspect 4.15 -- not a fish."""
        self.assertEqual(fv.find_fish(_load(FISHING / "caught.png")), ())

    def test_fish_come_back_largest_first(self) -> None:
        found = fv.find_fish(_load(FISHING / "point2.png"))
        self.assertEqual([int(b.area) for b in found],
                         sorted((int(b.area) for b in found), reverse=True))

    def test_no_fish_on_dry_land(self) -> None:
        """`read_fishing` gates the pond search on the Cast disc.

        Ungated, the shape filters find a spurious shadow on 8 of the 23
        non-fishing captures -- the gag pages' cream panels and the Shticker
        book's teal chrome -- which is precisely why the gate is there.
        """
        for path in NEGATIVES:
            with self.subTest(path.name):
                self.assertEqual(fv.read_fishing(_load(path)).fish, ())

    def test_a_blobs_geometry_is_self_consistent(self) -> None:
        for b in fv.find_fish(_load(FISHING / "point1.png")):
            x, y, w, h = b.bbox
            self.assertTrue(x <= b.center[0] <= x + w)
            self.assertTrue(y <= b.center[1] <= y + h)
            self.assertLessEqual(b.area, w * h)


@needs_refs
class BucketTests(unittest.TestCase):
    """The "N/M" plaque: Impress BT, matched a glyph at a time."""

    def test_every_capture_reads_its_hand_read_value(self) -> None:
        for name, truth in GROUND_TRUTH.items():
            with self.subTest(name):
                self.assertEqual(fv.read_bucket(_load(FISHING / f"{name}.png")),
                                 truth["bucket"])

    def test_a_mid_drag_frame_still_reads_the_plaque(self) -> None:
        """The counters are deliberately NOT gated on the Cast disc."""
        self.assertEqual(fv.read_fishing(_load(FISHING / "arrow2.png")).bucket,
                         (2, 20))

    def test_nothing_off_the_dock_reads_as_a_plaque(self) -> None:
        for path in NEGATIVES:
            with self.subTest(path.name):
                self.assertIsNone(fv.read_bucket(_load(path)))


@needs_refs
class JarTests(unittest.TestCase):
    """The jellybean balance: the money font, harvested from the captures."""

    def test_every_capture_reads_its_hand_read_balance(self) -> None:
        for name, truth in GROUND_TRUTH.items():
            with self.subTest(name):
                self.assertEqual(fv.read_jar(_load(FISHING / f"{name}.png")),
                                 truth["jar"])

    def test_the_balance_drops_by_one_across_each_cast(self) -> None:
        """A cast costs a jellybean; this is what pairs arrowN with pointN."""
        for tag in ("0", "1", "2"):
            with self.subTest(tag):
                before = fv.read_jar(_load(FISHING / f"arrow{tag}.png"))
                after = fv.read_jar(_load(FISHING / f"point{tag}.png"))
                self.assertEqual(before - after, 1)

    def test_the_atlas_has_the_digits_the_captures_show_and_no_others(self) -> None:
        """0, 4, 5, 6, 7, 8, 9 -- and no 1, 2 or 3, because no capture has one.

        This is not a wish, it is the reason `read_jar` abstains on roughly two
        balances in five.  A capture with a 1, a 2 or a 3 in the jellybean
        count is what closes it; when one arrives this test changes with the
        atlas.
        """
        atlas = fv._MoneyAtlas.get()
        self.assertEqual(sorted(atlas.templates), list("0456789"))

    def test_the_shop_jar_cross_validates_the_fishing_one(self) -> None:
        """The gag shop's "40" is the same font in another scene and size.

        It is the only independent check the money atlas has: its "0" template
        is harvested from ``ui.png``'s 50 at 20x24 px and its "4" from
        ``point0.png``'s 49 at 21x24, while the shop draws them at 26x28 and
        23x29 over a different background.  Measured: the shop's glyphs score
        0.79 and 0.88 against the right templates, and 0.59 and 0.52 against
        the best wrong one -- which is where :data:`MIN_MONEY_IOU` (0.70) and
        :data:`MIN_MONEY_MARGIN` (0.12) come from.

        This is deliberately NOT ``read_jar`` on that capture: the shop's jar
        sits somewhere else on screen and this module owns the fishing dock's
        geometry, not the shop's.
        """
        frame = _load(REF / "indoor_ui" / "gag_selection_ui.png")
        crop = frame[int(195 / 600 * frame.shape[0]):
                     int(250 / 600 * frame.shape[0]),
                     int(70 / 800 * frame.shape[1]):
                     int(150 / 800 * frame.shape[1])]
        glyphs = fv._counter_glyphs(crop, fv.JAR_MIN_BLOB, fv.JAR_HEIGHT_RATIO)
        self.assertEqual(len(glyphs), 2)
        atlas = fv._MoneyAtlas.get()
        for (mask, _bbox), want in zip(glyphs, "40"):
            ch, score, margin = fv._best_two(mask, atlas.templates)
            self.assertEqual(ch, want)
            self.assertGreaterEqual(score, fv.MIN_MONEY_IOU)
            self.assertGreaterEqual(margin, fv.MIN_MONEY_MARGIN)

    def test_nothing_off_the_dock_reads_as_a_balance(self) -> None:
        for path in NEGATIVES:
            if path.name == "gag_selection_ui.png":
                continue          # a real jar, checked above
            with self.subTest(path.name):
                self.assertIsNone(fv.read_jar(_load(path)))


@needs_refs
class PanelTests(unittest.TestCase):
    """The catch card and the fisherman's sell panel."""

    def test_the_catch_card_is_found_only_on_the_catch_capture(self) -> None:
        for name, truth in GROUND_TRUTH.items():
            with self.subTest(name):
                found = fv.detect_catch_card(_load(FISHING / f"{name}.png"))
                if truth["card"] is None:
                    self.assertIsNone(found)
                else:
                    self.assertIsNotNone(found)
                    self.assertLessEqual(abs(found[0] - truth["card"][0]),
                                         CLICK_TOLERANCE)
                    self.assertLessEqual(abs(found[1] - truth["card"][1]),
                                         CLICK_TOLERANCE)

    def test_the_sell_panel_is_found_only_in_the_playground(self) -> None:
        for name, truth in GROUND_TRUTH.items():
            with self.subTest(name):
                found = fv.detect_sell_dialogue(_load(FISHING / f"{name}.png"))
                if truth["sell"] is None:
                    self.assertIsNone(found)
                else:
                    self.assertIsNotNone(found)
                    self.assertLessEqual(abs(found[0] - truth["sell"][0]),
                                         CLICK_TOLERANCE)
                    self.assertLessEqual(abs(found[1] - truth["sell"][1]),
                                         CLICK_TOLERANCE)

    def test_the_sell_panels_own_fish_card_is_not_a_catch_card(self) -> None:
        """It carries the same border and the same tick; the panel wins."""
        frame = _load(FISHING / "fisherman_dialogue.png")
        self.assertIsNotNone(fv.detect_sell_dialogue(frame))
        self.assertIsNone(fv.detect_catch_card(frame))

    def test_the_settings_page_is_not_a_sell_panel(self) -> None:
        """Same size, same cream, no green border. FM-43's leftover panel."""
        frame = _load(REF / "settings_page.png")
        self.assertIsNone(fv.detect_sell_dialogue(frame))
        self.assertIsNone(fv.detect_catch_card(frame))

    def test_a_toontasks_poster_is_not_a_catch_card(self) -> None:
        """Cream, and 240x171 -- landscape where a catch card is portrait."""
        frame = _load(REF / "ttr-screenshot-Mon-Aug-03-18-18-08-2026-91675.png")
        self.assertIsNone(fv.detect_catch_card(frame))

    def test_no_panel_anywhere_else(self) -> None:
        for path in NEGATIVES:
            with self.subTest(path.name):
                frame = _load(path)
                self.assertIsNone(fv.detect_catch_card(frame))
                self.assertIsNone(fv.detect_sell_dialogue(frame))


@needs_refs
class ReadingTests(unittest.TestCase):
    """The one call the consumer makes."""

    def test_the_exit_x_lands_on_the_red_button(self) -> None:
        """Measured at (751.1, 566.8), identical on all eight dock captures."""
        for name in GROUND_TRUTH:
            with self.subTest(name):
                frame = _load(FISHING / f"{name}.png")
                self.assertEqual(fv.read_fishing(frame).exit_point, (751, 567))

    def test_the_exit_x_scales_with_the_frame(self) -> None:
        frame = _load(FISHING / "ui.png")
        big = cv.resize(frame, (1600, 1200), interpolation=cv.INTER_NEAREST)
        x, y = fv.exit_point(big)
        self.assertAlmostEqual(x / 1600, 751 / 800, places=2)
        self.assertAlmostEqual(y / 1200, 567 / 600, places=2)

    def test_every_channel_at_once(self) -> None:
        for name, truth in GROUND_TRUTH.items():
            with self.subTest(name):
                r = fv.read_fishing(_load(FISHING / f"{name}.png"))
                self.assertEqual(r.ui_present, truth["cast"])
                self.assertEqual(r.bucket, truth["bucket"])
                self.assertEqual(r.jar, truth["jar"])
                self.assertEqual(r.catch_card is None, truth["card"] is None)
                self.assertEqual(r.sell_dialogue is None, truth["sell"] is None)
                if truth["cast"]:
                    self.assertEqual(len(r.fish), len(truth["fish"]))
                    self.assertIsNotNone(r.cast_center)
                else:
                    self.assertIsNone(r.cast_center)

    def test_a_junk_frame_is_refused_rather_than_read(self) -> None:
        with self.assertRaises(ValueError):
            fv.read_fishing(None)

    def test_a_tiny_frame_reads_empty_instead_of_exploding(self) -> None:
        tiny = np.zeros((10, 12, 3), np.uint8)
        reading = fv.read_fishing(tiny)
        self.assertFalse(reading.ui_present)
        self.assertEqual(reading.fish, ())
        self.assertIsNone(reading.bucket)
        self.assertIsNone(reading.jar)

    def test_the_whole_reader_scales_to_another_resolution(self) -> None:
        """Every threshold is a fraction, so the game at 1600x1200 still reads.

        The reference captures are all 800x600 and the live window need not
        be, so this is the only check there is that nothing was calibrated in
        raw pixels by accident.
        """
        frame = _load(FISHING / "point1.png")
        big = cv.resize(frame, (1600, 1200), interpolation=cv.INTER_CUBIC)
        reading = fv.read_fishing(big)
        self.assertTrue(reading.ui_present)
        self.assertEqual(reading.bucket, (1, 20))
        self.assertEqual(reading.jar, 48)
        self.assertEqual(len(reading.fish), 2)
        for want in GROUND_TRUTH["point1"]["fish"]:
            match = [b for b in reading.fish
                     if abs(b.center[0] - 2 * want[0]) <= 2 * FISH_TOLERANCE
                     and abs(b.center[1] - 2 * want[1]) <= 2 * FISH_TOLERANCE]
            self.assertEqual(len(match), 1,
                             f"no blob near {want} doubled in "
                             f"{[b.center for b in reading.fish]}")


if __name__ == "__main__":                               # pragma: no cover
    unittest.main()
