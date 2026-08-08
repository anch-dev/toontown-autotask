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

from ttbot.paths import REFERENCE_UI
from pathlib import Path

import numpy as np

REF = REFERENCE_UI
FISHING = REF / "fishing"

_HAVE_CV = True
try:
    import cv2 as cv
except Exception:                                        # pragma: no cover
    _HAVE_CV = False

if _HAVE_CV:
    from ttbot.fishing import fishing_vision as fv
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

    def test_the_pale_cast_animation_disc_is_still_the_disc(self) -> None:
        """FM-56: mid-cast the disc is DESATURATED, not gone.

        Two live captures from different sessions.  `ui_present` is this one
        widget, so calling the pale state absent ended a bucket and walked the
        toon off a dock it was still pinned to.
        """
        for name in ("cast_pale", "cast_pale2"):
            with self.subTest(name):
                frame = _load(FISHING / f"{name}.png")
                found = fv.detect_cast_button(frame)
                self.assertIsNotNone(found)
                self.assertLessEqual(abs(found[0] - CAST_CENTER[0]),
                                     CAST_TOLERANCE)
                self.assertLessEqual(abs(found[1] - CAST_CENTER[1]),
                                     CAST_TOLERANCE)
                self.assertTrue(fv.read_fishing(frame).ui_present)

    def test_the_pale_disc_is_the_state_the_old_floor_refused(self) -> None:
        """The fixtures earn their keep only if they are genuinely PALE.

        Without this a later 'tidy-up' could raise CAST_MIN_SAT back over the
        pale band and the test above would still pass on some other red thing.
        Asserts the disc's own red pixels sit under the old floor of 140 and
        over the new one -- the measured 82-114 band.
        """
        for name in ("cast_pale", "cast_pale2"):
            with self.subTest(name):
                frame = _load(FISHING / f"{name}.png")
                hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
                cx, cy = CAST_CENTER
                box = hsv[cy - 14:cy + 15, cx - 14:cx + 15].reshape(-1, 3)
                red = box[(box[:, 0] <= fv.CAST_HUE_LOW)
                          | (box[:, 0] >= fv.CAST_HUE_HIGH)]
                self.assertGreater(len(red), 200)
                self.assertLess(float(np.median(red[:, 1])), 140.0)
                self.assertGreaterEqual(float(np.median(red[:, 1])),
                                        fv.CAST_MIN_SAT)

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

    def test_a_dialogues_own_red_button_is_not_the_cast_disc(self) -> None:
        """FM-56: what pays for admitting the pale disc.

        Both cream dialogues that can cover the dock draw a red close button
        of the disc's size and roundness, and no saturation floor separates
        them from a pale disc -- the notice's appears at 115 and the sell
        panel's at 110, both ABOVE the 90 the pale disc needs.  Position is
        the discriminator: these sit inside the dialogue that drew them.
        """
        for name in ("bucket_full", "fisherman_dialogue"):
            with self.subTest(name):
                frame = _load(FISHING / f"{name}.png")
                self.assertIsNone(fv.detect_cast_button(frame))
                self.assertFalse(fv.read_fishing(frame).ui_present)

    def test_a_red_toon_does_not_become_the_cast_button(self) -> None:
        """The bug that made three live fishing sessions cast at nothing.

        ``cast_red_toon.png`` is a recorded dock frame (a recorder JPEG, so it
        is softer than the other captures) of a toon with salmon arms and
        shoes: the arm crossing the disc merges with it into one blob the shape
        gates reject, and the SHOE at (380, 500) is round, solid, the right
        size and -- under the band this capture retired -- inside the search
        band, so it won.  Every cast then pressed the toon's foot.  Both halves
        of the fix are asserted here: the disc is FOUND (the strict saturation
        pass severs the merge) and the shoe is not what is reported.
        """
        frame = _load(FISHING / "cast_red_toon.png")
        found = fv.detect_cast_button(frame)
        self.assertIsNotNone(found)
        self.assertLessEqual(abs(found[0] - CAST_CENTER[0]), CAST_TOLERANCE)
        self.assertLessEqual(abs(found[1] - CAST_CENTER[1]), CAST_TOLERANCE)
        self.assertTrue(fv.read_fishing(frame).ui_present)

    def test_the_disc_is_GOLD_while_the_line_is_in_the_water(self) -> None:
        """The fourth disc state, and the one that lasts longest.

        ``cast_line_out.png`` is a live frame from the middle of a real cast:
        the lure is in the pond, the rod is up, and the disc in its usual place
        is a solid gold ball.  Refusing it makes ``ui_present`` False about
        three seconds after EVERY cast, which is under the session's absence
        grace -- so the bucket ends and the toon walks off the dock with a fish
        already on the line, blind, because the catch card that follows covers
        the coordinate panel.  That is what this frame was captured from.
        """
        frame = _load(FISHING / "cast_line_out.png")
        found = fv.detect_cast_button(frame)
        self.assertIsNotNone(found)
        self.assertLessEqual(abs(found[0] - CAST_CENTER[0]), CAST_TOLERANCE)
        self.assertLessEqual(abs(found[1] - CAST_CENTER[1]), CAST_TOLERANCE)
        self.assertTrue(fv.read_fishing(frame).ui_present)

        # ...and it really is gold, so nothing here can pass on a red disc.
        hsv = fv._hsv(frame)
        cx, cy = CAST_CENTER
        box = hsv[cy - 10:cy + 11, cx - 10:cx + 11].reshape(-1, 3)
        lit = box[(box[:, 1] >= fv.CAST_STRICT_SAT)]
        self.assertGreater(len(lit), 200)
        self.assertGreaterEqual(float(np.median(lit[:, 0])),
                                fv.CAST_GOLD_HUE[0])
        self.assertLessEqual(float(np.median(lit[:, 0])), fv.CAST_GOLD_HUE[1])

    def test_the_toons_shoe_is_outside_the_search_band(self) -> None:
        """The band is the half of the fix a saturation ladder cannot make.

        The disc has been measured at (400, 440) on three sessions with three
        toons and never anywhere else, so the band exists to tolerate a frame
        of a different SIZE, not a candidate 60 px down the toon's leg.
        """
        x0, y0, x1, y1 = fv._box(np.zeros((600, 800, 3), np.uint8),
                                 fv.CAST_SEARCH_FRAC)
        self.assertTrue(x0 < CAST_CENTER[0] < x1 and y0 < CAST_CENTER[1] < y1)
        self.assertFalse(y0 <= 500 <= y1)          # the shoe

    def test_the_strict_pass_is_a_ladder_and_not_a_new_floor(self) -> None:
        """FM-56 again: the pale disc must survive the strict-first pass.

        A later tidy-up that collapsed the ladder into one floor at
        CAST_STRICT_SAT would pass every other test in this class and lose the
        cast-animation state, which is what ended a bucket mid-dock.
        """
        self.assertGreater(fv.CAST_STRICT_SAT, fv.CAST_MIN_SAT)
        for name in ("cast_pale", "cast_pale2"):
            with self.subTest(name):
                frame = _load(FISHING / f"{name}.png")
                hsv = fv._hsv(frame)
                cx, cy = CAST_CENTER
                box = hsv[cy - 10:cy + 11, cx - 10:cx + 11].reshape(-1, 3)
                red = box[(box[:, 0] <= fv.CAST_HUE_LOW)
                          | (box[:, 0] >= fv.CAST_HUE_HIGH)]
                # The pale disc could not be found by the strict pass at all.
                self.assertLess(float(np.median(red[:, 1])), fv.CAST_STRICT_SAT)
                self.assertIsNotNone(fv.detect_cast_button(frame))

    def test_the_veto_ignores_specks_rather_than_the_disc(self) -> None:
        """Only DIALOGUE-sized panels may veto.

        The panel mask finds dozens of 1-2 px specks on a plain dock frame;
        one of them landing on the disc must not cost the reading, which is
        what CAST_PANEL_MIN_AREA_FRAC is for.  The catch-card capture is the
        live proof: a real 194x248 panel is up and the disc still reads.
        """
        frame = _load(FISHING / "caught.png")
        self.assertIsNotNone(fv.detect_cast_button(frame))
        specks = [p for p in fv._panels(frame)
                  if p[2] * p[3] < fv.CAST_PANEL_MIN_AREA_FRAC * 800 * 600]
        self.assertGreater(len(specks), 5)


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

    # -- FM-53: the game's "your fish bucket is full" modal ----------------

    def test_the_bucket_full_notice_is_found_only_on_its_own_capture(self):
        for name in GROUND_TRUTH:
            with self.subTest(name):
                frame = _load(FISHING / f"{name}.png")
                self.assertIsNone(fv.detect_bucket_full(frame))
        found = fv.detect_bucket_full(_load(FISHING / "bucket_full.png"))
        self.assertIsNotNone(found)
        self.assertLessEqual(abs(found[0] - 399), CLICK_TOLERANCE)
        self.assertLessEqual(abs(found[1] - 385), CLICK_TOLERANCE)

    def test_the_notice_is_not_a_catch_card_and_not_a_sell_panel(self):
        """The three cream cards must never be read as one another."""
        frame = _load(FISHING / "bucket_full.png")
        self.assertIsNone(fv.detect_catch_card(frame))
        self.assertIsNone(fv.detect_sell_dialogue(frame))
        self.assertIsNone(fv.detect_cast_button(frame))
        self.assertFalse(fv.read_fishing(frame).ui_present)
        self.assertIsNotNone(fv.read_fishing(frame).bucket_full)

    def test_the_green_ring_keeps_its_measured_margin(self):
        """The one gate that separates the modal from a cream building wall.

        Measured 0.508-0.528 over 446 live frames against 0.073-0.418 for the
        negatives that clear every other gate; the threshold sits mid-gap.
        This fails if a mask change closes that margin (FM-53's first cut, at
        the shared 0.06, fired on 2015 of 74 465 recorded frames).
        """
        frame = _load(FISHING / "bucket_full.png")
        ring = fv._green_ring_fraction(frame, (249, 222, 303, 204))
        self.assertGreater(ring, fv.NOTICE_MIN_GREEN_RING + 0.04)
        self.assertGreater(fv.NOTICE_MIN_GREEN_RING, 0.418)

    def test_the_notice_needs_its_red_button_not_just_a_cream_slab(self):
        """No Exit button, no notice -- miss-safe, like `detect_book_icon`."""
        frame = _load(FISHING / "bucket_full.png").copy()
        # Paint over the Exit button; the card itself is untouched.
        frame[370:400, 385:415] = (255, 250, 235)
        self.assertIsNone(fv.detect_bucket_full(frame))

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
