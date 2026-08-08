"""The grey glyph matcher and the `v2` coordinate-detector profile.

Everything here is either a real recorded frame or a rendering of the game's
own font.  The point of the module under test is that a SYNTHESISED glyph and
a rasterised one differ in exactly the sub-pixel greys the shipped matcher
throws away, so a fixture that cannot show that is not evidence -- the three
`fmXX_*.png` frames are the ones that matter.
"""

from __future__ import annotations

import unittest

import cv2 as cv
import numpy as np

from ttbot.paths import REFERENCE_UI
from ttbot.perception.coordinate_detector import (
    COORD_DETECTOR_PROFILES,
    DECIMAL_ASPECT,
    DECIMAL_ASPECT_TOLERANT,
    DEFAULT_COORD_PROFILE,
    CoordinateDetector,
    detector_for_profile,
)
from ttbot.perception.glyph_matcher import GreyGlyphMatcher

FIXTURES = REFERENCE_UI / "coords"
CALIBRATED_ROI = (411, 78, 537, 175)
# recordings/20260806-122554-flight: the camera is closer, so the bubble is
# bigger and lower and the run had relocated its window onto it.
CLOSE_CAMERA_ROI = (406, 194, 561, 346)


def read(name: str, roi, detector):
    image = cv.imread(str(FIXTURES / name))
    if image is None:  # pragma: no cover - fixture missing is a setup fault
        raise AssertionError(f"missing fixture {name}")
    return detector.detect(image, roi)


class ProfileTests(unittest.TestCase):
    """The switch itself, and the two things that must NOT move with it."""

    def test_v3_is_the_default_profile(self) -> None:
        # v3 because the LOCATOR is: a tracked bubble is whatever size the
        # camera drew it, and v2's tolerances are all measured in the
        # calibrated window's 14 px of ink.
        self.assertEqual(DEFAULT_COORD_PROFILE, "v3")

    def test_shipped_still_reproduces_the_old_reader_exactly(self) -> None:
        detector = detector_for_profile("shipped")
        self.assertEqual(detector.matcher, "binary")
        self.assertEqual(detector.decimal_aspect, DECIMAL_ASPECT)
        self.assertFalse(detector.verify_row_keys)
        self.assertEqual(detector.minimum_score, 0.28)
        self.assertEqual(detector.minimum_margin, 0.015)

    def test_a_bare_detector_does_NOT_follow_the_default(self) -> None:
        # `indoor_ui.coordinate_panel_score` and the filter studio build one of
        # these for a question that is not "where is the toon", and both were
        # calibrated on the shipped numbers. A profile is a property of a RUN;
        # recalibrating someone else's detector from a flag it cannot see is
        # how one fix becomes two bugs.
        detector = CoordinateDetector()
        self.assertEqual(detector.matcher, "binary")
        self.assertEqual(detector.decimal_aspect, DECIMAL_ASPECT)
        self.assertFalse(detector.verify_row_keys)
        self.assertEqual(detector.minimum_score, 0.28)
        self.assertEqual(detector.minimum_margin, 0.015)

    def test_v2_moves_both_knobs(self) -> None:
        detector = detector_for_profile("v2")
        self.assertEqual(detector.matcher, "grey")
        self.assertEqual(detector.decimal_aspect, DECIMAL_ASPECT_TOLERANT)

    def test_the_two_knobs_are_independent(self) -> None:
        # tools/ab_coordinate_detector.py --isolate depends on this: a result
        # that cannot be attributed to one change is not a measurement.
        grey_only = CoordinateDetector(matcher="grey")
        self.assertEqual(grey_only.decimal_aspect, DECIMAL_ASPECT)
        anchor_only = CoordinateDetector(decimal_aspect=DECIMAL_ASPECT_TOLERANT)
        self.assertEqual(anchor_only.matcher, "binary")

    def test_an_unknown_profile_is_refused_by_name(self) -> None:
        with self.assertRaises(ValueError):
            detector_for_profile("greyish")
        with self.assertRaises(ValueError):
            CoordinateDetector(matcher="greyish")

    def test_profiles_are_the_cli_choices(self) -> None:
        self.assertEqual(sorted(COORD_DETECTOR_PROFILES), ["shipped", "v2", "v3"])

    def test_only_v3_measures_the_panel_in_its_own_pixels(self) -> None:
        self.assertFalse(detector_for_profile("shipped").scaled_geometry)
        self.assertFalse(detector_for_profile("v2").scaled_geometry)
        self.assertTrue(detector_for_profile("v3").scaled_geometry)
        self.assertFalse(CoordinateDetector().scaled_geometry)


class ReaderInstallsItsProfileTests(unittest.TestCase):
    """The run's reader must be the one the run ASKED for -- including the default.

    `CoordinateReader` used to swap the detector only when the profile differed
    from `DEFAULT_COORD_PROFILE`, which was harmless while the default matched
    what `CoordDetectorOCR` builds for itself and became a silent lie the
    moment the default moved: every default run would have read with the binary
    matcher while the flag, the manifest and the console all said `v2`.  Every
    test that names a profile explicitly still passes through that bug, so this
    is the one that has to name the DEFAULT.
    """

    def test_the_default_run_really_gets_v2(self) -> None:
        from ttbot.mission.street_runtime import CoordinateReader

        reader = CoordinateReader()
        self.assertEqual(reader.profile, DEFAULT_COORD_PROFILE)
        self.assertEqual(reader.filter.detector.matcher, "grey")
        self.assertTrue(reader.filter.detector.verify_row_keys)

    def test_asking_for_shipped_gets_the_old_reader(self) -> None:
        from ttbot.mission.street_runtime import CoordinateReader

        reader = CoordinateReader(profile="shipped")
        self.assertEqual(reader.filter.detector.matcher, "binary")
        self.assertFalse(reader.filter.detector.verify_row_keys)

    def test_the_reader_reads_the_live_fixture_by_default(self) -> None:
        # End to end through the seam: the frame from FM-76 whose x row the
        # shipped matcher refuses. A default reader must now return it.
        from ttbot.mission.street_runtime import CoordinateReader

        image = cv.imread(
            str(FIXTURES / "fm76_thin_margin_refuses_a_legible_row.png")
        )
        self.assertIsNotNone(image)
        _, result = CoordinateReader().read(image)
        self.assertEqual(result.coordinates.get("x"), -390.741)


class ThinMarginTests(unittest.TestCase):
    """FM-76: a plainly legible row refused on a 0.008 margin.

    `recordings/20260806-135008/rec_162986515.png` reads `(-390.741` in crisp
    15-px ink.  The shipped matcher names the `9` correctly and beats `0` by
    0.0082 against a floor of 0.015, so the whole x row is refused -- for 284
    consecutive ticks, until the run gave up mid-street and teleported to the
    playground.  The blend is why: 0/6/9 share an aspect, a fill and a hole
    count, so only the binary correlation separates them and it is diluted by
    weight 0.60.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.shipped = detector_for_profile("shipped")
        cls.v2 = detector_for_profile("v2")

    def test_the_shipped_reader_refuses_the_x_row(self) -> None:
        result = read(
            "fm76_thin_margin_refuses_a_legible_row.png",
            CALIBRATED_ROI,
            self.shipped,
        )
        self.assertEqual(result.lines[0], "")
        self.assertNotIn("x", result.coordinates)
        # The row is THERE -- structure found, value refused.  That is what
        # makes it invisible: the dashboard draws the glyph boxes and the
        # relocation search keeps the window, so nothing looks wrong.
        self.assertGreaterEqual(len(result.baselines), 4)

    def test_v2_reads_the_number_that_is_on_the_screen(self) -> None:
        result = read(
            "fm76_thin_margin_refuses_a_legible_row.png",
            CALIBRATED_ROI,
            self.v2,
        )
        self.assertEqual(
            result.coordinates,
            {"x": -390.741, "y": -81.770, "z": -0.475, "h": 181.657},
        )

    def test_v2_wins_that_glyph_by_a_wide_margin(self) -> None:
        result = read(
            "fm76_thin_margin_refuses_a_legible_row.png",
            CALIBRATED_ROI,
            self.v2,
        )
        # The glyph that cost the run: the `9` of `-390.741`, which the
        # shipped matcher won by 0.0082 against a 0.015 floor.
        # 0.0082 shipped, 0.0870 here -- ten times the separation on the
        # very glyph that had none.
        nine = next(g for g in result.glyphs if g.bbox[:2] == (446, 81))
        self.assertEqual(nine.character, "9")
        self.assertGreater(nine.margin, 0.05)
        # And nothing on this panel is a coin flip any more: the weakest
        # glyph (0.0466) clears the shipped 0.015 floor three times over.
        self.assertGreater(min(g.margin for g in result.glyphs), 0.04)

    def test_the_shipped_reader_also_reads_digits_WRONG(self) -> None:
        # Not only refusals.  This frame plainly reads `(-77.520 / 46.980`
        # and the shipped matcher publishes -77.620 and 48.980 -- two
        # confidently wrong digits, which no downstream check can catch
        # because both are physically plausible poses.
        result = read(
            "fm76_binary_reads_two_digits_wrong.png",
            CLOSE_CAMERA_ROI,
            self.shipped,
        )
        self.assertEqual(result.coordinates.get("x"), -77.620)
        self.assertEqual(result.coordinates.get("y"), 48.980)

    def test_v2_reads_that_frame_correctly(self) -> None:
        result = read(
            "fm76_binary_reads_two_digits_wrong.png",
            CLOSE_CAMERA_ROI,
            self.v2,
        )
        self.assertEqual(
            result.coordinates,
            {"x": -77.520, "y": 46.980, "z": -3.280, "h": 180.000},
        )


class DroppedRowTests(unittest.TestCase):
    """FM-77: a row whose decimal point rasterised 4x2 is DROPPED, not refused.

    `recordings/20260805-150731-flight/rec_81075765.jpg` reads
    `(-106.507 / -27.247 / -1.422) H: 200.519`.  The x row's dot came out 4 px
    wide by 2 tall -- aspect 2.0, outside the shipped band -- so the row never
    registered, and because rows are keyed top-down the shipped reader
    publishes `x = -27.247`, which is the Y value.  A complete, plausible,
    wrong pose: the worst outcome this module has.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.shipped = detector_for_profile("shipped")
        cls.v2 = detector_for_profile("v2")

    def test_the_shipped_reader_shifts_every_row_up_a_key(self) -> None:
        result = read(
            "fm77_dropped_row_shifts_keys.png", CALIBRATED_ROI, self.shipped
        )
        self.assertEqual(result.coordinates.get("x"), -27.247)
        self.assertEqual(result.coordinates.get("y"), -1.422)
        self.assertNotIn("h", result.coordinates)

    def test_the_tolerant_anchor_alone_fixes_it(self) -> None:
        # Attributed deliberately to the ANCHOR and not to the grey matcher:
        # the shipped glyph matcher reads every digit on this frame correctly
        # once the row is registered at all.
        detector = CoordinateDetector(decimal_aspect=DECIMAL_ASPECT_TOLERANT)
        result = read(
            "fm77_dropped_row_shifts_keys.png", CALIBRATED_ROI, detector
        )
        self.assertEqual(result.coordinates.get("x"), -106.507)
        self.assertEqual(result.coordinates.get("y"), -27.247)

    def test_v2_reads_the_whole_panel(self) -> None:
        result = read("fm77_dropped_row_shifts_keys.png", CALIBRATED_ROI, self.v2)
        self.assertEqual(
            result.coordinates,
            {"x": -106.507, "y": -27.247, "z": -1.422, "h": 200.519},
        )


class RowKeyVerificationTests(unittest.TestCase):
    """FM-79: a row lost off the TOP is deleted, so every key moves up one.

    Found LIVE on 2026-08-06, driving into a Loopy Lane tunnel with
    ``--coord-detector v2``: the ROI's top edge clipped the x row, its glyphs
    were dropped as border ink, and a panel plainly reading
    ``(-451.277 / 71.765 / 0.025) H: 90.000`` came back as
    ``x=71.765, y=0.025, z=90.000`` for 56 consecutive ticks.  Only the
    reckoner's teleport test refused it, and only because the toon had a
    recent anchor -- in ACQUIRING the same read would have been believed.

    The panel labels its own rows and nothing else in the module reads the
    label: ``(`` opens x, ``)`` closes z.  So the CLOSING row must sit at
    index 2 and the OPENING one at index 0.  The two healthy frames here are
    the point of the test -- both have ink on the ROI's top border (the
    bubble's own scalloped outline, and street scenery above a low-sitting
    panel), which is why the obvious "top-border ink means a clipped row"
    guard was measured and thrown away: it killed both of them.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.shipped = detector_for_profile("shipped")
        cls.v2 = detector_for_profile("v2")

    def test_shipped_publishes_the_shifted_pose(self) -> None:
        result = read("fm79_row_shift_by_one.png", CALIBRATED_ROI, self.shipped)
        # y's value in x's slot, z's in y's, h's in z's. Complete, plausible,
        # wrong -- and 522 units from where the toon actually is.
        self.assertEqual(result.coordinates.get("x"), 71.765)
        self.assertEqual(result.coordinates.get("y"), 0.025)
        self.assertEqual(result.coordinates.get("z"), 90.0)

    def test_a_shift_of_one_is_re_keyed_rather_than_refused(self) -> None:
        """2026-08-08: the marks now SAY which row is which, so use that.

        This used to assert an empty reading -- the whole panel thrown away
        because its first row was missing.  That was the safe half of the
        answer and only the half: the marks that prove the keys are shifted
        also prove BY HOW MUCH, and every row below x is legible and
        correctly named.  On the live episode this fixture comes from, that
        is three good rows on each of 56 consecutive ticks instead of none.
        """
        result = read("fm79_row_shift_by_one.png", CALIBRATED_ROI, self.v2)
        self.assertNotIn("x", result.coordinates, "x is off the top of the ROI")
        self.assertEqual(
            result.coordinates, {"y": 71.765, "z": 0.025, "h": 90.0}
        )
        self.assertGreaterEqual(len(result.baselines), 3)

    def test_a_shift_of_two_is_re_keyed_too(self) -> None:
        # Here the z row lands in x's slot, so index 0 itself CLOSES -- and
        # `)` at index 0 says x is two rows above the ROI, not that the
        # reading is worthless.
        result = read("fm79_row_shift_by_two.png", CALIBRATED_ROI, self.shipped)
        self.assertEqual(result.coordinates.get("x"), 4.025)
        result = read("fm79_row_shift_by_two.png", CALIBRATED_ROI, self.v2)
        self.assertNotIn("x", result.coordinates)
        self.assertNotIn("y", result.coordinates)
        self.assertEqual(result.coordinates.get("z"), 4.025)

    def test_contradictory_marks_still_refuse_the_whole_reading(self) -> None:
        """The refusal survives for the case it was written for.

        Re-keying is only sound while the marks agree; `)` two rows under `(`
        is the panel, and anything else is a paren-shaped something that is
        not a paren.  There the values go and the baselines stay, which is
        what holds the ROI still instead of starting a search.
        """
        self.assertEqual(CoordinateDetector._x_row_index([1], [2]), (None, False))
        self.assertEqual(CoordinateDetector._x_row_index([0, 3], []), (None, False))
        self.assertEqual(CoordinateDetector._x_row_index([], [1, 2]), (None, False))
        # ...and the agreeing cases, including x above the top of the crop.
        self.assertEqual(CoordinateDetector._x_row_index([1], [3]), (1, True))
        self.assertEqual(CoordinateDetector._x_row_index([], [0]), (-2, True))
        self.assertEqual(CoordinateDetector._x_row_index([], []), (0, False))

    def test_the_bubbles_own_outline_is_not_a_lost_row(self) -> None:
        result = read(
            "fm79_healthy_outline_at_roi_top.png", CALIBRATED_ROI, self.v2
        )
        self.assertEqual(
            result.coordinates,
            {"x": -108.805, "y": -2.247, "z": -1.465},
        )

    def test_scenery_above_a_low_panel_is_not_a_lost_row(self) -> None:
        result = read(
            "fm79_healthy_panel_low_in_roi.png", CALIBRATED_ROI, self.v2
        )
        self.assertEqual(result.coordinates, {"x": -35.400, "y": -81.300})

    def test_an_unmarked_read_proves_nothing_and_is_left_alone(self) -> None:
        # A two-row read never reaches z, so no row closes and there is no
        # evidence either way. Refusing on absence would blind the reader
        # every time the ROI cropped a paren.
        detector = CoordinateDetector(
            matcher="grey", verify_row_keys=True, decimal_aspect=DECIMAL_ASPECT_TOLERANT
        )
        result = read("fm79_healthy_panel_low_in_roi.png", CALIBRATED_ROI, detector)
        self.assertIn("x", result.coordinates)

    def test_the_check_is_off_in_the_shipped_profile(self) -> None:
        self.assertFalse(detector_for_profile("shipped").verify_row_keys)
        self.assertTrue(detector_for_profile("v2").verify_row_keys)
        self.assertFalse(CoordinateDetector().verify_row_keys)


class MatcherUnitTests(unittest.TestCase):
    """The matcher on its own, away from the panel geometry."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.matcher = GreyGlyphMatcher()

    @staticmethod
    def _glyph(character: str, size: int = 20):
        """One rendered digit on paper, with the labels a component pass gives."""
        from PIL import Image, ImageDraw, ImageFont

        from ttbot.perception.glyph_matcher import DEFAULT_FONT

        canvas = Image.new("L", (40, 48), 255)
        font = ImageFont.truetype(str(DEFAULT_FONT), size)
        ImageDraw.Draw(canvas).text((10, 6), character, font=font, fill=0)
        gray = np.asarray(canvas)
        mask = (gray < 120).astype(np.uint8)
        count, labels = cv.connectedComponents(mask, 8)
        points = cv.findNonZero(mask)
        bbox = tuple(int(v) for v in cv.boundingRect(points))
        label = int(labels[bbox[1] + bbox[3] // 2, bbox[0] + bbox[2] // 2])
        if label == 0:
            label = int(labels[mask > 0][0])
        return gray, labels, bbox, label

    def test_every_digit_is_recognised_at_hud_sizes(self) -> None:
        for size in (16, 20, 26):
            for character in "0123456789":
                gray, labels, bbox, label = self._glyph(character, size)
                match = self.matcher.match_glyph(gray, labels, bbox, label)
                self.assertIsNotNone(match, f"{character} at {size}")
                self.assertEqual(match.character, character, f"size {size}")
                self.assertGreater(match.score, self.matcher.minimum_score)

    def test_the_ring_digits_separate(self) -> None:
        # 0/6/9 are the trio the shipped blend cannot tell apart; here they
        # must not merely win, they must win decisively.
        for character in "069":
            gray, labels, bbox, label = self._glyph(character, 20)
            match = self.matcher.match_glyph(gray, labels, bbox, label)
            self.assertEqual(match.character, character)
            self.assertGreater(match.margin, self.matcher.minimum_margin)

    def test_flat_paper_is_not_a_digit(self) -> None:
        patch = np.full((18, 14), 250.0, dtype=np.float32)
        self.assertIsNone(self.matcher.match(patch, 14))

    def test_a_neighbour_leaning_into_the_margin_is_painted_out(self) -> None:
        # The paper is scored, so ink that is not this glyph's would be read
        # as part of its shape.  A different component must not survive the
        # crop; the glyph's own must.
        gray = np.full((20, 20), 255, dtype=np.uint8)
        labels = np.zeros((20, 20), dtype=np.int32)
        gray[5:15, 5:9] = 20
        labels[5:15, 5:9] = 1
        gray[5:15, 10:14] = 20
        labels[5:15, 10:14] = 2
        patch = GreyGlyphMatcher.crop(gray, labels, (5, 5, 4, 10), 1)
        self.assertLess(patch.min(), 100, "the glyph's own ink was erased")
        # Column 10-13 sits inside the 2-px margin and belongs to label 2.
        self.assertGreater(patch[:, -1].min(), 200)

    def test_a_split_component_does_not_see_its_other_half(self) -> None:
        # `_split_touching_glyphs` cuts one component into several glyphs that
        # all carry the SAME label, so "not my label" is not enough.
        gray = np.full((20, 20), 255, dtype=np.uint8)
        labels = np.zeros((20, 20), dtype=np.int32)
        gray[5:15, 5:14] = 20
        labels[5:15, 5:14] = 1
        patch = GreyGlyphMatcher.crop(gray, labels, (5, 5, 4, 10), 1)
        self.assertGreater(patch[:, -1].min(), 200)

    def test_no_rendering_fits_the_box_is_an_abstention(self) -> None:
        # A one-pixel-tall crop cannot hold any digit; saying so is the
        # honest answer and the row-level gate refuses it as a weak match.
        patch = np.full((1, 1), 20.0, dtype=np.float32)
        self.assertIsNone(self.matcher.match(patch, 1))


class GreyMatcherAbstentionTests(unittest.TestCase):
    """A glyph the matcher cannot judge must reach the row gate as a refusal."""

    def test_an_unjudgeable_glyph_scores_zero(self) -> None:
        detector = detector_for_profile("v2")
        matches = detector._recognise_grey_batch(
            [(np.zeros((2, 2), np.uint8), (0, 0, 1, 1))],
            np.full((4, 4), 255, np.uint8),
            np.zeros((4, 4), np.int32),
            [1],
        )
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].score, 0.0)
        self.assertLess(matches[0].score, detector.minimum_score)


if __name__ == "__main__":
    unittest.main()
