"""The bubble is TRACKED, not calibrated: ttbot/perception/panel_locator.py.

Three separable claims are under test here and they fail in different ways,
so they are tested apart:

* the locator FINDS the paper -- anywhere in the frame, at any size, and
  including the sizes and positions the shipped shortlist rules out;
* the reader can READ what it hands over -- which is `Geometry`, the
  scale-relative half, because a located ROI is whatever size the camera made
  it and every tolerance in the reader was measured at 14 px of ink;
* and a located box that CANNOT be keyed publishes nothing, because the
  bubble the locator hands over may start below the panel's first row and
  rows keyed by position are then a wrong pose rather than a missing one.

The fixtures are drawn rather than captured wherever the point is geometric,
and real recorded frames are used for the two claims that are about
rasterisation (`RealBubbleTests`), which nothing drawn can stand in for.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ttbot.paths import FONTS, REPO_ROOT
from ttbot.perception.coordinate_detector import (
    Geometry,
    REFERENCE_INK_HEIGHT,
    detector_for_profile,
)
from ttbot.perception.panel_locator import PanelLocator

PANEL_LINES = (
    "(-437.175",
    "47.956",
    "-0.475)",
    "H: 46.198",
    "Zone: 2230,",
    "Ver: ttr-live-v4.4.2,",
    "District: Splat Summit",
)
EXPECTED = {"x": -437.175, "y": 47.956, "z": -0.475, "h": 46.198}


def bubble(
    frame_size: tuple[int, int] = (800, 600),
    origin: tuple[int, int] = (420, 60),
    font_size: int = 20,
    *,
    lines: tuple[str, ...] = PANEL_LINES,
    overlay: bool = False,
) -> np.ndarray:
    """A frame with the coordinate bubble drawn on it, at a chosen scale.

    ``origin`` may be negative, which is how the frame's own top edge cutting
    the panel's first rows is expressed -- the case the shipped shortlist
    refuses outright and this module offers.
    """
    image = Image.new("RGB", frame_size, (70, 130, 190))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONTS / "impress-bt.ttf"), font_size)
    step = font_size + max(2, font_size // 4)
    widest = max(draw.textlength(line, font=font) for line in lines)
    x, y = origin
    draw.rounded_rectangle(
        (x - 12, y - 12, x + widest + 14, y + step * len(lines) + 8),
        radius=18,
        fill="white",
        outline="black",
        width=3,
    )
    for row, line in enumerate(lines):
        draw.text((x, y + row * step), line, font=font, fill="black")
    if overlay:
        # The friends-list avatar, which the game draws ON the bubble's
        # top-right corner and which registers a row of its own above x.
        draw.ellipse(
            (x + widest - 40, y - 8, x + widest + 12, y + 44),
            fill=(200, 200, 200),
            outline="black",
            width=3,
        )
        draw.arc((x + widest - 30, y + 2, x + widest, y + 32), 0, 250, fill="black", width=4)
    return cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)


class FindingItTests(unittest.TestCase):
    def setUp(self) -> None:
        self.locator = PanelLocator()

    def test_it_finds_a_bubble_wherever_it_is_drawn(self) -> None:
        for origin in ((420, 60), (30, 300), (60, 40), (380, 260)):
            candidates = self.locator.scan(bubble(origin=origin))
            self.assertTrue(candidates, f"nothing found at {origin}")
            box = candidates[0].box
            self.assertLessEqual(abs(box[0] - (origin[0] - 12)), 6, str(origin))
            self.assertLessEqual(abs(box[1] - (origin[1] - 12)), 6, str(origin))

    def test_it_finds_a_bubble_at_any_size(self) -> None:
        for font_size in (11, 14, 20, 30, 40):
            candidates = self.locator.scan(bubble(font_size=font_size))
            self.assertTrue(candidates, f"nothing found at {font_size} px")

    def test_a_bubble_cut_by_the_frame_edge_is_still_offered(self) -> None:
        """The shipped shortlist refuses this and it is a whole panel lost.

        `find_panel_candidates` drops any blob touching y=0, because rows are
        keyed top-down and a row lost off the top shifts every key (FM-59).
        That is a fact about the READER, and the reader has since learned to
        key rows off the panel's own `(` and `)` -- so the box is offered,
        marked `clipped`, and it is `keys_must_be_marked` that keeps it safe.
        """
        frame = bubble(origin=(420, -30))
        candidates = self.locator.scan(frame)
        self.assertTrue(candidates)
        self.assertTrue(candidates[0].clipped)
        self.assertEqual(candidates[0].box[1], 0)

    def test_clipped_can_be_refused_for_a_reader_that_cannot_key_rows(self) -> None:
        strict = PanelLocator(allow_clipped=False)
        self.assertEqual(strict.scan(bubble(origin=(420, -30))), [])
        self.assertTrue(strict.scan(bubble(origin=(420, 60))))

    def test_nametags_and_washes_are_not_bubbles(self) -> None:
        image = Image.new("RGB", (800, 600), (70, 130, 190))
        draw = ImageDraw.Draw(image)
        for x in (100, 300, 500):
            draw.rectangle((x, 200, x + 55, 230), fill="white", outline="black")
        frame = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)
        self.assertEqual(self.locator.scan(frame), [])
        # A loading screen is not a bubble either.
        self.assertEqual(self.locator.scan(np.full((600, 800, 3), 250, np.uint8)), [])

    def test_empty_input_is_not_an_error(self) -> None:
        self.assertEqual(self.locator.scan(np.zeros((0, 0, 3), np.uint8)), [])
        self.assertIsNone(self.locator.track(np.zeros((0, 0, 3), np.uint8), None))


class TrackingTests(unittest.TestCase):
    """The cheap per-tick path, and the two ways it must give up."""

    def setUp(self) -> None:
        self.locator = PanelLocator()

    def test_it_follows_the_bubble_between_ticks(self) -> None:
        previous = self.locator.scan(bubble(origin=(420, 60)))[0].box
        moved = bubble(origin=(447, 78))
        tracked = self.locator.track(moved, previous)
        self.assertIsNotNone(tracked)
        self.assertLessEqual(abs(tracked.box[0] - 435), 6)
        self.assertLessEqual(abs(tracked.box[1] - 66), 6)

    def test_a_bubble_that_moved_too_far_is_a_miss_not_a_crop(self) -> None:
        """Half a panel is worse than no panel: it reads a shifted pose.

        A refit pressed against the edge of its own search window has not
        measured the bubble, it has measured the window, so the caller is
        told to scan rather than handed a box that starts mid-panel.
        """
        previous = self.locator.scan(bubble(origin=(420, 60)))[0].box
        self.assertIsNone(self.locator.track(bubble(origin=(80, 400)), previous))

    def test_a_bubble_that_went_away_is_not_tracked_onto_something_else(self) -> None:
        previous = self.locator.scan(bubble(origin=(420, 60)))[0].box
        empty = np.full((600, 800, 3), (70, 130, 190), np.uint8)
        self.assertIsNone(self.locator.track(empty, previous))

    def test_no_previous_box_means_no_track(self) -> None:
        self.assertIsNone(self.locator.track(bubble(), None))

    def test_a_remeasurement_is_not_a_movement(self) -> None:
        """The box breathes by a pixel with nothing in the world moving.

        It is the bounding box of an anti-aliased, JPEG-blurred sheet of
        paper thresholded at one level, and its edges wobble frame to frame --
        measured over the `--no-tab` recordings, half of all consecutive
        tracked pairs moved an edge, median 1 px.  That is not cosmetic: the
        ROI's edges decide which ink `_components` throws away as border and
        what scale `Geometry` measures from, so a one-pixel breath can add or
        drop a row on a toon that is standing still.
        """
        frame = bubble(origin=(420, 60))
        measured = self.locator.scan(frame)[0].box
        nudged = (measured[0] + 2, measured[1] - 1, measured[2] + 1, measured[3])
        tracked = self.locator.track(frame, nudged)
        self.assertIsNotNone(tracked)
        self.assertEqual(tracked.box, nudged, "a 2 px wobble moved the crop")

    def test_but_a_real_move_is_taken_whole(self) -> None:
        # The comparison is against the HELD box, so a bubble creeping a pixel
        # a tick is ignored until it has crept STICKY_PX and is then adopted
        # outright: the hysteresis cannot accumulate into a drift.
        frame = bubble(origin=(420, 60))
        measured = self.locator.scan(frame)[0].box
        far = (measured[0] + 14, measured[1] + 9, measured[2] + 14, measured[3] + 9)
        tracked = self.locator.track(frame, far)
        self.assertIsNotNone(tracked)
        self.assertNotEqual(tracked.box, far)
        self.assertLessEqual(
            max(abs(a - b) for a, b in zip(tracked.box, measured)), 2
        )

    def test_stickiness_can_be_switched_off(self) -> None:
        exact = PanelLocator(sticky_px=0)
        frame = bubble(origin=(420, 60))
        measured = exact.scan(frame)[0].box
        nudged = (measured[0] + 2, measured[1], measured[2], measured[3])
        self.assertEqual(exact.track(frame, nudged).box, measured)


class GeometryTests(unittest.TestCase):
    """Every tolerance in units of the row's own ink, and 14 px unchanged."""

    def test_the_reference_height_reproduces_the_shipped_constants(self) -> None:
        fixed = Geometry.fixed()
        self.assertEqual(fixed.min_baseline_ink, 7)
        self.assertEqual(fixed.baseline_tolerance, 4)
        self.assertEqual(fixed.row_tolerance, 4)
        self.assertEqual(fixed.decimal_max, 5)
        self.assertEqual(fixed.decimal_min, 1)
        self.assertEqual(fixed.gap_right, 6)
        self.assertEqual(fixed.gap_left, 5)
        self.assertEqual(fixed.sign_window, 4)
        self.assertEqual(fixed.minus_min_width, 4)
        self.assertEqual(fixed.paren_gap, 6)
        self.assertEqual(fixed.glyph_max_width, 30)
        self.assertEqual(fixed.glyph_max_height, 35)
        self.assertEqual(fixed.glyph_max_area, 550)
        self.assertEqual(Geometry(REFERENCE_INK_HEIGHT).decimal_max, 5)

    def test_it_grows_with_the_panel(self) -> None:
        big = Geometry(28.0)
        self.assertEqual(big.decimal_max, 10)
        self.assertEqual(big.glyph_max_width, 60)
        self.assertEqual(big.glyph_max_area, 2200)

    def test_the_floors_hold_a_small_panel_together(self) -> None:
        # FM-70's 9 px bubble: a pure ratio would ask for sub-pixel gaps, and
        # every one of these is a tolerance rather than a measurement.
        small = Geometry(9.0)
        self.assertGreaterEqual(small.baseline_tolerance, 3)
        self.assertGreaterEqual(small.gap_left, 4)
        self.assertGreaterEqual(small.decimal_max, 4)
        self.assertGreaterEqual(small.sign_window, 3)

    def test_a_speck_is_never_a_decimal_point_in_the_scaled_reader(self) -> None:
        # New rule, not a rescaled old one -- a located ROI has JPEG noise and
        # overlay ink in it, and a 1 px speck passes every aspect band there
        # is (`rec_282099531`: three of them, three junk rows, no pose).
        self.assertGreaterEqual(Geometry(14.0).decimal_min, 2)
        self.assertEqual(Geometry.fixed().decimal_min, 1)

    def test_the_unit_is_the_digits_not_the_lowercase_below_them(self) -> None:
        """The estimator's whole job, and the median got it wrong.

        A located box holds the panel's last three lines too, and those are
        mostly lowercase at about 0.7 of a digit's height.  Here x-height
        outnumbers cap-height 12 to 8, which is what the bubble actually
        looks like, and the median would answer 14.
        """
        components = [(0, 0, 8, 14, i) for i in range(12)]
        components += [(0, 0, 12, 20, 100 + i) for i in range(8)]
        self.assertEqual(
            detector_for_profile("v3")._estimate_unit(components), 20.0
        )

    def test_too_little_ink_to_measure_keeps_the_caller_s_guess(self) -> None:
        detector = detector_for_profile("v3")
        self.assertEqual(detector._estimate_unit([], fallback=17.0), 17.0)


class ReadingWhatTheLocatorFindsTests(unittest.TestCase):
    """The point of the whole thing: a located box has to deliver a pose."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.v2 = detector_for_profile("v2")
        cls.v3 = detector_for_profile("v3")
        cls.locator = PanelLocator()

    def _read(self, frame, detector, **kwargs):
        box = self.locator.scan(frame)[0].box
        return detector.detect(frame, box, **kwargs)

    def test_a_big_bubble_reads_only_with_the_scaled_geometry(self) -> None:
        # 36 px of font is 26 px of ink, which is about what the camera gives
        # the bubble indoors under `--no-tab`.
        frame = bubble(font_size=36)
        self.assertEqual(self._read(frame, self.v3).coordinates, EXPECTED)
        # ...and the fixed-constant reader is the thing being fixed: at this
        # scale its decimal-point ceiling and its glyph caps are both wrong.
        self.assertNotEqual(self._read(frame, self.v2).coordinates, EXPECTED)

    def test_the_ordinary_scale_reads_the_same_either_way(self) -> None:
        frame = bubble(font_size=14)
        self.assertEqual(self._read(frame, self.v3).coordinates, EXPECTED)
        self.assertEqual(self._read(frame, self.v2).coordinates, EXPECTED)

    def test_the_trailing_lines_never_take_a_coordinate_slot(self) -> None:
        # `Ver: ttr-live-v4.4.2,` has decimal points in it and registers as a
        # row; it must land past `h` and be dropped, not published as one.
        result = self._read(bubble(font_size=22), self.v3)
        self.assertEqual(result.coordinates, EXPECTED)

    def test_an_overlay_above_x_is_dropped_rather_than_keyed(self) -> None:
        """The friends-list avatar sits on the bubble's top-right corner.

        Keyed by position its ink is `x` and the panel is published one row
        out; keyed by the panel's own `(` it is not a panel row at all.
        """
        result = self._read(bubble(font_size=22, overlay=True), self.v3)
        self.assertEqual(result.coordinates.get("x"), EXPECTED["x"])
        self.assertEqual(result.coordinates.get("h"), EXPECTED["h"])

    def test_a_clipped_bubble_reads_the_rows_it_still_has(self) -> None:
        # -25 puts the x row off the top of the frame and leaves y's first
        # scanline on row 0, which is what the live FM-79 episode looks like.
        frame = bubble(origin=(420, -25), font_size=20)
        result = self._read(frame, self.v3, keys_must_be_marked=True)
        self.assertNotIn("x", result.coordinates)
        self.assertEqual(result.coordinates.get("y"), EXPECTED["y"])
        self.assertEqual(result.coordinates.get("z"), EXPECTED["z"])
        self.assertEqual(result.coordinates.get("h"), EXPECTED["h"])

    def test_a_clipped_bubble_with_no_marks_publishes_nothing(self) -> None:
        """The guard, and it is the reason clipped boxes may be offered.

        Cut below `(` and above `)` there is no mark left, so which row is
        which is a guess -- and a guess here is a complete plausible pose
        several hundred units from the truth.
        """
        frame = bubble(
            origin=(420, -25),
            font_size=20,
            lines=("47.956", "-0.475", "H: 46.198", "Zone: 2230,"),
        )
        box = self.locator.scan(frame)[0].box
        self.assertEqual(
            self.v3.detect(frame, box, keys_must_be_marked=True).coordinates, {}
        )
        # Refused, not blind: the rows still registered, so this reads
        # downstream as FM-42's "structure found, value refused" and holds
        # the window rather than starting a search.
        self.assertGreaterEqual(
            len(self.v3.detect(frame, box, keys_must_be_marked=True).baselines), 2
        )


class RealBubbleTests(unittest.TestCase):
    """Recorded frames, for the claims no drawn fixture can stand in for."""

    FRAMES = {
        # (recording, frame, the box the locator finds, what the eye reads)
        "big": (
            "20260808-000732-flight",
            "rec_286240156.jpg",
            {"x": -79.814, "y": -86.198, "z": 0.525, "h": 344.0},
        ),
        "overlay": (
            "20260807-225717-flight",
            "rec_282099531.jpg",
            {"y": -8.18, "z": 0.025, "h": 359.0},
        ),
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = detector_for_profile("v3")
        cls.locator = PanelLocator()

    def _frame(self, key):
        recording, name, expected = self.FRAMES[key]
        path = REPO_ROOT / "recordings" / recording / name
        if not path.is_file():
            self.skipTest(f"recording {recording} not available")
        image = cv.imread(str(path), cv.IMREAD_COLOR)
        if image.shape[:2] != (600, 800):
            image = cv.resize(image, (800, 600), interpolation=cv.INTER_AREA)
        return image, expected

    def test_a_camera_close_bubble_reads_end_to_end(self) -> None:
        image, expected = self._frame("big")
        candidates = self.locator.scan(image)
        self.assertTrue(candidates)
        result = self.detector.detect(
            image, candidates[0].box, keys_must_be_marked=True
        )
        self.assertEqual(result.coordinates, expected)

    def test_the_avatar_on_the_corner_costs_x_and_nothing_else(self) -> None:
        """`rec_282099531`: the overlay registers a row above x.

        Keyed top-down that publishes `x = -8.180` -- y's value -- and shifts
        the rest; keyed by the marks, x is refused (its own glyphs are behind
        the overlay) and y, z and h come through under their own names.
        """
        image, expected = self._frame("overlay")
        candidates = self.locator.scan(image)
        self.assertTrue(candidates)
        result = self.detector.detect(
            image, candidates[0].box, keys_must_be_marked=True
        )
        self.assertEqual(result.coordinates, expected)


if __name__ == "__main__":
    unittest.main()
