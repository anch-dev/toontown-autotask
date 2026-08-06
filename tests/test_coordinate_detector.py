import json

from ttbot.paths import FONTS, REFERENCE_UI
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ttbot.perception.coordinate_detector import (
    CoordinateDetector,
    GlyphMatch,
    find_panel_candidates,
)


EXPECTED = {"x": 87.7, "y": -22.0, "z": 4.025, "h": 66.0}


def coordinate_panel(
    font_size: int = 20,
    *,
    blur: float = 0.0,
    in_frame: bool = False,
    lines: tuple[str, str, str, str] = (
        "(87.700",
        "-22.000",
        "4.025)",
        "H: 66.000",
    ),
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    width, height = (800, 600) if in_frame else (150, 105)
    image = Image.new("RGB", (width, height), (70, 130, 190) if in_frame else "white")
    draw = ImageDraw.Draw(image)
    ox, oy = (411, 78) if in_frame else (0, 0)
    if in_frame:
        # The corner arc puts glyph-sized outline ink on the ROI border in
        # the x row's band — the signature of a clipped minus. The visible
        # `(` is what proves the row intact (HANDOVER_COORD_SIGN.md).
        draw.rounded_rectangle(
            (ox - 3, oy - 3, ox + 126, oy + 96),
            radius=14,
            fill="white",
            outline="black",
            width=2,
        )
    font = ImageFont.truetype(str(FONTS / "impress-bt.ttf"), font_size)
    line_step = font_size + 1
    for row, text in enumerate(lines):
        draw.text((ox + 7, oy - 1 + row * line_step), text, font=font, fill="black")
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    bgr = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)
    roi = (ox, oy, ox + 126, oy + 91) if in_frame else None
    return bgr, roi


CALIBRATED_ROI = (411, 78, 537, 175)


def displaced_panel(
    origin: tuple[int, int] = (406, 153),
    font_size: int = 14,
) -> np.ndarray:
    """A full frame with the coordinate bubble drawn somewhere else, smaller.

    FM-16's geometry: a battle the toon was joining that ends before it gets
    in leaves Toontown's camera in its zoomed-out sprinting pose, and the
    bubble -- a billboard over the toon's head, not a HUD element -- follows
    it.  Measured live 2026-08-04 it went from 182x178 px at y=60 to 112x118
    at y=153, entirely below the calibrated ROI.
    """
    image = Image.new("RGB", (800, 600), (70, 130, 190))
    draw = ImageDraw.Draw(image)
    ox, oy = origin
    line_step = font_size + 1
    draw.rounded_rectangle(
        (ox - 4, oy - 4, ox + 108, oy + 114),
        radius=12,
        fill="white",
        outline="black",
        width=2,
    )
    font = ImageFont.truetype(str(FONTS / "impress-bt.ttf"), font_size)
    for row, text in enumerate(
        ("(87.700", "-22.000", "4.025)", "H: 66.000", "Zone: 2000,")
    ):
        draw.text((ox + 5, oy - 1 + row * line_step), text, font=font, fill="black")
    return cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)


class PanelLocatorTests(unittest.TestCase):
    """FM-16: find the bubble when it is not where the calibration says."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = CoordinateDetector()

    def test_calibrated_roi_misses_a_displaced_panel(self) -> None:
        # The premise. Without this the rest proves nothing.
        result = self.detector.detect(displaced_panel(), CALIBRATED_ROI)
        self.assertEqual(result.coordinates, {})

    def test_locator_finds_it_and_the_reader_reads_it_there(self) -> None:
        frame = displaced_panel()
        candidates = find_panel_candidates(frame)
        self.assertTrue(candidates)
        best = max(
            (self.detector.detect(frame, box) for box in candidates),
            key=lambda r: len(r.coordinates),
        )
        self.assertEqual(best.coordinates, EXPECTED)

    def test_trailing_lines_do_not_shift_the_row_keys(self) -> None:
        # The located box is the whole bubble, so it contains "Zone: 2000,"
        # below the four numeric rows. Those must not take a coordinate slot:
        # a row that steals a key mirrors the toon exactly as FM-42 does.
        frame = displaced_panel()
        box = find_panel_candidates(frame)[0]
        self.assertEqual(self.detector.detect(frame, box).coordinates, EXPECTED)

    def test_nametag_sized_white_boxes_are_not_candidates(self) -> None:
        # A street is full of small white boxes with dark text in them.
        image = Image.new("RGB", (800, 600), (70, 130, 190))
        draw = ImageDraw.Draw(image)
        for x in (100, 300, 500):
            draw.rectangle((x, 200, x + 55, 230), fill="white", outline="black")
        frame = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)
        self.assertEqual(find_panel_candidates(frame), [])

    def test_a_full_screen_wash_is_not_a_candidate(self) -> None:
        # A loading screen or an open Shticker book is not a bubble.
        frame = np.full((600, 800, 3), 250, dtype=np.uint8)
        self.assertEqual(find_panel_candidates(frame), [])

    def test_empty_input_is_not_an_error(self) -> None:
        self.assertEqual(find_panel_candidates(np.zeros((0, 0, 3), np.uint8)), [])


class CoordinateDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = CoordinateDetector()

    def test_extracts_coordinates_from_full_frame_roi(self) -> None:
        image, roi = coordinate_panel(in_frame=True)
        result = self.detector.detect(image, roi)
        self.assertEqual(result.coordinates, EXPECTED)
        self.assertGreater(result.confidence, 0.75)

    def test_handles_touching_small_digits(self) -> None:
        image, _ = coordinate_panel(font_size=16)
        result = self.detector.detect(image)
        # At this raster the h row's sixes are near-ambiguous with eights
        # (margin ~0.007): the margin gate rejects that row by design —
        # a missing heading falls back to the cache, a 66->88 misread
        # poisons the follower. x/y/z must still read.
        for key in ("x", "y", "z"):
            self.assertEqual(result.coordinates[key], EXPECTED[key])
        self.assertNotIn("h", result.coordinates)

    def test_handles_antialiasing_blur(self) -> None:
        image, _ = coordinate_panel(font_size=22, blur=0.45)
        result = self.detector.detect(image)
        self.assertEqual(result.coordinates, EXPECTED)

    def test_distinguishes_six_from_eight(self) -> None:
        image, _ = coordinate_panel(
            lines=("(61.106", "-82.055", "3.025)", "H: 87.316")
        )
        result = self.detector.detect(image)
        self.assertEqual(
            result.coordinates,
            {"x": 61.106, "y": -82.055, "z": 3.025, "h": 87.316},
        )

    def test_invalid_roi_is_empty(self) -> None:
        image, _ = coordinate_panel()
        result = self.detector.detect(image, (20, 20, 10, 10))
        self.assertEqual(result.coordinates, {})

    def test_negative_x_keeps_its_sign(self) -> None:
        # The X row is the only one whose minus follows the opening `(`;
        # its raster can come out 5x3 px (aspect 1.67), which the old
        # aspect >= 1.8 test silently read as "no sign" on 933 of 1 061
        # negative-X frames (HANDOVER_COORD_SIGN.md).
        image, _ = coordinate_panel(
            lines=("(-58.336", "-58.595", "0.025)", "H: 89.043")
        )
        result = self.detector.detect(image)
        self.assertEqual(
            result.coordinates,
            {"x": -58.336, "y": -58.595, "z": 0.025, "h": 89.043},
        )


class GlyphMatchTests(unittest.TestCase):
    def test_margin_defaults_to_confident(self) -> None:
        match = GlyphMatch("7", 0.9, (0, 0, 5, 9))
        self.assertEqual(match.margin, 1.0)


RECORDING = Path("recordings/20260722-042637")


@unittest.skipUnless(
    RECORDING.is_dir(), "recording 20260722-042637 not available"
)
class RowRejectionFixtureTests(unittest.TestCase):
    """A weak or ambiguous glyph must invalidate its whole row instead of
    being silently dropped from the number (recording 20260722-042637:
    dropped or misassigned digits produced plausible-looking wrong
    coordinates that poisoned the path follower)."""

    @classmethod
    def setUpClass(cls) -> None:
        manifest = json.loads((RECORDING / "manifest.json").read_text())
        cls.roi = tuple(manifest["panel_roi"])
        cls.detector = CoordinateDetector()

    def load(self, name: str):
        return cv.imread(str(RECORDING / name))

    def test_clean_frame_reads_and_reports_margins(self) -> None:
        result = self.detector.detect(self.load("rec_21158109.png"), self.roi)
        self.assertAlmostEqual(result.coordinates["x"], -188.35)
        self.assertAlmostEqual(result.coordinates["y"], 60.316)
        self.assertTrue(result.glyphs)
        for glyph in result.glyphs:
            self.assertGreater(glyph.margin, 0.0)
            self.assertLessEqual(glyph.margin, 1.0)

    def test_ambiguous_row_is_rejected_whole(self) -> None:
        # This frame's x row misreads as a bare 0.55 without the margin
        # gate; the y row is crisp and must survive.
        result = self.detector.detect(self.load("rec_21136531.png"), self.roi)
        self.assertNotIn("x", result.coordinates)
        self.assertAlmostEqual(result.coordinates.get("y"), 67.735)

    def test_margin_threshold_gates_rows(self) -> None:
        # An absurd threshold rejects every row outright: proves rejection
        # runs per-row rather than per-glyph character dropping.
        strict = CoordinateDetector(minimum_margin=1.1)
        result = strict.detect(self.load("rec_21158109.png"), self.roi)
        self.assertEqual(result.coordinates, {})
        self.assertTrue(all(line == "" for line in result.lines))


SIGN_RECORDING = Path("recordings/20260729-210642")
CLIP_RECORDING = Path("recordings/20260729-211423")
SIGN_ROI = (411, 78, 537, 175)


@unittest.skipUnless(
    SIGN_RECORDING.is_dir() and CLIP_RECORDING.is_dir(),
    "sign-flip recordings 20260729-210642/-211423 not available",
)
class SignFlipFixtureTests(unittest.TestCase):
    """HANDOVER_COORD_SIGN.md: the X row's minus rasterises 5x3 px on real
    frames and the old aspect gate dropped it, mirroring the toon across
    the Y axis for runs of hundreds of ticks. A drifted panel clips the
    minus on the ROI border, which must abstain rather than read a
    confident positive."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = CoordinateDetector()

    def read(self, recording: Path, name: str):
        return self.detector.detect(
            cv.imread(str(recording / name)), SIGN_ROI
        )

    def test_negative_x_frames_keep_their_sign(self) -> None:
        for name, expected in (
            ("rec_45551968.png", -58.336),
            ("rec_45552062.png", -61.177),
            ("rec_45554000.png", -101.074),
        ):
            with self.subTest(frame=name):
                result = self.read(SIGN_RECORDING, name)
                self.assertEqual(result.coordinates.get("x"), expected)

    def test_positive_x_frame_stays_positive(self) -> None:
        # A positive X puts the `(` itself in the sign window (gap 1): it
        # must read as "no minus", not as an ambiguous blob.
        result = self.read(SIGN_RECORDING, "rec_45617421.png")
        self.assertEqual(
            result.coordinates,
            {"x": 73.105, "y": -63.645, "z": 0.025, "h": 241.565},
        )

    def test_border_clipped_minus_abstains(self) -> None:
        # rec_46015859: the panel drifted left and the x/y minus bars sit
        # on the ROI border where component filtering drops them. The
        # screen shows -130.627 / -62.943; reading +130.627 / +62.943
        # is the failure, reading nothing is the design.
        result = self.read(CLIP_RECORDING, "rec_46015859.png")
        self.assertNotIn("x", result.coordinates)
        self.assertNotIn("y", result.coordinates)


PAREN_FIXTURES = REFERENCE_UI / "coords"


class OpeningParenIsNotADigitTests(unittest.TestCase):
    """FM-69: X's opening ``(`` read as a leading ``1``, adding 1 000 units.

    Both captures are Punchline Place, seconds apart, and the number on
    screen is a plain three-digit positive X.  The paren rasterises 5 x 18
    against digits at 11-12 x 13-15, so the shipped height band admitted it
    whenever the ROI's median glyph height came out 15 rather than 14 --
    a one-pixel coin flip that decided whether the run believed it was on
    its own street or a thousand units past the end of it.  The synthesizer
    above cannot reproduce that (its glyphs rasterise too evenly), so these
    are real frames.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = CoordinateDetector()

    def read(self, name: str):
        image = cv.imread(str(PAREN_FIXTURES / name))
        self.assertIsNotNone(image, f"missing fixture {name}")
        return self.detector.detect(image, SIGN_ROI)

    def test_the_paren_does_not_become_a_leading_one(self) -> None:
        # The bubble reads "(433.400"; the old rule read "1433.400".
        result = self.read("fm69_paren_read_as_one.png")
        self.assertEqual(
            result.coordinates,
            {"x": 433.4, "y": 48.6, "z": 0.025, "h": 83.835},
        )

    def test_the_frame_that_always_read_right_still_does(self) -> None:
        # The same panel one row-height shorter in the median: it never
        # showed the fault, and tightening the digit slots must not cost it
        # a row.
        result = self.read("fm69_paren_same_number_read_right.png")
        self.assertEqual(
            result.coordinates,
            {"x": 425.456, "y": 42.42, "z": 0.025, "h": 114.757},
        )


if __name__ == "__main__":
    unittest.main()
