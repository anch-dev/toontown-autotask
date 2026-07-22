import json
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from coordinate_detector import CoordinateDetector, GlyphMatch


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
        draw.rounded_rectangle(
            (ox - 3, oy - 3, ox + 126, oy + 96),
            radius=14,
            fill="white",
            outline="black",
            width=2,
        )
    font = ImageFont.truetype("fonts/impress-bt.ttf", font_size)
    line_step = font_size + 1
    for row, text in enumerate(lines):
        draw.text((ox + 7, oy - 1 + row * line_step), text, font=font, fill="black")
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    bgr = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)
    roi = (ox, oy, ox + 126, oy + 91) if in_frame else None
    return bgr, roi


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


if __name__ == "__main__":
    unittest.main()
