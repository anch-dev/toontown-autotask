"""Golden tests for the overworld laff-dial reader (laff_reader.py).

Reads the 800x600 Toontown Realms reference frames with known laff values and
checks the presence gate (a black / non-overworld frame yields None).  Needs
cv2 + PIL + the Impress BT font; skips cleanly if a reference image or a
dependency is missing.

Three more classes since the 2026-07-29 rewrite (see the module docstring for
what went wrong):

  * ``EyeGeometryTests`` -- the hole-fill that turns the white blob into the
    two eye interiors, which is what replaced the fixed sub-rectangles.
  * ``RefusalTests`` -- the three ways ``read_laff`` now abstains.  A wrong
    number is the failure this channel cannot afford, so each refusal is
    pinned separately rather than inferred from an end-to-end read.
  * ``GroundTruthTests`` -- scores the reader against
    ``laff_ground_truth.json`` when the recordings it names are still on this
    machine, and skips when they are not (``recordings/`` is local-only).
"""

from __future__ import annotations

import json

from ttbot.paths import ASSETS
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2  # noqa: F401
    from ttbot.perception import laff_reader
    _HAVE = laff_reader.FONT_PATH.exists()
except Exception:  # pragma: no cover - environment guard
    _HAVE = False

_ROOT = Path(__file__).resolve().parent.parent


def _load(rel: str):
    path = ASSETS / rel
    if not path.exists():
        return None
    return laff_reader._load_frame(str(path))


# (relative path, expected current, expected maximum).  The four with stated
# ground truth are golden-exact; pg_thu (the Jul-16 street scene) has no
# independently documented value, so it is checked for plausibility only.
_GOLDEN = [
    ("reference_ui/combat/ttr_screenshot_accurate.png", 20, 20),
    ("reference_ui/combat/cog_info_panel.png", 15, 20),
    ("reference_ui/combat/run_back_to_pg_are_you_sure.png", 15, 20),
    ("reference_ui/return_to_pg/ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png",
     20, 20),
]
_PG_THU = "reference_ui/return_to_pg/ttr-screenshot-Thu-Jul-16-23-27-35-2026-136370.png"


@unittest.skipUnless(_HAVE, "cv2 / PIL / impress-bt.ttf not available")
class LaffGoldenTests(unittest.TestCase):
    def test_known_frames_read_exactly(self) -> None:
        for rel, cur, mx in _GOLDEN:
            frame = _load(rel)
            if frame is None:
                self.skipTest(f"missing reference {rel}")
            reading = laff_reader.read_laff(frame)
            self.assertIsNotNone(reading, f"{rel}: dial not found")
            self.assertEqual((reading.current, reading.maximum), (cur, mx),
                             f"{rel}: read {reading.current}/{reading.maximum}")

    def test_pg_thu_plausible(self) -> None:
        frame = _load(_PG_THU)
        if frame is None:
            self.skipTest("missing pg_thu reference")
        reading = laff_reader.read_laff(frame)
        self.assertIsNotNone(reading)
        # No documented ground truth; require a self-consistent read.
        self.assertLessEqual(reading.current, reading.maximum)
        self.assertGreaterEqual(reading.maximum, 10)

    def test_channel_order_independent(self) -> None:
        frame = _load(_GOLDEN[0][0])  # acc, 20/20, loaded BGR
        if frame is None:
            self.skipTest("missing reference")
        rgb = frame[:, :, ::-1].copy()
        r_bgr = laff_reader.read_laff(frame)
        r_rgb = laff_reader.read_laff(rgb)
        self.assertEqual((r_bgr.current, r_bgr.maximum), (20, 20))
        self.assertEqual((r_rgb.current, r_rgb.maximum), (20, 20))

    def test_black_frame_returns_none(self) -> None:
        self.assertIsNone(laff_reader.read_laff(np.zeros((600, 800, 3), np.uint8)))

    def test_none_frame_returns_none(self) -> None:
        self.assertIsNone(laff_reader.read_laff(None))

    def test_reading_fraction(self) -> None:
        self.assertAlmostEqual(laff_reader.LaffReading(15, 20).fraction, 0.75)
        self.assertEqual(laff_reader.LaffReading(5, 0).fraction, 0.0)


@unittest.skipUnless(_HAVE, "cv2 / PIL / impress-bt.ttf not available")
class EyeGeometryTests(unittest.TestCase):
    """The hole-filled oval interior -- what the digits are read out of."""

    @staticmethod
    def _twin_ovals() -> np.ndarray:
        """A 14x38 white mask shaped like the dial: two ovals, one hole each.

        The notch between the two ovals reaches the top and bottom edges but
        is fenced off along them by white, which is exactly the case the old
        unpadded flood fill got wrong.
        """
        import cv2

        white = np.zeros((14, 38), np.uint8)
        cv2.ellipse(white, (10, 7), (9, 6), 0, 0, 360, 1, -1)
        cv2.ellipse(white, (27, 7), (9, 6), 0, 0, 360, 1, -1)
        white[6:9, 8:12] = 0        # a digit's counter inside the left eye
        return white

    def test_digit_counter_is_inside_the_interior(self) -> None:
        interior = laff_reader._eye_interiors(self._twin_ovals())
        # The hole is enclosed by white, so filling puts it back -- otherwise
        # a digit's own counter is not a place the reader can find ink.
        self.assertEqual(int(interior[7, 9]), 1)

    def test_notch_between_the_eyes_is_not_interior(self) -> None:
        interior = laff_reader._eye_interiors(self._twin_ovals())
        # Column 18-19 at the very top is the notch: dark, touching the box
        # edge, and NOT part of either eye.
        self.assertEqual(int(interior[0, 18]), 0)

    def test_erosion_sheds_the_oval_rim(self) -> None:
        white = self._twin_ovals()
        interior = laff_reader._eye_interiors(white)
        # Every interior pixel is white-or-hole, and strictly inside it.
        self.assertTrue(interior.sum() > 0)
        self.assertLess(int(interior.sum()), int(white.sum()))

    def test_intensity_is_normalised_against_the_eye_white(self) -> None:
        interior = np.ones((6, 6), np.uint8)
        gray = np.full((6, 6), 200, np.uint8)
        gray[2:4, 2:4] = 80
        intensity = laff_reader._ink_intensity(gray, interior)
        self.assertIsNotNone(intensity)
        # Full ink at the darkest pixels, nothing at the paper.
        self.assertAlmostEqual(float(intensity[2, 2]), 1.0, places=2)
        self.assertAlmostEqual(float(intensity[0, 0]), 0.0, places=2)

    def test_intensity_needs_a_real_interior(self) -> None:
        self.assertIsNone(laff_reader._ink_intensity(
            np.full((6, 6), 200, np.uint8), np.zeros((6, 6), np.uint8)))

    def test_crop_keeps_the_glyphs_when_the_pad_is_one_sided(self) -> None:
        """A glyph run touching the eye's edge gets a pad on one side only.

        `_EyeCrop` carries the offsets rather than assuming `_BBOX_PAD` on
        every side, because slicing at a fixed offset here takes the blank
        column and drops a real one -- and at 2 px per "1" that is the glyph.
        """
        intensity = np.zeros((6, 8), np.float32)
        intensity[0:3, 0:2] = 1.0   # hard against the top-left corner
        crop = laff_reader._eye_crops(intensity, 8)[0]
        self.assertIsNotNone(crop)
        self.assertEqual((crop.offset_y, crop.offset_x), (0, 0))
        self.assertEqual((crop.height, crop.width), (3, 2))
        self.assertEqual(crop.tight.shape, (3, 2))
        self.assertTrue((crop.tight == 1.0).all())

    def test_crop_pads_both_sides_when_it_can(self) -> None:
        intensity = np.zeros((8, 12), np.float32)
        intensity[3:5, 2:4] = 1.0   # well inside the left eye's half
        crop = laff_reader._eye_crops(intensity, 12)[0]
        self.assertIsNotNone(crop)
        self.assertEqual((crop.height, crop.width), (2, 2))
        self.assertEqual((crop.offset_y, crop.offset_x),
                         (laff_reader._BBOX_PAD, laff_reader._BBOX_PAD))
        self.assertTrue((crop.tight == 1.0).all())


@unittest.skipUnless(_HAVE, "cv2 / PIL / impress-bt.ttf not available")
class StringTemplateTests(unittest.TestCase):
    """`str_mask` renders through the font's advance; `_num_masks` does not.

    This is not a style preference: the hstacked masks put a 1 px separator
    between glyphs rendered at size 64, which is a 1% gap where the game draws
    20%, so their "11" is nearly a solid block and a real ``##.##`` scored
    0.26 against it.  The hstacked ones stay as they are -- `gag_reader` and
    `indoor_ui` are calibrated on them -- so the two have to be kept distinct.
    """

    def test_string_render_is_wider_than_the_hstacked_one(self) -> None:
        atlas = laff_reader._Atlas.get()
        for n in (11, 17, 18):
            self.assertGreater(atlas.str_mask(n).shape[1],
                               atlas._num_masks[n].shape[1],
                               f"{n}: string render lost the digit advance")

    def test_hstacked_masks_are_untouched(self) -> None:
        atlas = laff_reader._Atlas.get()
        # One digit wide plus a 1 px separator per join -- the shape the other
        # modules match against.
        one = atlas._digit_masks["1"].shape[1]
        self.assertEqual(atlas._num_masks[11].shape[1], 2 * one + 1)

    def test_string_mask_is_intensity_not_a_binary_mask(self) -> None:
        mask = laff_reader._Atlas.get().str_mask(18)
        self.assertTrue(((mask >= 0.0) & (mask <= 1.0)).all())
        # Antialiasing is the whole signal at 6 px, so partial ink must exist.
        self.assertTrue(((mask > 0.05) & (mask < 0.95)).any())


@unittest.skipUnless(_HAVE, "cv2 / PIL / impress-bt.ttf not available")
class RefusalTests(unittest.TestCase):
    """The three ways `read_laff` abstains rather than publish a number."""

    def setUp(self) -> None:
        self.frame = _load(_GOLDEN[0][0])
        if self.frame is None:
            self.skipTest("missing reference")
        self._real = laff_reader._read_eye

    def tearDown(self) -> None:
        laff_reader._read_eye = self._real

    def _stub(self, left, right):
        calls = {"n": 0}

        def fake(crop, lo, hi):
            calls["n"] += 1
            return left if calls["n"] == 1 else right

        laff_reader._read_eye = fake

    def test_reads_when_both_eyes_are_confident_and_clear(self) -> None:
        self._stub((12, 0.9, 0.4), (18, 0.9, 0.4))
        reading = laff_reader.read_laff(self.frame)
        self.assertEqual((reading.current, reading.maximum), (12, 18))

    def test_low_confidence_abstains(self) -> None:
        # The live failure scored 0.26 and was published anyway.
        self._stub((41, 0.26, 0.4), (18, 0.9, 0.4))
        self.assertIsNone(laff_reader.read_laff(self.frame))

    def test_narrow_margin_abstains(self) -> None:
        self._stub((16, 0.9, 0.005), (18, 0.9, 0.4))
        self.assertIsNone(laff_reader.read_laff(self.frame))

    def test_current_above_maximum_abstains(self) -> None:
        # 41 / 18 is not a laff a toon can have; it is what the dashboard
        # rendered for a whole live session.
        self._stub((41, 0.9, 0.4), (18, 0.9, 0.4))
        self.assertIsNone(laff_reader.read_laff(self.frame))

    def test_equal_current_and_maximum_is_allowed(self) -> None:
        self._stub((18, 0.9, 0.4), (18, 0.9, 0.4))
        reading = laff_reader.read_laff(self.frame)
        self.assertEqual((reading.current, reading.maximum), (18, 18))

    def test_unreadable_eye_abstains(self) -> None:
        self._stub((None, 0.0, 0.0), (18, 0.9, 0.4))
        self.assertIsNone(laff_reader.read_laff(self.frame))


class HarnessTests(unittest.TestCase):
    """`evaluate_laff_reader.summarise` -- the scoring, with no frames needed."""

    def test_outcomes_are_counted_and_reads_high_is_broken_out(self) -> None:
        import tools.evaluate_laff_reader as harness

        rows = [
            {"id": 0, "current": 18, "maximum": 18, "got_current": 18,
             "got_maximum": 18, "outcome": "correct"},
            {"id": 1, "current": 4, "maximum": 18, "got_current": 41,
             "got_maximum": 18, "outcome": "wrong"},
            {"id": 2, "current": 15, "maximum": 18, "got_current": 5,
             "got_maximum": 18, "outcome": "wrong"},
            {"id": 3, "current": 17, "maximum": 17, "got_current": None,
             "got_maximum": None, "outcome": "abstain"},
            {"id": 4, "current": None, "maximum": None, "got_current": None,
             "got_maximum": None, "outcome": "correct_abstain"},
            {"id": 5, "current": None, "maximum": None, "got_current": 7,
             "got_maximum": 18, "outcome": "false_read"},
        ]
        result = harness.summarise(rows)
        self.assertEqual(result["legible"], 4)
        self.assertEqual(result["illegible"], 2)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["wrong"], 2)
        self.assertEqual(result["reads_high"], 1)   # only the 4 -> 41 row
        self.assertEqual(result["abstain"], 1)
        self.assertEqual(result["false_read"], 1)

    def test_impossible_pairs_are_flagged_however_they_are_scored(self) -> None:
        import tools.evaluate_laff_reader as harness

        result = harness.summarise([
            {"id": 0, "current": 18, "maximum": 18, "got_current": 41,
             "got_maximum": 18, "outcome": "wrong"},
        ])
        self.assertEqual(result["impossible"], 1)


_GT_PATH = _ROOT / "eval" / "laff_ground_truth.json"


def _ground_truth_available() -> bool:
    if not (_HAVE and _GT_PATH.exists()):
        return False
    with _GT_PATH.open() as fh:
        frames = json.load(fh)["frames"]
    present = sum(1 for e in frames
                  if (_ROOT / "recordings" / e["recording"] / e["frame"]).exists())
    return present >= 0.9 * len(frames)


@unittest.skipUnless(_ground_truth_available(),
                     "recordings/ for laff_ground_truth.json not on this machine")
class GroundTruthTests(unittest.TestCase):
    """Score the reader against the 100 hand-read frames.

    Thresholds are set below the measured result, not at it: the point is to
    catch a regression, and the two frames the reader abstains on are a
    genuinely blurred "18" that also looks like a "16" to the eye.
    """

    @classmethod
    def setUpClass(cls) -> None:
        import tools.evaluate_laff_reader as harness

        cls.result = harness.evaluate(harness.load_ground_truth(_GT_PATH),
                                      laff_reader.read_laff)

    def test_no_wrong_answers(self) -> None:
        self.assertEqual(self.result["wrong"], 0,
                         "a confident wrong laff is the failure that matters")

    def test_no_reading_off_a_frame_with_no_dial(self) -> None:
        self.assertEqual(self.result["false_read"], 0)

    def test_never_publishes_an_impossible_pair(self) -> None:
        self.assertEqual(self.result["impossible"], 0)

    def test_accuracy_holds(self) -> None:
        self.assertGreaterEqual(self.result["correct"], 75)


if __name__ == "__main__":
    unittest.main()
