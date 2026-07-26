"""Golden tests for the overworld laff-dial reader (laff_reader.py).

Reads the 800x600 Toontown Realms reference frames with known laff values and
checks the presence gate (a black / non-overworld frame yields None).  Needs
cv2 + PIL + the Impress BT font; skips cleanly if a reference image or a
dependency is missing.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

try:
    import cv2  # noqa: F401
    import laff_reader
    _HAVE = laff_reader.FONT_PATH.exists()
except Exception:  # pragma: no cover - environment guard
    _HAVE = False

_ROOT = Path(__file__).resolve().parent


def _load(rel: str):
    path = _ROOT / rel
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


if __name__ == "__main__":
    unittest.main()
