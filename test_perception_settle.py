"""Perception's post-F1 settle behaviour, including the "auto" handshake.

PERF_HANDOFF.md section 2: a streamed grab returns the newest *buffered*
frame, which was captured before the F1 press this tick just sent. "auto"
waits for a frame stamped after the press instead of sleeping a guessed
constant. These tests cover the mode selection and the read() sequencing;
the capture-side wait itself is covered in test_dxcam_capture.py.
"""
import unittest
from unittest.mock import Mock, patch

import numpy as np


def make_perception(capture, f1_settle):
    """Build a Perception with the OCR stack stubbed out."""
    with patch("street_runtime.CoordinateReader"), patch(
        "street_runtime.CoordinateSmoother"
    ):
        from street_runtime import Perception

        perception = Perception(capture, f1_settle=f1_settle)
    perception.reader = Mock()
    perception.reader.read.return_value = (
        np.zeros((1, 1, 3), dtype=np.uint8),
        Mock(coordinates={}),
    )
    perception.smoother = Mock()
    return perception


class ParseF1SettleTests(unittest.TestCase):
    def test_auto_is_recognised_case_insensitively(self):
        from street_runtime import parse_f1_settle

        self.assertEqual(parse_f1_settle("auto"), "auto")
        self.assertEqual(parse_f1_settle(" AUTO "), "auto")

    def test_numbers_stay_floats(self):
        from street_runtime import parse_f1_settle

        self.assertEqual(parse_f1_settle("0.02"), 0.02)
        self.assertEqual(parse_f1_settle("0"), 0.0)

    def test_garbage_raises_like_a_float_would(self):
        from street_runtime import parse_f1_settle

        with self.assertRaises(ValueError):
            parse_f1_settle("fast")


class PerceptionSettleTests(unittest.TestCase):
    def test_auto_waits_for_a_frame_newer_than_the_press(self):
        capture = Mock()
        capture.get_screenshot.return_value = np.zeros(
            (2, 2, 3), dtype=np.uint8
        )
        perception = make_perception(capture, f1_settle="auto")
        self.assertTrue(perception.f1_sync)

        with patch("street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_called_once_with("f1")
        capture.wait_for_frame_after.assert_called_once()
        stamp = capture.wait_for_frame_after.call_args[0][0]
        self.assertIsInstance(stamp, float)

    def test_auto_falls_back_to_no_wait_without_handshake_support(self):
        """Legacy captures (window_capture) have no frame timestamps."""
        capture = Mock(spec=["get_screenshot"])
        capture.get_screenshot.return_value = np.zeros(
            (2, 2, 3), dtype=np.uint8
        )
        perception = make_perception(capture, f1_settle="auto")

        self.assertFalse(perception.f1_sync)
        self.assertEqual(perception.f1_settle, 0.0)
        with patch("street_runtime.pg"):
            perception.read()    # must not try the missing handshake

    def test_numeric_settle_still_sleeps(self):
        capture = Mock()
        capture.get_screenshot.return_value = np.zeros(
            (2, 2, 3), dtype=np.uint8
        )
        perception = make_perception(capture, f1_settle=0.02)

        with patch("street_runtime.pg"), patch(
            "street_runtime.time.sleep"
        ) as sleep:
            perception.read()

        sleep.assert_called_once_with(0.02)
        capture.wait_for_frame_after.assert_not_called()

    def test_zero_settle_neither_sleeps_nor_waits(self):
        capture = Mock()
        capture.get_screenshot.return_value = np.zeros(
            (2, 2, 3), dtype=np.uint8
        )
        perception = make_perception(capture, f1_settle=0.0)

        with patch("street_runtime.pg"), patch(
            "street_runtime.time.sleep"
        ) as sleep:
            perception.read()

        sleep.assert_not_called()
        capture.wait_for_frame_after.assert_not_called()


class PerceptionForegroundGateTests(unittest.TestCase):
    """F1 goes to the FOCUSED window, so it is only pressed while that is the game."""

    def _capture(self):
        capture = Mock()
        capture.get_screenshot.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        return capture

    def test_no_press_while_the_game_is_not_foreground(self):
        capture = self._capture()
        capture.is_foreground.return_value = False
        perception = make_perception(capture, f1_settle="auto")

        with patch("street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_not_called()
        capture.wait_for_frame_after.assert_not_called()
        # The frame is still read: a stale panel beats no perception at all.
        capture.get_screenshot.assert_called_once()

    def test_press_resumes_when_focus_comes_back(self):
        capture = self._capture()
        capture.is_foreground.return_value = True
        perception = make_perception(capture, f1_settle="auto")

        with patch("street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_called_once_with("f1")

    def test_capture_without_the_probe_still_presses(self):
        """window_capture has no is_foreground; unknown must mean "press"."""
        capture = Mock(spec=["get_screenshot"])
        capture.get_screenshot.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        perception = make_perception(capture, f1_settle=0.0)

        with patch("street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_called_once_with("f1")

    def test_foreground_only_off_presses_regardless(self):
        capture = self._capture()
        capture.is_foreground.return_value = False
        perception = make_perception(capture, f1_settle=0.0)
        perception.foreground_only = False

        with patch("street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_called_once_with("f1")


if __name__ == "__main__":
    unittest.main()
