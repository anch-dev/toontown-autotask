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
    with patch("ttbot.mission.street_runtime.CoordinateReader"), patch(
        "ttbot.mission.street_runtime.CoordinateSmoother"
    ):
        from ttbot.mission.street_runtime import Perception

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
        from ttbot.mission.street_runtime import parse_f1_settle

        self.assertEqual(parse_f1_settle("auto"), "auto")
        self.assertEqual(parse_f1_settle(" AUTO "), "auto")

    def test_numbers_stay_floats(self):
        from ttbot.mission.street_runtime import parse_f1_settle

        self.assertEqual(parse_f1_settle("0.02"), 0.02)
        self.assertEqual(parse_f1_settle("0"), 0.0)

    def test_garbage_raises_like_a_float_would(self):
        from ttbot.mission.street_runtime import parse_f1_settle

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

        with patch("ttbot.mission.street_runtime.pg") as pg:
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
        with patch("ttbot.mission.street_runtime.pg"):
            perception.read()    # must not try the missing handshake

    def test_numeric_settle_still_sleeps(self):
        capture = Mock()
        capture.get_screenshot.return_value = np.zeros(
            (2, 2, 3), dtype=np.uint8
        )
        perception = make_perception(capture, f1_settle=0.02)

        with patch("ttbot.mission.street_runtime.pg"), patch(
            "ttbot.mission.street_runtime.time.sleep"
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

        with patch("ttbot.mission.street_runtime.pg"), patch(
            "ttbot.mission.street_runtime.time.sleep"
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

        with patch("ttbot.mission.street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_not_called()
        capture.wait_for_frame_after.assert_not_called()
        # The frame is still read: a stale panel beats no perception at all.
        capture.get_screenshot.assert_called_once()

    def test_press_resumes_when_focus_comes_back(self):
        capture = self._capture()
        capture.is_foreground.return_value = True
        perception = make_perception(capture, f1_settle="auto")

        with patch("ttbot.mission.street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_called_once_with("f1")

    def test_capture_without_the_probe_still_presses(self):
        """window_capture has no is_foreground; unknown must mean "press"."""
        capture = Mock(spec=["get_screenshot"])
        capture.get_screenshot.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        perception = make_perception(capture, f1_settle=0.0)

        with patch("ttbot.mission.street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_called_once_with("f1")

    def test_foreground_only_off_presses_regardless(self):
        capture = self._capture()
        capture.is_foreground.return_value = False
        perception = make_perception(capture, f1_settle=0.0)
        perception.foreground_only = False

        with patch("ttbot.mission.street_runtime.pg") as pg:
            perception.read()

        pg.press.assert_called_once_with("f1")


class FailSafeTests(unittest.TestCase):
    """A pointer in a screen CORNER must not end the run.

    pyautogui checks its four corner `FAILSAFE_POINTS` at the start of every
    call, keyboard ones included, and the game window sat flush against the
    screen's top-left live on 2026-08-05 -- so the game's own corner IS
    `(0, 0)` and a user reaching for it with the mouse killed a fishing run
    mid-lap. Nothing is disabled globally; the press just degrades to the
    stale-panel path the not-foreground case already takes.
    """

    class FailSafeException(Exception):
        pass

    def setUp(self):
        from ttbot.mission import street_runtime
        street_runtime._failsafe_noted = False

    def _pg(self, exc):
        pg = Mock()
        pg.press.side_effect = exc
        return pg

    def test_a_refused_press_reports_false_instead_of_raising(self):
        from ttbot.mission import street_runtime
        with patch("ttbot.mission.street_runtime.pg", self._pg(self.FailSafeException())):
            self.assertFalse(street_runtime.press_key("f1"))

    def test_a_normal_press_reports_true(self):
        from ttbot.mission import street_runtime
        with patch("ttbot.mission.street_runtime.pg") as pg:
            self.assertTrue(street_runtime.press_key("f1"))
        pg.press.assert_called_once_with("f1")

    def test_any_other_error_still_propagates(self):
        """Only the fail-safe is tolerated; a real fault must still be loud."""
        from ttbot.mission import street_runtime
        with patch("ttbot.mission.street_runtime.pg", self._pg(RuntimeError("boom"))):
            with self.assertRaises(RuntimeError):
                street_runtime.press_key("f1")

    def test_a_read_survives_the_refusal_and_still_returns_a_frame(self):
        capture = Mock(spec=["get_screenshot", "is_foreground"])
        capture.is_foreground.return_value = True
        capture.get_screenshot.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        perception = make_perception(capture, f1_settle=0.0)

        with patch("ttbot.mission.street_runtime.pg", self._pg(self.FailSafeException())):
            state = perception.read()

        self.assertIsNotNone(state.frame)

    def test_tap_key_reports_how_many_actually_went_out(self):
        """A short camera cycle must be visible, not assumed to have landed."""
        from ttbot.mission import street_runtime
        with patch("ttbot.mission.street_runtime.pg", self._pg(self.FailSafeException())):
            self.assertEqual(street_runtime.tap_key("tab", 5, interval=0.0), 0)


if __name__ == "__main__":
    unittest.main()
