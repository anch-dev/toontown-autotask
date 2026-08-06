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

from tests.fake_input import FakeInput, installed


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

        with installed() as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), ["f1"])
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
        with installed():
            perception.read()    # must not try the missing handshake

    def test_numeric_settle_still_sleeps(self):
        capture = Mock()
        capture.get_screenshot.return_value = np.zeros(
            (2, 2, 3), dtype=np.uint8
        )
        perception = make_perception(capture, f1_settle=0.02)

        with installed(), patch(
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

        with installed(), patch(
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

        with installed() as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), [])
        capture.wait_for_frame_after.assert_not_called()
        # The frame is still read: a stale panel beats no perception at all.
        capture.get_screenshot.assert_called_once()

    def test_press_resumes_when_focus_comes_back(self):
        capture = self._capture()
        capture.is_foreground.return_value = True
        perception = make_perception(capture, f1_settle="auto")

        with installed() as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), ["f1"])

    def test_capture_without_the_probe_still_presses(self):
        """window_capture has no is_foreground; unknown must mean "press"."""
        capture = Mock(spec=["get_screenshot"])
        capture.get_screenshot.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        perception = make_perception(capture, f1_settle=0.0)

        with installed() as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), ["f1"])

    def test_foreground_only_off_presses_regardless(self):
        capture = self._capture()
        capture.is_foreground.return_value = False
        perception = make_perception(capture, f1_settle=0.0)
        perception.foreground_only = False

        with installed() as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), ["f1"])


class FailSafeTests(unittest.TestCase):
    """A pointer in a screen CORNER must not end the run.

    pyautogui checks its four corner `FAILSAFE_POINTS` at the start of every
    call, keyboard ones included, and the game window sat flush against the
    screen's top-left live on 2026-08-05 -- so the game's own corner IS
    `(0, 0)` and a user reaching for it with the mouse killed a fishing run
    mid-lap. Nothing is disabled globally; the press just degrades to the
    stale-panel path the not-foreground case already takes.

    The hazard belongs to the pyautogui backend alone -- posted messages have
    no such abort channel -- so it is tested there, plus the two callers that
    have to survive a False coming back.
    """

    class FailSafeException(Exception):
        pass

    def _backend(self, exc=None):
        from ttbot.input import foreground_input

        foreground_input._failsafe_noted = False
        backend = foreground_input.ForegroundInput()
        pg = Mock()
        if exc is not None:
            pg.press.side_effect = exc
            pg.click.side_effect = exc
        backend._pg = lambda: pg
        return backend, pg

    def test_a_refused_press_reports_false_instead_of_raising(self):
        backend, _ = self._backend(self.FailSafeException())
        self.assertFalse(backend.press("f1"))

    def test_a_refused_click_reports_false_instead_of_raising(self):
        backend, _ = self._backend(self.FailSafeException())
        self.assertFalse(backend.click(4, 5))

    def test_a_normal_press_reports_true(self):
        backend, pg = self._backend()
        self.assertTrue(backend.press("f1"))
        pg.press.assert_called_once_with("f1")

    def test_any_other_error_still_propagates(self):
        """Only the fail-safe is tolerated; a real fault must still be loud."""
        backend, _ = self._backend(RuntimeError("boom"))
        with self.assertRaises(RuntimeError):
            backend.press("f1")

    def test_press_key_passes_the_refusal_through(self):
        from ttbot.mission import street_runtime

        with installed(FakeInput(press_result=False)):
            self.assertFalse(street_runtime.press_key("f1"))

    def test_a_read_survives_the_refusal_and_still_returns_a_frame(self):
        capture = Mock(spec=["get_screenshot", "is_foreground"])
        capture.is_foreground.return_value = True
        capture.get_screenshot.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        perception = make_perception(capture, f1_settle=0.0)

        with installed(FakeInput(press_result=False)):
            state = perception.read()

        self.assertIsNotNone(state.frame)

    def test_tap_key_reports_how_many_actually_went_out(self):
        """A short camera cycle must be visible, not assumed to have landed."""
        from ttbot.mission import street_runtime

        with installed(FakeInput(press_result=False)):
            self.assertEqual(street_runtime.tap_key("tab", 5, interval=0.0), 0)


class PostedBackendGateTests(unittest.TestCase):
    """A posted backend must NOT be gated on focus.

    This is the whole point of background operation and the easiest thing to
    get wrong: keeping the focus gate would suppress the F1 refresh for exactly
    the state the feature exists for, and would tell dead reckoning the keys
    were not landing while the toon drove on.
    """

    def _capture(self):
        capture = Mock()
        capture.get_screenshot.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        capture.is_foreground.return_value = False
        return capture

    def test_f1_still_goes_out_while_the_game_is_not_foreground(self):
        capture = self._capture()
        perception = make_perception(capture, f1_settle=0.0)

        with installed(FakeInput(needs_foreground=False)) as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), ["f1"])

    def test_the_foreground_backend_is_still_gated(self):
        capture = self._capture()
        perception = make_perception(capture, f1_settle=0.0)

        with installed(FakeInput(needs_foreground=True)) as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), [])

    def test_foreground_only_off_still_wins_for_either_backend(self):
        capture = self._capture()
        perception = make_perception(capture, f1_settle=0.0)
        perception.foreground_only = False

        with installed(FakeInput(needs_foreground=True)) as keys:
            perception.read()

        self.assertEqual(keys.keys("press"), ["f1"])


if __name__ == "__main__":
    unittest.main()
