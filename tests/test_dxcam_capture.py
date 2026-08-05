import unittest
from unittest.mock import Mock

import numpy as np

from ttbot.capture.dxcam_capture import DXCamCapture


class DXCamCaptureTests(unittest.TestCase):
    def make_capture(self, camera: Mock) -> DXCamCapture:
        capture = DXCamCapture.__new__(DXCamCapture)
        capture.camera = camera
        capture.region = (10, 20, 110, 120)
        return capture

    def test_running_capture_peeks_buffer_instead_of_waiting_for_new_frame(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        camera = Mock(is_capturing=True)
        camera.grab.return_value = frame

        result = self.make_capture(camera).get_screenshot()

        camera.grab.assert_called_once_with(copy=True)
        self.assertIs(result, frame)

    def test_one_shot_capture_reuses_cached_frame_when_desktop_is_idle(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        camera = Mock(is_capturing=False)
        camera.grab.return_value = frame

        result = self.make_capture(camera).get_screenshot()

        camera.grab.assert_called_once_with(
            region=(10, 20, 110, 120),
            new_frame_only=False,
        )
        self.assertIs(result, frame)

    def test_streamed_frames_report_their_age(self):
        """Frame age is control latency the loop's own fps cannot show."""
        import time

        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        camera = Mock(is_capturing=True)
        camera.grab.return_value = frame
        camera.latest_frame_time = time.perf_counter() - 0.020

        capture = self.make_capture(camera)
        capture.get_screenshot()

        self.assertAlmostEqual(capture.frame_age_ms(), 20.0, delta=5.0)

    def test_an_unusable_timestamp_does_not_break_capture(self):
        """The age is a diagnostic; capture must survive it being unavailable."""
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        camera = Mock(is_capturing=True)
        camera.grab.return_value = frame
        camera.latest_frame_time = None                # no frame stamped yet

        capture = self.make_capture(camera)

        self.assertIs(capture.get_screenshot(), frame)
        self.assertIsNone(capture.frame_age_ms())

    def test_frame_age_is_none_before_the_first_grab(self):
        self.assertIsNone(self.make_capture(Mock()).frame_age_ms())

    def test_wait_for_frame_after_returns_when_a_newer_frame_lands(self):
        """The F1 handshake: block until the buffer holds a post-press frame."""
        import time

        stamp = time.perf_counter()
        camera = Mock(is_capturing=True)
        # first poll: frame still pre-press; second poll: post-press
        type(camera).latest_frame_time = property(
            Mock(side_effect=[stamp - 0.015, stamp - 0.015, stamp + 0.004])
        )

        self.assertTrue(
            self.make_capture(camera).wait_for_frame_after(stamp, timeout=0.5)
        )

    def test_wait_for_frame_after_is_bounded_when_no_frame_arrives(self):
        """A game that stops presenting must not stall the loop."""
        import time

        stamp = time.perf_counter()
        camera = Mock(is_capturing=True)
        camera.latest_frame_time = stamp - 0.015    # forever pre-press

        started = time.perf_counter()
        result = self.make_capture(camera).wait_for_frame_after(
            stamp, timeout=0.02
        )
        waited = time.perf_counter() - started

        self.assertFalse(result)
        self.assertLess(waited, 0.5)

    def test_wait_for_frame_after_needs_a_running_stream(self):
        camera = Mock(is_capturing=False)

        self.assertFalse(self.make_capture(camera).wait_for_frame_after(0.0))

    def test_wait_for_frame_after_survives_an_unusable_timestamp(self):
        """Same defensiveness as frame_age_ms: diagnostics must not crash."""
        camera = Mock(is_capturing=True)
        camera.latest_frame_time = None

        result = self.make_capture(camera).wait_for_frame_after(
            0.0, timeout=0.01
        )

        self.assertFalse(result)

    def test_stream_uses_video_mode_to_duplicate_idle_desktop_frames(self):
        camera = Mock(is_capturing=False)
        capture = self.make_capture(camera)

        capture.start_stream(target_fps=30)

        camera.start.assert_called_once_with(
            region=(10, 20, 110, 120),
            target_fps=30,
            video_mode=True,
        )


if __name__ == "__main__":
    unittest.main()
