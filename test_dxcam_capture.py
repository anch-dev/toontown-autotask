import unittest
from unittest.mock import Mock

import numpy as np

from dxcam_capture import DXCamCapture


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
