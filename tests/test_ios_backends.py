"""Tests for the iPhone LAN capture and input adapters."""
import time
import unittest
from unittest.mock import patch

import numpy as np

from ttbot.capture.ios_capture import IOSCapture
from ttbot.input.ios_input import IOSInput


class FakeHub:
    def __init__(self, stamp=None):
        self.stamp = time.perf_counter() if stamp is None else stamp
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.commands = []

    def latest_frame(self):
        return self.frame.copy(), self.stamp

    def coordinate_size(self):
        return 320, 240

    def send(self, command):
        self.commands.append(command)


class IOSCaptureTests(unittest.TestCase):
    def test_returns_latest_phone_frame_and_tracks_dimensions(self):
        hub = FakeHub()
        with patch("ttbot.capture.ios_capture.active_hub", return_value=hub):
            capture = IOSCapture()
            frame = capture.get_screenshot()
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual((capture.w, capture.h), (640, 480))
        self.assertLess(capture.frame_age_ms(), 1000)

    def test_stale_phone_frame_fails_closed(self):
        hub = FakeHub(time.perf_counter() - 2.0)
        with patch("ttbot.capture.ios_capture.active_hub", return_value=hub):
            capture = IOSCapture()
            with self.assertRaisesRegex(RuntimeError, "frame stream is stale"):
                capture.get_screenshot()


class IOSInputTests(unittest.TestCase):
    def test_keys_are_forwarded_and_duplicate_holds_are_suppressed(self):
        hub = FakeHub()
        with patch("ttbot.input.ios_input.active_hub", return_value=hub):
            backend = IOSInput()
            backend.key_down("up")
            backend.key_down("up")
            backend.key_up("up")
        self.assertEqual(
            hub.commands,
            [
                {"type": "input", "action": "keyDown", "key": "ArrowUp"},
                {"type": "input", "action": "keyUp", "key": "ArrowUp"},
            ],
        )

    def test_frame_coordinates_scale_to_webview_css_coordinates(self):
        hub = FakeHub()
        with patch("ttbot.input.ios_input.active_hub", return_value=hub):
            backend = IOSInput()
            backend.click(320, 240)
        self.assertEqual(
            hub.commands,
            [{"type": "input", "action": "click", "x": 160, "y": 120}],
        )

    def test_release_all_releases_every_held_key(self):
        hub = FakeHub()
        with patch("ttbot.input.ios_input.active_hub", return_value=hub):
            backend = IOSInput()
            backend.key_down("left")
            backend.key_down("shift")
            backend.release_all()
        self.assertEqual(
            [item["action"] for item in hub.commands],
            ["keyDown", "keyDown", "keyUp", "keyUp"],
        )


if __name__ == "__main__":
    unittest.main()
