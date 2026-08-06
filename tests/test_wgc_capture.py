"""Unit tests for the Windows.Graphics.Capture backend.

Everything here runs with no game, no GPU and no ``windows_capture``: the
class is exercised by feeding its frame callback directly, which is what the
capture library would do.  The parts that genuinely need Windows -- the crop
maths and the live stream -- are covered by ``tools/probe_capture_backends.py``.
"""
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ttbot.capture.backends import BACKENDS, DEFAULT_BACKEND, create_capture
from ttbot.capture.wgc_capture import WgcCapture


def make_capture(*, crop=(2, 45, 8, 6), hwnd=1234, streaming=True) -> WgcCapture:
    """A WgcCapture with the window queries stubbed out.

    ``streaming`` defaults True so ``get_screenshot`` does not fall through
    into a real capture session; the one test about the un-started case turns
    it off explicitly.
    """
    capture = WgcCapture.__new__(WgcCapture)
    from threading import Lock

    capture.lock = Lock()
    capture.stopped = False
    capture.screenshot = None
    capture.hwnd = hwnd
    capture._cursor = False
    capture._capture = None
    capture._control = Mock() if streaming else None
    capture._closed = False
    capture._frame = None
    capture._stamp = None
    capture._frame_age_ms = None
    capture._crop = crop
    capture._crop_shape = None
    capture._iconic_noted = False
    capture.w, capture.h = crop[2], crop[3]
    capture.offset_x, capture.offset_y = 11, 45
    capture.region = (11, 45, 11 + crop[2], 45 + crop[3])
    return capture


def frame_of(shape=(60, 20, 4), value=7):
    """A fake windows_capture Frame: the wrapper only exposes frame_buffer."""
    buffer = np.full(shape, value, dtype=np.uint8)
    return Mock(frame_buffer=buffer)


class CropTests(unittest.TestCase):
    def test_the_callback_stores_only_the_client_area_in_bgr(self):
        """The crop is taken in the CALLBACK: it is the only copy, and holding
        the raw buffer past the callback reaches into the capture's memory."""
        capture = make_capture(crop=(2, 45, 8, 6))
        buffer = np.zeros((60, 20, 4), dtype=np.uint8)
        buffer[45:51, 2:10, :3] = 99
        capture._crop_shape = buffer.shape
        capture._on_frame(Mock(frame_buffer=buffer), Mock())

        stored = capture.get_screenshot()
        self.assertEqual(stored.shape, (6, 8, 3))       # alpha dropped
        self.assertTrue((stored == 99).all())
        self.assertTrue(stored.flags["C_CONTIGUOUS"])

    def test_a_resized_window_re_derives_the_crop(self):
        """WGC follows the window, so a resize changes the frame SHAPE. dxcam's
        region is fixed at construction and would keep returning stale pixels."""
        capture = make_capture(crop=(2, 45, 8, 6))
        capture._crop_shape = (60, 20, 4)
        with patch("ttbot.capture.wgc_capture.client_crop",
                   return_value=(1, 2, 30, 40)) as crop:
            box = capture._resolve_crop((100, 50, 4))
        crop.assert_called_once_with(1234)
        self.assertEqual(box, (1, 2, 30, 40))
        self.assertEqual((capture.w, capture.h), (30, 40))

    def test_an_unchanged_shape_does_not_re_query_the_window(self):
        capture = make_capture(crop=(2, 45, 8, 6))
        capture._crop_shape = (60, 20, 4)
        with patch("ttbot.capture.wgc_capture.client_crop") as crop:
            capture._resolve_crop((60, 20, 4))
        crop.assert_not_called()

    def test_a_crop_larger_than_the_frame_is_clamped(self):
        """Between a resize and the first frame at the new size the window can
        report a client area the buffer does not contain yet; clamping keeps
        that a smaller frame rather than an IndexError mid-run."""
        capture = make_capture()
        capture._crop_shape = None
        with patch("ttbot.capture.wgc_capture.client_crop",
                   return_value=(5, 5, 999, 999)):
            box = capture._resolve_crop((40, 30, 4))
        self.assertEqual(box, (5, 5, 25, 35))


class FrameAgeTests(unittest.TestCase):
    def test_streamed_frames_report_their_age(self):
        """Frame age is control latency the loop's own fps cannot show."""
        capture = make_capture()
        capture._crop_shape = (60, 20, 4)
        capture._on_frame(frame_of(), Mock())
        with capture.lock:
            capture._stamp = time.perf_counter() - 0.020

        capture.get_screenshot()

        self.assertAlmostEqual(capture.frame_age_ms(), 20.0, delta=5.0)

    def test_frame_age_is_none_before_the_first_grab(self):
        self.assertIsNone(make_capture().frame_age_ms())

    def test_latest_frame_time_is_none_before_the_first_frame(self):
        self.assertIsNone(make_capture().latest_frame_time())


class WaitForFrameTests(unittest.TestCase):
    def test_returns_when_a_newer_frame_lands(self):
        """The F1 handshake: block until the buffer holds a post-press frame."""
        capture = make_capture()
        capture._control = Mock()
        capture._crop_shape = (60, 20, 4)
        stamp = time.perf_counter()
        capture._on_frame(frame_of(), Mock())       # stamped after `stamp`

        self.assertTrue(capture.wait_for_frame_after(stamp, timeout=0.5))

    def test_is_bounded_when_no_frame_arrives(self):
        """A game that stops presenting must not stall the loop."""
        capture = make_capture()
        capture._control = Mock()
        capture._stamp = time.perf_counter() - 0.015     # forever pre-press

        started = time.perf_counter()
        result = capture.wait_for_frame_after(time.perf_counter(), timeout=0.02)

        self.assertFalse(result)
        self.assertLess(time.perf_counter() - started, 0.5)

    def test_needs_a_running_stream(self):
        capture = make_capture(streaming=False)
        self.assertFalse(capture.wait_for_frame_after(0.0))


class MinimisedWindowTests(unittest.TestCase):
    """A minimised window presents nothing, so WGC starves -- measured: frames
    stop ~1.5s into the minimise animation.  Serving the last frame forever
    looks exactly like an OCR failure, so it must say so."""

    def test_a_starved_minimised_window_is_reported_once(self):
        capture = make_capture()
        capture._crop_shape = (60, 20, 4)
        capture._on_frame(frame_of(), Mock())
        with capture.lock:
            capture._stamp = time.perf_counter() - 5.0

        with patch("ttbot.capture.wgc_capture.win32gui.IsIconic",
                   return_value=True), \
                patch("builtins.print") as printed:
            capture.get_screenshot()
            capture.get_screenshot()

        self.assertEqual(printed.call_count, 1)
        self.assertIn("MINIMISED", printed.call_args[0][0])

    def test_a_stale_frame_on_a_visible_window_also_says_so(self):
        """Live 2026-08-06: silence here is what let a client that had gone
        away become minutes of driving on a still image. The window was not
        minimised and the frame was perfectly valid, only old."""
        capture = make_capture()
        capture._crop_shape = (60, 20, 4)
        capture._on_frame(frame_of(), Mock())
        with capture.lock:
            capture._stamp = time.perf_counter() - 5.0

        with patch("ttbot.capture.wgc_capture.win32gui.IsIconic",
                   return_value=False), \
                patch("builtins.print") as printed:
            capture.get_screenshot()
            capture.get_screenshot()

        self.assertEqual(printed.call_count, 1)
        self.assertIn("not minimised", printed.call_args[0][0])

    def test_a_closed_session_raises_rather_than_serving_the_last_frame(self):
        """The capture item dies with its HWND, so a client restart leaves the
        session closed and every later frame identical. Raising hands it to the
        supervisor, which exists to restart exactly this."""
        capture = make_capture()
        capture._crop_shape = (60, 20, 4)
        capture._on_frame(frame_of(), Mock())
        self.assertIsNotNone(capture.get_screenshot())      # fine while open

        capture._on_closed()

        with self.assertRaises(RuntimeError) as caught:
            capture.get_screenshot()
        self.assertIn("closed", str(caught.exception))

    def test_no_frame_at_all_raises_rather_than_hanging(self):
        """A window that never delivers must fail with a sentence naming the
        likely cause, not block the mission loop forever."""
        capture = make_capture()
        capture.FIRST_FRAME_TIMEOUT = 0.01

        started = time.perf_counter()
        with self.assertRaises(RuntimeError) as caught:
            capture.get_screenshot()

        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertIn("minimised", str(caught.exception))


class StreamLifecycleTests(unittest.TestCase):
    def test_start_stream_throttles_to_the_requested_rate(self):
        """WGC's minimum_update_interval is the analogue of dxcam's target_fps:
        it bounds how stale the frame the loop acts on can be."""
        capture = make_capture(streaming=False)
        module = Mock()
        with patch.dict("sys.modules", {"windows_capture": module}):
            capture.start_stream(target_fps=120)

        kwargs = module.WindowsCapture.call_args.kwargs
        self.assertEqual(kwargs["minimum_update_interval"], 8)
        self.assertEqual(kwargs["window_hwnd"], 1234)
        self.assertFalse(kwargs["cursor_capture"])   # FM-46: no pointer in frame
        self.assertFalse(kwargs["draw_border"])

    def test_start_stream_is_idempotent(self):
        capture = make_capture()
        capture._control = Mock()
        module = Mock()
        with patch.dict("sys.modules", {"windows_capture": module}):
            capture.start_stream()
        module.WindowsCapture.assert_not_called()

    def test_stop_stream_stops_the_session_and_can_be_repeated(self):
        capture = make_capture()
        control = Mock()
        capture._control = control

        capture.stop_stream()
        capture.stop_stream()

        control.stop.assert_called_once()
        self.assertTrue(capture.stopped)


class ScreenPositionTests(unittest.TestCase):
    def test_frame_points_become_screen_points(self):
        self.assertEqual(make_capture().get_screen_position((5, 7)), (16, 52))


class BackendFactoryTests(unittest.TestCase):
    def test_wgc_is_the_default(self):
        self.assertEqual(DEFAULT_BACKEND, "wgc")
        self.assertIn("dxcam", BACKENDS)

    def test_an_unknown_backend_fails_loudly(self):
        """A typo in an overnight command line must not quietly run the other
        backend for eight hours."""
        with self.assertRaises(ValueError):
            create_capture("dxcamm", "Toontown Rewritten")

    def test_each_backend_builds_only_its_own_class(self):
        for name, target in (("wgc", "ttbot.capture.wgc_capture.WgcCapture"),
                             ("dxcam", "ttbot.capture.dxcam_capture.DXCamCapture")):
            with patch(target) as cls:
                create_capture(name, "Toontown Rewritten")
            cls.assert_called_once_with("Toontown Rewritten")


if __name__ == "__main__":
    unittest.main()
