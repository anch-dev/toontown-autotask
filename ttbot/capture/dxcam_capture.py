import numpy as np
import win32gui
import dxcam
import time
from threading import Thread, Lock

from ttbot.capture.window_focus import (
    focus_window,
    is_window_foreground,
    list_window_names,
)


class DXCamCapture:

    #: This backend duplicates a RECTANGLE OF THE DESKTOP, so anything drawn
    #: over the game -- the bot's own dashboard included -- is what the readers
    #: see.  ``WgcCapture`` binds the window itself and answers False.  The
    #: driver gates its "move the dashboard off the game" guard on this.
    reads_the_desktop = True

    stopped = True
    lock = None
    screenshot = None
    w = 0
    h = 0
    hwnd = None
    region = None
    offset_x = 0
    offset_y = 0
    _frame_age_ms = None

    def __init__(self, window_name=None):
        self.lock = Lock()

        if window_name is None:
            self.hwnd = win32gui.GetDesktopWindow()
        else:
            self.hwnd = win32gui.FindWindow(None, window_name)
            if not self.hwnd:
                raise Exception('Window not found: {}'.format(window_name))

        window_rect = win32gui.GetWindowRect(self.hwnd)

        border_pixels = 11
        titlebar_pixels = 45
        left   = window_rect[0] + border_pixels
        top    = window_rect[1] + titlebar_pixels
        right  = window_rect[2] - border_pixels
        bottom = window_rect[3] - border_pixels

        self.region = (left, top, right, bottom)
        self.w = right - left
        self.h = bottom - top
        self.offset_x = left
        self.offset_y = top

        self.camera = dxcam.create(output_color="BGR")

    def focus(self):
        """Bring the captured window to the foreground; True if it took.

        Shared with :class:`ttbot.capture.wgc_capture.WgcCapture`; the live
        lessons and the stray-ALT workaround live in
        :mod:`ttbot.capture.window_focus`.
        """
        return focus_window(self.hwnd)

    def is_foreground(self):
        """True while the captured window is the foreground app."""
        return is_window_foreground(self.hwnd)

    @staticmethod
    def _age_of(camera):
        """Age of ``camera``'s newest buffered frame in ms, or None.

        Defensive on purpose: this is a diagnostic hanging off a third-party
        attribute (``latest_frame_time``, documented as ``float | None``), and
        capture must not break if a backend ever returns something else.
        """
        try:
            return (time.perf_counter() - float(camera.latest_frame_time)) * 1000.0
        except (AttributeError, TypeError, ValueError):
            return None

    def frame_age_ms(self):
        """How stale the last streamed frame was, in ms, or None.

        Pure control latency: everything the bot decides this tick is based on
        a screen this many milliseconds out of date, and it is invisible in the
        loop's own frame rate -- a loop pinned at 30 fps can still be acting on
        50 ms old pixels if the capture thread is sampling too slowly. Bounded
        by ``start_stream(target_fps=...)``, which is why that is decoupled from
        the loop rate. ``latest_frame_time`` is on the same QPC clock as
        ``time.perf_counter``.
        """
        return self._frame_age_ms

    def latest_frame_time(self):
        """QPC timestamp (seconds) of the newest buffered frame, or None.

        Same clock as ``time.perf_counter`` (dxcam converts the duplicator's
        LastPresentTime with QueryPerformanceFrequency), so callers can compare
        it against their own perf_counter readings directly.
        """
        try:
            return float(self.camera.latest_frame_time)
        except (AttributeError, TypeError, ValueError):
            return None

    def wait_for_frame_after(self, stamp, timeout=0.033):
        """Block until the newest buffered frame is stamped after ``stamp``.

        The F1 handshake (PERF_HANDOFF.md section 2): a streamed grab returns
        the newest *buffered* frame, which is 10-20 ms old and was therefore
        captured BEFORE whatever keypress the caller just sent. Polling
        ``latest_frame_time`` until it passes ``stamp`` guarantees the next
        grab sees pixels presented after the press, without guessing a settle
        constant. Bounded by ``timeout`` so a game that stops presenting
        (unfocused / paused) cannot stall the loop; returns True only when a
        post-``stamp`` frame actually arrived.
        """
        if not getattr(self.camera, "is_capturing", False):
            return False
        deadline = time.perf_counter() + timeout
        while True:
            newest = self.latest_frame_time()
            if newest is not None and newest > stamp:
                return True
            if time.perf_counter() >= deadline:
                return False
            time.sleep(0.001)

    def get_screenshot(self):
        if self.camera.is_capturing:
            # Read the most recent buffered frame without waiting for a new
            # desktop update. Waiting here freezes OpenCV mouse handling and
            # repainting whenever the game stops presenting while unfocused.
            frame = self.camera.grab(copy=True)
            while frame is None:
                time.sleep(0.001)
                frame = self.camera.grab(copy=True)
            self._frame_age_ms = self._age_of(self.camera)
            return np.ascontiguousarray(frame)

        # Reuse DXCam's cached frame if the desktop has not changed. This also
        # keeps legacy one-shot callers responsive when their target is idle.
        frame = self.camera.grab(region=self.region, new_frame_only=False)
        while frame is None:
            time.sleep(0.001)
            frame = self.camera.grab(
                region=self.region,
                new_frame_only=False,
            )
        return np.ascontiguousarray(frame)

    def start_stream(self, target_fps=60):
        """Capture continuously so UI work never waits for the next desktop frame."""
        if not self.camera.is_capturing:
            self.camera.start(
                region=self.region,
                target_fps=max(1, int(target_fps)),
                video_mode=True,
            )

    def stop_stream(self):
        if self.camera.is_capturing:
            self.camera.stop()

    @staticmethod
    def list_window_names():
        list_window_names()

    def get_screen_position(self, pos):
        return (pos[0] + self.offset_x, pos[1] + self.offset_y)

    def start(self):
        self.stopped = False
        t = Thread(target=self.run)
        t.start()

    def stop(self):
        self.stopped = True

    def run(self):
        while not self.stopped:
            screenshot = self.get_screenshot()
            self.lock.acquire()
            self.screenshot = screenshot
            self.lock.release()
