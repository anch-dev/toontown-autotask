import numpy as np
import win32api
import win32gui
import dxcam
import time
from threading import Thread, Lock


class DXCamCapture:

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

        Synthetic keys go to whatever window has focus, so pressing a button on
        the dashboard hands focus to the dashboard and every subsequent arrow
        key is swallowed by it -- the toon stands still, wiggles, and the stall
        watchdog resets a run that never started. Clicks are exempt (they focus
        their target on the way in), which is why the book survey works and
        driving does not.
        """
        try:
            import win32con

            if win32gui.IsIconic(self.hwnd):
                win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
            if win32gui.GetForegroundWindow() == self.hwnd:
                return True
            try:
                win32gui.SetForegroundWindow(self.hwnd)
            except Exception:
                pass
            if win32gui.GetForegroundWindow() == self.hwnd:
                return True
            # A BARE SetForegroundWindow LOSES, and losing costs the whole run
            # (live 2026-08-04). Windows only grants the foreground to a
            # process that already owns it or has just synthesised input, so a
            # bot launched from a background shell -- or one whose own
            # dashboard window took focus on creation -- gets a silent refusal
            # and every arrow key after it lands somewhere else: the toon
            # stands still, the leg reports "no progress for 20s", and the run
            # resets in a loop having never moved. The documented workaround is
            # a stray ALT press, which makes this thread the last input source
            # and re-opens the foreground grant. ALT alone is inert in
            # Toontown, and this only fires when the bot is about to drive.
            for _ in range(3):
                win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
                win32api.keybd_event(
                    win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
                try:
                    win32gui.SetForegroundWindow(self.hwnd)
                except Exception:
                    continue
                if win32gui.GetForegroundWindow() == self.hwnd:
                    return True
        except Exception:
            # Still best-effort: every caller treats False as "say so and try
            # again next tick" rather than as an error.
            return False
        return win32gui.GetForegroundWindow() == self.hwnd

    def is_foreground(self):
        """True while the captured window is the foreground app.

        Synthetic keys go to whatever has focus, so anything the loop presses
        every tick (the F1 coordinate refresh above all) lands in the user's
        browser / editor the moment they alt-tab out. Callers use this to hold
        those presses back rather than spraying them at another window.
        """
        try:
            if self.hwnd == win32gui.GetDesktopWindow():
                # Whole-desktop capture: there is no "our window" to compare
                # against, so never gate anything off.
                return True
            return win32gui.GetForegroundWindow() == self.hwnd
        except Exception:                          # pragma: no cover - defensive
            return True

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
        def winEnumHandler(hwnd, ctx):
            if win32gui.IsWindowVisible(hwnd):
                print(hex(hwnd), win32gui.GetWindowText(hwnd))
        win32gui.EnumWindows(winEnumHandler, None)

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
