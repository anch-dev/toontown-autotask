import numpy as np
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
            if win32gui.IsIconic(self.hwnd):
                import win32con

                win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(self.hwnd)
        except Exception:
            # Windows refuses foreground changes from a background process in
            # some states; the caller only ever treats this as best-effort.
            return False
        return win32gui.GetForegroundWindow() == self.hwnd

    def get_screenshot(self):
        if self.camera.is_capturing:
            # Read the most recent buffered frame without waiting for a new
            # desktop update. Waiting here freezes OpenCV mouse handling and
            # repainting whenever the game stops presenting while unfocused.
            frame = self.camera.grab(copy=True)
            while frame is None:
                time.sleep(0.001)
                frame = self.camera.grab(copy=True)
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
