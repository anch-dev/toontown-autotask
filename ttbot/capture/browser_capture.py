"""Chromium DevTools Protocol capture for browser-hosted Toontown clients."""
from __future__ import annotations

import time
import cv2
import numpy as np

from ttbot.capture.browser_session import start_session, stop_session


class BrowserCapture:
    """Drop-in capture adapter backed by a dedicated Playwright CDP thread."""

    reads_the_desktop = False

    def __init__(
        self,
        window_name: str | None = None,
        *,
        cdp_url: str = "http://127.0.0.1:9222",
        page_url: str | None = None,
    ):
        self.session = start_session(cdp_url, page_url)
        self.hwnd = None
        self.offset_x = 0
        self.offset_y = 0
        self.w = 1
        self.h = 1
        self.region = (0, 0, 1, 1)
        self._stamp = None
        self._frame_age_ms = None
        self._closed = False
        self._refresh_dimensions()

    def _refresh_dimensions(self):
        size = self.session.call("dimensions")
        self.w = max(1, int(size["width"]))
        self.h = max(1, int(size["height"]))
        self.region = (0, 0, self.w, self.h)

    def start_stream(self, target_fps: int = 60) -> None:
        # CDP screenshots are pulled on demand. The mission loop controls the
        # sampling cadence, avoiding a second polling thread.
        self._refresh_dimensions()

    def stop_stream(self) -> None:
        self.close()

    def get_screenshot(self) -> np.ndarray:
        if self._closed:
            raise RuntimeError("browser capture has been closed")
        try:
            png = self.session.call("screenshot")
        except Exception as exc:
            raise RuntimeError(f"Could not capture the Toontown browser tab: {exc}") from exc
        frame = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Chromium returned an unreadable screenshot")
        self.h, self.w = frame.shape[:2]
        self.region = (0, 0, self.w, self.h)
        self._stamp = time.perf_counter()
        self._frame_age_ms = 0.0
        return np.ascontiguousarray(frame)

    def frame_age_ms(self):
        if self._stamp is None:
            return None
        self._frame_age_ms = (time.perf_counter() - self._stamp) * 1000.0
        return self._frame_age_ms

    def latest_frame_time(self):
        return self._stamp

    def wait_for_frame_after(self, stamp: float, timeout: float = 0.033) -> bool:
        if self._closed:
            return False
        self.get_screenshot()
        return self._stamp is not None and self._stamp > stamp

    def focus(self) -> bool:
        try:
            return bool(self.session.call("focus"))
        except Exception:
            return False

    def is_foreground(self) -> bool:
        try:
            return bool(self.session.call("visible"))
        except Exception:
            return False

    def get_screen_position(self, pos):
        return (int(pos[0]), int(pos[1]))

    @staticmethod
    def list_window_names():
        print("Browser mode: connect to the Toontown tab through the CDP endpoint.")

    def close(self):
        if self._closed:
            return
        self._closed = True
        stop_session(self.session)
