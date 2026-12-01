"""Chromium DevTools Protocol capture for browser-hosted Toontown clients.

Connects to an already-running Chrome, Edge, or Electron Chromium instance
with remote debugging enabled. Frames are captured from the game tab's
viewport; no Windows HWND or desktop capture is involved.
"""
from __future__ import annotations

import time
from urllib.parse import urlparse

import cv2
import numpy as np


_active_capture = None


def active_page():
    """Return the page owned by the active BrowserCapture for input routing."""
    if _active_capture is None or _active_capture.page is None:
        raise RuntimeError("browser capture is not connected")
    return _active_capture.page


class BrowserCapture:
    """Drop-in capture adapter backed by Playwright's Chromium CDP connection."""

    reads_the_desktop = False

    def __init__(
        self,
        window_name: str | None = None,
        *,
        cdp_url: str = "http://127.0.0.1:9222",
        page_url: str | None = None,
    ):
        global _active_capture
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Browser mode requires Playwright. Install requirements.txt "
                "and run the browser with remote debugging enabled."
            ) from exc

        self.cdp_url = cdp_url
        self.page_url = page_url
        self._playwright = sync_playwright().start()
        try:
            self.browser = self._playwright.chromium.connect_over_cdp(cdp_url)
            self.context = self._choose_context()
            self.page = self._choose_page()
            self.page.bring_to_front()
            self._refresh_dimensions()
        except Exception:
            self._playwright.stop()
            raise

        self.hwnd = None
        self.offset_x = 0
        self.offset_y = 0
        self.region = (0, 0, self.w, self.h)
        self._stamp = None
        self._frame_age_ms = None
        self._closed = False
        _active_capture = self

    def _choose_context(self):
        contexts = self.browser.contexts
        if not contexts:
            raise RuntimeError(
                "No browser context found at the CDP endpoint. Open "
                "Toontown: Anywhere in the debugging browser first."
            )
        return contexts[0]

    def _choose_page(self):
        pages = list(self.context.pages)
        if self.page_url:
            for page in pages:
                if page.url.startswith(self.page_url):
                    return page
        for page in pages:
            if "toontown.puffsco.com" in page.url:
                return page
        for page in pages:
            try:
                if page.locator("canvas").count():
                    return page
            except Exception:
                continue
        if pages:
            return pages[-1]
        raise RuntimeError(
            "No tab is open. Open https://toontown.puffsco.com/play/?install=0 "
            "in the browser connected to the CDP endpoint."
        )

    def _refresh_dimensions(self):
        size = self.page.evaluate(
            "() => ({width: window.innerWidth, height: window.innerHeight})"
        )
        self.w = max(1, int(size["width"]))
        self.h = max(1, int(size["height"]))
        self.region = (0, 0, self.w, self.h)

    def start_stream(self, target_fps: int = 60) -> None:
        # CDP screenshots are pulled on demand. The mission loop already
        # controls sampling cadence, avoiding a second polling thread.
        self._refresh_dimensions()

    def stop_stream(self) -> None:
        self.close()

    def get_screenshot(self) -> np.ndarray:
        if self._closed:
            raise RuntimeError("browser capture has been closed")
        try:
            png = self.page.screenshot(
                type="png", full_page=False, animations="disabled"
            )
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
            self.page.bring_to_front()
            return True
        except Exception:
            return False

    def is_foreground(self) -> bool:
        try:
            return self.page.evaluate("() => document.visibilityState === 'visible'")
        except Exception:
            return False

    def get_screen_position(self, pos):
        # Browser screenshots and Playwright mouse coordinates share viewport
        # CSS-pixel coordinates, so there is no desktop offset to add.
        return (int(pos[0]), int(pos[1]))

    @staticmethod
    def list_window_names():
        print("Browser mode: connect to the Toontown tab through the CDP endpoint.")

    def close(self):
        global _active_capture
        if self._closed:
            return
        self._closed = True
        if _active_capture is self:
            _active_capture = None
        try:
            self._playwright.stop()
        except Exception:
            pass
