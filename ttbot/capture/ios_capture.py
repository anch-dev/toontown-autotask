"""Capture adapter for frames streamed from an iPhone over the LAN bridge."""
from __future__ import annotations
import time
import numpy as np
from ttbot.remote.ios_hub import active_hub

class IOSCapture:
    reads_the_desktop = False
    def __init__(self, window_name=None, *, cdp_url=None):
        self.hub = active_hub()
        self.hwnd = None
        self.offset_x = self.offset_y = 0
        self.w = self.h = 1
        self.region = (0, 0, 1, 1)
        self._stamp = None
    def start_stream(self, target_fps: int = 15): return None
    def stop_stream(self): return None
    def get_screenshot(self):
        frame, stamp = self.hub.latest_frame()
        if stamp is None or time.perf_counter() - stamp > 1.5:
            raise RuntimeError("iPhone frame stream is stale (>1.5s); stopping automation until fresh frames resume")
        self.h, self.w = frame.shape[:2]
        self.region = (0, 0, self.w, self.h)
        self._stamp = stamp
        return np.ascontiguousarray(frame)
    def frame_age_ms(self):
        if self._stamp is None: return None
        return (time.perf_counter() - self._stamp) * 1000
    def latest_frame_time(self): return self._stamp
    def wait_for_frame_after(self, stamp: float, timeout: float = 0.2) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _, current = self.hub.latest_frame()
            if current is not None and current > stamp:
                self._stamp = current
                return True
            time.sleep(0.01)
        return False
    def focus(self): return self.hub.connected
    def is_foreground(self): return self.hub.connected
    def get_screen_position(self, pos): return (int(pos[0]), int(pos[1]))
    @staticmethod
    def list_window_names(): print("iOS bridge: connect AutoTask on the iPhone over the LAN.")
    def close(self): return None
