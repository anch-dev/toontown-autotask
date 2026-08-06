"""Does the game act on synthetic input while ANOTHER window has focus?

The unit tests pin the exact messages that go out.  What only the live game can
answer is whether it acts on them, so this runs the real gestures against the
real client with the foreground deliberately held by a probe window:

  1. keys      -- posts F9 (TTR's screenshot bind) and counts new PNGs in the
                  screenshots folder.  A filesystem side effect, so nothing has
                  to be inferred from pixels.  The files are deleted after.
  2. pointer   -- posts WM_MOUSEMOVE onto the Shticker book corner and off it,
                  and measures that corner of the capture (the icon has a
                  distinct hover image).  INFORMATIONAL, not pass/fail: a bare
                  posted move only reaches the mouse watcher while the physical
                  cursor is inside the window, and the bot only uses one to
                  PARK the pointer off a button.  Clicks do not depend on it.
  3. driving   -- holds an arrow key the way KeyController does and reads the
                  toon's HEADING off the F1 panel before and after.  Turning on
                  the spot, then turning back.
  4. click     -- clicks the book toggle open and shut.

    .\\venv\\Scripts\\python.exe -m tools.probe_input_backends

``--backend foreground`` runs the same four against pyautogui, which should
fail all of them while unfocused -- that is the control, and it is worth seeing
once so the pass means something.

The real cursor is parked off the game window for the duration and put back
afterwards: while it sits inside the client area Windows keeps delivering
genuine pointer motion, which overrides the posted position between a move and
a click.
"""
from __future__ import annotations

import argparse
import os
import time
import tkinter as tk
from pathlib import Path

import numpy as np
import win32api
import win32con
import win32gui

from ttbot.capture.wgc_capture import WgcCapture
from ttbot.input.backends import BACKENDS, create_input
from ttbot.mission.street_runtime import CoordinateReader

SHOTS = Path(r"C:\Program Files (x86)\Toontown Rewritten\screenshots")
BOOK_TOGGLE_FRAC = (0.9525, 0.9333)
BOOK_ICON_ROI_FRAC = (0.88, 0.83, 1.0, 1.0)
PARK_POINT = (300, -700)


class Probe:
    def __init__(self, backend_name: str, window: str) -> None:
        self.capture = WgcCapture(window)
        self.capture.start_stream(target_fps=120)
        self.hwnd = self.capture.hwnd
        self.input = create_input(backend_name, self.hwnd)
        self.reader = CoordinateReader()
        self.backend_name = backend_name
        self.root = None
        self.saved_cursor = win32api.GetCursorPos()
        time.sleep(1.0)

    # -- environment --------------------------------------------------------
    def take_foreground(self) -> bool:
        self.root = tk.Tk()
        self.root.title("probe -- holding the foreground")
        self.root.geometry("460x110+60+60")
        tk.Label(self.root,
                 text="probe holds focus; the game must respond anyway").pack(
            expand=True)
        self.root.update()
        self.root.focus_force()
        for _ in range(4):
            win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
            win32api.keybd_event(win32con.VK_MENU, 0,
                                 win32con.KEYEVENTF_KEYUP, 0)
            try:
                win32gui.SetForegroundWindow(self.root.winfo_id())
            except Exception:
                pass
            self.root.update()
            if win32gui.GetForegroundWindow() != self.hwnd:
                break
        try:
            win32api.SetCursorPos(PARK_POINT)
        except Exception:
            pass
        return win32gui.GetForegroundWindow() != self.hwnd

    def release(self) -> None:
        if self.root is not None:
            self.root.destroy()
            self.root = None
        try:
            win32api.SetCursorPos(self.saved_cursor)
        except Exception:
            pass
        self.capture.stop_stream()

    def pump(self, seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if self.root is not None:
                self.root.update()
            time.sleep(0.02)

    # -- helpers ------------------------------------------------------------
    def screen_point(self, frac) -> tuple[int, int]:
        fx = int(frac[0] * self.capture.w) + self.capture.offset_x
        fy = int(frac[1] * self.capture.h) + self.capture.offset_y
        return fx, fy

    def corner(self) -> np.ndarray:
        frame = self.capture.get_screenshot()
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = BOOK_ICON_ROI_FRAC
        return frame[int(y0 * h):int(y1 * h),
                     int(x0 * w):int(x1 * w)].astype(np.int16)

    def heading(self) -> float | None:
        """Read H off the F1 panel, refreshing it first."""
        for _ in range(8):
            self.input.press("f1")
            self.pump(0.12)
            _, result = self.reader.read(self.capture.get_screenshot())
            if "h" in result.coordinates:
                return result.coordinates["h"]
        return None

    # -- the four checks ----------------------------------------------------
    def check_keys(self) -> str:
        before = set(SHOTS.glob("*.png")) if SHOTS.is_dir() else set()
        if not SHOTS.is_dir():
            return "SKIP (screenshots folder not found)"
        for _ in range(2):
            self.input.press("f9")
            self.pump(0.8)
        self.pump(1.2)
        new = set(SHOTS.glob("*.png")) - before
        for path in new:
            try:
                os.remove(path)
            except OSError:
                pass
        return f"{'PASS' if new else 'FAIL'} ({len(new)} screenshot(s) written)"

    def check_pointer(self) -> str:
        away = self.screen_point((0.30, 0.30))
        onto = self.screen_point(BOOK_TOGGLE_FRAC)
        self.input.move_to(*away)
        self.pump(1.2)
        a = self.corner()
        self.input.move_to(*onto)
        self.pump(1.5)
        b = self.corner()
        self.input.move_to(*away)
        self.pump(1.2)
        c = self.corner()

        def delta(x, y):
            n = min(x.shape[0], y.shape[0]), min(x.shape[1], y.shape[1])
            return float(np.abs(x[:n[0], :n[1]] - y[:n[0], :n[1]]).mean())

        onto_delta, noise = delta(a, b), delta(a, c)
        landed = onto_delta > max(2.0, noise * 4)
        # Expected to be "not landed" with the cursor parked away -- see the
        # posted_input docstring. Reported either way so the behaviour is
        # visible rather than assumed.
        return (f"{'landed' if landed else 'no-op (expected: cursor parked)'} "
                f"(hover delta {onto_delta:.2f}, noise floor {noise:.2f})")

    def check_driving(self) -> str:
        start = self.heading()
        if start is None:
            return "SKIP (no heading on the F1 panel)"
        results = []
        for key in ("left", "right"):
            before = self.heading()
            self.input.key_down(key)
            end = time.perf_counter() + 0.8
            while time.perf_counter() < end:
                self.input.key_down(key, repeat=True)   # as KeyController does
                self.pump(0.033)
            self.input.key_up(key)
            self.pump(0.5)
            after = self.heading()
            if before is None or after is None:
                results.append(f"{key}: unreadable")
                continue
            turned = abs((after - before + 180.0) % 360.0 - 180.0)
            results.append(f"{key}: {turned:.0f} deg")
        turned_at_all = any("deg" in r and float(r.split()[1]) > 10 for r in results)
        return f"{'PASS' if turned_at_all else 'FAIL'} ({', '.join(results)})"

    def check_click(self) -> str:
        book = self.screen_point(BOOK_TOGGLE_FRAC)

        def paper() -> float:
            frame = self.capture.get_screenshot()
            h, w = frame.shape[:2]
            mid = frame[int(0.25 * h):int(0.75 * h), int(0.25 * w):int(0.75 * w)]
            # The book page is a big pale block; the world rarely is.
            return float((mid.min(axis=2) > 150).mean())

        before = paper()
        self.input.click(*book)
        self.pump(2.2)
        opened = paper()
        self.input.click(*book)
        self.pump(2.2)
        closed = paper()
        # The book page is a big pale block over a world that is mostly not:
        # measured 0.05 -> 0.26 -> 0.05 on two clean toggles, so 0.10 is well
        # inside the gap without being the noise floor.
        ok = opened > before + 0.10 and closed < opened - 0.10
        if opened > before + 0.10 and not ok:
            self.input.press("f8")             # leave nothing open
            self.pump(1.5)
        return (f"{'PASS' if ok else 'FAIL'} (pale fraction "
                f"{before:.2f} -> {opened:.2f} -> {closed:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", default="Toontown Rewritten")
    parser.add_argument("--backend", choices=BACKENDS, default="posted")
    args = parser.parse_args()

    probe = Probe(args.backend, args.window)
    try:
        unfocused = probe.take_foreground()
        print(f"backend={args.backend}  game unfocused={unfocused}  "
              f"frame={probe.capture.w}x{probe.capture.h}")
        if not unfocused:
            print("WARNING: could not take the foreground away; "
                  "the result proves nothing")
        for label, check in (
            ("1. keys (F9 screenshot)", probe.check_keys),
            ("2. pointer (book hover)", probe.check_pointer),
            ("3. driving (held arrow)", probe.check_driving),
            ("4. click (book toggle)", probe.check_click),
        ):
            print(f"  {label:<26} {check()}")
    finally:
        probe.release()


if __name__ == "__main__":
    main()
