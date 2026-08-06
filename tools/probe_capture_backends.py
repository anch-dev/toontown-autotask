"""Compare the capture backends against the live game, covered and uncovered.

The unit tests cover the crop maths and the push-to-pull adapter with no game
running.  What they cannot answer is the question the WGC backend exists for:
**can the bot still read the coordinate panel with another window on top of the
game?**  This runs both backends through the real
:class:`ttbot.mission.street_runtime.CoordinateReader` in three phases and
prints the answer.

    .\\venv\\Scripts\\python.exe -m tools.probe_capture_backends

Phases, ~6 s each:

  1. clear      -- nothing over the game
  2. covered    -- an opaque topmost window sits over it
  3. clear      -- the cover is destroyed again

Expect phase 2 to read normally under ``wgc`` and to collapse under ``dxcam``.

The F1 refresh is posted to the window (``PostMessage``) rather than typed, so
the probe never has to steal the foreground and the measurement is not about
focus.  Nothing else is sent: F1 only redraws Toontown's coordinate bubble.
"""
from __future__ import annotations

import argparse
import ctypes
import time
import tkinter as tk

import win32gui

from ttbot.capture.backends import BACKENDS, create_capture
from ttbot.mission.street_runtime import CoordinateReader

_VK_F1 = 0x70
_WM_KEYDOWN, _WM_KEYUP = 0x0100, 0x0101


def press_f1(hwnd: int) -> None:
    """Post the coordinate-panel refresh straight at the window.

    Posted rather than synthesised so an unfocused or covered game still gets
    it -- otherwise phase 2 would be measuring focus, not occlusion.
    """
    user32 = ctypes.windll.user32
    scan = user32.MapVirtualKeyW(_VK_F1, 0)
    user32.PostMessageW(hwnd, _WM_KEYDOWN, _VK_F1, 1 | (scan << 16))
    time.sleep(0.02)
    user32.PostMessageW(hwnd, _WM_KEYUP, _VK_F1,
                        1 | (scan << 16) | (1 << 30) | (1 << 31))


def make_cover(hwnd: int) -> tk.Tk:
    """An opaque, topmost window exactly over the game."""
    rect = win32gui.GetWindowRect(hwnd)
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg="#101820")
    root.geometry(
        f"{rect[2] - rect[0]}x{rect[3] - rect[1]}"
        f"+{max(0, rect[0])}+{max(0, rect[1])}"
    )
    tk.Label(root, text="probe: the game is covered", fg="#8899aa",
             bg="#101820", font=("Segoe UI", 18)).pack(expand=True)
    root.update()
    return root


def sample(capture, reader, hwnd, seconds, cover=None):
    """Read the panel for ``seconds``; return (reads_with_values, attempts)."""
    good = attempts = 0
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        press_f1(hwnd)
        time.sleep(0.09)
        try:
            frame = capture.get_screenshot()
        except RuntimeError:                   # minimised: no frames at all
            attempts += 1
            continue
        _, result = reader.read(frame)
        attempts += 1
        if result.coordinates:
            good += 1
        if cover is not None:
            cover.update()
        time.sleep(0.03)
    return good, attempts


def run_backend(name: str, window: str, seconds: float) -> None:
    print(f"\n=== {name} ===")
    capture = create_capture(name, window)
    hwnd = capture.hwnd
    capture.start_stream(target_fps=120)
    reader = CoordinateReader()
    time.sleep(1.0)
    try:
        good, total = sample(capture, reader, hwnd, seconds)
        print(f"  1. clear     coordinate reads {good}/{total}")

        cover = make_cover(hwnd)
        try:
            good, total = sample(capture, reader, hwnd, seconds, cover=cover)
        finally:
            cover.destroy()
        print(f"  2. COVERED   coordinate reads {good}/{total}")

        time.sleep(1.0)
        good, total = sample(capture, reader, hwnd, seconds)
        print(f"  3. clear     coordinate reads {good}/{total}")
    finally:
        capture.stop_stream()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", default="Toontown Rewritten")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--backend", choices=BACKENDS, action="append",
                        help="repeatable; default is both")
    args = parser.parse_args()

    for name in args.backend or list(BACKENDS):
        run_backend(name, args.window, args.seconds)


if __name__ == "__main__":
    main()
