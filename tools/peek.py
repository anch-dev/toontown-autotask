"""Grab one frame of the game window and save it. Claude's eyes during a live run.

    python -m tools.peek [out.png]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# DPI awareness BEFORE anything reads a window rectangle.  An unaware process
# reads the game's 822x656 window as 548x437 and every crop lands in the wrong
# place -- the same call run_bot_supervised makes, and for the same reason.
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import cv2  # noqa: E402

from ttbot.capture.dxcam_capture import DXCamCapture  # noqa: E402


def grab():
    """One frame via dxcam.

    NOT BitBlt: the client is a hardware-accelerated Panda3D window and
    GetWindowDC/BitBlt reads it as solid black, which looks exactly like a
    loading screen and would have me diagnosing the wrong thing all night.
    """
    cap = DXCamCapture("Toontown Rewritten")
    cap.start()
    try:
        frame = None
        for _ in range(40):
            frame = cap.get_screenshot()
            if frame is not None:
                return frame
            time.sleep(0.1)
        return frame
    finally:
        cap.stop()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "build/peek.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    frame = grab()
    if frame is None:
        print("no frame")
        return 1
    cv2.imwrite(out, frame)
    print(f"wrote {out} {frame.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
