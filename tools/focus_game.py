"""Bring the game window to the front.  Claude's hands, next to tools/peek.py.

    python -m tools.focus_game

Run it AFTER launching the bot, not just before.  ``Start-Process`` hands the
foreground to the new console, which then sits on top of the 822x656 client:
every capture reads the console, the coordinate panel never parses, and the
run dies in a RESET the game cannot serve.  The bot's own recorded frames show
it plainly -- a window full of ``book icon not confirmed in its corner``.

A bare ``SetForegroundWindow`` from a shell LOSES ("No error message is
available"): Windows only grants the foreground to a process that already owns
it or has just synthesised input.  The stray ALT below is the documented
workaround -- it makes this thread the last input source -- and ALT alone is
inert in Toontown.  Same trick, same reason, as ``DXCamCapture.focus``.
"""

import ctypes
import sys
import time

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:                                  # pragma: no cover - Windows only
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import win32api  # noqa: E402
import win32con  # noqa: E402
import win32gui  # noqa: E402

WINDOW = "Toontown Rewritten"


def focus(title=WINDOW, attempts=6):
    """True once ``title`` holds the foreground."""
    hwnd = win32gui.FindWindow(None, title)
    if not hwnd:
        return False
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    for _ in range(attempts):
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
        win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
        time.sleep(0.2)
    return win32gui.GetForegroundWindow() == hwnd


def main(argv=None):
    title = (argv or sys.argv[1:] or [WINDOW])[0]
    ok = focus(title)
    print(f"{'focused' if ok else 'FAILED to focus'}: "
          f"{win32gui.GetWindowText(win32gui.GetForegroundWindow())!r}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
