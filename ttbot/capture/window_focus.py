"""Foreground handling shared by every capture backend.

Focus is a *capture-adjacent* concern rather than a capture one: no backend
needs the window focused to read pixels (:mod:`ttbot.capture.wgc_capture`
reads a covered, unfocused window at full rate), but ``pyautogui`` delivers
synthetic input to whatever holds the foreground, so the driving path has to
ask about it and sometimes take it.  Both backends answer identically, and the
live lessons below are expensive enough that they should exist once.
"""
from __future__ import annotations

import win32api
import win32con
import win32gui


def focus_window(hwnd: int) -> bool:
    """Bring ``hwnd`` to the foreground; True if it took.

    Synthetic keys go to whatever window has focus, so pressing a button on
    the dashboard hands focus to the dashboard and every subsequent arrow
    key is swallowed by it -- the toon stands still, wiggles, and the stall
    watchdog resets a run that never started. Clicks are exempt (they focus
    their target on the way in), which is why the book survey works and
    driving does not.

    **A BARE SetForegroundWindow LOSES, and losing costs the whole run**
    (live 2026-08-04). Windows only grants the foreground to a process that
    already owns it or has just synthesised input, so a bot launched from a
    background shell -- or one whose own dashboard window took focus on
    creation -- gets a silent refusal and every arrow key after it lands
    somewhere else: the toon stands still, the leg reports "no progress for
    20s", and the run resets in a loop having never moved. The documented
    workaround is a stray ALT press, which makes this thread the last input
    source and re-opens the foreground grant. ALT alone is inert in Toontown,
    and this only fires when the bot is about to drive.
    """
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        for _ in range(3):
            win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
            win32api.keybd_event(
                win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
            try:
                win32gui.SetForegroundWindow(hwnd)
            except Exception:
                continue
            if win32gui.GetForegroundWindow() == hwnd:
                return True
    except Exception:
        # Still best-effort: every caller treats False as "say so and try
        # again next tick" rather than as an error.
        return False
    return win32gui.GetForegroundWindow() == hwnd


def is_window_foreground(hwnd: int) -> bool:
    """True while ``hwnd`` is the foreground app.

    Synthetic keys go to whatever has focus, so anything the loop presses
    every tick (the F1 coordinate refresh above all) lands in the user's
    browser / editor the moment they alt-tab out. Callers use this to hold
    those presses back rather than spraying them at another window.

    Whole-desktop capture has no "our window" to compare against, so it never
    gates anything off.
    """
    try:
        if hwnd == win32gui.GetDesktopWindow():
            return True
        return win32gui.GetForegroundWindow() == hwnd
    except Exception:                          # pragma: no cover - defensive
        return True


def list_window_names() -> None:
    """Print every visible top-level window, for finding ``--window``."""
    def handler(hwnd, _ctx):
        if win32gui.IsWindowVisible(hwnd):
            print(hex(hwnd), win32gui.GetWindowText(hwnd))

    win32gui.EnumWindows(handler, None)
