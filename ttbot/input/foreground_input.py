"""The pyautogui backend: synthetic input aimed at whatever holds the foreground.

What the bot has always done, kept as the one-flag retreat from
:mod:`ttbot.input.posted_input` and as the only thing that can drive a window
whose message loop ignores posted input.  Its two costs are structural rather
than incidental, and both are why the posted backend exists: the game must own
the foreground for the whole run, and any window that steals focus -- the
dashboard, the user's editor -- silently eats every keypress after it.
"""
from __future__ import annotations

import win32api
import win32con

_failsafe_noted = False


class ForegroundInput:
    """Device-level input via pyautogui.  Coordinates are SCREEN coordinates."""

    def __init__(self, hwnd: int | None = None, *, dry_run: bool = False) -> None:
        self.hwnd = hwnd
        self.dry_run = dry_run

    @staticmethod
    def _pg():
        """pyautogui, with its global pause disabled.

        ``PAUSE`` defaults to 0.1 s AFTER every call, which the drivers each
        used to zero by hand at start-up.  It belongs here: it is a property of
        this backend, it is meaningless to the posted one, and a run that
        forgot it spent a tenth of a second per keypress on a 30 Hz loop.
        """
        import pyautogui                       # deferred: game-only dependency

        pyautogui.PAUSE = 0
        return pyautogui

    # ------------------------------------------------------------------ keys
    def key_down(self, key: str, *, repeat: bool = False) -> None:
        if not self.dry_run:
            self._pg().keyDown(key)

    def key_up(self, key: str) -> None:
        if not self.dry_run:
            self._pg().keyUp(key)

    def press(self, key: str) -> bool:
        """One synthetic key press; False if pyautogui's fail-safe refused it.

        **A run must not die because the USER's mouse is in a screen corner.**
        pyautogui checks ``FAILSAFE_POINTS`` -- all four corners -- at the start
        of every call including keyboard ones, and raises ``FailSafeException``
        if the cursor is sitting on one.  That is its abort channel, and it is a
        good one for a script somebody is watching; here it is a hazard, because
        the F1 refresh runs 30x a second on the loop thread with nothing above
        it to catch anything.  Live 2026-08-05 the game window sat flush against
        the screen's top-left, so its OWN top-left corner IS ``(0, 0)`` -- a user
        reaching for the game with the mouse ends the run, which is what
        happened: the fishing click and its pointer park both completed and
        printed, and the next tick's F1 press raised.

        Nothing is disabled globally.  This bot already has a deliberate abort
        (Escape), so the corner is redundant as a stop; what it must not be is a
        crash.  A refused press degrades to exactly the path the not-foreground
        case already takes -- the panel goes stale rather than absent -- which
        is a designed, tested behaviour rather than a new one.
        """
        if self.dry_run:
            return True
        try:
            self._pg().press(key)
            return True
        except Exception as exc:               # pragma: no cover - live only
            if type(exc).__name__ != "FailSafeException":
                raise
            global _failsafe_noted
            if not _failsafe_noted:
                _failsafe_noted = True
                print(
                    "note: the pointer is in a screen corner, so pyautogui is "
                    "refusing synthetic input -- the coordinate panel will go "
                    "stale until it moves. Press Escape to stop the bot, or "
                    "use --input-backend posted, which has no fail-safe."
                )
            return False

    # ----------------------------------------------------------------- mouse
    def move_to(self, x: int, y: int) -> None:
        if self.dry_run:
            return
        pg = self._pg()
        try:
            # The caller is usually mid-gesture and pyautogui's global 0.1 s
            # pause would stretch it out of shape.
            pg.moveTo(int(x), int(y), _pause=False)
        except TypeError:                      # pragma: no cover - older pyautogui
            pg.moveTo(int(x), int(y))

    def click(self, x: int, y: int) -> bool:
        """Click; False if the screen-corner fail-safe refused it.

        Same hazard as :meth:`press` and the same answer -- a refused click is
        a click that did not land, which every caller already retries, where an
        uncaught ``FailSafeException`` would end the run.
        """
        if self.dry_run:
            return True
        try:
            self._pg().click(int(x), int(y))
            return True
        except Exception as exc:               # pragma: no cover - live only
            if type(exc).__name__ != "FailSafeException":
                raise
            return False

    def mouse_down(self) -> None:
        if not self.dry_run:
            self._pg().mouseDown()

    def mouse_up(self) -> None:
        if not self.dry_run:
            self._pg().mouseUp()

    def drag_move(self, x: int, y: int) -> None:
        """A move with the button held is just a move for a real device."""
        self.move_to(x, y)

    def position(self) -> tuple[int, int]:
        if self.dry_run:
            return (0, 0)
        pos = self._pg().position()
        return (int(pos[0]), int(pos[1]))

    # ---------------------------------------------------------------- window
    @property
    def needs_foreground(self) -> bool:
        """True: device-level input lands wherever the foreground is."""
        return True


def is_escape_pressed() -> bool:
    return bool(win32api.GetAsyncKeyState(win32con.VK_ESCAPE) & 0x8000)
