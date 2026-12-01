"""Pick an input backend, and hold the one this process is using.

Every synthetic key and click in the run goes through one object, because
"where does input land" is a property of the PROCESS, not of a call site: a
run that posted its arrow keys and clicked with pyautogui would drive a
background window and click at the foreground.

The module-level default exists because the presses are issued from deep
inside the perception and recovery paths -- ``Perception.read`` sends the F1
refresh, ``tap_key`` sends the indoor camera cycle -- and threading a backend
through every one of them would be a far larger change than the feature
warrants.  ``main()`` calls :func:`install` once; everything that wants to be
testable still takes an explicit ``input=``.
"""
from __future__ import annotations

from typing import Protocol

#: ``--input-backend`` choices.
BACKENDS = ("posted", "foreground", "browser", "ios")

#: The default.  Posted messages reach the game whatever holds the foreground,
#: which is the whole point; ``foreground`` is the retreat and is what every
#: run before 2026-08-06 used.
DEFAULT_BACKEND = "posted"


class InputBackend(Protocol):
    """What the bot needs of an input device.

    Coordinates are SCREEN coordinates in every method, matching pyautogui, so
    that no call site has to change how it converts a frame point -- the
    posted backend does its own ``ScreenToClient`` at the last moment.
    """

    dry_run: bool

    def key_down(self, key: str, *, repeat: bool = False) -> None: ...
    def key_up(self, key: str) -> None: ...
    def press(self, key: str) -> bool: ...
    def move_to(self, x: int, y: int) -> None: ...
    def click(self, x: int, y: int) -> bool: ...
    def mouse_down(self) -> None: ...
    def mouse_up(self) -> None: ...
    def drag_move(self, x: int, y: int) -> None: ...
    def position(self) -> tuple[int, int]: ...

    @property
    def needs_foreground(self) -> bool: ...


_installed: InputBackend | None = None


def create_input(backend: str, hwnd: int | None, *, dry_run: bool = False):
    """Build the input backend named ``backend``.

    Raises ``ValueError`` for an unknown name rather than falling back, for the
    same reason the capture factory does: a typo in an overnight command line
    should fail at start-up, not run the wrong thing all night.
    """
    if backend == "posted":
        from ttbot.input.posted_input import PostedInput

        if hwnd is None:
            raise ValueError(
                "the posted input backend needs a window to post at; "
                "use --input-backend foreground for whole-desktop capture"
            )
        return PostedInput(hwnd, dry_run=dry_run)
    if backend == "foreground":
        from ttbot.input.foreground_input import ForegroundInput

        return ForegroundInput(hwnd, dry_run=dry_run)
    if backend == "browser":
        from ttbot.input.browser_input import BrowserInput

        return BrowserInput(hwnd, dry_run=dry_run)
    if backend == "ios":
        from ttbot.input.ios_input import IOSInput

        return IOSInput(hwnd, dry_run=dry_run)
    raise ValueError(
        f"unknown input backend {backend!r}; expected one of "
        + ", ".join(BACKENDS)
    )


def install(backend: InputBackend) -> None:
    """Make ``backend`` this process's input device."""
    global _installed
    _installed = backend


def current() -> InputBackend:
    """The installed backend, or the pyautogui one.

    Falling back to ``foreground`` rather than raising keeps every tool and
    test that never calls :func:`install` behaving exactly as it did before
    this module existed.
    """
    global _installed
    if _installed is None:
        from ttbot.input.foreground_input import ForegroundInput

        _installed = ForegroundInput()
    return _installed


def reset() -> None:
    """Forget the installed backend (tests)."""
    global _installed
    _installed = None
