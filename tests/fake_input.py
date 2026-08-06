"""A recording stand-in for the input backend, for tests that assert on keys.

Before 2026-08-06 these tests patched ``street_runtime.pg`` -- the module's
pyautogui import -- which worked only because there was exactly one way to send
a key.  There are two now, and the thing worth asserting is not "pyautogui was
called" but "the key went out", so the double sits at the backend seam instead.
"""
from __future__ import annotations

from contextlib import contextmanager

from ttbot.input import backends as input_backends


class FakeInput:
    """Records every verb; ``events`` is the assertion surface.

    ``needs_foreground`` is a constructor argument because it is the one thing
    the two real backends genuinely disagree about, and the F1 gate branches on
    it -- a test that wants the old focus behaviour asks for True.
    """

    def __init__(self, *, needs_foreground: bool = True,
                 press_result: bool = True, click_result: bool = True) -> None:
        self.events: list[tuple] = []
        self.dry_run = False
        self._needs_foreground = needs_foreground
        self._press_result = press_result
        self._click_result = click_result
        self.pointer = (0, 0)

    @property
    def needs_foreground(self) -> bool:
        return self._needs_foreground

    def key_down(self, key: str, *, repeat: bool = False) -> None:
        self.events.append(("down", key))

    def key_up(self, key: str) -> None:
        self.events.append(("up", key))

    def press(self, key: str) -> bool:
        self.events.append(("press", key))
        return self._press_result

    def move_to(self, x: int, y: int) -> None:
        self.pointer = (int(x), int(y))
        self.events.append(("move", int(x), int(y)))

    def drag_move(self, x: int, y: int) -> None:
        self.pointer = (int(x), int(y))
        self.events.append(("drag", int(x), int(y)))

    def click(self, x: int, y: int) -> bool:
        self.pointer = (int(x), int(y))
        self.events.append(("click", int(x), int(y)))
        return self._click_result

    def mouse_down(self) -> None:
        self.events.append(("mouse_down",))

    def mouse_up(self) -> None:
        self.events.append(("mouse_up",))

    def position(self) -> tuple[int, int]:
        return self.pointer

    # -- convenience --------------------------------------------------------
    def keys(self, verb: str) -> list[str]:
        return [event[1] for event in self.events if event[0] == verb]


@contextmanager
def installed(backend: FakeInput | None = None):
    """Install ``backend`` as the process input device for the block."""
    backend = backend if backend is not None else FakeInput()
    try:
        input_backends.install(backend)
        yield backend
    finally:
        input_backends.reset()
