"""Playwright input backend for Chromium-hosted Toontown clients."""
from __future__ import annotations

from ttbot.capture.browser_session import active_session


_KEY_NAMES = {
    "ctrl": "Control", "ctrlleft": "Control", "control": "Control",
    "shift": "Shift", "alt": "Alt", "esc": "Escape", "escape": "Escape",
    "enter": "Enter", "return": "Enter", "space": "Space",
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft",
    "right": "ArrowRight", "pageup": "PageUp", "pagedown": "PageDown",
    "backspace": "Backspace", "delete": "Delete", "insert": "Insert",
    "home": "Home", "end": "End", "tab": "Tab",
}


def _key_name(key: str) -> str:
    value = str(key).lower()
    if value in _KEY_NAMES:
        return _KEY_NAMES[value]
    if len(value) == 1:
        return value.upper()
    if value.startswith("f") and value[1:].isdigit():
        return value.upper()
    return value


class BrowserInput:
    """InputBackend implementation routing all events through the CDP thread."""

    needs_foreground = False

    def __init__(self, hwnd=None, *, dry_run: bool = False):
        self.dry_run = dry_run
        self._pointer = (0, 0)
        self._held = set()

    @property
    def session(self):
        return active_session()

    def key_down(self, key: str, *, repeat: bool = False) -> None:
        name = _key_name(key)
        if self.dry_run or name in self._held:
            return
        self.session.call("key_down", name)
        self._held.add(name)

    def key_up(self, key: str) -> None:
        name = _key_name(key)
        if name in self._held and not self.dry_run:
            self.session.call("key_up", name)
        self._held.discard(name)

    def press(self, key: str) -> bool:
        if not self.dry_run:
            self.session.call("key_press", _key_name(key))
        return True

    def move_to(self, x: int, y: int) -> None:
        self._pointer = (int(x), int(y))
        if not self.dry_run:
            self.session.call("mouse_move", *self._pointer)

    def click(self, x: int, y: int) -> bool:
        self._pointer = (int(x), int(y))
        if not self.dry_run:
            self.session.call("mouse_click", *self._pointer)
        return True

    def mouse_down(self) -> None:
        if not self.dry_run:
            self.session.call("mouse_down")

    def mouse_up(self) -> None:
        if not self.dry_run:
            self.session.call("mouse_up")

    def drag_move(self, x: int, y: int) -> None:
        self.move_to(x, y)

    def position(self):
        return self._pointer

    def release_all(self) -> None:
        for key in tuple(self._held):
            self.key_up(key)
