"""Playwright input backend for Chromium-hosted Toontown clients."""
from __future__ import annotations

from ttbot.capture.browser_capture import active_page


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
    return _KEY_NAMES.get(value, value.upper() if len(value) == 1 else value)


class BrowserInput:
    """InputBackend implementation sending events to the active game tab."""

    needs_foreground = False

    def __init__(self, hwnd=None, *, dry_run: bool = False):
        self.dry_run = dry_run
        self._pointer = (0, 0)
        self._held = set()

    @property
    def page(self):
        return active_page()

    def key_down(self, key: str, *, repeat: bool = False) -> None:
        name = _key_name(key)
        if self.dry_run or name in self._held:
            return
        self.page.keyboard.down(name)
        self._held.add(name)

    def key_up(self, key: str) -> None:
        name = _key_name(key)
        if name in self._held and not self.dry_run:
            self.page.keyboard.up(name)
        self._held.discard(name)

    def press(self, key: str) -> bool:
        if not self.dry_run:
            self.page.keyboard.press(_key_name(key))
        return True

    def move_to(self, x: int, y: int) -> None:
        self._pointer = (int(x), int(y))
        if not self.dry_run:
            self.page.mouse.move(*self._pointer)

    def click(self, x: int, y: int) -> bool:
        self._pointer = (int(x), int(y))
        if not self.dry_run:
            self.page.mouse.click(*self._pointer)
        return True

    def mouse_down(self) -> None:
        if not self.dry_run:
            self.page.mouse.down()

    def mouse_up(self) -> None:
        if not self.dry_run:
            self.page.mouse.up()

    def drag_move(self, x: int, y: int) -> None:
        self._pointer = (int(x), int(y))
        if not self.dry_run:
            self.page.mouse.move(*self._pointer)

    def position(self):
        return self._pointer

    def release_all(self) -> None:
        if not self.dry_run:
            for key in tuple(self._held):
                try:
                    self.page.keyboard.up(key)
                except Exception:
                    pass
        self._held.clear()
