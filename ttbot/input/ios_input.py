"""Input backend forwarding game controls to the connected iPhone."""
from __future__ import annotations
from ttbot.remote.ios_hub import active_hub

_KEY_NAMES = {
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft",
    "right": "ArrowRight", "ctrl": "Control", "ctrlleft": "Control",
    "control": "Control", "shift": "Shift", "alt": "Alt",
    "esc": "Escape", "escape": "Escape", "enter": "Enter",
    "return": "Enter", "space": " ", "pageup": "PageUp",
    "pagedown": "PageDown", "backspace": "Backspace",
}

def _key_name(key: str) -> str:
    value = str(key).lower()
    if value in _KEY_NAMES: return _KEY_NAMES[value]
    if len(value) == 1: return value.upper()
    if value.startswith("f") and value[1:].isdigit(): return value.upper()
    return str(key)

class IOSInput:
    needs_foreground = False
    def __init__(self, hwnd=None, *, dry_run: bool = False):
        self.dry_run = dry_run
        self._pointer = (0, 0)
        self._held = set()
    @property
    def hub(self): return active_hub()
    def _send(self, action, **values):
        if not self.dry_run: self.hub.send({"type":"input","action":action,**values})
    def key_down(self, key: str, *, repeat: bool = False):
        name = _key_name(key)
        if name in self._held: return
        self._send("keyDown", key=name); self._held.add(name)
    def key_up(self, key: str):
        name = _key_name(key)
        if name in self._held: self._send("keyUp", key=name)
        self._held.discard(name)
    def press(self, key: str) -> bool:
        self._send("keyPress", key=_key_name(key)); return True
    def _css_point(self, x, y):
        css_w, css_h = self.hub.coordinate_size()
        if css_w and css_h:
            frame, _ = self.hub.latest_frame()
            height, width = frame.shape[:2]
            return (round(int(x) * css_w / width), round(int(y) * css_h / height))
        return int(x), int(y)
    def move_to(self, x: int, y: int):
        self._pointer=(int(x),int(y)); px,py=self._css_point(*self._pointer); self._send("pointerMove",x=px,y=py)
    def click(self,x:int,y:int)->bool:
        self._pointer=(int(x),int(y)); px,py=self._css_point(x,y); self._send("click",x=px,y=py); return True
    def mouse_down(self):
        px,py=self._css_point(*self._pointer); self._send("pointerDown",x=px,y=py)
    def mouse_up(self):
        px,py=self._css_point(*self._pointer); self._send("pointerUp",x=px,y=py)
    def drag_move(self,x:int,y:int): self.move_to(x,y)
    def position(self): return self._pointer
    def release_all(self):
        for key in tuple(self._held): self.key_up(key)
