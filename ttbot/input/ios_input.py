"""Input backend forwarding game controls to the connected iPhone."""
from __future__ import annotations
from ttbot.remote.ios_hub import active_hub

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
        if key in self._held: return
        self._send("keyDown", key=key); self._held.add(key)
    def key_up(self, key: str):
        if key in self._held: self._send("keyUp", key=key)
        self._held.discard(key)
    def press(self, key: str) -> bool:
        self._send("keyPress", key=key); return True
    def move_to(self, x: int, y: int):
        self._pointer=(int(x),int(y)); self._send("pointerMove",x=self._pointer[0],y=self._pointer[1])
    def click(self,x:int,y:int)->bool:
        self._pointer=(int(x),int(y)); self._send("click",x=x,y=y); return True
    def mouse_down(self): self._send("pointerDown",x=self._pointer[0],y=self._pointer[1])
    def mouse_up(self): self._send("pointerUp",x=self._pointer[0],y=self._pointer[1])
    def drag_move(self,x:int,y:int): self.move_to(x,y)
    def position(self): return self._pointer
    def release_all(self):
        for key in tuple(self._held): self.key_up(key)
