"""Drive the game with posted window messages instead of the input device.

``pyautogui`` synthesises input at the DEVICE level, so it lands in whatever
window owns the foreground -- which is why the run has always had to hold focus,
why clicking the dashboard used to strand the toon, and why the bot takes over
the machine while it plays.  Posting ``WM_KEYDOWN`` / ``WM_LBUTTONDOWN`` at the
game's HWND addresses the window directly, so the foreground is free.

**Why this works here specifically.**  ``TTREngine64.exe`` imports ``USER32``
and ``OPENGL32`` and no ``dinput8``, ``dxgi`` or raw input, so every key and
click arrives through the window procedure -- and Panda3D's
``WinGraphicsWindow::window_proc`` reads ``wparam`` for keys and ``lParam`` for
the pointer with **no focus test anywhere**.  Measured live 2026-08-06 with
another window holding the foreground:

* keys -- posting F9 (TTR's screenshot bind) wrote a PNG to the screenshots
  folder; ``pyautogui.press("f9")`` in the same state did nothing at all.  A
  filesystem side effect, so nothing had to be inferred from pixels.
* pointer -- posting ``WM_MOUSEMOVE`` onto the Shticker book corner flipped the
  icon to its hover art (``shticker_closed.png`` -> ``shticker_mouse_hovering``),
  a 19.36 mean delta against a **0.000** noise floor, with the real cursor
  stationary.
* clicks -- a posted ``WM_LBUTTONDOWN``/``UP`` opened the book to the Districts
  page, and a second one closed it.

**A BARE MOVE IS NOT RELIABLE; A BUTTON MESSAGE IS.**  Measured 2026-08-06 on
the same window, hovering the book icon and watching its rollover art:

    real cursor OFF the window   away->onto delta  0.000   (nothing happened)
    real cursor ON  the window   away->onto delta 25.442
    clicks, cursor OFF window    2 of 2 book toggles, clean

So a posted ``WM_MOUSEMOVE`` only reaches Panda3D's mouse watcher while the
physical pointer is inside the client area -- once ``WM_MOUSELEAVE`` has told
the window the pointer left, posted motion does not bring it back.  A posted
BUTTON works either way, because Panda3D takes the press position out of that
message's own ``lParam`` and updates the pointer and the button together.

Two consequences, and they are the difference between this backend working and
quietly not.  :meth:`click` never relies on the moves it posts first; the
button carries the position.  And :meth:`mouse_down` re-asserts the point for
the same reason, because ``move_to`` then ``mouse_down`` -- how the fishing
cast begins -- would otherwise press wherever the game's pointer already was.
What genuinely does not work in the background is a pure hover: ``move_to``
alone, which the bot uses only to PARK the pointer off a button it has just
clicked (FM-41, FM-46).  That is a no-op here and harmlessly so: FM-46 was the
OS cursor graphic physically covering a button, and a WGC capture taken with
``cursor_capture=False`` has no cursor in it at all.

**The real cursor also still wins while it is over the game window**, the other
way round: Windows keeps delivering genuine motion for the physical pointer,
which interleaves with the posted messages, so a hand resting on the client
area can move the mouse watcher out from under a click between the move and the
press -- exactly how the first two live click tests failed before the cursor was
parked.  Stated plainly, the precondition is that the pointer belongs somewhere
else, which in the background use case it is by definition.

Two smaller notes.  ``WM_KILLFOCUS`` makes Panda3D release every held button,
so a game that gains and then loses focus mid-drive drops the arrow keys --
harmless here only because :class:`KeyController` already re-sends ``keyDown``
every tick for its own reasons (an F1 refresh can clear the same state).  And
coordinates are taken in SCREEN space, identical to ``pyautogui``, so no call
site has to change how it converts a frame point; ``ScreenToClient`` does the
last step, which also keeps working if the window moves mid-run.
"""
from __future__ import annotations

import ctypes
import time
from contextlib import contextmanager
from threading import RLock

import win32api
import win32con
import win32gui

_WM_KEYDOWN, _WM_KEYUP = 0x0100, 0x0101
_WM_MOUSEMOVE, _WM_LBUTTONDOWN, _WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
_MK_LBUTTON = 0x0001

#: pyautogui key names -> virtual key codes, for the keys this bot presses.
#: Toontown's own binds (settings.json "controls") are the reason for the
#: selection: arrows drive, control jumps, shift walks, F1 is the coordinate
#: panel, Tab cycles the camera, End opens ToonTasks, F8 the Shticker book.
KEY_CODES = {
    "up": win32con.VK_UP,
    "down": win32con.VK_DOWN,
    "left": win32con.VK_LEFT,
    "right": win32con.VK_RIGHT,
    "ctrl": win32con.VK_CONTROL,
    "ctrlleft": win32con.VK_CONTROL,
    "control": win32con.VK_CONTROL,
    "shift": win32con.VK_SHIFT,
    "alt": win32con.VK_MENU,
    "tab": win32con.VK_TAB,
    "enter": win32con.VK_RETURN,
    "return": win32con.VK_RETURN,
    "esc": win32con.VK_ESCAPE,
    "escape": win32con.VK_ESCAPE,
    "space": win32con.VK_SPACE,
    "home": win32con.VK_HOME,
    "end": win32con.VK_END,
    "pageup": win32con.VK_PRIOR,
    "pagedown": win32con.VK_NEXT,
    "delete": win32con.VK_DELETE,
    "insert": win32con.VK_INSERT,
    "backspace": win32con.VK_BACK,
}
KEY_CODES.update({f"f{n}": getattr(win32con, f"VK_F{n}") for n in range(1, 13)})
KEY_CODES.update({chr(c): c for c in range(ord("A"), ord("Z") + 1)})
KEY_CODES.update({chr(c): ord(chr(c).upper()) for c in range(ord("a"), ord("z") + 1)})
KEY_CODES.update({str(d): ord(str(d)) for d in range(10)})

#: Keys whose messages must carry ``KF_EXTENDED``.  The arrows are the ones
#: that matter: they are the whole steering vocabulary, and Panda3D's
#: ``MapVirtualKey`` round trip is ambiguous without the flag.
EXTENDED_KEYS = frozenset({
    win32con.VK_UP, win32con.VK_DOWN, win32con.VK_LEFT, win32con.VK_RIGHT,
    win32con.VK_PRIOR, win32con.VK_NEXT, win32con.VK_HOME, win32con.VK_END,
    win32con.VK_INSERT, win32con.VK_DELETE,
})


class UnknownKey(KeyError):
    """A key name with no virtual-key code.

    Loud on purpose: a silently dropped keypress on the driving path is a toon
    that stands still while every watchdog blames something else.
    """


def _lparam(vk: int, *, up: bool, repeat: bool = False) -> int:
    """Build the ``lParam`` a real keyboard message would carry.

    The scancode and the extended flag are what Panda3D's ``MapVirtualKey``
    round trip reads; the was-down / transition bits are what make an
    auto-repeat look like an auto-repeat rather than a fresh press.
    """
    scan = ctypes.windll.user32.MapVirtualKeyW(vk, 0)   # MAPVK_VK_TO_VSC
    value = 1 | (scan << 16)
    if vk in EXTENDED_KEYS:
        value |= 1 << 24
    if up:
        value |= (1 << 30) | (1 << 31)
    elif repeat:
        value |= 1 << 30
    return value


class PostedInput:
    """Post input at one window; the foreground is never touched.

    ``dry_run`` suppresses every message, exactly as it does for the pyautogui
    backend, so a dry run is still a dry run.
    """

    #: Posted moves before a click.  Panda3D's mouse watcher updates from the
    #: message, and a DirectGUI region has to see the pointer arrive before the
    #: button lands -- one move is enough in practice, several are free.
    MOVES_BEFORE_CLICK = 4

    #: Gap between the posted moves, and between button down and up.  A click
    #: with no dwell reads as a glitch to a client sampling once a frame.
    CLICK_DWELL = 0.06

    #: How long to hold key output back after a click.
    #:
    #: **A POSTED KEY CANCELS A POSTED CLICK**, and this is the single hardest
    #: thing about this backend.  Measured live 2026-08-06, clicking the
    #: Shticker book toggle and sampling ``detect_book_state`` every 250 ms:
    #:
    #:     no key traffic                   . O O O O O O O   (opens)
    #:     F1 posted at 30 Hz               . . . . . . . .   (never opens)
    #:     F2 posted at 30 Hz               . . . . . . . .   (never opens)
    #:     F1 at 2 Hz                       . . . . . . . .   (never opens)
    #:     F1 at 30 Hz, paused 0.4s/1.2s    O O O O O O O O   (opens)
    #:
    #: So it is not F1, and it is not message INTERLEAVING either -- a mutex
    #: making the click atomic did not help, and 2 Hz is far too slow to land
    #: inside a 140 ms gesture.  A key arriving up to about a second AFTER the
    #: release undoes the button.  Real input never showed this because the OS
    #: input queue serialises device events with the click that produced them.
    #:
    #: Holding keys back is safe because the caller already handles it: a
    #: refused ``press`` is the designed "the panel goes stale rather than
    #: absent" path (``street_runtime.press_key`` returns False), which is what
    #: the not-foreground case has always done.  A book interaction covers the
    #: F1 panel anyway, which is what ``panel_blocked`` is about.
    KEY_QUIET_AFTER_CLICK = 1.0

    def __init__(self, hwnd: int, *, dry_run: bool = False) -> None:
        self.hwnd = int(hwnd)
        self.dry_run = dry_run
        self._pointer = (0, 0)
        # A CLICK IS ATOMIC. See `gesture`.
        self._gesture_lock = RLock()
        self._last_click_at = float("-inf")

    @contextmanager
    def gesture(self):
        """Hold the window's message queue for one indivisible gesture.

        **This is the difference between posted input working and not**, and it
        has no analogue in the pyautogui backend because the OS input queue
        serialises real input for free.  Posted messages do not: the mission
        loop sends the F1 coordinate refresh ~30 times a second on its own
        thread while book reads run on a WORKER thread, so a keypress lands
        between a click's ``WM_LBUTTONDOWN`` and its ``WM_LBUTTONUP`` and the
        button never fires.

        Measured live 2026-08-06, the same posted click on the Shticker book
        toggle, sampling ``detect_book_state`` every 250 ms for 3 s:

            no F1 spam            . O O O O O O O O O O O   (opens, stays open)
            F1 posted at 30 Hz    . . . . . . . . . . . .   (never opens)

        Every gesture takes this, and so does every key, so a press waits the
        ~140 ms a click costs rather than corrupting it.  Clicks are rare; a
        dropped one costs a retry loop or a whole recovery.
        """
        with self._gesture_lock:
            yield

    # ------------------------------------------------------------------ keys
    def _post(self, message: int, wparam: int, lparam: int) -> None:
        if self.dry_run:
            return
        ctypes.windll.user32.PostMessageW(
            self.hwnd, message, wparam, lparam)

    @staticmethod
    def code_for(key: str) -> int:
        try:
            return KEY_CODES[key.lower()]
        except KeyError:
            raise UnknownKey(
                f"no virtual-key code for {key!r}; add it to "
                "ttbot.input.posted_input.KEY_CODES"
            ) from None

    def _in_click_quiet(self) -> bool:
        """True while a recent click must not be disturbed by a key."""
        return (time.perf_counter() - self._last_click_at
                < self.KEY_QUIET_AFTER_CLICK)

    def key_down(self, key: str, *, repeat: bool = False) -> None:
        vk = self.code_for(key)
        with self._gesture_lock:
            if self._in_click_quiet():
                # Skipping a re-assert is free: the game is already holding the
                # key. Skipping a fresh press costs one tick of steering, and
                # clicking is not something the bot does while driving.
                return
            self._post(_WM_KEYDOWN, vk, _lparam(vk, up=False, repeat=repeat))

    def key_up(self, key: str) -> None:
        """Always sent, quiet window or not.

        The asymmetry is the point: a skipped key-DOWN is a key the game is
        already holding, while a skipped key-UP is a movement key stuck down
        and a toon that runs away on its own.
        """
        vk = self.code_for(key)
        with self._gesture_lock:
            self._post(_WM_KEYUP, vk, _lparam(vk, up=True))

    def press(self, key: str) -> bool:
        """Press and release once.  Always True -- there is no fail-safe here.

        The pyautogui backend can refuse (its corner fail-safe, which once
        ended a live run when the game sat flush against the screen's
        top-left); posting has no such abort channel, so this cannot fail for
        a reason the caller has to handle.
        """
        with self.gesture():
            if self._in_click_quiet():
                return False
            self.key_down(key)
            if not self.dry_run:
                time.sleep(0.02)
            self.key_up(key)
        return True

    # ----------------------------------------------------------------- mouse
    def _client_point(self, x: int, y: int) -> tuple[int, int]:
        """Screen -> client, so callers keep passing what pyautogui wanted.

        Done per call rather than cached against a window origin read at
        start-up: the window can be dragged mid-run, and a stale origin aims
        every click at the wrong place with nothing to say so.
        """
        try:
            return win32gui.ScreenToClient(self.hwnd, (int(x), int(y)))
        except Exception:                      # pragma: no cover - defensive
            return int(x), int(y)

    def _post_move(self, cx: int, cy: int, *, buttons: int = 0) -> None:
        self._post(_WM_MOUSEMOVE, buttons,
                   ((cy & 0xFFFF) << 16) | (cx & 0xFFFF))

    def move_to(self, x: int, y: int) -> None:
        cx, cy = self._client_point(x, y)
        self._pointer = (cx, cy)
        self._post_move(cx, cy)

    def click(self, x: int, y: int) -> bool:
        """Move onto the point and click it.  Always True: nothing can refuse.

        The move is re-posted immediately before the button because the user's
        physical pointer, if it happens to be over the client area, keeps
        generating real motion that would otherwise be the last thing the
        mouse watcher saw.
        """
        cx, cy = self._client_point(x, y)
        self._pointer = (cx, cy)
        with self.gesture():
            for _ in range(self.MOVES_BEFORE_CLICK):
                self._post_move(cx, cy)
                if not self.dry_run:
                    time.sleep(0.02)
            self._post(_WM_LBUTTONDOWN, _MK_LBUTTON,
                       ((cy & 0xFFFF) << 16) | (cx & 0xFFFF))
            if not self.dry_run:
                time.sleep(self.CLICK_DWELL)
            self._post(_WM_LBUTTONUP, 0, ((cy & 0xFFFF) << 16) | (cx & 0xFFFF))
            self._last_click_at = time.perf_counter()
        return True

    def mouse_down(self) -> None:
        """Press the button at the last requested point, re-asserting it first.

        The re-assert is not belt-and-braces, it is the load-bearing part: a
        bare :meth:`move_to` does NOT move the game's pointer while the real
        cursor is outside the window (see the module docstring), so a
        ``move_to`` then ``mouse_down`` pair -- which is exactly how the
        fishing cast starts -- would otherwise press wherever the game's
        pointer happened to already be.  A button message carries its own
        position and always lands, so pressing IS the move.
        """
        cx, cy = self._pointer
        self._post_move(cx, cy)
        self._post(_WM_LBUTTONDOWN, _MK_LBUTTON,
                   ((cy & 0xFFFF) << 16) | (cx & 0xFFFF))

    def mouse_up(self) -> None:
        cx, cy = self._pointer
        self._post(_WM_LBUTTONUP, 0, ((cy & 0xFFFF) << 16) | (cx & 0xFFFF))

    def drag_move(self, x: int, y: int) -> None:
        """A move with the left button held -- the fishing cast's gesture.

        Separate from :meth:`move_to` because the button state travels in
        ``wParam``: a client that samples it would see a plain move as the
        button having been released mid-drag.
        """
        cx, cy = self._client_point(x, y)
        self._pointer = (cx, cy)
        self._post_move(cx, cy, buttons=_MK_LBUTTON)

    def position(self) -> tuple[int, int]:
        """Where the POSTED pointer is, in screen coordinates.

        Not the physical cursor: this backend never moves that one, and the
        game is following the posted position.  Callers asking "where is the
        pointer" want the one the game believes in.
        """
        try:
            return win32gui.ClientToScreen(self.hwnd, self._pointer)
        except Exception:                      # pragma: no cover - defensive
            return self._pointer

    # ---------------------------------------------------------------- window
    @property
    def needs_foreground(self) -> bool:
        """False: this is the whole point of the backend.

        Callers gate their per-tick presses on it -- the F1 refresh above all,
        which otherwise sprays at the user's editor the moment they alt-tab.
        """
        return False


def is_escape_pressed() -> bool:
    """The physical Escape key, whatever has focus.

    Deliberately still a DEVICE-level read rather than a posted message: it is
    the human's abort, so it must work from wherever the human is, which is
    now by definition not the game window.
    """
    return bool(win32api.GetAsyncKeyState(win32con.VK_ESCAPE) & 0x8000)
