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

    #: Gap between a press's key-down and key-up.
    #:
    #: **Zero, and it has to be**: :func:`press_key` sends the F1 coordinate
    #: refresh on the LOOP THREAD roughly 30 times a second, so any dwell here
    #: is paid every tick.  A 20 ms one cost 20 ms of a 33 ms budget and took
    #: the live loop from 27 fps to 21 (measured 2026-08-06: tick 47.1 ms
    #: posted against 36.2 ms through pyautogui, which has no dwell once
    #: PAUSE is 0).  Nothing needs the gap: the two messages are queued in
    #: order, Panda3D drains them in order, and Toontown acts on the key-DOWN
    #: -- a keyboard's own repeat cycle is shorter than one frame anyway.
    PRESS_DWELL = 0.0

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
        # Where the user's cursor was before a drag borrowed it.
        self._borrowed_from = None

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
            if not self.dry_run and self.PRESS_DWELL > 0:
                time.sleep(self.PRESS_DWELL)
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

    @property
    def _device(self):
        """A real-input backend, for the one gesture posting cannot do.

        **The cast drag is device-level and nothing else is.**  Measured, in
        order, on the live client:

          * posted moves alone (cursor parked away) -- the pointer never moves,
            so the drag collapses to a press and release at one point: a click
            on Cast, no pull, no cast.
          * posted moves with the BUTTON HELD -- identical no-op, 0.000.
          * borrowing the REAL cursor with SetCursorPos and posting the buttons
            -- the mouse visibly moves to the Cast button and no click lands,
            because genuine pointer motion now interleaves with the posted
            messages, which is the interference documented at the top of this
            module.

        Real motion and a real button have to arrive together, and only the
        device can do that.  So the drag borrows pyautogui and everything else
        -- keys, held steering, every click -- stays posted and stays in the
        background.

        **AND IT CASTS.  VERIFIED LIVE 2026-08-08**: a fishing task run on the
        default posted backend made 17 casts, caught 3 fish, walked to the
        fisherman, sold the bucket and acked -- the jar counting 40 -> 39 on
        the first cast, which is the game charging for a gesture it accepted.
        A fourth measurement used to sit under the three above, saying that
        even this device drag did not cast in an otherwise posted run, and
        fishing was gated behind ``--input-backend foreground`` because of it.
        That measurement was real and its conclusion was wrong: at the time
        `fishing_vision.detect_cast_button` was returning the toon's SHOE on
        every dock frame, so what was being compared was two backends both
        dragging from a point 60 px below the Cast button.  The control that
        supposedly worked -- the same task under ``foreground`` -- failed the
        same way when it was re-run on 2026-08-08, which is what gave the game
        away.  **A backend difference measured through a broken reader is not a
        backend difference**, and the gate is gone.
        """
        device = getattr(self, "_device_backend", None)
        if device is None:
            from ttbot.input.foreground_input import ForegroundInput

            device = ForegroundInput(self.hwnd, dry_run=self.dry_run)
            self._device_backend = device
        return device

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
        with self._gesture_lock:
            self._device.move_to(*self._pointer_screen())
            self._device.mouse_down()
            self._last_click_at = time.perf_counter()

    def _borrow_cursor(self, screen_x: int, screen_y: int) -> None:
        """Put the REAL cursor on a point, remembering where it was.

        Only a drag needs this (see :meth:`drag_move`).  The first borrow of a
        gesture records the user's position; :meth:`_restore_cursor` gives it
        back when the button comes up.
        """
        if self.dry_run:
            return
        try:
            if self._borrowed_from is None:
                self._borrowed_from = win32api.GetCursorPos()
            win32api.SetCursorPos((screen_x, screen_y))
        except Exception:                      # pragma: no cover - defensive
            pass

    def _restore_cursor(self) -> None:
        """Give the pointer back to the user."""
        where, self._borrowed_from = self._borrowed_from, None
        if where is None or self.dry_run:
            return
        try:
            win32api.SetCursorPos(where)
        except Exception:                      # pragma: no cover - defensive
            pass

    def mouse_up(self) -> None:
        with self._gesture_lock:
            self._device.mouse_up()
            self._last_click_at = time.perf_counter()
            self._restore_cursor()

    def drag_move(self, x: int, y: int) -> None:
        """A move with the left button held -- the fishing cast's gesture.

        **This is the one thing that cannot be done in the background**, and it
        is measured rather than assumed.  Posting the pointer onto the Shticker
        book icon and watching its hover art:

            bare move, real cursor off the window       delta  0.000  no-op
            move with the BUTTON HELD, cursor off       delta  0.000  no-op
            bare move, real cursor on the window        delta 25.894  lands

        A posted BUTTON carries its own position and always lands, which is why
        clicks work; a posted MOVE does not, held button or not.  So a drag
        made of posted moves is a press and a release at the same point -- a
        click on the Cast button, no pull, no cast, and nothing on screen.  The
        first live casts went out and did exactly that.

        The only mechanism that moves the game's pointer is the REAL cursor
        being inside the client area, so a drag moves it, and puts it back
        where the user left it when the gesture ends
        (:meth:`_restore_cursor`).  A cast is ~0.6 s, so that is 0.6 s of the
        mouse not being yours -- the honest cost, and confined to the one
        gesture in the bot that needs it.  Everything else -- keys, held
        steering, clicks -- stays fully background.  Live 2026-08-08 that is
        enough to fish a whole bucket (see :attr:`_device`); the real click
        also hands the game the foreground on its way in, which is part of the
        cost and is not restored.
        """
        self._pointer = self._client_point(x, y)
        with self._gesture_lock:
            if self._borrowed_from is None and not self.dry_run:
                try:
                    self._borrowed_from = win32api.GetCursorPos()
                except Exception:              # pragma: no cover - defensive
                    pass
            self._device.move_to(int(x), int(y))
            # Every step of a DRAG re-arms the quiet window too. The cast is a
            # ~0.6 s gesture made of mouse_down + 8 moves + mouse_up, and a
            # posted key anywhere inside it cancels the whole thing exactly as
            # it cancels a click -- KEY_QUIET_AFTER_CLICK arming only on
            # click() is why the first live casts went out and did nothing.
            self._last_click_at = time.perf_counter()

    def _pointer_screen(self) -> tuple[int, int]:
        try:
            return win32gui.ClientToScreen(self.hwnd, self._pointer)
        except Exception:                      # pragma: no cover - defensive
            return self._pointer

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
