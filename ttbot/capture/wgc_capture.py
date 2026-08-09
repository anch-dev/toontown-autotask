"""Windows.Graphics.Capture backend: read the game while it is in the BACKGROUND.

Drop-in for :class:`ttbot.capture.dxcam_capture.DXCamCapture` -- same methods,
same return shapes -- differing in the one way that matters: it is bound to the
game's HWND instead of duplicating a rectangle of the desktop.

**Why this exists.**  Desktop Duplication returns the COMPOSITED desktop, so a
window with anything on top of it is simply not in the output; the bot could
only ever see a game that owned an uncovered patch of screen.  WGC captures
the window's own frames, which is a different question, and the answer is
measured (2026-08-06, live, over 5 s phases, distinct frames per second):

    covered by another window   dxcam  24.5 -> 0.6 -> 24.8   (blind)
                                WGC    25.1 -> 38.7 -> 26.2  (unaffected)
    another window has focus    dxcam  24.6 -> 25.6 -> 24.2
                                WGC    25.1 -> 26.0 -> 24.8

Note the second table: **TTR does not throttle when unfocused**, contradicting
a note in PERF_HANDOFF.md section 1.  Occlusion, not focus, was what blinded
duplication.

It is also cheaper.  Sampled at 800x600 with `tools/probe_gpu_engines.ps1`,
iGPU 3D over an idle baseline of 17.6%: dxcam **+10.7** points, WGC **+4.2**.
Our own CPU halves (9.8% of a core -> 4.7%) because frames are PUSHED -- there
is no polling loop -- and the session delivers ~52 a second where duplication
only ever exposed ~30.

**The one thing it cannot do is a MINIMIZED window.**  Measured: frames keep
arriving for ~1.5 s into the minimise animation and then stop dead, because an
iconified window presents nothing for WGC to receive.  Covered, shoved behind
the editor, dragged half off-screen -- all fine; iconified is not, so
:meth:`get_screenshot` says so once rather than serving a frozen frame in
silence.

**DPI awareness is not optional and is easy to lose.**  The frame arrives in
PHYSICAL pixels while an unaware process is told the game's 822x656 window is
548x437, and every crop computed from that is wrong.  The dxcam path never had
to think about it because ``import dxcam`` calls ``SetProcessDpiAwareness(2)``
as an import side effect (``dxcam/core/output.py``); this module imports no
dxcam, so it must ask for itself -- before it reads a single rectangle.
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from threading import Lock

import numpy as np
import win32gui

from ttbot.capture.window_focus import (
    focus_window,
    is_window_foreground,
    list_window_names,
)

_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_dpi_aware = False


def _enable_dpi_awareness() -> None:
    """Opt this process into real pixels on a scaled Windows display.

    Deliberately a local copy of ``dashboard_ui._enable_dpi_awareness`` rather
    than an import: the capture layer must not drag tkinter in behind it, and
    this has to run before the first ``GetWindowRect`` in ``__init__`` -- long
    before any dashboard exists.  Safe to call more than once; no-op off
    Windows.
    """
    global _dpi_aware
    if _dpi_aware:
        return
    _dpi_aware = True
    try:
        try:                                   # Windows 8.1+: per-monitor
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:                      # Vista+: system-wide fallback
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:                          # pragma: no cover - not Windows
        pass


class _Rect(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


def _frame_origin(hwnd: int) -> tuple[int, int]:
    """Screen position of pixel (0, 0) of the captured frame.

    WGC hands back the window's DWM **extended frame bounds**, which is not
    ``GetWindowRect``: on this machine the rect is (0, 0, 822, 656) while the
    bounds are (9, 0, 813, 647), so assuming the rect puts every crop 9 px out
    horizontally.  Falls back to the rect if DWM will not answer, which is the
    old assumption and no worse than not having the method.
    """
    bounds = _Rect()
    try:
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            ctypes.c_uint(_DWMWA_EXTENDED_FRAME_BOUNDS),
            ctypes.byref(bounds),
            ctypes.sizeof(bounds),
        )
        if hr == 0:
            return int(bounds.left), int(bounds.top)
    except Exception:                          # pragma: no cover - defensive
        pass
    rect = win32gui.GetWindowRect(hwnd)
    return int(rect[0]), int(rect[1])


def client_crop(hwnd: int) -> tuple[int, int, int, int]:
    """``(x, y, w, h)`` of the client area within the captured frame.

    Derived rather than guessed: the dxcam backend subtracts a hardcoded 11 px
    border and 45 px titlebar, which happen to be exactly right for TTR's
    window at 150% scaling and are a coincidence at any other size or theme.
    ``ClientToScreen`` and the frame origin give the same answer for any
    window.
    """
    origin_x, origin_y = _frame_origin(hwnd)
    client_x, client_y = win32gui.ClientToScreen(hwnd, (0, 0))
    _, _, width, height = win32gui.GetClientRect(hwnd)
    return client_x - origin_x, client_y - origin_y, width, height


class WgcCapture:
    """Stream one window's own frames, whether or not anything is on top of it.

    The interface is :class:`DXCamCapture`'s so the drivers can swap a class
    name: ``get_screenshot`` / ``w`` / ``h`` / ``offset_x`` / ``offset_y`` /
    ``start_stream`` / ``stop_stream`` / ``frame_age_ms`` /
    ``latest_frame_time`` / ``wait_for_frame_after`` / ``is_foreground`` /
    ``focus`` / ``get_screen_position``.

    The adapter in the middle is push-to-pull.  WGC delivers frames on its own
    thread; the callback crops to the client area, drops alpha and stores the
    result, and ``get_screenshot`` hands out whatever is newest.  Cropping in
    the CALLBACK is the cheap way round -- it is the only copy taken, it is
    1.4 MB rather than the 3.3 MB full frame, and holding the raw buffer past
    the callback would be reaching into memory the capture owns.
    """

    #: The frames come from the WINDOW, not from the desktop in front of it,
    #: so something drawn on top changes nothing about what the readers see --
    #: which is the whole point of this backend (see the covered/uncovered
    #: measurements above).  ``DXCamCapture`` answers True.
    reads_the_desktop = False

    #: Warn once when a minimised window has starved the stream this long.
    ICONIC_WARN_SECONDS = 2.0

    #: How long ``get_screenshot`` waits for the very first frame before
    #: giving up.  Generous: starting a session and receiving frame one takes
    #: ~0.5 s in practice, and the only thing that never delivers is a
    #: minimised window, which the error names.
    FIRST_FRAME_TIMEOUT = 2.0

    def __init__(self, window_name: str | None = None, *, cursor: bool = False):
        _enable_dpi_awareness()

        self.lock = Lock()
        self.stopped = True
        self.screenshot = None
        self._cursor = cursor
        self._capture = None
        self._control = None
        self._closed = False
        self._frame = None
        self._stamp = None
        self._frame_age_ms = None
        self._crop = None
        self._crop_shape = None
        self._iconic_noted = False

        if window_name is None:
            self.hwnd = win32gui.GetDesktopWindow()
        else:
            self.hwnd = win32gui.FindWindow(None, window_name)
            if not self.hwnd:
                raise Exception('Window not found: {}'.format(window_name))

        x, y, width, height = client_crop(self.hwnd)
        self.w, self.h = width, height
        client_x, client_y = win32gui.ClientToScreen(self.hwnd, (0, 0))
        self.offset_x, self.offset_y = client_x, client_y
        # Kept for parity with DXCamCapture's attribute, and for anything that
        # wants to know what rectangle of the SCREEN the frame corresponds to.
        self.region = (client_x, client_y, client_x + width, client_y + height)

    # ------------------------------------------------------------ streaming
    def _resolve_crop(self, shape) -> tuple[int, int, int, int]:
        """Crop box for a frame of ``shape``, recomputed only when it changes.

        WGC follows the window, so a resize changes the frame shape rather
        than silently returning the wrong pixels -- which is what dxcam's
        fixed-at-construction region does.  Re-deriving on a shape change is
        what makes a mid-run resize survivable.
        """
        if self._crop is not None and self._crop_shape == shape:
            return self._crop
        x, y, width, height = client_crop(self.hwnd)
        frame_h, frame_w = shape[0], shape[1]
        x = max(0, min(x, frame_w))
        y = max(0, min(y, frame_h))
        width = max(1, min(width, frame_w - x))
        height = max(1, min(height, frame_h - y))
        self._crop = (x, y, width, height)
        self._crop_shape = shape
        self.w, self.h = width, height
        return self._crop

    def _on_frame(self, frame, control) -> None:
        buffer = frame.frame_buffer
        x, y, width, height = self._resolve_crop(buffer.shape)
        cropped = np.ascontiguousarray(
            buffer[y:y + height, x:x + width, :3]
        )
        stamp = time.perf_counter()
        with self.lock:
            self._frame = cropped
            self._stamp = stamp
        if self.stopped:
            control.stop()

    def start_stream(self, target_fps: int = 60) -> None:
        """Begin receiving frames.  Idempotent, like the dxcam backend's."""
        if self._control is not None:
            return
        from windows_capture import WindowsCapture   # deferred: game-only dep

        target_fps = max(1, int(target_fps))
        capture = WindowsCapture(
            cursor_capture=self._cursor,
            draw_border=False,
            # WGC's throttle, and the analogue of dxcam's target_fps: it
            # bounds how stale the frame the loop acts on can be.  The pointer
            # is excluded by default -- with no cursor in the frame, a hand
            # resting on the game can no longer hide the very button the bot
            # is trying to read (FM-46).
            minimum_update_interval=max(1, round(1000.0 / target_fps)),
            window_hwnd=int(self.hwnd),
        )
        # ``WindowsCapture.event`` dispatches on the handler's ``__name__`` and
        # rejects anything not called ``on_frame_arrived`` / ``on_closed``, so
        # bound methods cannot be registered directly -- these thin wrappers
        # carry the names the library insists on.
        def on_frame_arrived(frame, control):
            self._on_frame(frame, control)

        def on_closed():
            self._on_closed()

        capture.event(on_frame_arrived)
        capture.event(on_closed)
        self.stopped = False
        self._closed = False
        self._capture = capture
        self._control = capture.start_free_threaded()

    def _on_closed(self) -> None:
        self._closed = True

    def stop_stream(self) -> None:
        self.stopped = True
        control, self._control = self._control, None
        self._capture = None
        if control is not None:
            try:
                control.stop()
            except Exception:                  # pragma: no cover - shutdown
                pass

    # -------------------------------------------------------------- reading
    def get_screenshot(self) -> np.ndarray:
        """Newest client-area frame as contiguous BGR.

        Starts the stream on demand so one-shot callers work without knowing
        about it, then blocks (briefly, bounded) for the first frame -- after
        which there is always one to hand back.
        """
        if self._control is None:
            self.start_stream()
        deadline = time.perf_counter() + self.FIRST_FRAME_TIMEOUT
        while True:
            with self.lock:
                frame, stamp = self._frame, self._stamp
            if frame is not None:
                self._frame_age_ms = (time.perf_counter() - stamp) * 1000.0
                self._check_session_alive()
                self._note_if_starved()
                return frame
            if time.perf_counter() >= deadline:
                raise RuntimeError(
                    "no frame from Windows.Graphics.Capture after 2s -- is the "
                    "game window minimised? WGC cannot read an iconified "
                    "window (restore it, or cover it instead)."
                )
            time.sleep(0.002)

    def _check_session_alive(self) -> None:
        """Refuse to serve a frozen frame from a session that has ENDED.

        Live 2026-08-06, and it is the failure this backend can have that
        duplication cannot.  The client restarted mid-run; the capture item
        died with its HWND, ``on_closed`` fired, and ``get_screenshot`` went on
        handing out the last frame it ever received -- so the bot drove for
        minutes on a still image, its position frozen at one value, the reset
        it escalated into unable to find a book icon that was not in that
        picture.  Nothing said anything, because the window was not minimised
        and the frame was perfectly valid, just old.

        Raising is the right answer rather than warning: the supervisor's whole
        job is restarting a bot whose client went away, and there is nothing
        this process can do about a dead capture item -- the HWND it was bound
        to no longer exists.
        """
        if not self._closed:
            return
        raise RuntimeError(
            "the Windows.Graphics.Capture session has closed -- the game "
            "window went away (client restarted or crashed). Every frame from "
            "here would be the last one captured, so the run stops instead."
        )

    def _note_if_starved(self) -> None:
        """Say once that the frame has stopped moving, and why if it is known.

        The failure is otherwise silent and looks exactly like an OCR problem:
        the newest frame is served forever, coordinates read the same values,
        and the coords watchdog escalates into a reset that cannot help.
        """
        if self._iconic_noted or self._frame_age_ms is None:
            return
        if self._frame_age_ms < self.ICONIC_WARN_SECONDS * 1000.0:
            return
        try:
            iconic = bool(win32gui.IsIconic(self.hwnd))
        except Exception:                      # pragma: no cover - defensive
            return
        if not iconic:
            # Starving for some other reason -- a hung client, a session that
            # is about to report itself closed. Say so once anyway: silence
            # here is what turned a dead client into ten minutes of driving on
            # a still image.
            self._iconic_noted = True
            print(
                f"note: no new frame for {self._frame_age_ms / 1000.0:.1f}s "
                "and the game window is not minimised -- the client may be "
                "hung. The bot is acting on a frozen screen."
            )
            return
        self._iconic_noted = True
        print(
            "note: the game window is MINIMISED, so no new frames are being "
            "captured and the bot is acting on a frozen screen. Restore it -- "
            "covering it or sending it behind another window is fine, "
            "minimising is not."
        )

    def frame_age_ms(self) -> float | None:
        """How stale the frame last handed out was, in ms, or None.

        Pure control latency: everything the bot decides this tick is based on
        a screen this many milliseconds out of date, and it is invisible in
        the loop's own frame rate.
        """
        return self._frame_age_ms

    def latest_frame_time(self) -> float | None:
        """``time.perf_counter`` stamp of the newest buffered frame, or None.

        Our own clock rather than the capture's presentation time, which is
        what makes it directly comparable with the caller's ``perf_counter``
        readings -- the same guarantee dxcam gives by converting QPC.
        """
        with self.lock:
            return self._stamp

    def wait_for_frame_after(self, stamp: float, timeout: float = 0.033) -> bool:
        """Block until a frame stamped after ``stamp`` has arrived.

        The F1 handshake (PERF_HANDOFF.md section 2): a grab returns the
        newest BUFFERED frame, which was captured before whatever keypress the
        caller just sent.  Bounded by ``timeout`` so a game that stops
        presenting -- minimised, or mid-teleport -- cannot stall the loop.
        """
        if self._control is None:
            return False
        deadline = time.perf_counter() + timeout
        while True:
            newest = self.latest_frame_time()
            if newest is not None and newest > stamp:
                return True
            if time.perf_counter() >= deadline:
                return False
            time.sleep(0.001)

    # --------------------------------------------------------------- window
    def focus(self) -> bool:
        """Bring the game to the foreground; see :mod:`window_focus`.

        Still needed while input goes through pyautogui, which delivers to
        whatever holds the foreground.  Capture itself has not needed it since
        this backend landed.
        """
        return focus_window(self.hwnd)

    def is_foreground(self) -> bool:
        return is_window_foreground(self.hwnd)

    def get_screen_position(self, pos):
        return (pos[0] + self.offset_x, pos[1] + self.offset_y)

    @staticmethod
    def list_window_names():
        list_window_names()

    # ----------------------------------------------- legacy threading parity
    def start(self) -> None:
        self.start_stream()

    def stop(self) -> None:
        self.stop_stream()

    def run(self) -> None:                     # pragma: no cover - parity only
        """No-op: WGC already delivers on its own thread."""
