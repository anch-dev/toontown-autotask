"""The OpenCV dashboard shell: a control panel column beside the rendered view.

This is the **cv backend** for the live dashboard, and a drop-in replacement for
`dashboard_ui.BotWindow` -- same constructor keywords, same methods, same
semantics -- so `navigate_mission` swaps one class name and nothing else.

Why it exists: the Tk shell was adopted on a benchmark that turned out to be
wrong (`cv.waitKey(1)` measures 15.5 ms in a tight loop and 1.8 ms in the real
loop, see PERF_HANDOFF.md §5), and live it cost far more than the offline
harness predicted -- 20 fps on a street against 30 with `--no-visualization`,
measured by the user 2026-07-27. `imshow` scales the image in the window
manager, so the control thread pays for the *image*, not for the window; Tk's
`paste` + redraw is paid on the loop.

Layout, left to right::

    [ graph | coordinate crop | cog / battle ] [ control panel ]
    \___________ GraphVisualizer.render() ___/ \__ this module _/

The panel is its **own composited column**, never an overlay: `render` is still
called with `bot_status=None`, so the graph, the coordinate crop and the cog
panel are never covered. That was the one real improvement the Tk migration
brought and it is kept here.

Everything that decides *text* or *geometry* is a module-level pure function
(`panel_layout`, `hit_test`, and `dashboard_ui`'s `state_line` family), so the
panel is unit-testable with no display and no window -- construct with
``create_window=False``.

Threading model: **there is none**, exactly as before. `pump()` is one
`cv.waitKey(1)`, called once per mission tick where it always was, and OpenCV
services the window's message queue inside it -- so mouse callbacks fire
*between* mission ticks, never concurrently with one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import cv2 as cv
import numpy as np

# Pure formatting shared with the Tk shell. dashboard_ui imports tkinter lazily
# (inside BotWindow.__init__), so this costs nothing here -- no Tk is loaded.
from ttbot.dashboard.dashboard_ui import (
    ACCENT,
    DANGER,
    FG,
    MUTED,
    NO_TASK,
    WARN,
    area_line,
    gags_line,
    laff_line,
    place_beside,
    progress_line,
    state_line,
)
from ttbot.dashboard.navigation_visualizer import _wrap, point_in_rect

# Panel geometry. Wider than Tk's 330 because Hershey glyphs are wider than
# Segoe UI at the same legible size.
PANEL_WIDTH = 360

PAD = 12
BUTTON_HEIGHT = 34
ROW_STEP = 19
TASK_ROW_HEIGHT = 22
LABEL_WIDTH = 74
# Beyond this the list is truncated with a "+N more" line; the dropdown it
# replaces could scroll, a drawn list cannot. Real task counts are 1-4.
MAX_TASK_ROWS = 6

_BG = (26, 22, 20)                  # panel background (BGR), matches the render
_SEPARATOR = (55, 47, 42)
_BUTTON_INIT = (176, 108, 43)       # blue
_BUTTON_INIT_OFF = (70, 58, 50)     # disabled while a survey runs
_BUTTON_START = (69, 122, 30)       # green
_BUTTON_STOP = (44, 44, 160)        # red
_SELECTED_BG = (58, 50, 44)
_SELECTED_MARK = (122, 214, 55)

# The smallest window worth placing. Much smaller than Tk's (900, 760): imshow
# scales the composite to whatever size the window has, so a cramped gap gives a
# small-but-complete dashboard instead of Tk's "grow past the gap and cover the
# game" failure. Keeping this low makes place_beside MORE likely to find a gap
# that clears the game -- which is the property that matters, because dxcam
# captures the game's screen region.
MIN_WINDOW_SIZE = (700, 460)


def hex_to_bgr(colour: str) -> tuple[int, int, int]:
    """'#rrggbb' -> (b, g, r), so the Tk palette drives the drawn panel."""
    text = str(colour).lstrip("#")
    if len(text) != 6:
        return (235, 235, 235)
    r, g, b = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


# ---------------------------------------------------------------------------
# Pure layout (testable with no window)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PanelLayout:
    """Hit-boxes and drawing origins, in panel-local pixels.

    Panel-local means x=0 is the panel's left edge, NOT the composite's -- the
    mouse callback subtracts the render width before hit-testing. Deterministic
    from (width, height, task count) so the callback can hit-test without
    waiting for a draw pass, the same contract `start_button_rect` has always
    had in navigation_visualizer.
    """

    width: int
    height: int
    init_button: tuple[int, int, int, int]
    task_rows: tuple[tuple[int, int, int, int], ...]
    start_button: tuple[int, int, int, int]
    tasks_top: int
    detail_top: int
    message_top: int
    overflow: int = 0


def panel_layout(
    width: int = PANEL_WIDTH, height: int = 720, task_count: int = 0
) -> PanelLayout:
    """Geometry for a panel of ``height`` px showing ``task_count`` tasks."""
    shown = max(0, min(int(task_count), MAX_TASK_ROWS))
    overflow = max(0, int(task_count) - shown)

    y = PAD
    init_button = (PAD, y, width - PAD, y + BUTTON_HEIGHT)
    y += BUTTON_HEIGHT + 20                       # + "TASK" header below

    tasks_top = y
    task_rows = tuple(
        (PAD, tasks_top + i * TASK_ROW_HEIGHT,
         width - PAD, tasks_top + (i + 1) * TASK_ROW_HEIGHT - 3)
        for i in range(shown)
    )
    rows_end = tasks_top + max(shown, 1) * TASK_ROW_HEIGHT
    if overflow:
        rows_end += ROW_STEP
    detail_top = rows_end + 14

    start_button = (PAD, height - PAD - BUTTON_HEIGHT, width - PAD, height - PAD)
    # The message block sits directly above START and grows upward.
    message_top = start_button[1] - 10 - 3 * ROW_STEP
    return PanelLayout(
        width=width,
        height=height,
        init_button=init_button,
        task_rows=task_rows,
        start_button=start_button,
        tasks_top=tasks_top,
        detail_top=detail_top,
        message_top=message_top,
        overflow=overflow,
    )


def hit_test(layout: PanelLayout, point: tuple[float, float]):
    """Which control is at ``point`` (panel-local): 'init', 'start', ('task', i).

    Returns None for a click on dead panel space, so the caller can ignore it.
    """
    if layout is None:
        return None
    if point_in_rect(point, layout.init_button):
        return "init"
    if point_in_rect(point, layout.start_button):
        return "start"
    for index, rect in enumerate(layout.task_rows):
        if point_in_rect(point, rect):
            return ("task", index)
    return None


@dataclass
class PanelState:
    """Everything the panel draws. Mirrors the Tk widget states 1:1."""

    options: list = field(default_factory=list)
    selected: int = -1
    rows: dict = field(default_factory=dict)      # key -> (text, hex colour)
    message: tuple = ("", MUTED)
    busy: bool = False
    running: bool = False


_ROW_ORDER = (
    ("where", "Where"),
    ("target", "Target"),
    ("progress", "Progress"),
    ("laff", "Laff"),                             # separator drawn above this
    ("gags", "Gags"),
    ("area", "Area"),
    ("state", "State"),
    ("phase", "Phase"),
)


# Hershey fonts are ASCII-only: cv.putText draws "???" for every character it
# cannot map, so the em-dashes the status lines use for "unknown" came out as
# noise. The shared formatters (state_line, area_line, NO_TASK, ...) are also
# used by the Tk shell, where the dashes are right -- so the transliteration
# belongs here, at the drawing edge, not in the formatters.
_ASCII = str.maketrans({
    "—": "-", "–": "-", "‑": "-", "·": "-", "•": "*", "…": "...",
    "“": '"', "”": '"', "‘": "'", "’": "'", "×": "x", "≈": "~", "→": "->",
    "°": "deg",
})


def ascii_text(text: Any) -> str:
    """Fold ``text`` to something Hershey can actually draw."""
    folded = str(text).translate(_ASCII)
    return folded.encode("ascii", "replace").decode("ascii")


def _put(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    colour,
    scale: float = 0.45,
    thickness: int = 1,
) -> None:
    cv.putText(
        canvas, ascii_text(text), (x, y), cv.FONT_HERSHEY_SIMPLEX, scale,
        colour if isinstance(colour, tuple) else hex_to_bgr(colour),
        thickness, cv.LINE_AA,
    )


def _draw_button(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    label: str,
    colour: tuple[int, int, int],
    scale: float = 0.62,
) -> None:
    x0, y0, x1, y1 = rect
    label = ascii_text(label)
    cv.rectangle(canvas, (x0, y0), (x1, y1), colour, -1)
    cv.rectangle(canvas, (x0, y0), (x1, y1), (245, 245, 245), 1)
    (tw, th), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, scale, 2)
    _put(
        canvas, label, x0 + (x1 - x0 - tw) // 2, y0 + (y1 - y0 + th) // 2,
        (250, 250, 250), scale, 2,
    )


def draw_control_panel(canvas: np.ndarray, state: PanelState) -> PanelLayout:
    """Draw the whole control column into ``canvas``; return its hit-boxes.

    ``canvas`` is the panel region only (a view into the composite is fine --
    everything is written in place), so this never touches the rendered view and
    cannot overlay the graph.
    """
    height, width = canvas.shape[:2]
    canvas[:] = _BG
    layout = panel_layout(width, height, len(state.options))

    _draw_button(
        canvas,
        layout.init_button,
        "WORKING..." if state.busy else "INIT",
        _BUTTON_INIT_OFF if state.busy else _BUTTON_INIT,
        scale=0.55,
    )

    _put(canvas, "TASK", PAD, layout.tasks_top - 7, hex_to_bgr(MUTED), 0.40)
    if not state.options:
        _put(
            canvas, NO_TASK, PAD + 4, layout.tasks_top + 15,
            hex_to_bgr(MUTED), 0.40,
        )
    for index, rect in enumerate(layout.task_rows):
        option = state.options[index]
        label = str(getattr(option, "label", option))
        chosen = index == state.selected
        if chosen:
            cv.rectangle(
                canvas, (rect[0], rect[1]), (rect[2], rect[3]), _SELECTED_BG, -1
            )
            cv.rectangle(
                canvas, (rect[0], rect[1]), (rect[0] + 3, rect[3]),
                _SELECTED_MARK, -1,
            )
        # ~7.4 px per glyph at scale 0.42; leave room for the selection bar.
        room = max(8, (rect[2] - rect[0] - 16) // 7)
        if len(label) > room:
            label = label[: room - 3] + "..."      # ASCII: width math stays true
        _put(
            canvas, label, rect[0] + 10, rect[3] - 6,
            hex_to_bgr(FG if chosen else MUTED), 0.42,
        )
    if layout.overflow:
        _put(
            canvas, f"+{layout.overflow} more (not shown)", PAD + 4,
            layout.tasks_top + len(layout.task_rows) * TASK_ROW_HEIGHT + 12,
            hex_to_bgr(MUTED), 0.38,
        )

    y = layout.detail_top
    value_room = max(8, (width - PAD - LABEL_WIDTH - PAD) // 7)
    for key, label in _ROW_ORDER:
        if key == "laff":                          # the Tk separator, redrawn
            cv.line(canvas, (PAD, y - 6), (width - PAD, y - 6), _SEPARATOR, 1)
            y += 8
        text, colour = state.rows.get(key, ("—", MUTED))
        _put(canvas, label, PAD, y + 10, hex_to_bgr(MUTED), 0.40)
        lines = _wrap(str(text), value_room)[:2]
        for offset, line in enumerate(lines):
            _put(
                canvas, line, PAD + LABEL_WIDTH, y + 10 + offset * ROW_STEP,
                hex_to_bgr(colour), 0.42,
            )
        y += ROW_STEP * len(lines)

    text, colour = state.message
    if text:
        room = max(8, (width - 2 * PAD) // 6)
        for offset, line in enumerate(_wrap(str(text), room)[:3]):
            _put(
                canvas, line, PAD, layout.message_top + offset * ROW_STEP,
                hex_to_bgr(colour), 0.38,
            )

    _draw_button(
        canvas,
        layout.start_button,
        "STOP" if state.running else "START",
        _BUTTON_STOP if state.running else _BUTTON_START,
    )
    return layout


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------

def screen_size() -> tuple[int, int]:
    """Primary screen size in real pixels, without pulling in Tk.

    Call :func:`dashboard_ui._enable_dpi_awareness` *before* this (and before
    creating any window), or a scaled display reports virtualised pixels -- a
    2560x1440 panel at 150% comes back as 1707x1067, and place_beside then fits
    the dashboard to a screen that is not the real one.
    """
    try:
        import ctypes

        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:                              # pragma: no cover - non-Windows
        return (1920, 1080)


class CvBotWindow:
    """OpenCV shell around the rendered view plus the drawn control panel.

    Drop-in for :class:`dashboard_ui.BotWindow`: same keywords, same methods.
    Callbacks are optional and fire on the mission-loop thread inside
    :meth:`pump`, exactly as the Tk shell's did.

    ``create_window=False`` builds the state and layout with no HighGUI window,
    which is what the tests use.
    """

    def __init__(
        self,
        *,
        title: str = "Toontown Autotask",
        view_width: int = 0,
        screen_fraction: float = 0.92,
        avoid_rect: Optional[tuple] = None,
        image_fps: float = 30.0,
        max_view_pixels: int = 0,
        on_init: Optional[Callable[[], None]] = None,
        on_start: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
        on_select: Optional[Callable[[Any], None]] = None,
        panel_width: int = PANEL_WIDTH,
        create_window: bool = True,
    ) -> None:
        self.title = title
        self.on_init = on_init
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_select = on_select
        self.panel_width = panel_width
        # Accepted for API parity with BotWindow and deliberately unused: the Tk
        # cap existed because the blit scaled with DISPLAYED pixels and was paid
        # on the control thread. imshow hands a fixed-size image to the window
        # manager, which does any scaling itself, so window size costs the loop
        # nothing and there is nothing to cap.
        self.max_view_pixels = max_view_pixels
        self.view_width = view_width

        self.image_period = 1.0 / image_fps if image_fps > 0 else 0.0
        self._last_image_at = 0.0
        self._last_frame = None
        self._composite: Optional[np.ndarray] = None
        self._render_width = 0
        self._layout: Optional[PanelLayout] = None
        self._dirty = True
        self._closed = False
        self._has_window = False
        self._hwnd = 0                             # resolved lazily; see flush()

        self.options: list = []
        self.state = PanelState(rows={key: ("—", MUTED) for key, _ in _ROW_ORDER})

        self._avoid_rect = avoid_rect
        self._screen_fraction = screen_fraction
        self.overlaps_game = False
        if create_window:
            self._create_window()

    # -- window ------------------------------------------------------------

    def _create_window(self) -> None:
        # Before namedWindow: DPI awareness is a process-wide setting that only
        # takes effect for windows created after it, and it decides whether
        # GetSystemMetrics reports real pixels. Shares dashboard_ui's one-shot
        # guard so the two backends cannot fight over it.
        from ttbot.dashboard.dashboard_ui import _enable_dpi_awareness

        _enable_dpi_awareness()
        cv.namedWindow(self.title, cv.WINDOW_NORMAL)
        cv.setMouseCallback(self.title, self._on_mouse)
        self._has_window = True
        w, h, x, y = place_beside(
            screen_size(), self._avoid_rect, self._screen_fraction,
            min_size=MIN_WINDOW_SIZE,
        )
        try:
            cv.resizeWindow(self.title, int(w), int(h))
            cv.moveWindow(self.title, int(x), int(y))
        except Exception:                          # pragma: no cover - backend
            pass
        a = self._avoid_rect
        self.overlaps_game = bool(
            a and x < a[2] and x + w > a[0] and y < a[3] and y + h > a[1]
        )
        try:
            from ttbot.mission.street_runtime import keep_window_on_top

            keep_window_on_top(self.title)
        except Exception:                          # pragma: no cover - win32 only
            pass

    def flush(self) -> None:
        """Force the window to repaint NOW, without waiting for WM_PAINT.

        This is load-bearing, not belt-and-braces. `cv.imshow` only calls
        `InvalidateRect`; the actual redraw happens when `WM_PAINT` is
        dispatched, and `WM_PAINT` is the *lowest priority* message Windows
        has -- it is synthesized only when the window's queue is otherwise
        empty. The mission loop presses F1 every tick
        (`street_runtime.Perception.read`), and pyautogui sends it to the
        FOCUSED window. So the moment the user clicks the dashboard, every
        tick posts a key-down/key-up pair into *this* window's queue, the
        queue is never empty, and the repaint is starved indefinitely -- the
        panel (and the rendered view with it) freezes until the user tabs back
        into the game and the queue drains. That is exactly the reported
        symptom: "the next click still requires me to tab into toontown to
        see".

        `RedrawWindow(..., RDW_UPDATENOW)` sends `WM_PAINT` straight to the
        window procedure, bypassing the queue entirely. `RDW_ALLCHILDREN` is
        required because HighGUI puts the image in a child window of the
        titled frame.

        Silently degrades to today's behaviour if win32gui is unavailable or
        the handle cannot be found -- it is an optimisation of *when* the
        paint happens, never of what is painted.
        """
        if not self._has_window or self._closed:
            return
        try:
            import win32con
            import win32gui

            if not self._hwnd:
                self._hwnd = win32gui.FindWindow(None, self.title)
            if self._hwnd:
                win32gui.RedrawWindow(
                    self._hwnd,
                    None,
                    None,
                    win32con.RDW_INVALIDATE
                    | win32con.RDW_UPDATENOW
                    | win32con.RDW_ALLCHILDREN,
                )
        except Exception:                          # pragma: no cover - win32 only
            self._hwnd = 0

    @property
    def closed(self) -> bool:
        if self._closed or not self._has_window:
            return self._closed
        try:
            if cv.getWindowProperty(self.title, cv.WND_PROP_VISIBLE) < 1:
                self._closed = True
        except Exception:                          # window already gone
            self._closed = True
        return self._closed

    def pump(self) -> None:
        """One UI update; call once per mission tick (this IS the waitKey).

        Repaints first when panel state changed since the last frame, so
        `set_message` / `set_busy` show up immediately even on ticks that paint
        no image -- the Tk shell got that for free from `update()`. The repaint
        is skipped when nothing changed, which is the common case.
        """
        if self._closed or not self._has_window:
            return
        try:
            self._repaint_if_dirty()
            cv.waitKey(1)
            # AND again afterwards. Mouse callbacks are dispatched *inside*
            # waitKey, so anything a click changed became dirty after the check
            # above -- without this second pass the new selection would not
            # reach the screen until the next tick's paint.
            self._repaint_if_dirty()
        except Exception:                          # pragma: no cover - destroyed
            self._closed = True

    def destroy(self) -> None:
        self._closed = True
        if not self._has_window:
            return
        try:
            cv.destroyWindow(self.title)
        except Exception:                          # pragma: no cover - already gone
            pass

    # -- input -------------------------------------------------------------

    def _repaint_if_dirty(self) -> None:
        """Redraw the panel and push it to the window, if state changed.

        Cheap when clean (one bool), and when dirty it is only the panel
        column's putText calls plus an imshow -- the rendered view is already
        sitting in the composite and is not rebuilt.
        """
        if not self._dirty or self._composite is None:
            return
        self._paint_panel()
        if self._has_window:                       # headless tests stop here
            cv.imshow(self.title, self._composite)
            self.flush()

    def _on_mouse(self, event, x, y, flags, param) -> None:
        if event != cv.EVENT_LBUTTONDOWN or self._layout is None:
            return
        hit = hit_test(self._layout, (x - self._render_width, y))
        if hit == "init":
            if self.on_init is not None and not self.state.busy:
                self.on_init()
        elif hit == "start":
            if self.state.running:
                if self.on_stop is not None:
                    self.on_stop()
            elif self.on_start is not None:
                self.on_start()
        elif isinstance(hit, tuple) and hit[0] == "task":
            index = hit[1]
            if 0 <= index < len(self.options):
                self.state.selected = index
                self._dirty = True
                option = self.options[index]
                self.set_task_detail(option)
                if self.on_select is not None:
                    self.on_select(option)
        else:
            return                                 # dead space: nothing changed
        # Paint the result of the click NOW, from inside the callback. We are
        # being dispatched from within cv.waitKey, so deferring this to the
        # caller costs a whole tick of "did my click land?" -- and the callbacks
        # above (INIT's survey, START's preflight) can take far longer than a
        # tick, during which the panel would still show the pre-click state.
        try:
            self._repaint_if_dirty()
        except Exception:                          # pragma: no cover - destroyed
            self._closed = True

    # -- state in ----------------------------------------------------------

    def _set_row(self, key: str, text: str, colour: str = FG) -> None:
        if self.state.rows.get(key) != (text, colour):
            self.state.rows[key] = (text, colour)
            self._dirty = True

    def set_options(self, options: Sequence[Any]) -> None:
        """Replace the task list; selects the first entry."""
        self.options = list(options)
        self.state.options = self.options
        self.state.selected = 0 if self.options else -1
        self._dirty = True
        if self.options:
            self.set_task_detail(self.options[0])
            if self.on_select is not None:
                self.on_select(self.options[0])

    def select_option(self, option: Any) -> bool:
        """Move the selection onto ``option``; False if it is not on the list.

        What the mouse does, done from code: --auto picks the first RUNNABLE
        option, which is not always the first one, and then presses START --
        which reads its choice back off this widget exactly as a user's click
        would leave it (``selected_option``, and the two other callers that ask
        the dashboard which task is running).
        """
        for index, candidate in enumerate(self.options):
            if candidate is option:
                self.state.selected = index
                self._dirty = True
                self.set_task_detail(candidate)
                if self.on_select is not None:
                    self.on_select(candidate)
                return True
        return False

    def selected_option(self) -> Optional[Any]:
        if 0 <= self.state.selected < len(self.options):
            return self.options[self.state.selected]
        return None

    def set_task_detail(self, option: Any) -> None:
        from ttbot.tasks.bot_init import target_text, where_text

        destination = getattr(option, "destination", None)
        known = destination is not None
        self._set_row("where", where_text(destination), FG if known else MUTED)
        self._set_row("target", target_text(destination), FG if known else MUTED)
        text, colour = progress_line(getattr(option, "progress", None))
        self._set_row("progress", text, colour)
        if known and not getattr(destination, "resolvable", True):
            self.set_message(
                f"cannot run: {getattr(destination, 'reason', '') or 'unresolved'}",
                WARN,
            )
        else:
            self.set_message("")

    def set_status(
        self,
        status: Any = None,
        *,
        laff: Any = None,
        gags: Any = None,
        progress: Optional[tuple] = None,
        phase: Optional[str] = None,
        laff_floor: int = 10,
    ) -> None:
        """Refresh the live rows.  Safe to call every tick."""
        text, colour = state_line(status)
        self._set_row("state", text, colour)
        text, colour = area_line(status)
        self._set_row("area", text, colour)
        text, colour = laff_line(laff, laff_floor)
        self._set_row("laff", text, colour)
        text, colour = gags_line(gags)
        self._set_row("gags", text, colour)
        if progress is not None:
            text, colour = progress_line(progress)
            self._set_row("progress", text, colour)
        self._set_row("phase", phase or "—", FG if phase else MUTED)
        running = bool(getattr(status, "controls_enabled", False))
        if running != self.state.running:
            self.state.running = running
            self._dirty = True

    def set_message(self, text: str, colour: str = MUTED) -> None:
        if self.state.message != (text, colour):
            self.state.message = (text, colour)
            self._dirty = True

    def set_busy(self, busy: bool, text: str = "") -> None:
        """Disable INIT while a survey runs (it presses keys in the game)."""
        if busy != self.state.busy:
            self.state.busy = busy
            self._dirty = True
        if text:
            self.set_message(text)

    # -- image out ---------------------------------------------------------

    def image_due(self) -> bool:
        """Would :meth:`set_image` accept a frame right now?

        Lets the caller skip BUILDING a frame it would only throw away -- the
        mission loop's render costs far more than the blit.
        """
        if self._closed:
            return False
        if not self.image_period:
            return True
        import time

        return time.monotonic() - self._last_image_at >= self.image_period

    def set_image(self, frame, *, force: bool = False) -> None:
        """Show a BGR ndarray with the control panel composited beside it.

        Rate-limited to ``image_fps`` (``force=True`` bypasses it). The panel is
        drawn into the composite's right-hand slice, so the rendered view is
        copied in untouched and nothing is ever drawn over the graph.
        """
        if self._closed or frame is None:
            return
        import time

        now = time.monotonic()
        if not force and self.image_period and (
            now - self._last_image_at < self.image_period
        ):
            return
        self._last_image_at = now
        self._last_frame = frame
        self._compose(frame)
        if self._has_window:
            try:
                cv.imshow(self.title, self._composite)
                # See flush(): without this the whole window -- graph, cog
                # panel and all -- stops repainting while the dashboard holds
                # focus, because the per-tick F1 press starves WM_PAINT.
                self.flush()
            except Exception:                      # pragma: no cover - destroyed
                self._closed = True

    def _compose(self, frame) -> None:
        """Copy ``frame`` into the composite and redraw the panel beside it."""
        height, width = frame.shape[:2]
        shape = (height, width + self.panel_width, 3)
        if self._composite is None or self._composite.shape != shape:
            self._composite = np.empty(shape, np.uint8)
            self._render_width = width
        self._composite[:, :width] = frame
        self._paint_panel()

    def _paint_panel(self) -> None:
        if self._composite is None:
            return
        panel = self._composite[:, self._render_width:]
        self._layout = draw_control_panel(panel, self.state)
        self._dirty = False
