"""The Tk dashboard shell: native widgets beside the rendered view.

The OpenCV window could not host a real dropdown, and its status panel was
drawn *over* the graph column.  This module replaces `cv.imshow` with a Tk
window that keeps both halves apart:

  * **left**  -- the image `GraphVisualizer.render()` already produces, shown
    through `PIL.ImageTk`.  Nothing is overlaid on it, so the graph, the
    coordinate crop and the cog/battle panel are never covered.
  * **right** -- real widgets: the INIT button, a `ttk.Combobox` task dropdown,
    the selected task's street/target/progress, laff, gags, area, the FSM
    state, and START/STOP.

`GraphVisualizer` is untouched -- it still returns a BGR ndarray and knows
nothing about Tk.  The renderer's own status overlay is simply not requested
any more (pass `bot_status=None`); everything it used to draw now lives in the
side panel, which is the "bot info must not block the graph" fix.

Threading model: **there is none**.  Tk runs on the mission loop's thread and
`pump()` (one `update()`) is called once per tick, exactly where
`cv.waitKey(1)` used to be -- so the loop keeps its existing shape, and the
15 ms/tick the old waitKey cost on the default Windows timer goes away.
Callbacks therefore fire inside `pump()`, i.e. between mission ticks, never
concurrently with one.

Everything that decides *text* is a module-level pure function (`state_line`,
`laff_line`, ...) so the formatting is unit-testable without a display; the
class itself is a thin widget shell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

# Colours (dark shell to match the rendered panels).
BG = "#14161a"
FG = "#e8ebef"
MUTED = "#8b939e"
ACCENT = "#37d67a"
WARN = "#f0b429"
DANGER = "#e5484d"

PANEL_WIDTH = 330
NO_TASK = "— no tasks — press INIT —"

# Ceiling on the area of the rendered view, in pixels. The blit is paid on the
# control thread and scales with displayed pixels (measured 2026-07-26 with the
# paste path: 0.16 Mpx 2.0 ms, 0.32 Mpx 3.6, 0.63 Mpx 6.9, 1.32 Mpx 11.4), so
# an unbounded view lets the size of the user's window set the bot's frame rate.
#
# Note this cap only bites on a LARGE window: with the game at 800x600 and the
# dashboard placed beside it, the view pane comes out ~1274 px wide, which fits
# the 1840x720 render into 0.63 Mpx -- already under the cap. It is insurance
# against a maximised dashboard, not a routine tuning knob.
# See _target_size / _blit. Override per-window with max_view_pixels=.
MAX_VIEW_PIXELS = 640_000

# The smallest window Tk will actually give us once the control panel's widget
# stack and the START button are laid out. MEASURED, not guessed: asking for
# 636px high yielded 734, which silently overran the gap the window had been
# fitted into and put it back over the game. `winfo_reqheight()` is useless
# here -- before the children are mapped it reports 27 -- so this floor is what
# place_beside must respect.
MIN_WINDOW_SIZE = (900, 760)


# ---------------------------------------------------------------------------
# Pure formatting (unit-testable with no display)
# ---------------------------------------------------------------------------

def laff_line(laff: Any, floor: int = 10) -> tuple[str, str]:
    """('42 / 45', colour) for the laff row; flags at/below ``floor``."""
    current = getattr(laff, "current", None) if laff is not None else None
    if current is None:
        return "unknown", MUTED
    maximum = getattr(laff, "maximum", None)
    text = f"{current} / {maximum}" if maximum is not None else str(current)
    if current < floor:
        return f"{text}  LOW", DANGER
    return text, FG


def gags_line(gags: Any) -> tuple[str, str]:
    """(text, colour) for the gag row; unknown when no reader is wired."""
    if gags is None:
        return "unknown", MUTED
    describe = getattr(gags, "describe", None)
    text = describe() if callable(describe) else str(gags)
    if getattr(gags, "sufficient", True) is False:
        return f"{text}  LOW", WARN
    return text, FG


def progress_line(progress: Optional[tuple]) -> tuple[str, str]:
    """(text, colour) for task progress; '-' when the panel read none."""
    if not progress:
        return "-", MUTED
    done, total = progress[0], progress[1]
    colour = ACCENT if total and done >= total else FG
    return f"{done} / {total}", colour


def state_line(status: Any) -> tuple[str, str]:
    """(text, colour) for the FSM state row."""
    if status is None:
        return "—", MUTED
    state = getattr(status, "state", "—")
    if state in ("FAILED",):
        return state, DANGER
    if state in ("IDLE", "DONE"):
        return state, MUTED
    if state in (
        "BATTLE", "RESET", "RECOVER DOOR", "RECOVER LAFF", "RECOVER STUCK",
        "RETURNING",
    ):
        return state, WARN
    return state, ACCENT


def area_line(status: Any) -> tuple[str, str]:
    """(text, colour) for the area row, mirroring BotStatus.area_*.

    The SOURCE is shown because a value read from the book and a value merely
    guessed from the mission's first leg used to render identically -- and the
    guess for leg 0 'ttc' reads "Toontown Central", which is exactly what a
    successful book reading looks like. A failed INIT was therefore
    indistinguishable from a good one. 'start' is dimmed to say "not observed".
    """
    if status is None:
        return "—", MUTED
    name = getattr(status, "area_name", None)
    graph = getattr(status, "area_graph", None)
    source = getattr(status, "area_source", None)
    if not name and not graph:
        return "unknown", MUTED
    text = name or "?"
    text += f"  [{graph}]" if graph else "  (ungraphed)"
    if source:
        text += f"  · {source}"
    if not graph:
        return text, WARN
    # A guess is not knowledge: dim it so it cannot pass for a book reading.
    if source in (None, "start", "unknown"):
        return text, MUTED
    return text, FG


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------

def place_beside(
    screen: tuple, avoid: Optional[tuple], fraction: float = 0.92,
    min_size: tuple = MIN_WINDOW_SIZE,
) -> tuple:
    """Pick a dashboard geometry that does NOT cover ``avoid``.

    ``screen`` is (w, h); ``avoid`` is the game window's (x0, y0, x1, y1) or
    None.  Returns (w, h, x, y).

    This exists because the dashboard is captured *through*: dxcam grabs the
    screen region where Toontown sits, so a dashboard drawn on top of the game
    means every reader sees dashboard pixels and every synthetic click lands on
    the dashboard. A centred 92%-of-screen window covers a windowed game
    completely -- INIT then reads nothing and clicks nothing, which looks
    exactly like "the detectors are broken".

    Strategy: take the largest of the four gaps around the game window. If none
    is big enough, fall back to the centred placement (better a working layout
    than a useless sliver) -- the caller warns in that case.
    """
    sw, sh = screen
    if not avoid:
        w, h = int(sw * fraction), int(sh * fraction)
        return w, h, (sw - w) // 2, (sh - h) // 3
    ax0, ay0, ax1, ay1 = avoid
    gaps = [
        (ax0, sh, 0, 0),                       # left of the game
        (sw - ax1, sh, ax1, 0),                # right of it
        (sw, ay0, 0, 0),                       # above
        (sw, sh - ay1, 0, ay1),                # below
    ]
    gaps = [g for g in gaps if g[0] >= min_size[0] and g[1] >= min_size[1]]
    if not gaps:
        w, h = int(sw * fraction), int(sh * fraction)
        return w, h, (sw - w) // 2, (sh - h) // 3
    gw, gh, gx, gy = max(gaps, key=lambda g: g[0] * g[1])
    w = max(min_size[0], int(gw * fraction))
    h = max(min_size[1], int(gh * fraction))
    return w, h, gx + (gw - w) // 2, gy + (gh - h) // 2


_dpi_aware = False


def _enable_dpi_awareness() -> None:
    """Opt this process into real pixels on a scaled Windows display.

    Without it Windows lies about the screen size (a 2560x1440 panel at 150%
    scaling reports 1707x1067) and then bitmap-upscales the whole window, so
    the render arrives blurry and smaller than the panel can show. Per-monitor
    awareness makes Tk see native pixels. No-op off Windows, and safe to call
    more than once.
    """
    global _dpi_aware
    if _dpi_aware:
        return
    _dpi_aware = True
    try:
        import ctypes

        try:                                   # Windows 8.1+: per-monitor
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:                      # Vista+: system-wide fallback
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:                          # not Windows, or already set
        pass


@dataclass
class _Row:
    label: Any
    value: Any


class BotWindow:
    """Tk shell around the rendered view plus the native control panel.

    Callbacks are all optional and fire on the mission-loop thread inside
    :meth:`pump`.  ``on_select`` receives the chosen :class:`bot_init.TaskOption`.
    """

    def __init__(
        self,
        *,
        title: str = "Toontown Autotask",
        view_width: int = 0,
        screen_fraction: float = 0.92,
        avoid_rect: Optional[tuple] = None,
        image_fps: float = 30.0,
        max_view_pixels: int = MAX_VIEW_PIXELS,
        on_init: Optional[Callable[[], None]] = None,
        on_start: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
        on_select: Optional[Callable[[Any], None]] = None,
    ) -> None:
        _enable_dpi_awareness()

        import tkinter as tk
        from tkinter import ttk

        self._tk = tk
        self.on_init = on_init
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_select = on_select
        # 0 = follow the window. The view pane reports its real size through a
        # <Configure> binding below, so the image fills whatever space the
        # window gives it instead of sitting at a fixed width inside a growing
        # grey border.
        self.view_width = view_width
        self.fixed_view_width = view_width > 0
        self._view_size = (view_width or 920, 0)
        # Repaint rate. This was 15 -- half the control loop -- because a
        # painted frame cost 22 ms (render 7 + blit 15) and the loop could not
        # afford one every tick. Three fixes (the paste path in _blit, the
        # cached route layer, and the cheaper cog thumbnail, all 2026-07-26)
        # brought a painted frame to 13 ms, which fits inside a 33 ms tick
        # alongside the ~16 ms bot half -- so the dashboard is back at the
        # loop's own rate. If the perf line ever shows the loop falling under
        # its --fps cap, --dashboard-fps 20 is the knob to reach for first.
        self.image_period = 1.0 / image_fps if image_fps > 0 else 0.0
        self.max_view_pixels = max_view_pixels
        self._last_image_at = 0.0
        self._last_frame = None

        self.options: list[Any] = []
        self._photo = None            # keep a reference or Tk garbage-collects it
        self._closed = False
        self._running = False
        self._busy = False

        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        # Geometry is chosen at the END of __init__, once the widgets exist:
        # Tk enforces its content's required size, so a gap that merely clears
        # `min_size` can still be overrun (asking for 636px high yielded 734
        # and clipped the game again). See _place_window.
        self._avoid_rect = avoid_rect
        self._screen_fraction = screen_fraction
        self.overlaps_game = False

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:                          # pragma: no cover - theme-dependent
            pass
        style.configure("TCombobox", fieldbackground="#20242b", background="#20242b")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)

        # PACK THE PANEL FIRST. Tk's packer allocates in packing order, so an
        # expanding widget packed ahead of a fixed-width sidebar claims the
        # whole cavity and squeezes the sidebar off-screen. That is exactly
        # what happened once place_beside started producing narrow windows
        # (922px): the entire control panel -- INIT, the dropdown, START --
        # silently vanished, which looked like "INIT does nothing".
        panel = tk.Frame(body, bg=BG, width=PANEL_WIDTH, padx=12, pady=10)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)

        self.view = tk.Label(body, bg=BG, bd=0)
        self.view.pack(side="left", fill="both", expand=True)
        # Track the pane's real size so the image scales WITH the window.
        self.view.bind("<Configure>", self._on_view_resize)

        self.init_button = tk.Button(
            panel, text="INIT", command=self._click_init,
            bg="#2b6cb0", fg="white", activebackground="#3182ce",
            relief="flat", font=("Segoe UI", 11, "bold"), pady=6,
        )
        self.init_button.pack(fill="x")

        tk.Label(panel, text="TASK", bg=BG, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(14, 2))
        self.task_var = tk.StringVar(value=NO_TASK)
        self.task_box = ttk.Combobox(
            panel, textvariable=self.task_var, state="readonly", values=[NO_TASK],
        )
        self.task_box.pack(fill="x")
        self.task_box.bind("<<ComboboxSelected>>", self._on_combo)

        self.rows: dict[str, _Row] = {}
        for key, label in (
            ("where", "Where"),
            ("target", "Target"),
            ("progress", "Progress"),
            ("laff", "Laff"),
            ("gags", "Gags"),
            ("area", "Area"),
            ("state", "State"),
            ("phase", "Phase"),
        ):
            if key == "laff":
                tk.Frame(panel, bg="#2a2f37", height=1).pack(fill="x", pady=(12, 8))
            row = tk.Frame(panel, bg=BG)
            row.pack(fill="x", pady=1)
            name = tk.Label(row, text=label, bg=BG, fg=MUTED, width=9, anchor="w",
                            font=("Segoe UI", 9))
            name.pack(side="left")
            value = tk.Label(row, text="—", bg=BG, fg=FG, anchor="w",
                             justify="left", wraplength=PANEL_WIDTH - 110,
                             font=("Consolas", 9))
            value.pack(side="left", fill="x", expand=True)
            self.rows[key] = _Row(name, value)

        self.message = tk.Label(
            panel, text="", bg=BG, fg=MUTED, anchor="w", justify="left",
            wraplength=PANEL_WIDTH - 24, font=("Segoe UI", 8),
        )
        self.message.pack(fill="x", pady=(10, 0))

        self.start_button = tk.Button(
            panel, text="START", command=self._click_start,
            bg="#1e7a45", fg="white", activebackground="#259955",
            relief="flat", font=("Segoe UI", 12, "bold"), pady=8,
        )
        self.start_button.pack(fill="x", side="bottom")

        self._place_window()

    def _place_window(self) -> None:
        """Size and position the window, keeping it clear of the game.

        Runs after the widgets are built so Tk can report the size it actually
        needs (``winfo_reqheight``). Using a guessed minimum instead let Tk
        silently grow the window past the gap it was fitted into, back over the
        game -- which blinds every reader, since capture reads that screen
        region. The real requirement is fed to :func:`place_beside` as
        ``min_size``, and the outcome is re-checked against the game rect
        afterwards so ``overlaps_game`` reports the truth rather than the
        intent.
        """
        self.root.update_idletasks()
        screen = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        w, h, x, y = place_beside(
            screen, self._avoid_rect, self._screen_fraction,
            min_size=MIN_WINDOW_SIZE,
        )
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(*MIN_WINDOW_SIZE)
        self.root.update_idletasks()
        # Trust the REALISED frame, not the requested one (window chrome and
        # content minimums both push it around).
        try:
            rx, ry = self.root.winfo_rootx(), self.root.winfo_rooty()
            rw, rh = self.root.winfo_width(), self.root.winfo_height()
        except Exception:                          # pragma: no cover
            rx, ry, rw, rh = x, y, w, h
        a = self._avoid_rect
        self.overlaps_game = bool(
            a and rx < a[2] and rx + rw > a[0] and ry < a[3] and ry + rh > a[1]
        )

    # -- lifecycle ---------------------------------------------------------

    def _on_close(self) -> None:
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed

    def pump(self) -> None:
        """One UI update; call once per mission tick (replaces cv.waitKey)."""
        if self._closed:
            return
        try:
            self.root.update()
        except Exception:                          # window destroyed mid-update
            self._closed = True

    def destroy(self) -> None:
        self._closed = True
        try:
            self.root.destroy()
        except Exception:                          # pragma: no cover - already gone
            pass

    # -- callbacks ---------------------------------------------------------

    def _click_init(self) -> None:
        if self.on_init is not None and not self._busy:
            self.on_init()

    def _click_start(self) -> None:
        if self._running:
            if self.on_stop is not None:
                self.on_stop()
        elif self.on_start is not None:
            self.on_start()

    def _on_combo(self, _event=None) -> None:
        option = self.selected_option()
        if option is not None:
            self.set_task_detail(option)
            if self.on_select is not None:
                self.on_select(option)

    # -- state in -----------------------------------------------------------

    def set_options(self, options: Sequence[Any]) -> None:
        """Replace the dropdown contents; selects the first entry."""
        self.options = list(options)
        labels = [getattr(o, "label", str(o)) for o in self.options] or [NO_TASK]
        self.task_box["values"] = labels
        self.task_var.set(labels[0])
        if self.options:
            self.set_task_detail(self.options[0])
            if self.on_select is not None:
                self.on_select(self.options[0])

    def select_option(self, option: Any) -> bool:
        """Move the dropdown onto ``option``; False if it is not on the list.

        The Tk twin of :meth:`dashboard_cv.CvBotWindow.select_option` -- see
        there for why --auto goes through the widget instead of round it.
        """
        for candidate in self.options:
            if candidate is option:
                self.task_var.set(getattr(candidate, "label", str(candidate)))
                self.set_task_detail(candidate)
                if self.on_select is not None:
                    self.on_select(candidate)
                return True
        return False

    def selected_option(self) -> Optional[Any]:
        label = self.task_var.get()
        for option in self.options:
            if getattr(option, "label", None) == label:
                return option
        return None

    def set_task_detail(self, option: Any) -> None:
        from ttbot.tasks.bot_init import target_text, where_text

        destination = getattr(option, "destination", None)
        self._set_row("where", where_text(destination),
                      FG if destination is not None else MUTED)
        self._set_row("target", target_text(destination),
                      FG if destination is not None else MUTED)
        text, colour = progress_line(getattr(option, "progress", None))
        self._set_row("progress", text, colour)
        if destination is not None and not getattr(destination, "resolvable", True):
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
        if running != self._running:
            self._running = running
            self.start_button.configure(
                text="STOP" if running else "START",
                bg="#a02c2c" if running else "#1e7a45",
                activebackground="#c53030" if running else "#259955",
            )

    def set_message(self, text: str, colour: str = MUTED) -> None:
        self.message.configure(text=text, fg=colour)

    def set_busy(self, busy: bool, text: str = "") -> None:
        """Disable INIT while a survey runs (it presses keys in the game)."""
        self._busy = busy
        self.init_button.configure(
            state="disabled" if busy else "normal",
            text="WORKING..." if busy else "INIT",
        )
        if text:
            self.set_message(text)

    def image_due(self) -> bool:
        """Would :meth:`set_image` accept a frame right now?

        Lets the caller skip BUILDING a frame it would only throw away -- the
        mission loop's render (graph + coordinate crop + cog view) costs far
        more than the blit, and rate-limiting only the blit meant that whole
        cost was paid every tick for nothing.
        """
        if self._closed:
            return False
        if not self.image_period:
            return True
        import time

        return time.monotonic() - self._last_image_at >= self.image_period

    def set_image(self, frame, *, force: bool = False) -> None:
        """Show a BGR ndarray in the view pane, scaled to ``view_width``.

        Rate-limited to ``image_fps`` (``force=True`` bypasses it): the repaint
        is the expensive half of the UI, and the widgets stay current regardless
        because :meth:`pump` runs every tick.

        The downscale and the colour swap go through cv2, NOT PIL: PIL's
        ``fromarray`` on the full 1840x720 render costs ~10.6 ms and its resize
        another ~5.2 ms, which alone would blow a third of the tick budget.
        Resizing first with ``cv.INTER_AREA`` (~1.5 ms, and the right filter for
        a downscale -- text and the coordinate crop stay legible) and only then
        handing a small array to PIL brings the whole path to ~3.6 ms.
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
        self._blit(frame)

    def _blit(self, frame) -> None:
        """Scale ``frame`` to fill the view pane and show it.

        **The PhotoImage is created once and then written in place.** Building
        a fresh ``ImageTk.PhotoImage`` and handing it to
        ``Label.configure(image=)`` every frame was the single largest cost in
        the whole tick: measured 2026-07-26 on a 1274x498 view, ``configure``
        alone is 4.4 ms (it allocates a new Tk image object, drops the old one,
        and re-propagates the label's requested geometry), on top of 2.1 ms to
        build the PhotoImage. ``paste`` reuses the existing Tk image, so the
        geometry never changes and Tk simply redraws the pixels -- same output,
        8.5 ms cheaper per painted frame (24.9 -> 16.4 ms including the render
        and the pump that flushes the redraw).

        The PhotoImage is only rebuilt when the target SIZE changes (a window
        drag-resize), because ``paste`` cannot reshape a Tk image.

        The downscale and the colour swap go through cv2, NOT PIL: PIL's
        ``fromarray`` on the full 1840x720 render costs ~10.6 ms and its resize
        another ~5.2 ms. ``cv.INTER_AREA`` is the right filter for a downscale
        and keeps text and the coordinate crop legible.
        """
        import cv2 as cv
        from PIL import Image, ImageTk

        height, width = frame.shape[:2]
        target_w, target_h = self._target_size(width, height)
        if (target_w, target_h) != (width, height):
            frame = cv.resize(
                frame, (target_w, target_h), interpolation=cv.INTER_AREA
            )
        image = Image.fromarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
        photo = self._photo
        if photo is None or (photo.width(), photo.height()) != (
            target_w, target_h
        ):
            self._photo = ImageTk.PhotoImage(image, master=self.root)
            self.view.configure(image=self._photo)
        else:
            photo.paste(image)

    def _target_size(self, width: int, height: int) -> tuple[int, int]:
        """Largest size fitting the pane while preserving aspect ratio.

        Fitting BOTH dimensions is what stops the grey border growing: a pure
        width-fit leaves vertical slack on a wide window and horizontal slack
        on a tall one.

        Two caps, both there to bound _blit's cost:

        * **never upscale.** Blowing the render up past 1:1 adds no detail and
          costs repaint time in proportion to the extra pixels. On a maximised
          window the old 2x allowance turned an 1840x720 render into 2025x792.
        * **``max_view_pixels``.** Even at 1:1 a big render is expensive (1.32
          Mpx costs ~14 ms), and the window size is the user's choice, not a
          performance budget. Clamping the AREA keeps a maximised dashboard
          from starving the control loop; the view is then letterboxed in the
          pane rather than filling it.
        """
        if self.fixed_view_width:
            scale = self.view_width / float(width)
        else:
            pane_w, pane_h = self._view_size
            if pane_w <= 1 or pane_h <= 1:
                return width, height
            scale = min(pane_w / float(width), pane_h / float(height))
        scale = min(scale, 1.0)
        if self.max_view_pixels > 0:
            budget = (self.max_view_pixels / float(width * height)) ** 0.5
            scale = min(scale, budget)
        scale = max(0.1, scale)
        return max(1, int(width * scale)), max(1, int(height * scale))

    def _on_view_resize(self, event) -> None:
        """The pane changed size: remember it and re-fit the last frame."""
        size = (max(1, event.width), max(1, event.height))
        if size == self._view_size:
            return
        self._view_size = size
        if not self.fixed_view_width:
            # An explicit --view-width is a pin, not a starting point; letting
            # the pane's Configure event overwrite it made the flag a no-op.
            self.view_width = size[0]
        if self._last_frame is not None and not self._closed:
            # Immediate re-fit so a drag-resize tracks instead of waiting for
            # the next rate-limited tick.
            self._blit(self._last_frame)

    def _set_row(self, key: str, text: str, colour: str = FG) -> None:
        row = self.rows.get(key)
        if row is not None:
            row.value.configure(text=text, fg=colour)
