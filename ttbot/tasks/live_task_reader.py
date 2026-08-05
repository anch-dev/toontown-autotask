"""Live End-key task reader: the glue that turns the game panel into a Task.

``LiveTaskProvider`` is a :class:`~task_provider.TaskProvider` that drives the
actual End-key task view:

1. press End to open the panel,
2. capture until :func:`task_reader.detect_slot_markers` fires (the panel is
   present) -- with a timeout and one retry,
3. :func:`task_reader.read_task_panel` the frame into per-slot readings,
4. press End again to close, and verify the panel is gone,
5. hand back the first occupied slot's :class:`~task_reader.Task` (all slot
   readings are exposed on ``last_slots``).

Everything the provider touches is injected so it is fully unit-testable with
fakes:

* ``capture_fn() -> np.ndarray``   -- a fresh BGR frame,
* ``key_press_fn(key: str)``       -- press-and-release a key ('end'),
* ``sleep_fn(seconds: float)``     -- cooperative sleep between captures,
* ``clock_fn() -> float``          -- monotonic seconds (for the read cooldown).

Discipline
----------
* No keys are pressed at import or construction -- only inside ``poll``.
* The reader must run torch-free (PaddleOCR/torch cuDNN conflict, see
  TASK_READER.md): ``task_reader`` and the OCR reader are imported lazily, and
  nothing here imports torch.  The bot loop is ONNX-only so a same-process call
  is safe as long as torch stays unimported.
* ``poll`` is idempotent: once a task has been read it is cached and returned
  unchanged (no fresh End presses) until ``ack`` consumes it.  Between reads a
  cooldown throttles how often End is pressed, so an IDLE runner polling every
  tick cannot spam the key.

Caller contract: ``poll`` presses movement-neutral keys (End) and reads the
panel, which requires the toon to be STATIONARY with no movement keys held.
The runner only polls a provider in IDLE, where controls are disabled and no
movement key is down, so this holds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    import numpy as np

    from ttbot.tasks.task_reader import SlotReading, Task

CaptureFn = "Callable[[], np.ndarray]"
KeyPressFn = Callable[[str], None]
SleepFn = Callable[[float], None]
ClockFn = Callable[[], float]


class LiveTaskProvider:
    """Read the live End-key task panel into Tasks (see module docstring)."""

    def __init__(
        self,
        capture_fn: "CaptureFn",
        key_press_fn: KeyPressFn,
        sleep_fn: SleepFn = time.sleep,
        clock_fn: ClockFn = time.monotonic,
        *,
        reader=None,
        open_key: str = "end",
        panel_timeout: float = 1.5,
        poll_interval: float = 0.1,
        read_cooldown: float = 3.0,
    ) -> None:
        self._capture = capture_fn
        self._press = key_press_fn
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._reader = reader          # lazily built on first read if None
        self.open_key = open_key
        self.panel_timeout = panel_timeout
        self.poll_interval = poll_interval
        self.read_cooldown = read_cooldown

        # State exposed for the dashboard / debugging.
        self.last_slots: "list[SlotReading]" = []
        self.last_read_ok: bool = False
        self._pending: "Optional[Task]" = None
        self._last_read_clock: float | None = None

    # -- reader plumbing ---------------------------------------------------
    def _get_reader(self):
        if self._reader is None:
            from ttbot.tasks.task_reader import default_reader
            self._reader = default_reader()
        return self._reader

    def _markers(self, frame):
        from ttbot.tasks.task_reader import detect_slot_markers
        return detect_slot_markers(frame)

    # -- panel open / close ------------------------------------------------
    def _await_panel(self):
        """Press End, then capture until slot markers appear.  Returns the
        frame with the panel visible, or None on timeout."""
        self._press(self.open_key)
        deadline = self._clock() + self.panel_timeout
        while True:
            frame = self._capture()
            if frame is not None and self._markers(frame):
                return frame
            if self._clock() >= deadline:
                return None
            self._sleep(self.poll_interval)

    def _close_panel(self) -> bool:
        """Press End to close; verify markers are gone.  Returns True if the
        panel is confirmed closed."""
        self._press(self.open_key)
        deadline = self._clock() + self.panel_timeout
        while True:
            frame = self._capture()
            if frame is None or not self._markers(frame):
                return True
            if self._clock() >= deadline:
                # One more nudge in case the first press was swallowed.
                self._press(self.open_key)
                frame = self._capture()
                return frame is None or not self._markers(frame)
            self._sleep(self.poll_interval)

    # -- one full read cycle ----------------------------------------------
    def _read_cycle(self) -> "list[SlotReading]":
        from ttbot.tasks.task_reader import read_task_panel
        frame = self._await_panel()
        if frame is None:
            # Retry the open-and-await once (a dropped key / slow zone load).
            frame = self._await_panel()
        slots: "list[SlotReading]" = []
        ok = False
        if frame is not None:
            slots = read_task_panel(frame, self._get_reader())
            ok = True
        self._close_panel()
        self.last_read_ok = ok
        return slots

    @staticmethod
    def _first_task(slots: "list[SlotReading]") -> "Optional[Task]":
        for reading in slots:
            if reading.occupied and reading.task is not None:
                return reading.task
        return None

    # -- TaskProvider ------------------------------------------------------
    def poll(self) -> "Optional[Task]":
        if self._pending is not None:
            return self._pending            # idempotent: no re-read
        now = self._clock()
        if (self._last_read_clock is not None
                and now - self._last_read_clock < self.read_cooldown):
            return None                     # throttle End presses
        self._last_read_clock = now
        self.last_slots = self._read_cycle()
        self._pending = self._first_task(self.last_slots)
        return self._pending

    def ack(self, task: "Task") -> None:
        if self._pending is not None and (self._pending is task
                                          or self._pending == task):
            self._pending = None            # next poll reads afresh


# ---------------------------------------------------------------------------
# Book-based acquisition (the live path)
# ---------------------------------------------------------------------------
#
# LiveTaskProvider above drives the End key. That was written from Realms and
# is DEAD in TTR: pressing End was verified live to produce no panel at all.
# Tasks live on the Shticker book's ToonTasks page (5th tab). This reader
# navigates there the same way the gag reader reaches the gag page.

TASKS_PAGE_TITLE = "ToonTasks"


def is_tasks_page(frame) -> bool:
    """True when the book is open on ToonTasks.

    Keys on the PAGE TITLE, not on the posters.  Counting posters made an empty
    page and a tab click that never landed the same thing, and -- worse -- a
    toon whose only task was FINISHED also looked empty, because a completed
    task's poster is pale green rather than parchment.  The predicate then never
    passed, so ``_click_until`` clicked the tab until its retries ran out and
    handed back "could not reach the tasks page" for the one board state the bot
    most needs to read.  The title is on the page whatever the toon carries.
    """
    from ttbot.tasks.task_reader import PAGE_TITLE_ACCEPT, page_title_score

    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    return page_title_score(frame, TASKS_PAGE_TITLE) >= PAGE_TITLE_ACCEPT


@dataclass
class BookTasksRead:
    """One trip's whole answer: the parsed slots plus the cheap poster census.

    ``complete_posters`` / ``active_posters`` are counted by poster COLOUR
    (:func:`task_reader.classify_posters` -- pure CV, no OCR) the moment the
    page is reached, so they are trustworthy even when the parse itself fails.
    """

    slots: "list[SlotReading]"
    page_reached: bool = False
    complete_posters: int = 0
    active_posters: int = 0

    @property
    def only_complete_posters(self) -> bool:
        """Every poster on the page is a finished task's green turn-in card.

        With single-task support this IS "the bot's task finished": its card
        was replaced by a green poster and no cream (still running) poster is
        left to be anybody's active task.  A cream poster alongside makes the
        colours inconclusive -- the green card could be a stale user-completed
        task next to the bot's still-running one (the 1_of_3_defeated fixture)
        -- and the caller must fall back on the parse.
        """
        return self.complete_posters > 0 and self.active_posters == 0


def read_tasks_via_book_ex(
    *,
    capture_fn,
    frame_size=None,
    offset=(0, 0),
    dry_run: bool = False,
    reader=None,
    quick_probe=None,
) -> BookTasksRead:
    """Book -> TASKS tab -> poster census -> OCR parse -> close.

    The tab-click predicate is :func:`is_tasks_page`, not "the book is open":
    the book remembers its last page, so an openness-only predicate lets
    ``_click_until`` return without ever clicking the tab (the bug that broke
    the map page -- see book_reset.BUTTON_BAND_FRAC).

    ``quick_probe(complete_posters, active_posters)``, if given, is called as
    soon as the page frame is captured -- BEFORE the OCR parse -- so a caller
    waiting only for "did my task finish?" can act seconds before the parse
    lands (the census is worker-thread cheap; navigate_mission's progress
    probe reads it mid-flight).

    ``slots`` is ``[]`` when the page could not be reached, and ``[]`` again
    for a toon with no tasks -- INIT treats both as "no tasks offered", the
    same outcome either way; ``page_reached`` tells them apart when a caller
    cares.
    """
    from ttbot.recovery.book_reset import BookResetActions, TASKS_TAB_FRAC
    from ttbot.tasks.task_reader import classify_posters, read_task_page

    actions = BookResetActions(
        capture_fn=capture_fn,
        frame_size=frame_size,
        offset=offset,
        dry_run=dry_run,
    )
    if not actions.open_book():
        return BookTasksRead(slots=[])
    reached = actions._click_until(
        TASKS_TAB_FRAC, "goto tasks page", is_tasks_page
    )
    complete = active = 0
    slots: "list[SlotReading]" = []
    if reached:
        frame = capture_fn()
        for _box, is_complete in classify_posters(frame):
            if is_complete:
                complete += 1
            else:
                active += 1
        if quick_probe is not None:
            try:
                quick_probe(complete, active)
            except Exception:
                pass
        slots = read_task_page(frame, reader)
    actions.close_book()
    return BookTasksRead(
        slots=slots,
        page_reached=bool(reached),
        complete_posters=complete,
        active_posters=active,
    )


def read_tasks_via_book(
    *,
    capture_fn,
    frame_size=None,
    offset=(0, 0),
    dry_run: bool = False,
    reader=None,
):
    """Back-compat wrapper: :func:`read_tasks_via_book_ex`'s slots alone."""
    return read_tasks_via_book_ex(
        capture_fn=capture_fn,
        frame_size=frame_size,
        offset=offset,
        dry_run=dry_run,
        reader=reader,
    ).slots
