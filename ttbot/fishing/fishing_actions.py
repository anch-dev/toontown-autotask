"""Clicking and dragging the fishing UI: the live half of a fishing trip.

:mod:`fishing_session` decides *what* to do, :mod:`fishing_vision` reads the
screen, and this is the bit that touches the mouse.  Same split as
`combat_vision`/`combat_actions` and `indoor_ui`/`indoor_ui_actions`, and for
the same reason: everything above the click layer then runs against a still
capture with no game.

**A cast is a DRAG, and that is the only genuinely new gesture in the bot.**
Every other click in this codebase is a point; a cast is a slingshot -- mouse
down on the red Cast button, pull *away* from where the lure should go, release
-- and the client only registers it as a pull if it sees the pointer MOVE.  A
teleporting `mouseDown`/`mouseUp` pair a pixel apart is not a drag, so
:meth:`FishingActions.cast_drag` walks the pointer out in
:data:`DRAG_STEPS` steps over :data:`DEFAULT_DRAG_S` and holds briefly at each
end.  How much of that the client actually needs is the one thing no offline
test can settle -- the numbers below are chosen to look like a human hand
rather than measured, and FISHING.md lists them first among the live unknowns.

**The pointer is parked after every click AND after every drag release**
(:data:`fishing_actions.PARK_POINT_FRAC`, bottom-left).  This is FM-46 exactly:
the pointer is part of the screen the bot reads, and a hand left where it
clicked hides a ~9 px glyph underneath it.  Here the stake is bigger than a
dialogue arrow -- the pointer released on the Cast button sits *on the Cast
button*, which is the one landmark every reading needs and the anchor every
subsequent cast is aimed from.  Leaving it there would blind the reader to the
very thing it must find, on every tick, for the rest of the bucket.

``FishingUiSession`` is the live loop's side: a throttled ``read()`` and a
``perform()``, the same shape as `indoor_ui_actions.NpcUiSession`, so
`navigate_mission.main` keeps its three lines and the executor keeps its
"relay, never act" contract.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, Tuple

from ttbot.fishing import fishing_session
from ttbot.input import backends as input_backends
Point = Tuple[int, int]

# Where the pointer is parked after a click or a drag, as fractions of the
# frame.  Bottom-left, exactly as `indoor_ui_actions.PARK_POINT_FRAC`: nothing
# the fishing reader looks at lives there.  The Cast button is centre-low, the
# bucket counter bottom-RIGHT, the jellybean jar bottom-left but inset well
# above the corner (it sits around (170, 545) of 800x600 on
# `reference_ui/fishing/ui.png`), and the exit X is bottom-right.
PARK_POINT_FRAC = (0.02, 0.98)

# How the drag is walked out.  Intermediate moves exist so the client sees a
# pull rather than a teleport; the holds either side exist because a press and
# a release in the same frame are easy for a game loop to miss entirely.
DRAG_STEPS = 8
DEFAULT_DRAG_S = 0.40
DEFAULT_PRESS_HOLD_S = 0.08
DEFAULT_RELEASE_HOLD_S = 0.08


class FishingActions:
    """Click and drag the fishing UI.  Everything is injected.

    Mirrors `indoor_ui_actions.IndoorUiActions` field for field where the two
    overlap, so a caller that has wired one knows how to wire the other:

      * ``offset`` -- screen position of the capture's top-left corner
        (``DXCamCapture.offset_x/offset_y``).  **This class never takes screen
        points**; every point that comes in is a FRAME point and is offset here,
        which is `combat_actions._click`'s rule and the reason a windowed game
        does not need a second calibration.
      * ``dry_run`` -- log what would happen and move nothing.
      * ``frame_size`` -- only used to place the parked pointer.
    """

    def __init__(
        self,
        *,
        offset: Point = (0, 0),
        frame_size: Point = (800, 600),
        dry_run: bool = False,
        click_fn: Optional[Callable[[int, int], None]] = None,
        move_fn: Optional[Callable[[int, int], None]] = None,
        mouse_down_fn: Optional[Callable[[], None]] = None,
        mouse_up_fn: Optional[Callable[[], None]] = None,
        drag_s: float = DEFAULT_DRAG_S,
        drag_steps: int = DRAG_STEPS,
        press_hold_s: float = DEFAULT_PRESS_HOLD_S,
        release_hold_s: float = DEFAULT_RELEASE_HOLD_S,
        click_delay: float = 0.18,
        log: Callable[[str], None] = print,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.offset = offset
        self.frame_size = frame_size
        self.dry_run = dry_run
        self._click_fn = click_fn
        self._move_fn = move_fn
        self._mouse_down_fn = mouse_down_fn
        self._mouse_up_fn = mouse_up_fn
        self.drag_s = drag_s
        self.drag_steps = max(2, int(drag_steps))
        self.press_hold_s = press_hold_s
        self.release_hold_s = release_hold_s
        self.click_delay = click_delay
        self.log = log
        self.sleep_fn = sleep_fn

    # -- primitives --------------------------------------------------------

    def _screen(self, point: Point) -> Point:
        return (int(point[0]) + self.offset[0], int(point[1]) + self.offset[1])

    def _sleep(self, seconds: float) -> None:
        if not self.dry_run and seconds > 0:
            self.sleep_fn(seconds)

    def click_point(self, point: Point, label: str) -> None:
        """Click a FRAME point, then park the pointer off it.

        Parking is not optional here (see the module docstring): the catch card
        and the exit X both sit on top of things the next reading has to find.
        """
        sx, sy = self._screen(point)
        if self.dry_run:
            self.log(f"[dry-run] fishing click {label} frame={tuple(point)} "
                     f"screen=({sx},{sy})")
            return
        self.log(f"fishing click {label} at screen=({sx},{sy})")
        if self._click_fn is not None:
            self._click_fn(sx, sy)
        else:
            input_backends.current().click(sx, sy)
        self._sleep(self.click_delay)
        self.park_pointer(label)

    def cast_drag(self, press_point: Point, release_point: Point) -> None:
        """The slingshot: press on Cast, pull out over ~0.4 s, release.

        Staged deliberately.  ``mouseDown`` then a single ``moveTo`` then
        ``mouseUp`` is what a naive implementation does, and a client that
        samples the pointer once a frame can see the whole gesture as a click
        in place -- no arrow renders and no lure flies.  So the pointer is
        walked out in ``drag_steps`` moves across ``drag_s``, with a short hold
        after the press and before the release so neither lands inside a single
        frame's worth of nothing.

        Like every point in this class, both arguments are FRAME points.
        """
        px, py = self._screen(press_point)
        rx, ry = self._screen(release_point)
        if self.dry_run:
            self.log(f"[dry-run] cast drag frame {tuple(press_point)} -> "
                     f"{tuple(release_point)} screen ({px},{py}) -> ({rx},{ry})")
            return
        self.log(f"cast: drag screen ({px},{py}) -> ({rx},{ry}) "
                 f"over {self.drag_s:.2f}s")
        self._move(px, py)
        self._mouse_down()
        self._sleep(self.press_hold_s)
        step_s = self.drag_s / self.drag_steps
        for i in range(1, self.drag_steps + 1):
            frac = i / self.drag_steps
            # dragging=True so the posted backend carries MK_LBUTTON in the
            # move: a client that reads the button state out of wParam would
            # otherwise see the drag as a release followed by a hover, which
            # is the same nothing-happens the staging above exists to avoid.
            self._move(round(px + (rx - px) * frac),
                       round(py + (ry - py) * frac), dragging=True)
            self._sleep(step_s)
        self._sleep(self.release_hold_s)
        self._mouse_up()
        self._sleep(self.click_delay)
        # The release lands ON or beside the Cast button, which is the anchor
        # every subsequent reading is taken from. Get the hand off it (FM-46).
        self.park_pointer("cast released")

    def park_pointer(self, reason: str) -> None:
        """Move the pointer to a neutral corner, clicking nothing."""
        w, h = self.frame_size
        fx, fy = int(w * PARK_POINT_FRAC[0]), int(h * PARK_POINT_FRAC[1])
        sx, sy = fx + self.offset[0], fy + self.offset[1]
        if self.dry_run:
            self.log(f"[dry-run] park pointer ({reason}) frame=({fx},{fy})")
            return
        self._move(sx, sy)

    # -- the three mouse verbs, injected or from the input backend ----------

    def _move(self, x: int, y: int, *, dragging: bool = False) -> None:
        if self._move_fn is not None:
            self._move_fn(int(x), int(y))
            return
        backend = input_backends.current()
        if dragging:
            backend.drag_move(int(x), int(y))
        else:
            backend.move_to(int(x), int(y))

    def _mouse_down(self) -> None:
        if self._mouse_down_fn is not None:
            self._mouse_down_fn()
            return
        input_backends.current().mouse_down()

    def _mouse_up(self) -> None:
        if self._mouse_up_fn is not None:
            self._mouse_up_fn()
            return
        input_backends.current().mouse_up()


# ---------------------------------------------------------------------------
# The live loop's side of it
# ---------------------------------------------------------------------------

class FishingUiSession:
    """Throttled reads and the action relay, for one fishing trip.

    The twin of `indoor_ui_actions.NpcUiSession`, and the throttle is the point
    in exactly the same way: reading the pond walks the water for fish
    shadows, which is affordable while the toon is parked on a dock with the
    controls off and is not affordable every tick of a 30 fps loop.  A skipped
    tick returns **None**, which `fishing_session` reads as "I did not look"
    and never as "nothing was there" -- getting that backwards would exit the
    dock at the throttle rate.

    One reader serves BOTH stops of the trip.  The fisherman's sell panel is a
    field on the same :class:`fishing_vision.FishingReading` the dock is read
    from (``sell_dialogue``), so the alternative -- a second reader for the
    fisherman -- would mean a second throttle, a second stale-frame policy and
    a second copy of the None rule to keep in step with this one.  Cheaper and
    safer to ask the same question twice.
    """

    def __init__(
        self,
        actions: FishingActions,
        *,
        vision: Any = None,
        scan_interval_s: float = 0.3,
        log: Callable[[str], None] = print,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.actions = actions
        if vision is None:                  # pragma: no cover - live wiring
            from ttbot.fishing import fishing_vision
            vision = fishing_vision
        self.vision = vision
        self.scan_interval_s = scan_interval_s
        self.log = log
        self.time_fn = time_fn
        self._last_scan: Optional[float] = None
        self.last_reading: Any = None
        self.scans = 0

    def read(self, frame: Any) -> Any:
        """Read the fishing UI in ``frame``, or None if throttled.

        Takes the frame the loop already captured rather than grabbing its own,
        for `NpcUiSession.read`'s reason: a second grab costs another capture
        and describes a different moment from every other reading this tick.
        """
        if frame is None:
            return None
        now = self.time_fn()
        if (self._last_scan is not None
                and now - self._last_scan < self.scan_interval_s):
            return None
        self._last_scan = now
        self.scans += 1
        self.last_reading = self.vision.read_fishing(frame)
        return self.last_reading

    def _emit_cast(self, press: Point, release: Point) -> None:
        """Record the cast that is about to go out, so the aim can be graded.

        ``DRAG_GAIN`` is the one number in the whole fishing stack that no
        offline capture can settle -- the pointer is not composited into a
        Windows screen grab, so the calibration had to be read off the gold
        power arrow and the pointer's real distance out is an inference
        (`fishing_aim`'s docstring).  A live run CAN settle it, because
        `fishing_aim.find_lure` sees where the lure actually came down: the
        drag is known, the landing is observable, and the ratio between the
        predicted landing and the real one IS the gain error.

        None of that is measurable after the fact unless the drag is written
        down at the moment it is made -- the console line is not parseable back
        to a tick, and the pond has moved on by the next reading.  So this
        emits one event per cast carrying everything the fit needs: the drag,
        the landing the current calibration predicts for it, the target the
        session aimed at (the fish it picked, or open water), and how many fish
        were on the reading it chose from.

        Best-effort in every direction.  The recorder is imported lazily and a
        failure is swallowed, because a run must not die over telemetry, and
        `emit_event` is a no-op when nothing is recording.
        """
        try:
            from ttbot.mission.street_runtime import emit_event
        except Exception:                   # pragma: no cover - defensive
            return
        target = None
        landing = None
        fish = None
        gain = None
        try:
            from ttbot.fishing import fishing_aim
            gain = getattr(fishing_aim, "DRAG_GAIN", None)
            centre = (float(press[0]), float(press[1]))
            landing = [int(v) for v in
                       fishing_aim.landing_for_drag(centre, release)]
            reading = self.last_reading
            blobs = tuple(getattr(reading, "fish", ()) or ())
            fish = [[int(b.center[0]), int(b.center[1]), int(b.area)]
                    for b in blobs if getattr(b, "center", None) is not None]
            # The session aims at the largest blob when there is one and lobs
            # into open water when there is not; recording which lets a later
            # fit drop the lobs, whose "target" is not a fish at all.
            target = fish[0][:2] if fish else None
        except Exception:                   # pragma: no cover - defensive
            pass
        try:
            emit_event("fishing_cast", {
                "press": [int(press[0]), int(press[1])],
                "release": [int(release[0]), int(release[1])],
                "predicted_landing": landing,
                "target": target,
                "fish": fish,
                # Read above, beside the module it belongs to.  It used to be
                # `__import__("fishing_aim")` inline, which was true when every
                # module sat at the repo root and became an ImportError the day
                # they moved into packages -- and since the whole emit is
                # wrapped in a swallow, that silently stopped recording EVERY
                # cast.  The 2026-08-06 fishing sessions have 0 `fishing_cast`
                # rows for exactly this reason, which is the telemetry the aim
                # fit is made of.
                "gain": gain,
            })
        except Exception:                   # pragma: no cover - defensive
            pass

    def _emit_catch(self, point: Point) -> None:
        """Record that a fish landed, so a cast can be graded ON ITS OWN.

        Catch cards are the only per-cast outcome the run can see, and without
        this the nearest thing to attribution is "did the executor's bucket
        line change between two casts" -- which is loose enough to have
        produced a slice where blind lobs out-caught aimed ones, contradicting
        the same run's totals (FISHING.md, "The aim, measured").

        Attribution is by TIME rather than by any identifier: a card belongs
        to the most recent `fishing_cast` before it, because a dismissed card
        also reels the line in, so there is never more than one cast in
        flight. Nothing is computed here -- the pairing is the reader's job,
        and doing it in the analysis is what keeps this a fact rather than a
        conclusion.
        """
        try:
            from ttbot.mission.street_runtime import emit_event

            reading = self.last_reading
            bucket = getattr(reading, "bucket", None)
            emit_event("fishing_catch", {
                "card": [int(point[0]), int(point[1])],
                "bucket": list(bucket) if bucket is not None else None,
            })
        except Exception:                   # pragma: no cover - defensive
            pass

    def perform(
        self,
        action: str,
        point: Optional[Point] = None,
        second_point: Optional[Point] = None,
        label: str = "",
    ) -> str:
        """Carry out one relayed action; returns a line for the console.

        Every route returns a sentence rather than raising, for
        `NpcUiSession.perform`'s reason: the caller is a tick body inside a run
        that must not die over a click.
        """
        try:
            return self._perform(action, point, second_point, label)
        except Exception as exc:            # pragma: no cover - defensive
            return f"fishing: {action} failed - {exc!r}"

    def _perform(self, action: str, point: Optional[Point],
                 second_point: Optional[Point], label: str) -> str:
        if action == fishing_session.CAST:
            if point is None or second_point is None:
                return "fishing: no drag to make"
            self._emit_cast(point, second_point)
            self.actions.cast_drag(point, second_point)
            return f"fishing: cast {tuple(point)} -> {tuple(second_point)}"
        if action == fishing_session.CLICK:
            if point is None:
                return "fishing: nothing to click"
            if label == fishing_session.CATCH_CARD:
                self._emit_catch(point)
            self.actions.click_point(point, label or "fishing UI")
            return f"fishing: clicked {label or 'the UI'} at {tuple(point)}"
        return f"fishing: unknown action {action!r}"
