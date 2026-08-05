"""Fishing at a Toontown dock, and selling the bucket -- as pure state.

A fishing task ("Recover 4 Goldfish **by:** Fishing") is a loop the bot can
actually drive, and it is made of two stops rather than one:

  the DOCK       stand on it and the fishing UI appears by itself -- a red Cast
                 button on the toon, a bucket counter ``N/20`` bottom right, a
                 jellybean jar bottom left, a red X in the corner.  A cast is a
                 slingshot: press on the Cast button, drag out, release, and the
                 lure flies the *opposite* way.  Fish are dark shadows in the
                 water; land near one and it bites, and a catch puts a card on
                 screen that has to be dismissed by its blue check.  Each cast
                 costs one jellybean (measured: the jar reads 50 on
                 ``reference_ui/fishing/ui.png`` and 49 one cast later on
                 ``arrow1.png``).
  the FISHERMAN  the bucket is sold to him in one click of *Sell All*, which is
                 also what refills the jellybeans the casting spent.

:class:`FishingSession` is the dock half and :class:`SellStop` the fisherman
half.  Both are pure: an injected clock, duck-typed readings
(:class:`fishing_vision.FishingReading` shaped -- nothing here imports it, or
cv2, or the game), and every side effect handed back to the caller as an
ACTION.  The session never clicks; :mod:`fishing_actions` does, because the live
loop is the only thing in the run that owns a mouse.  Exactly the split
:mod:`indoor_visit` / :mod:`npc_interaction` use, and for the same reason: this
file unit-tests against scripted readings with no game, no cv2 and no captures.

Rules that are not obvious, each of which is an existing lesson re-applied
---------------------------------------------------------------------------
**One click per APPEARANCE of a UI, not one per tick.**  The catch card stays on
screen for several ticks after its blue check is clicked, and the red X is a
button the game takes a moment to act on.  Clicking again on those ticks
dismisses a *second* card -- or, on the exit, cancels the walk out and starts
another cast.  So a click arms again only once the thing it targets has been
*off* the screen, with a hard cap on top.  This is
:mod:`npc_interaction`'s rule, and the cap is there for the same reason: a UI
the bot reads but cannot dismiss must end as a give-up, not as a loop.

**``reading=None`` means "I did not look", never "nothing is there".**  The scan
is throttled by the caller (:class:`fishing_actions.FishingUiSession`), so most
ticks carry no reading at all.  A skipped tick therefore touches *nothing*: it
does not advance the quiet clocks, it does not count towards a timeout, and
above all it is not evidence that the fishing UI has gone away -- which is the
one reading that ends the session.  Letting a throttled tick speak would exit
the dock at the throttle rate.

**Exit conditions are checked BETWEEN casts, never mid-card.**  A catch card
outranks everything: it is dismissed first and the tick returns, so the bucket
count the exit test reads is never one the bot is halfway through changing.
Three things end a bucket -- the bucket is full (``n >= m``), the jar cannot
afford another cast (:data:`CAST_COST`), or the caller asked
(:meth:`FishingSession.request_stop`).

**An unreadable counter keeps its LAST KNOWN value, and the beans get a
fallback of their own.**  ``bucket``/``jar`` come back None whenever the digits
did not parse, and treating that as zero would exit the dock on the first blurry
frame -- the same "abstain, do not guess" contract every other reader in this
bot publishes (`laff_reader`, `gag_reader`).  But *keeping* the last known jar
count forever is its own trap: a jar that never reads again would fund an
infinite number of casts, so every cast also decrements a local counter and the
effective bean count is ``last read - casts since that read``.  Conservative on
purpose (assume every cast spent a bean), because the two errors are not
symmetric: stopping one cast early costs a cast, while never stopping at all is
a bot standing on a dock pulling an empty line for the rest of the session.

**Every give-up says WHY.**  The fishing UI that never appears, the exit click
that never takes, the dock that goes quiet -- each raises :data:`ESCALATE` with
a sentence, because the caller answers it with the same book
return-to-playground reset :mod:`indoor_visit` escalates into, and a bot that
stops without a reason is indistinguishable from a bot that hung.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

Point = Tuple[int, int]

# ---------------------------------------------------------------------------
# What the caller should do about this tick
# ---------------------------------------------------------------------------

WAIT = "WAIT"                # nothing; stay parked
CAST = "FISH_CAST"           # drag from `press_point` to `release_point`
CLICK = "FISH_CLICK"         # click `click_point` (`click_label` says what)
DONE = "DONE"                # this stop is finished
ESCALATE = "ESCALATE"        # hopeless; `reason` says why

# The two actions that touch the mouse, so the live loop can tell a fishing
# relay from an NPC one with a membership test (`navigate_mission.main`).
UI_ACTIONS = (CAST, CLICK)

# Click labels, for the console line the loop prints.
CATCH_CARD = "catch card"
EXIT_FISHING = "exit fishing"
# The game's own "your fish bucket is full" modal (FM-53).
BUCKET_FULL_NOTICE = "bucket-full notice"
SELL_ALL = "Sell All"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Jellybeans a cast costs.  MEASURED off the reference captures rather than
# assumed: `ui.png` reads jar 50 / bucket 0-20, `arrow1.png` one cast later
# reads 49 / 1-20.
CAST_COST = 1

# Where to aim when the water shows no fish at all.  Fish wander in, so a cast
# into open water is never wasted -- it is how the bot waits with a line out
# rather than standing still.  Straight up-screen from the Cast button, because
# that is the only landmark a reading always carries and it sits on the toon,
# who is facing the pond: on the 800x600 references the button is at (400, 445)
# and open water spans roughly y 60..380, so 245 px up lands mid-pond.  Using
# the button rather than a frame fraction is what keeps this independent of the
# capture size.
DEFAULT_LOB_PIXELS = 245

# How long a line may sit in the water with no bite before it is reeled in and
# re-cast.  Dragging the Cast button while a line is out reels in and re-casts
# in one gesture, so this is cheap and is the only recovery from a lure that
# landed nowhere near a fish.
DEFAULT_NO_BITE_S = 10.0
# The fishing UI appears on its own once the toon is standing on the dock; this
# is how long to believe it is coming.  Generous, because the leg has just
# arrived and the game is still settling the toon onto the boards.
DEFAULT_UI_TIMEOUT_S = 15.0
# Between clicks on the same button, so the game has drawn the result before
# the next tick decides anything.
DEFAULT_CLICK_COOLDOWN_S = 0.8
# A click is armed again by its target LEAVING the screen -- but a target that
# never leaves would then never be clicked again either, and "one click per
# appearance" would turn a missed click into a hang.  So a click that has not
# taken after this long re-arms on the clock instead, still under the hard cap.
DEFAULT_RETRY_AFTER_S = 2.0
# After the red X: how long to wait for the UI to actually go away, and how
# many times to re-click it before giving up on the walk out.
DEFAULT_EXIT_TIMEOUT_S = 10.0
DEFAULT_MAX_EXIT_CLICKS = 3
# Nothing at all has happened for this long (no cast went out, no card was
# dismissed) with the UI up: something on the dock is not what this machine
# thinks it is.  Comfortably above `no_bite_s`, which re-casts on its own and
# so refreshes this clock on every healthy bucket.
DEFAULT_IDLE_TIMEOUT_S = 30.0
# Ceilings.  Neither is expected to bite; they exist so that a bucket which
# cannot be filled ends as a give-up instead of a loop.  A 20-fish bucket needs
# 20 catches and a catch is rarely worse than three casts.
DEFAULT_MAX_CASTS = 80
DEFAULT_MAX_CARD_CLICKS = 80
# `ui_present` is the RED Cast disc, and the disc renders GREEN for as long as
# the mouse holds it (measured on arrow0-2.png -- `detect_cast_button` refuses
# the green state deliberately, because the toon, the banks and the water are
# all green too).  So one absent frame mid-bucket can be the tail of the bot's
# own drag, or whatever the client draws while the lure is in flight -- states
# no offline capture shows -- and absence is only believed once it has
# PERSISTED.  Two windows, because the two phases expect opposite things: while
# FISHING an absence is a surprise and gets the long look before the session
# ends over it, while EXITING absence is exactly what the X-click ordered and
# only needs to outlive a single odd frame (an occluding passer-by, say).
DEFAULT_UI_ABSENT_GRACE_S = 2.5
DEFAULT_EXIT_CONFIRM_S = 0.8


def _default_aim(cast_center: Point, target: Point) -> Tuple[Point, Point]:
    """The drag for a lure aimed at ``target``: ``(press, release)``.

    Deferred import, and that is the whole point of the seam: this module is
    stdlib-only at import time (so it tests with nothing installed), while
    :mod:`fishing_aim` is free to do geometry against the capture.  A caller
    with its own aim -- a test, or a future model that knows the lure's arc --
    passes ``aim_fn``.

    Called with two arguments, so ``drag_for_target``'s ``frame_size`` takes
    its default (800x600 -- what it clamps the drag against, and the size of
    every reference capture and of `indoor_ui`'s own reference frame).  A
    capture of a different size would want that passed through; nothing here
    knows the frame, which is why it is not.
    """
    from ttbot.fishing.fishing_aim import drag_for_target

    return drag_for_target(cast_center, target)


# ---------------------------------------------------------------------------
# The dock
# ---------------------------------------------------------------------------

# Phases.
WAIT_UI = "WAIT_UI"          # on the dock, waiting for the UI to appear
FISHING = "FISHING"          # casting, waiting for bites, dismissing cards
EXITING = "EXITING"          # the red X has been clicked; waiting for it to take
FINISHED = "FINISHED"        # off the UI; the caller may walk to the fisherman


class FishingSession:
    """One bucket's worth of fishing at one dock.

    Feed it a tick and a reading and perform the action it returns.  It owns no
    mouse, no clock and no capture: ``now`` comes from the caller's clock and
    ``reading`` from the caller's throttled scan, which is what makes the whole
    thing testable against a list of scripted readings.

    The reading is duck-typed -- anything with ``ui_present``, ``cast_center``,
    ``fish``, ``bucket``, ``jar``, ``catch_card`` and ``exit_point`` will do --
    so no import of :mod:`fishing_vision` is needed here or in the tests.
    """

    def __init__(
        self,
        *,
        no_bite_s: float = DEFAULT_NO_BITE_S,
        ui_timeout_s: float = DEFAULT_UI_TIMEOUT_S,
        click_cooldown_s: float = DEFAULT_CLICK_COOLDOWN_S,
        exit_timeout_s: float = DEFAULT_EXIT_TIMEOUT_S,
        max_exit_clicks: int = DEFAULT_MAX_EXIT_CLICKS,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        max_casts: int = DEFAULT_MAX_CASTS,
        max_card_clicks: int = DEFAULT_MAX_CARD_CLICKS,
        retry_after_s: float = DEFAULT_RETRY_AFTER_S,
        lob_pixels: int = DEFAULT_LOB_PIXELS,
        ui_absent_grace_s: float = DEFAULT_UI_ABSENT_GRACE_S,
        exit_confirm_s: float = DEFAULT_EXIT_CONFIRM_S,
        aim_fn: Optional[Callable[[Point, Point], Tuple[Point, Point]]] = None,
    ) -> None:
        self.no_bite_s = no_bite_s
        self.ui_timeout_s = ui_timeout_s
        self.click_cooldown_s = click_cooldown_s
        self.retry_after_s = retry_after_s
        self.exit_timeout_s = exit_timeout_s
        self.max_exit_clicks = max_exit_clicks
        self.idle_timeout_s = idle_timeout_s
        self.max_casts = max_casts
        self.max_card_clicks = max_card_clicks
        self.lob_pixels = lob_pixels
        self.ui_absent_grace_s = ui_absent_grace_s
        self.exit_confirm_s = exit_confirm_s
        self.aim_fn = aim_fn if aim_fn is not None else _default_aim

        self.phase = WAIT_UI
        self.phase_changed = False
        self.reason = ""                    # why it stopped, for the console
        # Did it stop because it could not go on?  Latched, so :data:`ESCALATE`
        # is raised exactly once (the caller answers it with a book reset) and
        # every tick after it is a plain WAIT -- a give-up must never decay
        # into the DONE that would walk the toon off to sell an empty bucket.
        self.gave_up = False
        # Side data for the action just returned. Carried on the object rather
        # than in the return value so the action stays a plain string and the
        # existing `ExecutorTick` relay keeps its shape (`indoor_visit` does
        # exactly this with `click_point`).
        self.press_point: Optional[Point] = None
        self.release_point: Optional[Point] = None
        self.click_point: Optional[Point] = None
        self.click_label = ""

        # What the screen last managed to say. None from a reading is an
        # abstention, so these are only ever written from a real number.
        self.bucket: Optional[Tuple[int, int]] = None
        self.jar: Optional[int] = None
        # Casts issued since `jar` was last read -- the fallback that stops a
        # jar which never reads again from funding an endless session.
        self._casts_since_jar = 0

        self.casts = 0
        self.cards_clicked = 0
        self.notices_clicked = 0
        # Set when the dock never served a UI at all, so the caller can
        # tell 'this dock will not fish' from 'this bucket went wrong'.
        self.never_fished = False
        self.exit_clicks = 0
        self.catches = 0                    # cards dismissed, i.e. fish landed

        self._started: Optional[float] = None
        # When the UI STOPPED being seen (first absent read of the current
        # streak); cleared by any read that shows it.  Both phase steps measure
        # absence against this rather than acting on a single frame.
        self._ui_absent_since: Optional[float] = None
        self._cast_at: Optional[float] = None
        self._last_click: Optional[float] = None
        self._card_armed = True             # is a card click allowed to fire?
        self._notice_armed = True           # ...and a bucket-full Exit click?
        self._exit_since: Optional[float] = None
        self._progress_at: Optional[float] = None
        self._stop_requested = False
        self._stop_reason = ""

    # -- what the caller shows ---------------------------------------------

    @property
    def finished(self) -> bool:
        return self.phase == FINISHED and not self.gave_up

    def describe(self) -> str:
        """One line for the dashboard's task-phase row."""
        if self.phase == WAIT_UI:
            return "on the dock - waiting for the fishing UI"
        if self.phase == EXITING:
            return f"leaving the dock ({self._bucket_text()})"
        if self.gave_up:
            return f"stuck on the dock - {self.reason}"
        if self.phase == FINISHED:
            return f"off the dock - {self.reason or 'done fishing'}"
        return f"fishing - {self._bucket_text()}, {self.casts} cast(s)"

    def _bucket_text(self) -> str:
        if self.bucket is None:
            return "bucket ?"
        return f"bucket {self.bucket[0]}/{self.bucket[1]}"

    # -- the caller's one lever --------------------------------------------

    def request_stop(self, reason: str = "") -> None:
        """End the bucket at the next between-casts gate.

        The dock has exactly ONE clean way off it -- the red X -- so a caller
        that learns mid-bucket that the trip is over must be able to say so
        without abandoning the UI behind it.  Abandoning matters more here than
        it looks: the fishing UI pins the toon to the boards, so a run that
        walks away from it walks away from nothing at all and the next leg
        cannot drive.

        Deliberately NOT immediate: it is checked where the bucket-full and
        out-of-beans tests are checked, so a stop cannot land in the middle of
        a catch card and leave the card up.
        """
        self._stop_requested = True
        self._stop_reason = reason or "the caller asked me to stop"

    # -- the tick ----------------------------------------------------------

    def update(self, now: float, reading: Any = None) -> str:
        """Feed one tick and get the action for it.

        ``reading`` is a :class:`fishing_vision.FishingReading`, or **None** for
        "I did not look this tick" -- which is not the same as "nothing was
        there" and is not treated as such (see the module docstring).
        """
        before = self.phase
        action = self._step(now, reading)
        self.phase_changed = self.phase != before
        return action

    def _step(self, now: float, reading: Any) -> str:
        if self.phase == FINISHED:
            return WAIT if self.gave_up else DONE
        if self._started is None:
            self._started = now
        if reading is None:
            # A throttled tick. It is evidence of nothing whatsoever, so no
            # clock is read against it and no state moves.
            return WAIT
        ui_present = bool(getattr(reading, "ui_present", False))
        self._remember(reading)

        # THE GAME'S OWN "your fish bucket is full" MODAL, checked ahead of
        # everything including the phase dispatch (FM-53, live 2026-08-04).
        #
        # It is the game ending the bucket before the bot does, and three
        # things about it are load-bearing. It hides the Cast disc, so
        # `ui_present` is False under it and the absence branch below read that
        # as the UI closing and walked the toon off the dock -- WITH THE MODAL
        # STILL UP. It covers the F1 coordinate readout, so that walk was
        # blind: the leg could not arrive, COORDS_LOST escalated into a book
        # reset the modal also blocks, and the run reset in a loop, twice
        # identically. And nothing dismisses it on its own.
        #
        # So a notice frame is POSITIVE evidence the toon is still on the dock
        # -- it resets the absence streak rather than feeding it -- and the
        # only thing to do with it is click Exit. Checked before the phase
        # dispatch because it can land in any of them and the answer never
        # differs.
        notice = getattr(reading, "bucket_full", None)
        if notice is not None:
            self._ui_absent_since = None
            return self._step_notice(now, notice)
        self._notice_armed = True

        if ui_present:
            self._ui_absent_since = None
        elif self._ui_absent_since is None:
            self._ui_absent_since = now

        if self.phase == WAIT_UI:
            if ui_present and getattr(reading, "cast_center", None) is not None:
                self.phase = FISHING
                self._progress_at = now
            elif now - self._started >= self.ui_timeout_s:
                # NEVER FISHED AT ALL, which is a different problem from a
                # bucket that went wrong halfway, and the caller can act on it.
                #
                # **The fishing UI is triggered by WALKING ON to the dock, not
                # by standing on it** (user, 2026-08-04).  Leaving the UI by
                # its red X does not move the toon, so it ends up on the boards
                # with no UI and no way to get one -- and every trip cut short
                # (a crash, a watchdog reset, a stopped run) leaves it exactly
                # there.  What fixes it is stepping OFF the dock and walking
                # back ON; what cannot fix it is a reset, which teleports the
                # toon to the playground and walks it back to a dock it is
                # already considered to be standing on.  Live 2026-08-04: three
                # laps of timeout -> reset -> timeout, FM-54.
                self.never_fished = True
                return self._give_up(
                    f"the fishing UI never appeared in "
                    f"{self.ui_timeout_s:.0f}s - the toon may be standing on "
                    f"the dock already, which is what suppresses it"
                )
            else:
                return WAIT

        if self.phase == EXITING:
            return self._step_exiting(now, reading, ui_present)
        return self._step_fishing(now, reading, ui_present)

    def _remember(self, reading: Any) -> None:
        """Keep the last READ bucket and jar; abstentions change nothing."""
        bucket = getattr(reading, "bucket", None)
        if bucket is not None:
            try:
                self.bucket = (int(bucket[0]), int(bucket[1]))
            except (TypeError, ValueError, IndexError):
                pass
        jar = getattr(reading, "jar", None)
        if jar is not None:
            try:
                self.jar = int(jar)
            except (TypeError, ValueError):
                pass
            else:
                # A fresh number supersedes the running estimate.
                self._casts_since_jar = 0

    # -- fishing -----------------------------------------------------------

    def _step_fishing(self, now: float, reading: Any, ui_present: bool) -> str:
        """One tick with the UI up: card first, then exit, then cast.

        The order IS the "never mid-card" rule.  A catch card returns before
        anything else can look at the bucket, so the count the exit test reads
        is never one the game is halfway through incrementing -- and the cast
        gate is last, so a bucket that filled on the card just dismissed is
        spotted before another bean is spent.
        """
        if not ui_present:
            # One absent frame proves nothing: the Cast disc is GREEN under a
            # held mouse (arrow0-2.png), so the tail of the bot's own drag --
            # or whatever the client draws while the lure flies, which no
            # offline capture shows -- reads exactly like this.  Absence that
            # PERSISTS is the user closing the UI or the toon off the dock:
            # nothing left to drive, and the bucket (whatever is in it) is
            # still worth selling.
            since = (self._ui_absent_since
                     if self._ui_absent_since is not None else now)
            if now - since >= self.ui_absent_grace_s:
                return self._finish("the fishing UI closed")
            return WAIT

        card = getattr(reading, "catch_card", None)
        if card is not None:
            return self._step_card(now, card)
        # No card on screen: the next one may be clicked.
        self._card_armed = True

        stop = self._stop_reason_now()
        if stop is not None:
            return self._begin_exit(now, reading, stop)

        # Checked BEFORE the cast gate, because the commonest way to get stuck
        # here is a cast that is due and cannot be made -- no Cast button in
        # the reading -- and that path returns WAIT from inside the gate, where
        # a check below it would never run. A healthy bucket refreshes this
        # clock on every cast, and `no_bite_s` is well under `idle_timeout_s`,
        # so it cannot fire on a toon that is merely waiting for a bite.
        if (
            self._progress_at is not None
            and now - self._progress_at >= self.idle_timeout_s
        ):
            seen = "seen" if getattr(reading, "cast_center", None) else "MISSING"
            return self._give_up(
                f"nothing to do on the dock for {self.idle_timeout_s:.0f}s "
                f"(cast button {seen})"
            )

        if self._cast_due(now):
            return self._step_cast(now, reading)
        return WAIT

    def _step_card(self, now: float, point: Any) -> str:
        """A catch is on screen: click its blue check, once per appearance.

        Armed again by the card LEAVING (the honest one-per-appearance rule --
        a second click on a card the game has already taken dismisses the NEXT
        one, unseen).  A card still up ``retry_after_s`` after the click is a
        click that missed, not a card that is being clicked twice, so the clock
        re-arms it: without that escape the cap below is unreachable and a
        missed click parks the bot on the dock forever.
        """
        if not self._card_armed and not self._stale_click(now):
            return WAIT
        if self.cards_clicked >= self.max_card_clicks:
            return self._give_up(
                f"the catch card is still up after {self.cards_clicked} clicks"
            )
        if not self._cooled(now):
            return WAIT
        self._card_armed = False
        self.cards_clicked += 1
        self.catches += 1
        self._last_click = now
        self._progress_at = now
        # A dismissed card also ends the line that caught it: the next tick's
        # between-casts gate should cast again rather than wait out `no_bite_s`
        # on a rod that is already reeled in.
        self._cast_at = None
        self.click_point = _point(point)
        self.click_label = CATCH_CARD
        return CLICK

    def _step_notice(self, now: float, point: Any) -> str:
        """Dismiss the bucket-full modal: click Exit, once per appearance.

        The catch card's rule and the catch card's escape (`_step_card`), for
        the same two reasons -- a second click on a modal the game has already
        taken lands on whatever is behind it, and a modal still up
        ``retry_after_s`` later is a click that MISSED rather than one being
        repeated.

        The give-up is what makes this safe rather than merely helpful: the one
        thing the session must never do is leave the dock with this modal up,
        because that is the blind walk FM-53 is. So an Exit that will not take
        ESCALATEs -- which latches, and lands in the executor's reset -- rather
        than decaying into the DONE that walks away.
        """
        if not self._notice_armed and not self._stale_click(now):
            return WAIT
        if self.notices_clicked >= self.max_card_clicks:
            return self._give_up(
                f"the 'bucket is full' notice is still up after "
                f"{self.notices_clicked} clicks - it covers the coordinate "
                f"readout, so the toon must not walk off the dock under it"
            )
        if not self._cooled(now):
            return WAIT
        self._notice_armed = False
        self.notices_clicked += 1
        self._last_click = now
        self._progress_at = now
        self._cast_at = None
        self.click_point = _point(point)
        self.click_label = BUCKET_FULL_NOTICE
        return CLICK

    def _stop_reason_now(self) -> Optional[str]:
        """Should this bucket end?  The reason, or None to keep fishing.

        Read only between casts (see :meth:`_step_fishing`).  Each test uses
        the last value the SCREEN managed to report, so an unreadable frame
        never ends a session by itself.
        """
        if self._stop_requested:
            return self._stop_reason
        if self.bucket is not None and self.bucket[0] >= self.bucket[1]:
            return f"the bucket is full ({self.bucket[0]}/{self.bucket[1]})"
        beans = self.beans_left
        if beans is not None and beans < CAST_COST:
            return f"only {beans} jellybean(s) left - a cast costs {CAST_COST}"
        if self.casts >= self.max_casts:
            return f"{self.casts} casts without filling the bucket"
        return None

    @property
    def beans_left(self) -> Optional[int]:
        """Jellybeans the toon can still spend, or None if it never read one.

        The last READ jar minus the casts issued since -- the conservative
        fallback that makes a jar which stops reading terminate the session
        anyway.  Assuming each cast spent its bean can only ever stop early,
        which costs one cast; the other direction costs the rest of the run.
        """
        if self.jar is None:
            return None
        return self.jar - self._casts_since_jar * CAST_COST

    def _cast_due(self, now: float) -> bool:
        """Is there no line in the water, or has it sat there long enough?

        Dragging the Cast button while a line is out reels in AND re-casts in
        one gesture, so a no-bite timeout needs no separate recovery: the same
        action covers both cases.
        """
        if self._cast_at is None:
            return True
        return now - self._cast_at >= self.no_bite_s

    def _step_cast(self, now: float, reading: Any) -> str:
        centre = _point(getattr(reading, "cast_center", None))
        if centre is None:
            # UI up but the button not located this frame. Wait for a frame
            # that has it; `idle_timeout_s` is what ends this if it never comes.
            return WAIT
        if not self._cooled(now):
            return WAIT
        target = self._aim_target(reading, centre)
        try:
            press, release = self.aim_fn(centre, target)
        except Exception as exc:            # pragma: no cover - defensive
            return self._give_up(f"could not work out a cast ({exc!r})")
        self.press_point = _point(press)
        self.release_point = _point(release)
        self.casts += 1
        self._casts_since_jar += 1
        self._cast_at = now
        self._last_click = now
        self._progress_at = now
        return CAST

    def _aim_target(self, reading: Any, centre: Point) -> Point:
        """Where the lure should land: the best fish, else open water.

        ``fish`` arrives best-first (largest blob, i.e. nearest), so the choice
        is simply the head of it.  An empty pond is not a reason to stand
        still: fish wander in, the aim consumer only needs a screen point, and
        a line already in the water is what catches the one that swims past.
        """
        fish = tuple(getattr(reading, "fish", ()) or ())
        if fish:
            point = _point(getattr(fish[0], "center", None))
            if point is not None:
                return point
        return (centre[0], centre[1] - self.lob_pixels)

    # -- leaving -----------------------------------------------------------

    def _begin_exit(self, now: float, reading: Any, why: str) -> str:
        point = _point(getattr(reading, "exit_point", None))
        if point is None:
            # The contract fills `exit_point` always, so this is a fake or a
            # reader that changed shape. Treat the dock as finished rather
            # than stand on it forever with a bucket to sell.
            return self._finish(f"{why} (no exit button to click)")
        self.phase = EXITING
        self.reason = why
        self._exit_since = now
        return self._click_exit(now, point)

    def _click_exit(self, now: float, point: Point) -> str:
        self.exit_clicks += 1
        self._last_click = now
        self.click_point = point
        self.click_label = EXIT_FISHING
        return CLICK

    def _step_exiting(self, now: float, reading: Any, ui_present: bool) -> str:
        """The X has been clicked; the UI going away is what confirms it.

        Confirmation is the UI's ABSENCE and nothing else -- the same shape as
        `building_exit` counting the door blackout, and for the same reason:
        the click landing is not evidence that it worked.  Held for
        ``exit_confirm_s`` rather than taken off one frame: absence is what the
        click ordered, but a single odd frame (a passer-by over the disc) must
        not walk the next leg out from under a UI that is still up and still
        pinning the toon to the boards.
        """
        if not ui_present:
            since = (self._ui_absent_since
                     if self._ui_absent_since is not None else now)
            if now - since >= self.exit_confirm_s:
                return self._finish(self.reason)
            return WAIT
        if self.exit_clicks >= self.max_exit_clicks:
            if (
                self._exit_since is not None
                and now - self._exit_since >= self.exit_timeout_s
            ):
                return self._give_up(
                    f"clicked the fishing X {self.exit_clicks} times and the "
                    f"UI is still up after {self.exit_timeout_s:.0f}s"
                )
            return WAIT
        if not self._cooled(now):
            return WAIT
        point = _point(getattr(reading, "exit_point", None))
        if point is None:
            return WAIT
        return self._click_exit(now, point)

    # -- helpers -----------------------------------------------------------

    def _cooled(self, now: float) -> bool:
        return (
            self._last_click is None
            or now - self._last_click >= self.click_cooldown_s
        )

    def _stale_click(self, now: float) -> bool:
        """Has the last click had long enough to have plainly not worked?"""
        return (
            self._last_click is not None
            and now - self._last_click >= self.retry_after_s
        )

    def _finish(self, why: str) -> str:
        self.phase = FINISHED
        self.reason = why
        return DONE

    def _give_up(self, why: str) -> str:
        self.phase = FINISHED
        self.gave_up = True
        self.reason = why
        return ESCALATE


# ---------------------------------------------------------------------------
# The fisherman
# ---------------------------------------------------------------------------

# Phases.
ARRIVING = "ARRIVING"        # parked at the NPC, waiting for his panel
SELLING = "SELLING"          # Sell All has been clicked; waiting for it to take
SOLD = "SOLD"


class SellStop:
    """Hand the bucket over: wait for the fisherman's panel, click *Sell All*.

    The same three rules as the dock (one click per appearance, ``None`` is not
    evidence, every give-up says why), over a much smaller screen.  It is a
    separate machine rather than a phase of :class:`FishingSession` because it
    happens somewhere else: the toon has to walk off the dock to reach the
    fisherman, and a leg runs in between.

    **The panel is expected to open on its own**, the way every Toontown NPC
    opens on contact once the toon is standing against it -- which is what the
    walk-to-the-fisherman leg's tight arrival radius is for.  If it turns out
    to need a click, this is the one place that changes, and the give-up below
    is what will say so out loud rather than hanging: only a live run can
    settle it.
    """

    def __init__(
        self,
        *,
        appear_timeout_s: float = 20.0,
        settle_s: float = 2.0,
        retry_after_s: float = DEFAULT_RETRY_AFTER_S,
        max_clicks: int = 3,
    ) -> None:
        self.appear_timeout_s = appear_timeout_s
        self.settle_s = settle_s
        self.retry_after_s = retry_after_s
        self.max_clicks = max_clicks

        self.phase = ARRIVING
        self.phase_changed = False
        self.reason = ""
        self.click_point: Optional[Point] = None
        self.click_label = SELL_ALL
        self.clicks = 0

        self._started: Optional[float] = None
        self._last_click: Optional[float] = None
        self._gone_since: Optional[float] = None
        self.gave_up = False

    @property
    def sold(self) -> bool:
        return self.phase == SOLD and not self.gave_up

    def describe(self) -> str:
        if self.gave_up:
            return f"at the fisherman - {self.reason}"
        if self.phase == ARRIVING:
            return "at the fisherman - waiting for the sell panel"
        if self.phase == SELLING:
            return "at the fisherman - selling the bucket"
        return f"sold the bucket ({self.clicks} click(s))"

    def update(self, now: float, reading: Any = None) -> str:
        before = self.phase
        action = self._step(now, reading)
        self.phase_changed = self.phase != before
        return action

    def _step(self, now: float, reading: Any) -> str:
        if self.phase == SOLD:
            return WAIT if self.gave_up else DONE
        if self._started is None:
            self._started = now
        if reading is None:
            return WAIT                     # "I did not look" -- see the module docs

        point = _point(getattr(reading, "sell_dialogue", None))
        if point is not None:
            self._gone_since = None
            return self._step_panel(now, point)

        # No panel this frame.
        if self.clicks:
            # It has been clicked and the panel has gone: that IS the sale.
            # Confirmed by ABSENCE, never by the click landing -- the same
            # shape `building_exit` uses for a door.
            if self._gone_since is None:
                self._gone_since = now
                return WAIT
            if now - self._gone_since < self.settle_s:
                return WAIT
            self.phase = SOLD
            self.reason = f"the sell panel closed after {self.clicks} click(s)"
            return DONE
        if now - self._started >= self.appear_timeout_s:
            return self._give_up(
                f"the fisherman's panel never appeared in "
                f"{self.appear_timeout_s:.0f}s - is the toon up against him?"
            )
        return WAIT

    def _step_panel(self, now: float, point: Point) -> str:
        """The panel is up.  Click *Sell All* -- once, then only if it missed.

        A re-click is bounded by ``max_clicks`` and gated on ``retry_after_s``
        for the reason the dock's catch card is: a panel still up two seconds
        after the click is a click that MISSED, and an un-retryable click makes
        the cap unreachable and the wait unbounded.
        """
        if self._last_click is not None and not self._stale(now):
            return WAIT
        if self.clicks >= self.max_clicks:
            return self._give_up(
                f"the sell panel is still up after {self.clicks} clicks"
            )
        self.phase = SELLING
        self.clicks += 1
        self._last_click = now
        self.click_point = point
        self.click_label = SELL_ALL
        return CLICK

    def _stale(self, now: float) -> bool:
        return (
            self._last_click is not None
            and now - self._last_click >= self.retry_after_s
        )

    def _give_up(self, why: str) -> str:
        self.phase = SOLD
        self.gave_up = True
        self.reason = why
        return ESCALATE


# ---------------------------------------------------------------------------

def _point(value: Any) -> Optional[Point]:
    """``(int, int)`` from whatever the reading carried, or None."""
    if value is None:
        return None
    try:
        return (int(value[0]), int(value[1]))
    except (TypeError, ValueError, IndexError):
        return None
