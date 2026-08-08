"""LAG: the game is not serving, so the escape from it cannot run either.

Two rules and a measurement that failed, all about one report (user,
2026-08-08): *"LAG / prolonged lack of shticker book leads to a backtoPG
reset. (technically its prolonged lack of coords that leads to this) instead,
hold off, the situation may recover itself. if it never recovers for several
minutes, the bot ends gracefully."*

**The chain, and every link of it is doing its job.**  A connection stall takes
the F1 readout with it.  ``CoordsLostDetector`` fires after 10 s, ``COORDS_LOST``
is the one anomaly still mapped straight to ``RESET``, and the reset then finds
no Shticker book icon in its corner -- because the states that stop the game
serving the toon are the states that hide the icon (FM-43/FM-75).  So it DEFERS
(FM-58), bounces off the missing corner for as long as the stall lasts, and
**commits the teleport the moment the client comes back**: the run loses its
position, its route and about a minute of walking, to fix something that had
already fixed itself.

Two things are wrong there and this module owns the second of them.

**The teleport is decided by a RACE.**  When the stall ends, the book icon and
the coordinate panel come back within a tick or two of each other -- and the
icon wins every time, because it is a template match on a static corner while
the panel needs an F1 press, an OCR pass and five smoother samples.  So the
reset commits before the evidence for it can be re-examined.  That half lives
in :mod:`book_reset` (``BookResetHandler._cause_has_cleared`` and
``COORDS_RECHECK_S``): a reset stamped ``anomaly:COORDS_LOST`` that has clicked
nothing must re-prove its cause for a few seconds before its first click, and
any real coordinate read inside that window stands it down.

**And a deferral has no end.**  ``HandlerResult.DEFER`` hands the tick back and
the anomaly re-fires a second later, for ever: nothing counts the laps, so a
stall that never clears is a run that never stops and never gets anywhere
either.  :class:`DeferralWatch` is the clock for that -- and it is the honest
place for "several minutes", because the state it measures is exactly the one
the report names: the coordinates are gone AND the game will not serve the
book.  It does not have to tell lag from anything else, and that is the point:
while the corner refuses the book the reset *cannot run whatever the cause is*,
so waiting there costs nothing that was not already lost, and the only question
left is when to stop waiting.

WHAT WAS TRIED AND MEASURED AND DOES NOT WORK, so that nobody rebuilds it: the
obvious discriminator is *a live client keeps DRAWING*, scored as the mean
absolute difference between consecutive captured frames.  Against ordinary
DRIVING it looks superb -- ``recordings/20260806-044210`` frozen in RESET
measures a median 0.11 against 15.22 while driving, two orders of magnitude.
It is a mirage.  **A blind bot RELEASES ITS KEYS**, so the toon stands still
and the scene goes quiet for a reason that has nothing to do with the client,
and that third population is the one that matters: pooled over the eleven
recordings whose ``COORDS_LOST`` episodes are known to be wedges and clipped
cameras (3 080 consecutive-frame pairs), blind-but-live measures a median
**0.22** against the frozen client's **0.11**.  There is no threshold in that.
Frame motion cannot separate "the client stopped" from "the bot stopped", and
a rule built on it would have held -- and eventually parked -- 15 of the 45
recorded ``COORDS_LOST`` episodes that the reset chain recovers today.

Pure, stdlib only, no clock of its own: time comes from the caller, exactly as
in :mod:`world_freeze`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# How long one unbroken deferral episode may run before the run is parked.
# The same number :mod:`world_freeze` uses and it may not be smaller: that is
# the supervisor's threshold for restarting a client that has stopped serving,
# and giving up faster would park a run that was about to be rescued.  Nor
# should it be much larger -- past this the bot is only spending laps.
GIVE_UP_SECONDS = 180.0


@dataclass(frozen=True)
class DeferralVerdict:
    """What the watch makes of the deferral episode so far."""

    seconds: float
    give_up: bool
    kind: Optional[str] = None
    detail: str = ""

    def describe(self) -> str:
        return (f"{self.kind or 'a recovery'} has been unable to start for "
                f"{self.seconds:.0f}s ({self.detail or 'no reason given'})")


class DeferralWatch:
    """How long the same recovery has been unable to start.

    Fed once per DEFER, which is what makes it impossible to fire on stale
    state: a run that recovers simply stops calling it, and any other handler
    outcome ends the episode through :meth:`clear`.
    """

    def __init__(self, *, give_up_s: float = GIVE_UP_SECONDS) -> None:
        self.give_up_s = float(give_up_s)
        self._since: Optional[float] = None
        self._kind: Optional[str] = None

    def clear(self) -> None:
        """The recovery ran (or the run moved on): the episode is over."""
        self._since = None
        self._kind = None

    def deferred(self, now: float, *, kind: Optional[str],
                 detail: str = "") -> DeferralVerdict:
        """One deferral.  ``kind`` names the episode; a change starts a new one.

        A give-up NEVER fires with ``give_up_s`` at or below zero, which is how
        the flag turns the whole thing off -- and the episode is left open
        afterwards on purpose, so the caller decides whether parking ended it.
        """
        if self._since is None or self._kind != kind:
            self._since, self._kind = now, kind
        seconds = now - self._since
        return DeferralVerdict(
            seconds=seconds,
            give_up=self.give_up_s > 0.0 and seconds >= self.give_up_s,
            kind=kind,
            detail=detail,
        )
