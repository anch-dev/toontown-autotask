"""Spot the toon walking back OUT of a building the bot walked it into.

Two flows need exactly this and nothing more: the gag-shop restock detour
(`preflight.RestockTrip`) and a task's building visit (`task_executor`).  Both
drive the toon through a door, hand over to the user for the indoor part
(navigation and the shopkeeper / NPC are theirs), and must then notice the walk
back out on their own.

What it counts is **door crossings, and only door crossings**: every crossing
blacks the screen out and back in, so the way out is the SECOND blackout since
the bot parked -- one in, one out.  Which side of the door the toon is on is
pure parity, seeded when the watcher is armed: :meth:`arm` mid-entry (a
drive-through door leg reaches its terminal state on the entry blackout's first
frame, so that blackout is already on screen), or :meth:`reset` standing
outside.

Two things it deliberately does NOT look at, both learned the hard way:

* **The coordinate lock is not a side of the door.**  Shop and NPC interiors
  have their own readable coordinate frame, so a lock returns a couple of
  seconds after the toon walks IN -- which the first version read as the exit.
* **The coordinate lock is not a clock, either.**  Waiting for one to *confirm*
  the exit deadlocks: after a zone change the F1 panel needs the runner's
  wiggle-forward recovery to come back, and that recovery only runs in the
  driving states -- never while the bot is parked waiting at a door.  So the
  bot sat there waiting for a fix that could not arrive until it stopped
  waiting.  The exit is confirmed on the blackout ending, full stop; whatever
  runs next (a gag re-read, a task survey, the next mission) re-locks by itself.

Pure and clock-injected: feed it ``(now, black_screen)`` per tick.
"""

from __future__ import annotations

from typing import Optional

# Phases -- which side of the door the toon is on.
ENTERING = "ENTERING"    # the blackout that takes the toon IN is on screen
INSIDE = "INSIDE"        # in the building; the NEXT blackout is the way out
LEAVING = "LEAVING"      # the exit blackout; its end confirms the exit
OUTSIDE = "OUTSIDE"      # on the street, waiting for a (re)visit to start
EXITED = "EXITED"        # confirmed back out


class BuildingExitWatcher:
    """Count door crossings; report the one that leads back outside.

    ``settle_s`` is how long a clear screen must hold before it counts as the
    end of a crossing (one stray non-black frame inside a loading screen must
    not end it); ``confirm_s`` is the same guard on the crossing that matters,
    so it is the longer of the two.
    """

    def __init__(
        self,
        *,
        confirm_s: float = 1.5,
        settle_s: float = 0.5,
        entering: bool = False,
    ) -> None:
        self.confirm_s = confirm_s
        self.settle_s = settle_s
        self.phase = ENTERING if entering else OUTSIDE
        self._clear_since: Optional[float] = None
        self.exited = False

    def reset(self, *, entering: bool = False) -> None:
        """Re-arm.  ``entering`` means a door blackout is already on screen."""
        self.phase = ENTERING if entering else OUTSIDE
        self._clear_since = None
        self.exited = False

    def arm(self) -> None:
        """Arm at the door, mid-entry-blackout."""
        self.reset(entering=True)

    def update(self, now: float, black_screen: bool) -> bool:
        """Feed one tick; returns True once the exit is confirmed."""
        if self.exited:
            return True
        if black_screen:
            # A blackout is a door crossing; the direction is parity alone.
            self._clear_since = None
            if self.phase == OUTSIDE:
                self.phase = ENTERING
            elif self.phase == INSIDE:
                self.phase = LEAVING
            return False
        if self._clear_since is None:
            self._clear_since = now
        held = now - self._clear_since
        if self.phase == ENTERING:
            if held >= self.settle_s:
                self.phase = INSIDE
            return False
        if self.phase != LEAVING:
            return False
        if held >= self.confirm_s:
            self.phase = EXITED
            self.exited = True
        return self.exited
