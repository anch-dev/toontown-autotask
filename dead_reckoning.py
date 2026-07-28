"""Estimate the toon's pose from the keys being held while OCR is blind.

The F1 coordinate panel goes unreadable for all sorts of short-lived reasons:
the info bubble swells over the ROI, a cog nametag lands on top of it, the
panel blinks on an F1 refresh, or a squished bubble produces a read the
smoother rejects as a teleport (``CoordinateSmoother._plausible``).  Every one
of those used to do the same thing -- release the keys and let the runner's
clocks start ticking toward a recovery -- for a gap the toon could simply have
walked through.

Dead reckoning fills that gap.  The bot knows exactly which movement keys it
is holding, because it is the thing holding them, so between two real fixes it
can integrate the toon forward instead of admitting it is lost.  This is only
ever a *bridge*: it is armed by a real coordinate lock, it expires after
``max_seconds`` (3 s by default), and once it expires the fix passes through
untouched so every existing recovery -- the coords-lost watchdog, the battle
detector, the localization wiggle -- behaves exactly as it did before.

*The motion model is measured, not guessed.*  Every constant below comes from
the 17 telemetry recordings in ``recordings/`` (2026-07-28), which log the
smoothed pose and the held keys on the same tick.  Over all constant-key runs
longer than 0.6 s, with the first 0.25 s of each run dropped as the ramp
(``evaluate_dead_reckoning.py --calibrate`` reproduces all of it):

  * forward speed 20.5 units/s (p10 19.2, p90 21.3, 70 runs), and it is the
    SAME while turning -- a turn key costs no speed;
  * turn rate 91 deg/s (90.5 reduced per run, 91.5 per windowed sample),
    likewise the same standing still as walking;
  * a press takes ~0.2 s to have any effect and ~0.15 s more to reach full
    speed, folded here into one first-order lag.

*And it is scored, not assumed.*  ``evaluate_dead_reckoning.py`` slides a
synthetic blackout over the same recordings and compares the estimate with
what the toon actually did.  After a 1 s blackout the pose is off by 1.5 units
median / 4.5 p90; after the full 3 s, 2.9 median / 11.7 p90 against a toon
that covered ~41 units.  Heading is the weaker half (5 deg median but 38 p90
at 3 s): a turn key is short and the error is dominated by where in the press
the blackout landed.  The genuinely bad case is a toon that is NOT moving
while the bot holds forward -- wedged on street geometry -- where three blind
seconds put the estimate 16 units from the truth.  That case is why
``TickSnapshot.dead_reckoned`` exists and why the stall watchdog refuses to
count a reckoned pose as progress.

Positive heading is LEFT and game heading 270 deg is math 0 deg (+X), the same
convention as the rest of the bot -- see CLAUDE.md "Load-bearing conventions".

Pure: stdlib only, no capture, no graph, no game.  The caller passes in the
key state it applied and gets a pose back or ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin
from typing import Mapping, Optional, Tuple


Point = Tuple[float, float]

# Measured over recordings/*/telemetry.jsonl; see the module docstring.
WALK_SPEED_UNITS_S = 20.5
TURN_RATE_DEG_S = 91.5
# One first-order lag standing in for "~0.2 s of dead time, then ~0.15 s of
# ramp". It deliberately under-shoots the measured curve in the 0.3-0.6 s band:
# a dead-reckoned pose that lags the toon is recoverable, one that runs ahead
# of it steers into geometry the toon has not reached yet.
RESPONSE_TIME_S = 0.25
# How long the bridge may carry the run before the real recovery machinery is
# allowed to see the loss it has been hiding.
MAX_BLIND_SECONDS = 3.0


@dataclass(frozen=True)
class MotionModel:
    """How the toon responds to held keys. Units: units/s, deg/s, s."""

    walk_speed: float = WALK_SPEED_UNITS_S
    turn_rate: float = TURN_RATE_DEG_S
    response_time: float = RESPONSE_TIME_S


@dataclass(frozen=True)
class Estimate:
    """One dead-reckoned pose, plus how far out on the limb it is.

    ``elapsed`` is measured from the last REAL fix, not from the first blind
    tick, so it is directly comparable with ``max_seconds``.  ``distance`` is
    the path length walked blind -- the honest measure of how much of the
    estimate is extrapolation rather than memory.
    """

    position: Point
    heading: float
    elapsed: float
    distance: float


class DeadReckoner:
    """Bridge coordinate gaps by integrating the held keys forward.

    Feed it every tick, real fix or not.  It returns ``None`` whenever the
    caller should use the real fix -- because one arrived, because no lock has
    ever been seen, or because the blind window has run out -- and an
    :class:`Estimate` only while it is genuinely standing in.

    The speed/turn state is advanced on EVERY tick, including the ones with a
    real fix.  That is what makes the response lag continuous: when the panel
    goes blind two ticks after the forward key went down, the model already
    knows the toon is still accelerating rather than assuming full speed.
    """

    def __init__(
        self,
        *,
        max_seconds: float = MAX_BLIND_SECONDS,
        model: MotionModel = MotionModel(),
    ) -> None:
        self.max_seconds = max_seconds
        self.model = model
        self._position: Optional[Point] = None
        self._heading: Optional[float] = None
        # Wall-clock of the previous update, and of the last REAL fix.
        self._last: Optional[float] = None
        self._locked_at: Optional[float] = None
        self._speed = 0.0
        self._turn = 0.0
        self._distance = 0.0

    def reset(self) -> None:
        """Forget the pose (a zone transition: the frame itself changed).

        The key-response state is deliberately kept -- the toon's legs do not
        stop moving because it walked through a tunnel -- but nothing that was
        true about *where* it was survives.
        """
        self._position = None
        self._heading = None
        self._locked_at = None
        self._distance = 0.0

    @property
    def active(self) -> bool:
        """Is a bridge currently standing in for a real fix?"""
        return self._position is not None and self._locked_at is not None

    def _respond(self, dt: float, keys: Mapping[str, bool]) -> None:
        """Advance the speed/turn state one step toward what the keys ask."""
        forward = self.model.walk_speed if keys.get("up") else 0.0
        turn = 0.0
        if keys.get("left"):
            turn += self.model.turn_rate
        if keys.get("right"):
            turn -= self.model.turn_rate
        if self.model.response_time <= 0.0:
            blend = 1.0
        else:
            blend = min(1.0, max(0.0, dt) / self.model.response_time)
        self._speed += (forward - self._speed) * blend
        self._turn += (turn - self._turn) * blend

    def _integrate(self, dt: float) -> None:
        """Walk the remembered pose forward one step along its arc.

        The step is taken along the MIDPOINT heading rather than the starting
        one, which is what keeps a turning walk on its arc instead of on the
        tangent -- at 91 deg/s and a 30 ms tick the difference is small per
        step but it is the term that compounds over three seconds.
        """
        heading = self._heading + self._turn * dt * 0.5
        angle = radians((heading + 90.0) % 360.0)
        step = self._speed * dt
        self._position = (
            self._position[0] + step * cos(angle),
            self._position[1] + step * sin(angle),
        )
        self._heading = (self._heading + self._turn * dt) % 360.0
        self._distance += abs(step)

    def update(
        self,
        *,
        ready: bool,
        position: Optional[Point],
        heading: Optional[float],
        now: float,
        keys: Mapping[str, bool],
    ) -> Optional[Estimate]:
        """One tick. Returns the pose to stand in with, or ``None``.

        ``ready``/``position``/``heading`` are the real fix; ``keys`` is the
        key state the caller applied for the interval that just elapsed (the
        live loop reads coordinates at the top of a tick, so the keys still
        held are the ones the previous tick's steering set).
        """
        dt = 0.0 if self._last is None else max(0.0, now - self._last)
        self._last = now
        self._respond(dt, keys)
        if ready and position is not None and heading is not None:
            self._position = (float(position[0]), float(position[1]))
            self._heading = float(heading)
            self._locked_at = now
            self._distance = 0.0
            return None
        if self._position is None or self._locked_at is None:
            # No lock has ever been seen (or a transition dropped it): there is
            # nothing to reckon from, so the real "no coordinates" path stands.
            return None
        elapsed = now - self._locked_at
        if elapsed > self.max_seconds:
            # Out of runway. Disarm so the caller sees the honest loss and the
            # usual recovery machinery starts from a clean slate.
            self.reset()
            return None
        self._integrate(dt)
        return Estimate(
            position=self._position,
            heading=self._heading,
            elapsed=elapsed,
            distance=self._distance,
        )
