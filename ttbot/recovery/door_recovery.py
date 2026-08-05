"""Wrong-door recovery: detector + handler for the RECOVER_DOOR FSM state.

While DRIVING down a street the toon sometimes clips a shop door and enters
the building.  That teleport blanks the screen exactly like a tunnel, but it
is unexpected: the toon is now inside an interior it never meant to enter.

Recovery, per the user's plan, is mechanical: make a 180 turn, walk forward
until another zone transition fires (which exits back through the same door),
then let the runner reacquire the street position and resume the current leg.

Two pieces, both wave-2 seam registrations (see INTEGRATION.md):

  * :class:`WrongInteriorDetector` - an ``AnomalyDetector``.  It fires
    ``WRONG_INTERIOR`` on the tick a black-screen transition BEGINS while the
    runner is DRIVING a non-tunnel leg.  A drive-through (tunnel) leg produces
    the same black screen legitimately, so those legs are excluded; the FSM's
    own DRIVING branch already routes a tunnel black screen to TRANSITION.
    (The "any transition while DRIVING is a wrong door" wording in the brief
    does NOT hold: verified against ``MissionRunner.update`` - a black screen
    on a ``drive_through`` leg is the expected tunnel entry.)

  * :class:`DoorRecoveryHandler` - the ``StateHandler`` MissionRunner delegates
    RECOVER_DOOR to.  An internal phase machine (WAIT_INTERIOR -> TURN_180 ->
    WALK_OUT -> WAIT_STREET) with a timeout on every phase; any timeout (or a
    walk-out that never transitions, after one re-aimed retry) escalates to
    RESET.  On success it reports ``done()`` so the runner re-enters ACQUIRING
    and replans the current leg.

Indoors the F1 coordinate panel still reads (user-verified): heading and
position remain available, but the coordinate FRAME is the interior's own
local space.  We only ever use the HEADING here (for the 180), never the
interior position, so nothing indoors reaches the street PathFollower.

Imports stay light (mission_contracts + navigation only): no cv2/torch/paddle,
so the handler and detector unit-test without a GPU or the game.
"""

from __future__ import annotations

from typing import Iterable, Optional

from ttbot.mission.mission_contracts import (
    DRIVING,
    AnomalyEvent,
    AnomalyKind,
    BaseStateHandler,
    HandlerResult,
    TickSnapshot,
)
from ttbot.navigation.navigation import ControlCommand, signed_angle_error


# ---------------------------------------------------------------------------
# Shared key-command builders (indoors: forward = up arrow, turning = arrows,
# exactly as on the street).
# ---------------------------------------------------------------------------

def _still_command() -> None:
    """No steering command -> the handler releases keys via release_keys."""
    return None


def _turn_command(left: bool, heading_error: float) -> ControlCommand:
    """Rotate in place (no forward hold) toward the recovery heading."""
    return ControlCommand(
        forward=False,
        left=left,
        right=not left,
        arrived=False,
        heading_error=heading_error,
        lookahead_point=(0.0, 0.0),
        distance_to_target=0.0,
        segment_index=0,
    )


def _forward_command() -> ControlCommand:
    """Hold forward (walk straight out through the door)."""
    return ControlCommand(
        forward=True,
        left=False,
        right=False,
        arrived=False,
        heading_error=0.0,
        lookahead_point=(0.0, 0.0),
        distance_to_target=0.0,
        segment_index=0,
    )


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class WrongInteriorDetector:
    """Fire ``WRONG_INTERIOR`` when a wrong-door teleport begins while driving.

    Satisfies the :class:`~mission_contracts.AnomalyDetector` protocol.  The
    runner polls it once per DRIVING tick; it returns an event only on the
    rising edge of the black screen (a transition *beginning*), and only on a
    non-drive-through leg, so a legitimate tunnel entry is never mistaken for a
    wrong door and no second event fires while the screen stays black.

    ``drive_through_legs`` names the leg indices whose black screen is an
    expected tunnel transition; pass the mission's drive-through leg indices at
    registration.  When None, the detector falls back to sniffing the leg
    description (it carries a "(drive through)" suffix).
    """

    def __init__(
        self, drive_through_legs: Optional[Iterable[int]] = None
    ) -> None:
        self._drive_through_legs = (
            None if drive_through_legs is None else frozenset(drive_through_legs)
        )
        self._prev_black = False
        self._last_heading: Optional[float] = None

    def _leg_is_drive_through(self, snapshot: TickSnapshot) -> bool:
        if self._drive_through_legs is not None:
            return snapshot.leg_index in self._drive_through_legs
        return "drive through" in (snapshot.leg_description or "").lower()

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        # Detectors are only polled in DRIVING, but stay defensive so a direct
        # caller (or a future poll site) can't fire us mid-tunnel.
        if snapshot.state != DRIVING:
            return None
        black = bool(snapshot.black_screen)
        was_black = self._prev_black
        self._prev_black = black
        if snapshot.heading is not None:
            self._last_heading = snapshot.heading
        # Only the START of a transition counts; a still-black screen (or no
        # black at all) is not a fresh wrong-door event.
        if not black or was_black:
            return None
        # A drive-through leg's black screen is the expected tunnel entry; the
        # FSM routes that to TRANSITION on its own. Do not divert it.
        if self._leg_is_drive_through(snapshot):
            return None
        return AnomalyEvent(
            AnomalyKind.WRONG_INTERIOR,
            detail="black-screen transition while driving a non-tunnel leg",
            data={
                "entry_heading": self._last_heading,
                "leg_index": snapshot.leg_index,
            },
        )


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class DoorRecoveryHandler(BaseStateHandler):
    """RECOVER_DOOR body: turn 180, walk out, hand back to the leg.

    Phase machine (each phase has a timeout; any timeout escalates to RESET):

      WAIT_INTERIOR  wait for the teleport to finish - the black screen clears
                     and the interior's coordinate panel reads again.  The
                     first indoor heading read becomes the entry reference.
      TURN_180       rotate in place until the heading is ~180 from the entry
                     heading (tolerance +/-``turn_tolerance_deg``, wrap-aware).
      WALK_OUT       hold forward until a new black screen begins (exiting back
                     through the door).  On timeout, re-aim once and retry;
                     a second timeout escalates.
      WAIT_STREET    wait for that transition to finish, then ``done()`` so the
                     runner re-enters ACQUIRING and replans the current leg.

    Only the HEADING is used indoors; the interior's local-frame position is
    never consulted, so nothing indoors leaks into the street follower.
    """

    WAIT_INTERIOR = "WAIT_INTERIOR"
    TURN_180 = "TURN_180"
    WALK_OUT = "WALK_OUT"
    WAIT_STREET = "WAIT_STREET"

    def __init__(
        self,
        *,
        turn_tolerance_deg: float = 20.0,
        interior_timeout_s: float = 8.0,
        turn_timeout_s: float = 8.0,
        walk_timeout_s: float = 7.0,
        street_timeout_s: float = 8.0,
        max_walk_retries: int = 1,
    ) -> None:
        self.turn_tolerance_deg = turn_tolerance_deg
        self.interior_timeout_s = interior_timeout_s
        self.turn_timeout_s = turn_timeout_s
        self.walk_timeout_s = walk_timeout_s
        self.street_timeout_s = street_timeout_s
        self.max_walk_retries = max_walk_retries
        self._phase = self.WAIT_INTERIOR
        self._phase_started = 0.0
        self._entry_heading: Optional[float] = None
        self._turn_left = True
        self._walk_attempts = 0

    # -- lifecycle ---------------------------------------------------------

    def enter(self, snapshot: TickSnapshot) -> None:
        self._phase = self.WAIT_INTERIOR
        self._phase_started = snapshot.now
        self._entry_heading = None
        self._turn_left = True
        self._walk_attempts = 0

    # -- helpers -----------------------------------------------------------

    def _goto(self, phase: str, now: float) -> None:
        self._phase = phase
        self._phase_started = now

    def _elapsed(self, now: float) -> float:
        return now - self._phase_started

    def _target_heading(self) -> float:
        return ((self._entry_heading or 0.0) + 180.0) % 360.0

    def _status(self, extra: str = "") -> str:
        text = f"door recovery: {self._phase.replace('_', ' ').lower()}"
        return f"{text} {extra}".rstrip()

    # -- per-tick body -----------------------------------------------------

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        now = snapshot.now
        if self._phase == self.WAIT_INTERIOR:
            return self._step_wait_interior(snapshot, now)
        if self._phase == self.TURN_180:
            return self._step_turn(snapshot, now)
        if self._phase == self.WALK_OUT:
            return self._step_walk_out(snapshot, now)
        if self._phase == self.WAIT_STREET:
            return self._step_wait_street(snapshot, now)
        # Unreachable; escalate rather than silently stall.
        return HandlerResult.escalate("door recovery: unknown phase")

    def _step_wait_interior(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        # Interior is ready once the loading blackout has cleared and the
        # coordinate panel reads a heading again.
        interior_ready = (
            not snapshot.black_screen
            and snapshot.coordinates_ready
            and snapshot.heading is not None
        )
        if interior_ready:
            self._entry_heading = snapshot.heading
            self._goto(self.TURN_180, now)
            return HandlerResult.busy(
                release_keys=True, detail=self._status("entry heading captured")
            )
        if self._elapsed(now) >= self.interior_timeout_s:
            return HandlerResult.escalate(
                "door recovery: interior never became readable"
            )
        return HandlerResult.busy(release_keys=True, detail=self._status())

    def _step_turn(self, snapshot: TickSnapshot, now: float) -> HandlerResult:
        target = self._target_heading()
        if snapshot.heading is not None:
            # signed_angle_error is space-agnostic: game-heading in, positive
            # means steer LEFT (adding the constant math offset to both angles
            # cancels), so we drive on game headings directly.
            error = signed_angle_error(target, snapshot.heading)
            if abs(error) <= self.turn_tolerance_deg:
                self._goto(self.WALK_OUT, now)
                return HandlerResult.busy(
                    release_keys=True, detail=self._status("aligned")
                )
            self._turn_left = error > 0.0
            command = _turn_command(self._turn_left, error)
        else:
            # Heading momentarily lost mid-turn: keep rotating the same way.
            command = _turn_command(self._turn_left, 0.0)
        if self._elapsed(now) >= self.turn_timeout_s:
            return HandlerResult.escalate(
                "door recovery: 180 turn timed out"
            )
        return HandlerResult.busy(
            release_keys=False, command=command, detail=self._status()
        )

    def _step_walk_out(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        if snapshot.black_screen:
            # Walked back out through the door: a new transition is starting.
            self._goto(self.WAIT_STREET, now)
            return HandlerResult.busy(
                release_keys=True, detail=self._status("exiting")
            )
        if self._elapsed(now) >= self.walk_timeout_s:
            if self._walk_attempts < self.max_walk_retries:
                # Re-aim on the 180 target and try walking out once more.
                self._walk_attempts += 1
                self._goto(self.TURN_180, now)
                return HandlerResult.busy(
                    release_keys=True, detail=self._status("re-aiming")
                )
            return HandlerResult.escalate(
                "door recovery: never found the door out"
            )
        return HandlerResult.busy(
            release_keys=False,
            command=_forward_command(),
            detail=self._status(),
        )

    def _step_wait_street(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        if not snapshot.black_screen:
            # Back on the street: hand control to the runner, which re-enters
            # ACQUIRING and replans the current leg.
            return HandlerResult.done("door recovery: back on the street")
        if self._elapsed(now) >= self.street_timeout_s:
            return HandlerResult.escalate(
                "door recovery: street never loaded after walking out"
            )
        return HandlerResult.busy(release_keys=True, detail=self._status())
