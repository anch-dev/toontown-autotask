"""Unstick recovery: the answer to "coordinates read fine, the toon is not moving".

The trigger is :class:`watchdogs.StallDetector` -- net route progress under
``min_progress_units`` over its window while the pose keeps reading and the
toon is not manoeuvring.  On a street that means one thing far more often than
anything else: the toon has walked into geometry (a lamppost, a fence corner,
the lip of a stairway) and is pressing forward into it.

``STALLED`` used to map straight to ``RESET``, so the only answer the bot had
was the universal one -- open the book, teleport to the playground, re-plan the
whole leg.  That works, and it costs about a minute of the run every time,
which on a cog hunt is several fights.  A wedged toon is usually one JUMP and
one TURN away from free, because what holds it is a collision box its feet are
inside: lifting off it and leaving on a different heading is the whole trick.

So ``STALLED`` now lands in ``RECOVER_STUCK`` and this handler gets first
refusal.  It escalates when it runs out of budget, and ESCALATE from a handler
state is exactly the old behaviour -- the runner enters RESET and the book
handler walks the toon home.  **The reset is not replaced, it is delayed**:
with no handler registered for ``RECOVER_STUCK``
(:data:`mission_contracts.DEFAULT_HANDLERS` supplies ``EscalateHandler``), a
stall reaches RESET on the very tick it used to.

*The manoeuvre, per the user's brief.*  One attempt is a TURN phase followed by
a SURGE phase; forward is held through both and jump is pulsed through both:

  * **TURN** -- forward + one rotation key, for ``turn_seconds * round``
    (capped at ``turn_max_seconds``), alternating LEFT / RIGHT per round.  The
    turns grow because the small ones are the cheap ones: a toon caught on a
    kerb comes off with a nudge, and only a toon wedged in a corner needs to be
    walked out backwards-ish through a 150 degree arc.  At the measured turn
    rate (91 deg/s, :mod:`dead_reckoning`) the default schedule sweeps roughly
    32, 64, 95, 127, 159, 180 degrees.
  * **SURGE** -- forward alone for ``surge_seconds``, which is what converts the
    new heading into distance and lets the pose say whether it worked.

*Jump is pulsed, not merely held.*  ``KeyController.set_jump`` re-presses on
every tick it stays down, but the duty cycle is what guarantees a clean rising
edge whatever the client does with a held Ctrl -- and a toon that is hopping
half the time is still walking the other half, which is what the surge needs.

*Success is measured off the SCREEN, never off the bridge.*  A dead-reckoned
pose is the held keys played back, and this handler holds forward at full walk
speed into the very obstacle that stopped the toon -- so the bridge reports the
escape that is not happening.  ``TickSnapshot.dead_reckoned`` is consulted for
exactly the reason ``StallDetector`` consults it, and this makes a third
consumer that must see through the bridge.

*The budget is per EPISODE, not per entry.*  ``round`` survives a DONE, so a
toon that breaks free, drives four seconds and wedges again resumes at the next
turn size up instead of re-trying the nudge that already failed -- and the
episode ends in a RESET after ``max_rounds`` of that, rather than looping the
15 s stall window forever.  Only a quiet gap of ``budget_reset_after`` seconds
(the toon really did get going) or an escalation clears it.

Pure state over an injected clock: stdlib plus ``mission_contracts`` and
``navigation``'s ``ControlCommand``, so it unit-tests with no game, no capture
stack and no GPU.
"""

from __future__ import annotations

from math import hypot

from ttbot.mission.mission_contracts import (
    BaseStateHandler,
    HandlerResult,
    TickSnapshot,
    wiggle_pulse,
)
from ttbot.navigation.navigation import ControlCommand

# Turn length of the FIRST round; round N turns for N times this (capped).
TURN_SECONDS = 0.35
TURN_MAX_SECONDS = 2.0
# Forward-only burst after each turn: long enough to convert the new heading
# into measurable distance (20.5 units/s walking, so ~16 units when free).
SURGE_SECONDS = 0.8
# Jump duty cycle. ON is a hair longer than a hop so the toon is airborne for
# most of it; OFF exists to guarantee the key's rising edge.
JUMP_ON_S = 0.35
JUMP_OFF_S = 0.15
# Rounds spent before conceding and handing over to the reset chain.
MAX_ROUNDS = 6
# Hard cap on ONE entry, in case a round somehow never completes (a clock that
# jumps, a snapshot stream that stops). The round budget is the real bound.
MAX_ENTRY_SECONDS = 25.0
# How far from the entry pose counts as free. A stall means under 3 units of
# net progress over its whole window, so this is unambiguous real motion --
# and less than one surge's worth, so a working manoeuvre is not cut short by
# being judged too strictly.
ESCAPE_UNITS = 8.0
# Quiet time between an exit and the next entry that means "it worked, and this
# is a new problem": the round budget starts over.
BUDGET_RESET_AFTER_S = 60.0

TURN = "TURN"
SURGE = "SURGE"


def _unstick_command(turn: int) -> ControlCommand:
    """Hold forward, plus one rotation key: +1 steers LEFT, -1 RIGHT, 0 straight.

    Forward is held during the turn as well as the surge on purpose. Rotating on
    the spot re-aims a toon that is free; a wedged one needs to be *pushed*
    along the new heading, and the arc that comes out of turning while walking
    is what slides it off the corner it is caught on.
    """
    return ControlCommand(
        forward=True,
        left=turn > 0,
        right=turn < 0,
        arrived=False,
        heading_error=0.0,
        lookahead_point=(0.0, 0.0),
        distance_to_target=0.0,
        segment_index=0,
    )


class UnstickRecovery(BaseStateHandler):
    """``RECOVER_STUCK`` body: jump, drive and turn out of it, else escalate.

    One ``step`` per tick, returning BUSY with the manoeuvre's command and jump
    flag until either the pose shows the toon has moved ``escape_units`` from
    where it entered (DONE -- the runner reacquires and re-plans the leg) or the
    round budget is spent (ESCALATE -> RESET -> back to the playground).
    """

    def __init__(
        self,
        *,
        turn_seconds: float = TURN_SECONDS,
        turn_max_seconds: float = TURN_MAX_SECONDS,
        surge_seconds: float = SURGE_SECONDS,
        jump_on: float = JUMP_ON_S,
        jump_off: float = JUMP_OFF_S,
        max_rounds: int = MAX_ROUNDS,
        max_entry_seconds: float = MAX_ENTRY_SECONDS,
        escape_units: float = ESCAPE_UNITS,
        budget_reset_after: float = BUDGET_RESET_AFTER_S,
        log=print,
    ) -> None:
        self.turn_seconds = turn_seconds
        self.turn_max_seconds = turn_max_seconds
        self.surge_seconds = surge_seconds
        self.jump_on = jump_on
        self.jump_off = jump_off
        self.max_rounds = max_rounds
        self.max_entry_seconds = max_entry_seconds
        self.escape_units = escape_units
        self.budget_reset_after = budget_reset_after
        self.log = log
        # Rounds spent in this stall EPISODE (survives a DONE; see the module
        # docstring). Round N's turn is N times ``turn_seconds``.
        self.round = 0
        self._phase = TURN
        self._phase_started: float | None = None
        self._entered_at: float | None = None
        self._exited_at: float | None = None
        # The pose the entry was taken from: the only thing "did it work?" is
        # measured against, so it is NOT re-based between rounds -- a toon that
        # shuffles two units per round is not escaping, however many it does.
        self._start_position = None

    # ---- lifecycle ---------------------------------------------------------

    def enter(self, snapshot: TickSnapshot) -> None:
        if (
            self._exited_at is not None
            and snapshot.now - self._exited_at >= self.budget_reset_after
        ):
            self.round = 0
        self.round += 1
        self._entered_at = snapshot.now
        self._phase_started = snapshot.now
        self._phase = TURN
        self._start_position = snapshot.position
        self.log(
            f"unstick: round {self.round}/{self.max_rounds} at "
            f"{self._describe(snapshot.position)} -- jump + forward, "
            f"{self._turn_direction_name()} for {self._turn_length():.2f}s"
        )

    def exit(self, snapshot: TickSnapshot) -> None:
        self._exited_at = snapshot.now
        self._entered_at = None
        self._phase_started = None

    # ---- geometry ----------------------------------------------------------

    @staticmethod
    def _describe(position) -> str:
        if position is None:
            return "no pose"
        return f"({position[0]:.1f}, {position[1]:.1f})"

    def _turn_length(self) -> float:
        return min(self.turn_seconds * max(1, self.round), self.turn_max_seconds)

    def _turn_direction(self) -> int:
        """+1 (LEFT) on odd rounds, -1 (RIGHT) on even ones.

        Alternating matters: the direction that frees a toon is a property of
        the geometry it is caught on, so trying one side harder and harder
        would spend the whole budget on the wrong answer.
        """
        return 1 if self.round % 2 else -1

    def _turn_direction_name(self) -> str:
        return "left" if self._turn_direction() > 0 else "right"

    def _escaped(self, snapshot: TickSnapshot) -> float | None:
        """Distance from the entry pose, or None when nothing can be measured.

        A dead-reckoned pose is refused outright: it is this handler's own keys
        integrated forward, and this handler holds forward into the obstacle.
        """
        if (
            self._start_position is None
            or snapshot.position is None
            or not snapshot.coordinates_ready
            or snapshot.dead_reckoned
        ):
            return None
        return hypot(
            snapshot.position[0] - self._start_position[0],
            snapshot.position[1] - self._start_position[1],
        )

    # ---- per-tick ----------------------------------------------------------

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        now = snapshot.now
        if self._entered_at is None:  # pragma: no cover - enter() always runs
            self.enter(snapshot)
        # Explicit None tests, not ``or``: a clock reading exactly 0.0 is
        # falsy, and reading it as "unset" froze both the phase machine and the
        # jump duty cycle at elapsed 0 for the whole recovery.
        entry_elapsed = now - self._entered_at if self._entered_at is not None else 0.0
        phase_elapsed = (
            now - self._phase_started if self._phase_started is not None else 0.0
        )
        moved = self._escaped(snapshot)
        if moved is not None and moved >= self.escape_units:
            return HandlerResult.done(
                f"unstuck after {self.round} round(s): moved {moved:.1f} units"
            )
        if self.round > self.max_rounds:
            return self._give_up(
                f"still stuck after {self.max_rounds} unstick rounds"
            )
        if entry_elapsed >= self.max_entry_seconds:
            return self._give_up(
                f"unstick ran {self.max_entry_seconds:.0f}s without breaking free"
            )

        if self._phase == TURN and phase_elapsed >= self._turn_length():
            self._phase, self._phase_started = SURGE, now
            phase_elapsed = 0.0
        elif self._phase == SURGE and phase_elapsed >= self.surge_seconds:
            # A full attempt is over and the toon is still here: escalate the
            # manoeuvre rather than repeating it. The round counter is the
            # budget as well as the turn size, so this is also how the handler
            # walks itself towards the reset.
            self.round += 1
            if self.round > self.max_rounds:
                return self._give_up(
                    f"still stuck after {self.max_rounds} unstick rounds"
                )
            self._phase, self._phase_started = TURN, now
            phase_elapsed = 0.0
            self.log(
                f"unstick: round {self.round}/{self.max_rounds} -- "
                f"{self._turn_direction_name()} for {self._turn_length():.2f}s"
            )

        turn = self._turn_direction() if self._phase == TURN else 0
        return HandlerResult.busy(
            release_keys=False,
            command=_unstick_command(turn),
            jump=wiggle_pulse(phase_elapsed, on=self.jump_on, off=self.jump_off),
            detail=(
                f"UNSTICKING {self.round}/{self.max_rounds} "
                f"({self._phase.lower()}"
                + (f" {self._turn_direction_name()}" if turn else "")
                + ")"
            ),
        )

    def _give_up(self, reason: str) -> HandlerResult:
        # The episode is over either way: the reset relocates the toon to the
        # playground, so whatever it was caught on is no longer its problem and
        # the next stall deserves the cheap nudge again.
        self.round = 0
        return HandlerResult.escalate(reason)
