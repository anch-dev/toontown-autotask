"""Recovery for "the toon's position is too far from the navigation graph".

The trigger is `GraphPlanner.plan` refusing a start position that sits further
from every graph edge than ``maximum_start_distance`` (45 units).  Until now
that ValueError escaped into the live loop and ended the run outright, which
is a harsh answer to a question the bot never asked: *is the position even
real?*

There are two ways to be off-graph and they want opposite responses:

* **The coordinate was misread.** The F1 panel is OCR'd, and a squished info
  bubble produces confident, wrong, self-consistent numbers -- the same
  mechanism as FM-6 and the ~440-unit jump in recording 20260722-042637.  The
  smoother's speed gate catches a *jump*, but a bad read that is already
  steady when the plan is attempted (fresh after a transition, say) sails
  through.  Nothing is wrong with the toon; moving it slightly and reading
  again is enough, and is nearly free.
* **The toon really is off-graph.** It walked into street geometry the graph
  does not cover, or a teleport put it somewhere unexpected.  No amount of
  re-reading will fix that, and the honest answer is the universal one: go
  back to the playground and re-plan from there.

So this handler spends the cheap test first and escalates only when the
position survives it.  The test is the wiggle -- the forward pulse plus
left/right sweep that FM-3 already uses to shake a stuck coordinate reading
loose (``mission_contracts.wiggle_pulse`` / ``wiggle_sweep``, shared with
MissionRunner rather than re-derived here).

**Verification is the runner's retry, not a second planner.** On DONE the
runner re-enters ACQUIRING, re-locks coordinates and the live loop plans
again; if the position was a misread the plan now succeeds and the leg
resumes.  If it was real, the plan refuses again, the detector fires again,
and this handler is re-entered -- which is why it counts attempts and
escalates once the budget is spent.  That keeps the module free of any
dependency on the graphs, the planner or the capture stack: it is pure state
over a clock, and unit-testable as such.
"""

from __future__ import annotations

from typing import Optional

from ttbot.mission.mission_contracts import (
    AnomalyEvent,
    AnomalyKind,
    BaseStateHandler,
    HandlerResult,
    TickSnapshot,
    wiggle_pulse,
    wiggle_sweep,
)

# How long one wiggle round lasts before the handler hands back to the runner
# for a re-plan.  Long enough for several on/off pulses (the toon has to
# actually move for the reading to change), short enough that two rounds plus
# the re-acquires stay well under the cost of the book reset they precede.
WIGGLE_ROUND_S = 2.5
# Duty cycle of the pulse within a round.  Mirrors MissionRunner's FM-3 wiggle
# defaults; the point is to move in nudges, not to sprint off the street.
WIGGLE_ON_S = 0.35
WIGGLE_OFF_S = 0.25
# Seconds per full left-right sweep of the layered turn.
WIGGLE_TURN_PERIOD_S = 1.4
# Wiggle rounds spent before conceding the position is real and escalating to
# the return-to-playground RESET chain.
MAX_ATTEMPTS = 2
# A gap this long between a handler exit and the next entry means the bot drove
# normally in between, so the new refusal is a fresh problem and gets a fresh
# budget rather than inheriting a spent one.
BUDGET_RESET_AFTER_S = 60.0


class PlanFailedDetector:
    """Report the planner's refusal as an anomaly -- for off-graph ones only.

    ``TickSnapshot.plan_failure`` is set by the live loop whenever a plan
    attempt raised.  Only the off-graph guard is recoverable here: the other
    ways to fail (a graph with no edges, no route to the target because every
    path crosses an avoided node) describe a broken graph or an impossible
    mission, and wiggling cannot help.  Returning None for those leaves them
    on the runner's unclaimed-failure path, where they end the run with the
    same message as before -- which for a mission-authoring bug is the right
    outcome, loudly and immediately.
    """

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        failure = snapshot.plan_failure
        if failure is None or not failure.off_graph:
            return None
        return AnomalyEvent(
            AnomalyKind.PLAN_FAILED,
            detail=(
                f"position {failure.distance:.1f} units off {failure.graph} "
                f"(max {failure.maximum:.1f})"
            ),
            data={
                "distance": failure.distance,
                "maximum": failure.maximum,
                "graph": failure.graph,
                "leg_index": failure.leg_index,
                "position": failure.position,
            },
        )


class LocalizationRecovery(BaseStateHandler):
    """RECOVER_LOCALIZATION body: wiggle, re-plan, and escalate if it persists.

    One ``step`` per tick.  Within a round it returns BUSY with the wiggle
    flags set on the ON phase of the duty cycle and cleared on the OFF phase
    (the runner turns the ON phase into "do not release the keys" on its own).
    When the round is up it returns DONE, and the runner's normal resume path
    -- ACQUIRING, re-lock, re-plan -- is what decides whether the wiggle
    worked.  Being re-entered is therefore the failure signal, and the
    ``attempt`` count is what turns a would-be infinite loop into a bounded
    one ending in ESCALATE (-> RESET -> back to the playground).
    """

    def __init__(
        self,
        *,
        round_seconds: float = WIGGLE_ROUND_S,
        wiggle_on: float = WIGGLE_ON_S,
        wiggle_off: float = WIGGLE_OFF_S,
        turn_period: float = WIGGLE_TURN_PERIOD_S,
        max_attempts: int = MAX_ATTEMPTS,
        budget_reset_after: float = BUDGET_RESET_AFTER_S,
        relocated_fn=None,
        log=print,
    ) -> None:
        # ``() -> str | None``: WHY the runner already knows the toon is not on
        # the graph being planned against -- an observed area that contradicts
        # it -- or None when it does not know any such thing.
        #
        # This whole module rests on "the cheap explanation is an OCR misread,
        # so test it before the expensive one".  A positive relocation reading
        # REFUTES that premise, and wiggling on top of it is not merely wasted,
        # it is harmful: live 2026-08-07 the toon tunnelled to Barnacle
        # Boulevard, the door recovery read the book and said so, and three
        # wiggle rounds then walked it from 56.6 to 100.8 units off the
        # punchlineplace graph before escalating to the reset it should have
        # gone to at once.
        self.relocated_fn = relocated_fn
        self.round_seconds = round_seconds
        self.wiggle_on = wiggle_on
        self.wiggle_off = wiggle_off
        self.turn_period = turn_period
        self.max_attempts = max_attempts
        self.budget_reset_after = budget_reset_after
        self.log = log
        self.attempt = 0
        self._entered_at: float | None = None
        self._exited_at: float | None = None
        # The pose the round started from, so the log can say whether the
        # reading actually moved (a misread that "corrects" to the same wrong
        # number is worth seeing in the console).
        self._start_position = None

    def _relocated(self) -> str | None:
        """Does the runner already KNOW the toon left this graph?

        A raise, or no callback at all, means "nothing known" -- the wiggle is
        this module's job and must still happen when nobody can say otherwise.
        """
        if self.relocated_fn is None:
            return None
        try:
            return self.relocated_fn() or None
        except Exception:                     # pragma: no cover - defensive
            return None

    # ---- lifecycle ---------------------------------------------------------

    def enter(self, snapshot: TickSnapshot) -> None:
        if (
            self._exited_at is not None
            and snapshot.now - self._exited_at >= self.budget_reset_after
        ):
            # Drove normally for a while in between: this is a new problem.
            self.attempt = 0
        self.attempt += 1
        self._entered_at = snapshot.now
        self._start_position = snapshot.position
        detail = (
            snapshot.plan_failure.describe()
            if snapshot.plan_failure is not None
            else "position off-graph"
        )
        self.log(
            f"localization recovery: attempt {self.attempt}/"
            f"{self.max_attempts} -- {detail}"
        )

    def exit(self, snapshot: TickSnapshot) -> None:
        self._exited_at = snapshot.now
        self._entered_at = None

    # ---- per-tick ----------------------------------------------------------

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        relocated = self._relocated()
        if relocated is not None:
            # Not a misread: the toon really is somewhere else, and something
            # already read that off the screen. Escalate on the FIRST tick --
            # spending the wiggle budget here buys nothing and moves the toon
            # further from wherever it will have to be replanned from.
            return HandlerResult.escalate(
                f"the position is off-graph because the toon is not on it: "
                f"{relocated}"
            )
        if self.attempt > self.max_attempts:
            # The budget was already spent on earlier rounds and the position
            # keeps refusing: it is real, not a misread. Hand over to the
            # universal reset.
            return HandlerResult.escalate(
                f"position still off-graph after {self.max_attempts} "
                "wiggle attempts"
            )
        if self._entered_at is None:  # pragma: no cover - enter() always runs
            self._entered_at = snapshot.now
        elapsed = snapshot.now - self._entered_at
        if elapsed >= self.round_seconds:
            moved = (
                self._start_position is not None
                and snapshot.position is not None
                and snapshot.position != self._start_position
            )
            return HandlerResult.done(
                "wiggled; re-planning "
                f"({'reading moved' if moved else 'reading unchanged'})"
            )
        on_phase = wiggle_pulse(
            elapsed, on=self.wiggle_on, off=self.wiggle_off
        )
        return HandlerResult.busy(
            release_keys=not on_phase,
            wiggle_forward=on_phase,
            wiggle_turn=(
                wiggle_sweep(snapshot.now, period=self.turn_period)
                if on_phase
                else 0
            ),
            detail=f"WIGGLING ({self.attempt}/{self.max_attempts})",
        )
