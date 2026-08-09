"""``--auto``: keep doing the first task in the toon's list, forever.

The dashboard flow is INIT -> pick a task -> START, once per task, with a human
at the buttons.  Auto mode is that same flow with nobody there: it presses the
same buttons in the same order and, when the task finishes, presses them again.
It adds no state to the runner and no phase to any FSM -- everything it drives
already existed for the dashboard, which is the whole reason it is this small.

Nothing here touches the game.  ``AutoPilot`` is pure state over an injected
clock and returns a DECISION the live loop performs, the same split as
``preflight.restock_tick`` and ``indoor_visit``.

Four things it can decide, and they are all it can say:

``SURVEY``   read the whole book (location + laff + gags + tasks).  The first
             lap only: the task list is the one third of it that goes stale
             every lap, gag stock is folded back in from each fight's
             ``BattleReport``, laff has a live reader, and every second the
             book is open is a second the F1 coordinate panel is covered.
``REFRESH``  re-read the ToonTasks page alone -- every lap after the first.
``START``    run ``decision.option``: the first RUNNABLE option on the list.
             First, not best -- the ask is "do my tasks" and the book hands
             them over in slot order.  Runnable rather than literally first
             because one unresolvable card (an ungraphed destination, a "by:"
             activity nobody has implemented -- fishing was that example until
             2026-08-03) would otherwise stall the loop forever on the one
             thing the bot cannot do, and skipping it leaves it on the list
             for the user.
``PARK``     stand down and say why.  It never ends the run: the toon is left
             where it is with the dashboard alive and the buttons live, exactly
             like every other give-up route in the bot.

An empty task list needs no special case, because ``bot_init`` puts the *Toon
HQ pickup* option on any list with a free slot and the bot can work an NPC's
task panel now (``npc_interaction``).  So "no tasks" resolves by itself to
"walk to Toon HQ, take one, come back and do it".

Two rules keep an unattended loop honest:

**A remembered list is dropped the moment the bot moves.**  ``load_option_mission``
hands its plan straight to :meth:`task_executor.TaskExecutor.offer_plan`, which
is honoured AHEAD of the executor's own "I have already finished this" guard
(FM-22) -- so a stale list is the one way the bot could re-run the task it just
completed.  Every start, every finish and every failure therefore clears it,
and the next lap cannot act until a fresh read has landed.

**A refusal that TIME fixes is not a failed attempt** (``note_waiting``).  The
START gate refuses a toon below the laff floor, and laff comes back on its own
-- so counting those as repeats would spend the whole budget below and stand the
run down for a condition that was always going to clear.  They get their own
backoff and their own (much longer) budget instead; see FM-34 and
:mod:`laff_recovery`, which is the same fix for the same floor mid-run.

**The same option may not be started forever** (``repeat_limit``).  Keyed on the
option's LABEL rather than its slot key: a finished task is REPLACED in its slot
by the next stage of its chain, so three chain stages in slot 0 are three
different labels and must not read as a repeat -- while three fruitless trips to
Toon HQ carry one constant label and must.  It is the guard for every way a lap
can be unproductive at once (a card the NPC never hands over, a task that fails
the same way every time, a START the preflight gate refuses), which is why
there is one of it rather than a counter per failure mode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

# What the loop is being asked to do.  Deliberately the names of things the
# dashboard already does, not of new machinery.
SURVEY = "survey"
REFRESH = "refresh"
START = "start"
PARK = "park"


@dataclass(frozen=True)
class AutoDecision:
    """One tick's answer.  ``action`` None means "nothing to do right now"."""

    action: Optional[str] = None
    option: Any = None
    reason: str = ""

    def __bool__(self) -> bool:
        return self.action is not None


NOTHING = AutoDecision()


def option_label(option: Any) -> str:
    """The identity an auto lap is keyed on (see the repeat guard above)."""
    return str(
        getattr(option, "label", None)
        or getattr(option, "key", None)
        or option
    )


def is_runnable(option: Any) -> bool:
    """Can this option be started at all?

    ``TaskOption.runnable`` is the resolver's verdict already computed; the
    fallback re-derives it so a hand-made option in a test (or any other
    duck-typed shape) works without inheriting from ``bot_init``.
    """
    runnable = getattr(option, "runnable", None)
    if runnable is not None:
        return bool(runnable)
    return bool(getattr(getattr(option, "destination", None), "resolvable", False))


def is_injected(option: Any) -> bool:
    """Did this option come from ``--inject-task`` rather than the book?

    ``bot_init.SOURCE_JSON``, matched by value so nothing is imported: this
    module stays pure stdlib and duck-typed like the rest of its inputs.
    """
    return str(getattr(option, "source", "")) == "json"


def refusal_reason(option: Any) -> str:
    """Why the resolver will not run ``option`` -- for the park message."""
    destination = getattr(option, "destination", None)
    return str(getattr(destination, "reason", None) or "no destination")


class AutoPilot:
    """Decide, once per tick, what the unattended run should do next."""

    def __init__(
        self,
        *,
        retry_delay_s: float = 15.0,
        survey_timeout_s: float = 120.0,
        repeat_limit: int = 3,
        max_survey_failures: int = 3,
        heal_retry_delay_s: float = 20.0,
        heal_budget_s: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[..., None] = print,
    ) -> None:
        self.retry_delay_s = retry_delay_s
        # A START refused because the toon is hurt is a WAIT, not a failure:
        # laff comes back on its own. Its own (longer) backoff, because nothing
        # about the answer can change in fifteen seconds, and its own budget,
        # because a toon healing in a playground clears the floor in minutes
        # while one parked on a STREET never will -- and standing down is the
        # only honest end for that (nothing drives a parked toon home).
        self.heal_retry_delay_s = heal_retry_delay_s
        self.heal_budget_s = heal_budget_s
        # How long a requested book read may take to land before it is asked
        # for again. Only ever reached when a survey neither finishes nor
        # reports an error -- the worker is watched through ``busy`` normally.
        self.survey_timeout_s = survey_timeout_s
        self.repeat_limit = repeat_limit
        self.max_survey_failures = max_survey_failures
        self.clock = clock
        self.log = log

        self.armed = True
        # Set to the reason the loop stood down; the run continues without it.
        self.parked: Optional[str] = None
        self.laps = 0          # tasks that finished
        self.starts = 0        # missions actually launched

        self._options: Optional[list] = None
        self._full_survey_done = False
        self._awaiting: Optional[str] = None
        self._await_deadline = 0.0
        self._wait_until = 0.0
        self._last_label: Optional[str] = None
        self._repeats = 0
        self._survey_failures = 0
        # Labels that have FAILED since the last task actually finished, so a
        # lap tries something else rather than the same card again.  See
        # ``_start_the_first_one``.
        self._failed: set[str] = set()
        # A wait for something time fixes (see note_waiting): the reason, for
        # the dashboard, and when it started, for the budget.
        self.waiting: Optional[str] = None
        self._waiting_since: Optional[float] = None
        self._wait_logged = 0.0

    # ------------------------------------------------------------------
    # Arming
    # ------------------------------------------------------------------

    def pause(self, reason: str = "paused") -> None:
        """The user took over (the STOP button).  Stay out of the way."""
        if self.armed:
            self.log(f"auto: {reason} -- standing by")
        self.armed = False

    def resume(self, reason: str = "resumed") -> None:
        """Hand the buttons back (the START button, or a user un-park).

        Everything the pilot believed about the world is dropped: whatever the
        user just did, the task list it remembered is older than that.
        """
        if not self.armed or self.parked is not None:
            self.log(f"auto: {reason}")
        self.armed = True
        self.parked = None
        self._options = None
        self._awaiting = None
        self._wait_until = 0.0
        self._last_label = None
        self._repeats = 0
        self._survey_failures = 0
        self._failed = set()
        self._clear_wait()

    # ------------------------------------------------------------------
    # What the loop tells it
    # ------------------------------------------------------------------

    def note_options(self, options: Sequence[Any], *, full: bool) -> None:
        """A book read landed.  ``full`` distinguishes INIT from the refresh."""
        self._options = list(options or [])
        self._awaiting = None
        self._survey_failures = 0
        if full:
            self._full_survey_done = True

    def require_full_survey(self, reason: str = "the world moved") -> None:
        """The toon is somewhere ELSE: the location has to be read again.

        ``note_options(full=True)`` latches "the book has been surveyed", and
        every lap after that re-reads the task LIST only -- a REFRESH, which
        never touches the "You are in:" box. That is right while the toon stays
        put and wrong the moment something teleports it.

        Live 2026-08-05: the way-home teleport out of Goofy Speedway (see
        `navigate_mission._ask_the_book_for_a_way_home`) landed the toon in a
        real playground, and the very next lap still read ``area=unknown`` and
        stood down -- because the lap was a refresh, and the refresh had
        nothing to say about where the toon was standing.
        """
        self.log(f"auto: {reason} -- the book needs a full re-read")
        self._options = None
        self._full_survey_done = False
        self._awaiting = None
        self._clear_wait()

    def note_survey_failed(self, reason: str) -> None:
        """A book read came back empty-handed (it errored, or never ran)."""
        self._awaiting = None
        self._survey_failures += 1
        self._wait_until = self.clock() + self.retry_delay_s
        if self._survey_failures >= self.max_survey_failures:
            self._park(
                f"could not read the task list {self._survey_failures} times "
                f"({reason})"
            )
        else:
            self.log(
                f"auto: task list unreadable ({reason}) -- retry "
                f"{self._survey_failures}/{self.max_survey_failures}"
            )

    def note_waiting(self, reason: str) -> None:
        """The START was refused by something TIME fixes: a toon still healing.

        Neither a failure nor really an attempt.  The list and the pick are
        kept (nothing moved, and the tasks page carries no laff), the retry is
        paced by its own longer backoff, and the repeat counter is ROLLED BACK
        -- because "started the same task three times and the list never
        changed" is a statement about fruitless *trips*, and this one never
        left the playground.  Without the rollback a toon healing from 4 laff
        to 10 spends the whole repeat budget in its first minute and the run
        stands down for a condition that was always going to clear.

        ``heal_budget_s`` is what keeps that honest.  A toon healing in a
        playground clears the floor in minutes; a toon parked on a STREET never
        will, and nothing in the bot drives a parked toon home -- so an expired
        budget stands down and says so, like every other give-up route here.
        """
        now = self.clock()
        if self.waiting is None:
            self._waiting_since = now
            self._wait_logged = now
            self.log(f"auto: waiting -- {reason}")
        elif now - self._wait_logged >= 60.0:
            self._wait_logged = now
            waited = now - (self._waiting_since or now)
            self.log(f"auto: still waiting after {waited / 60.0:.0f} min -- {reason}")
        self.waiting = reason
        self._repeats = max(0, self._repeats - 1)
        self._wait_until = now + self.heal_retry_delay_s
        if now - (self._waiting_since or now) >= self.heal_budget_s:
            self._park(
                f"{reason} -- no better after "
                f"{self.heal_budget_s / 60.0:.0f} min (a toon only heals in a "
                "playground)"
            )

    def note_started(self, ok: bool, *, reason: str = "") -> None:
        """The loop performed a START.  ``ok`` = the toon is now going somewhere."""
        self._clear_wait()
        if ok:
            self.starts += 1
            # The list named a task that is now RUNNING; see the module note on
            # why a remembered one is the only way it could be run twice.
            self._options = None
            return
        # A refusal moved nothing, so the list it came from is still good and
        # re-reading the book would buy nothing -- the gate refuses on laff and
        # gags, which the tasks page does not carry. The backoff paces the
        # retry and the repeat guard, which has already counted this attempt,
        # is what ends it.
        self._wait_until = self.clock() + self.retry_delay_s
        self.log(f"auto: start refused ({reason or 'no reason given'})")

    def note_task_finished(self, task: Any = None) -> None:
        """A task was acked and the runner parked."""
        self.laps += 1
        self._options = None
        # Something WORKED, so every earlier failure is stale news: the world
        # has moved and a card that failed before this may not now.
        self._failed = set()
        self._clear_wait()
        self.log(f"auto: task {self.laps} finished -- re-reading the list")

    def note_task_failed(self, reason: str) -> None:
        """A task was given up on (the executor parked without acking)."""
        if self._last_label:
            self._failed.add(self._last_label)
        self._options = None
        self._clear_wait()
        self._wait_until = self.clock() + self.retry_delay_s
        self.log(f"auto: task failed ({reason}) -- re-reading the list")

    # ------------------------------------------------------------------
    # The decision
    # ------------------------------------------------------------------

    def tick(self, *, busy: bool, driving: bool) -> AutoDecision:
        """What should the loop do this tick?

        ``busy``: a book read is in flight (its clicks and the covered F1 panel
        belong to somebody else).  ``driving``: the toon is on a mission, in a
        battle, in a reset or on a gag-shop detour.  The pilot only ever acts
        on a bot that is idle and quiet, which is what makes it safe to run it
        every tick.
        """
        if not self.armed or self.parked is not None:
            return NOTHING
        if busy or driving:
            return NOTHING
        now = self.clock()
        if now < self._wait_until:
            return NOTHING
        if self._awaiting is not None:
            if now < self._await_deadline:
                return NOTHING
            self.log(f"auto: the {self._awaiting} never landed -- asking again")
            self._awaiting = None
        if self._options is None:
            return self._ask_for_the_list(now)
        return self._start_the_first_one()

    def describe(self) -> str:
        """One line for the dashboard / console."""
        if self.parked is not None:
            return f"auto stopped: {self.parked}"
        if not self.armed:
            return "auto standing by"
        if self.waiting is not None:
            return f"auto waiting: {self.waiting}"
        return f"auto: {self.laps} task(s) done"

    # ------------------------------------------------------------------

    def _clear_wait(self) -> None:
        """The thing being waited for happened (or stopped mattering)."""
        self.waiting = None
        self._waiting_since = None
        self._wait_logged = 0.0

    def _ask_for_the_list(self, now: float) -> AutoDecision:
        action = SURVEY if not self._full_survey_done else REFRESH
        self._awaiting = action
        self._await_deadline = now + self.survey_timeout_s
        reason = (
            "surveying the toon"
            if action == SURVEY
            else "re-reading the task list"
        )
        return AutoDecision(action, reason=reason)

    def _start_the_first_one(self) -> AutoDecision:
        """Start the first RUNNABLE option -- untried ones first, injected first.

        ``bot_init`` appends ``--inject-task`` cards after the book's, which is
        the right order for a picker a human reads (what the toon really has,
        then the run's extras) and the wrong one for auto: a run started with
        ``--inject-task`` brought that card ON PURPOSE, and taking a book task
        ahead of it means the injected one is never run at all while the book
        has anything in it. So an injected card is preferred when there is one,
        and everything after -- the runnable test, the repeat guard, the park
        -- is unchanged.

        **A TASK THAT JUST FAILED GOES TO THE BACK OF THE LIST** (2026-08-09,
        the user's report: "injecting multiple visits leads to the first visit
        being looped").  ``note_task_failed`` re-reads the book and this method
        then picked the same first option again, so a task that fails takes the
        whole ``repeat_limit`` budget on ITS OWN -- and each of those laps
        spends the executor's full ``max_resets``.  Measured on the Donald's
        Dock tour: four laps x four door entries and three teleports each,
        roughly a quarter of an hour of one failing card, while the two
        perfectly good cards behind it were never tried once.
        Failure is per-LABEL and remembered until something finishes, so the
        lap rotates: try what has not failed yet, and only when every runnable
        option has failed is there nothing left to learn -- which is a park,
        not another lap.  The supervisor's restart is what buys a fresh
        attempt, exactly as it does for every other stand-down.
        """
        options = self._options or []
        runnable = [option for option in options if is_runnable(option)]
        fresh = [o for o in runnable if option_label(o) not in self._failed]
        if runnable and not fresh:
            return self._park(
                "every task on the list has been tried and failed "
                f"({', '.join(sorted(self._failed))})"
            )
        pool = fresh or runnable
        option = next(
            (o for o in pool if is_injected(o)),
            pool[0] if pool else None,
        )
        if option is None:
            return self._park(self._nothing_runnable(options))
        label = option_label(option)
        if label == self._last_label:
            self._repeats += 1
            if self._repeats > self.repeat_limit:
                return self._park(
                    f"started {label!r} {self.repeat_limit} times and the "
                    "task list never changed"
                )
        else:
            self._last_label = label
            self._repeats = 1
        return AutoDecision(START, option=option, reason=label)

    def _nothing_runnable(self, options: Sequence[Any]) -> str:
        if not options:
            # No cards AND no Toon HQ option, which means the book read
            # returned nothing at all rather than "this toon has no tasks".
            return "the task list is empty and Toon HQ was not offered"
        first = options[0]
        return (
            f"nothing on the task list can be run "
            f"({option_label(first)}: {refusal_reason(first)})"
        )

    def _park(self, reason: str) -> AutoDecision:
        self.parked = reason
        self.log(f"auto: standing down -- {reason}")
        return AutoDecision(PARK, reason=reason)

    def stand_down(self, reason: str) -> None:
        """Park from OUTSIDE the decide cycle: the loop knows something we don't.

        ``tick`` refuses to act once ``parked`` is set, so this is the whole
        mechanism.  It exists for conditions that are not visible in the task
        list or the clock -- "the toon is in a zone nothing can drive it out
        of", established by a book reading the loop takes; and FM-87's
        give-up, established by a recovery that has been unable to start for
        minutes.  Idempotent, because those conditions are usually true on
        every tick afterwards and one stand-down is one event.
        """
        if self.parked == reason:
            return
        self._park(reason)
