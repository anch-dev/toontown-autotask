"""Low laff: stand still where the toon heals, instead of driving home again.

The laff floor means one thing everywhere in the bot -- below it the toon is a
gag or two from going sad, so it must not walk into another cog.  Two places
enforce it, and both used to answer a low reading with an ACTION:

  * ``watchdogs.LowLaffDetector`` fired ``LOW_LAFF``, which mapped straight to
    ``RESET`` -- the universal return-to-playground book teleport;
  * ``preflight.evaluate`` refused the START outright.

Neither of those makes a toon any healthier, and the first one LOOPS (FM-34).
Laff comes back on its own, slowly, and only in a playground -- so the reset
lands the toon exactly where it needs to be and then parks it in IDLE, the
executor resumes the task from the playground, the toon walks off with the same
5 laff it had, the detector fires again three seconds later, and the bot drives
the whole book sequence again.  A toon that is ALREADY in the playground when it
fires -- the reported bug -- makes it worse still: ``book_reset`` finds no "Back
to Playground" button there (FM-31) and detours through Go Home and the estate
to arrive back where it was standing.

So the answer here is the only one that raises the number: **wait**.
:class:`LaffRecovery` is the ``RECOVER_LAFF`` handler and it does nothing at all
-- keys released, one dial read a second -- until the toon has healed past
``resume_at``, and then reports DONE, which resumes the leg.  No START button,
no user: the run picks itself back up, which is what ``--auto`` needs.

Two things it does more than wait, and they are the whole design:

**Where it waits matters.**  A toon only heals in a playground, so a low reading
taken on a street is answered with ONE escalation to the reset chain -- the
existing return-to-playground, used for the thing it is actually good at -- and
the wait then happens on the far side of it, when the detector fires again with
``current_area`` naming the playground.  ``max_trips`` is what makes that a step
rather than the FM-34 loop: the budget is spent by the escalation and refilled
only by an actual recovery (a DONE), so the second low reading in the playground
can only wait.

**"Somewhere it can heal" is the GRAPH KEY, never the name.**  ``CurrentArea``
names a street "Toontown Central" too (it is the neighbourhood), so a name test
would call Loopy Lane a playground and wait on a street forever.  An unknown key
is treated as "not here" -- which costs at most the one trip, and that trip is
the very thing that establishes the key, since the book reset reads it.

Everything else degrades to waiting with the reason on the console and the
dashboard, the same as every other give-up route in the bot: the toon is safe
where it stands and the user can press STOP.  The one case this does not fix is
a toon parked on a STREET at low laff between tasks -- nothing drives it home,
because nothing is driving at all; ``auto_pilot`` bounds that with its own heal
budget and stands down when it expires.

Pure state over a clock plus one injected reader, so it unit-tests with no game
and no GPU: ``laff_reader`` is imported lazily on first use, exactly as
``watchdogs.LowLaffDetector`` does it.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from ttbot.mission.mission_contracts import BaseStateHandler, HandlerResult, TickSnapshot

# Graph keys where laff regenerates on its own: the playgrounds.  DERIVED from
# the extracted world like every other playground table
# (docs/CROSS_TOONTOWN.md §2), through ``ttbot.world_index`` -- which is a
# stdlib-only leaf, so this module stays stdlib-only too; importing
# ``task_missions`` would pull the whole graph stack in.
#
# ``ttc-old`` is a superseded hand graph with no extracted world of its own and
# is kept by name: a run driving it is still standing in Toontown Central.
def _healing_graphs() -> frozenset[str]:
    from ttbot import world_index

    return (world_index.playground_keys() or frozenset({"ttc"})) | {"ttc-old"}


HEALING_GRAPHS: frozenset[str] = _healing_graphs()

# How far ABOVE the floor the toon must heal before the run resumes.  Resuming
# at exactly the floor means the next hit puts it straight back here, so the
# margin is what turns healing into an episode instead of a flutter.  Capped by
# the dial's own maximum, or a 15-laff starter toon with a floor of 10 and a
# margin of 5 would be asked for 20 it cannot reach.
DEFAULT_RESUME_MARGIN = 5

# How long the toon may stand somewhere that is not visibly healing it before
# the handler spends a trip on the reset chain (if it has one left).  Generous:
# playground regeneration is slow, and the cost of waiting is only time.
DEFAULT_HEAL_TIMEOUT_S = 420.0

# A gap this long between an exit and the next entry means the run drove
# normally in between, so the new low reading is a fresh episode and gets a
# fresh trip budget.  Comfortably longer than an escalate -> reset -> resume ->
# re-fire round trip (~1 min), which must NOT refill the budget.
BUDGET_RESET_AFTER_S = 300.0

# Seconds between "still waiting" console lines.  A bot that stops driving
# without saying why reads as a hang.
REPORT_EVERY_S = 30.0


def heals_at(graph_key: Optional[str]) -> Optional[bool]:
    """Does a toon standing in ``graph_key`` get its laff back?

    True for a playground, False for any other graph the bot knows it is in,
    None when the area is unknown or ungraphed.  Callers treat None as False:
    the answer costs one book reset, and the reset is what establishes the key.
    """
    if graph_key is None:
        return None
    return graph_key in HEALING_GRAPHS


class LaffWatch:
    """A throttled read of the overworld laff dial, for a bot standing still.

    The dial read is cheap but not free (~1 Hz is what ``laff_reader`` was
    calibrated for), and two callers want it while nothing is driving: this
    module's handler, and the live loop's parked-in-IDLE poll -- without which
    ``live_laff`` goes stale the moment the watchdog stops running (it only
    polls in DRIVING) and a healing toon looks forever as low as it was when it
    stopped.

    ``read`` returns the reading TAKEN THIS CALL, or None when it was throttled
    or the dial was unreadable -- an unreadable dial is not a low one.  The last
    good reading is kept on ``last_reading`` with the clock stamp
    ``last_reading_at``, which is how the loop picks the freshest of several
    laff sources.
    """

    def __init__(
        self,
        *,
        interval_s: float = 1.0,
        reader: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.interval_s = interval_s
        self._reader = reader
        self.last_reading: Any = None
        self.last_reading_at: Optional[float] = None
        self._attempted_at: Optional[float] = None

    def read(self, frame: Any, now: float) -> Any:
        if frame is None:
            return None
        if (
            self._attempted_at is not None
            and now - self._attempted_at < self.interval_s
        ):
            return None
        self._attempted_at = now
        if self._reader is None:
            from ttbot.perception.laff_reader import read_laff

            self._reader = read_laff
        reading = self._reader(frame)
        if getattr(reading, "current", None) is None:
            return None
        self.last_reading = reading
        self.last_reading_at = now
        return reading

    @property
    def current(self) -> Optional[int]:
        return getattr(self.last_reading, "current", None)


class LaffRecovery(BaseStateHandler):
    """``RECOVER_LAFF`` body: heal where healing happens, then resume the leg.

    One ``step`` per tick.  It returns BUSY (keys released) for as long as the
    toon is below ``resume_at``, DONE the moment a dial read clears it, and
    ESCALATE -- at most ``max_trips`` times per episode -- when the toon is not
    standing anywhere that will ever heal it.
    """

    def __init__(
        self,
        *,
        laff_floor: int = 10,
        resume_margin: int = DEFAULT_RESUME_MARGIN,
        heals_here: Optional[Callable[[], Optional[bool]]] = None,
        reader: Optional[Callable[[Any], Any]] = None,
        check_interval_s: float = 1.0,
        heal_timeout_s: float = DEFAULT_HEAL_TIMEOUT_S,
        max_trips: int = 1,
        budget_reset_after: float = BUDGET_RESET_AFTER_S,
        report_every_s: float = REPORT_EVERY_S,
        log: Callable[..., None] = print,
    ) -> None:
        self.laff_floor = laff_floor
        self.resume_margin = resume_margin
        self.heals_here = heals_here
        self.watch = LaffWatch(interval_s=check_interval_s, reader=reader)
        self.heal_timeout_s = heal_timeout_s
        self.max_trips = max_trips
        self.budget_reset_after = budget_reset_after
        self.report_every_s = report_every_s
        self.log = log
        # Trips spent driving the reset chain to reach a playground. Refilled
        # by a DONE (a real recovery) or by a long quiet gap -- never by being
        # re-entered, which is exactly the FM-34 loop.
        self.trips = 0
        self.target: Optional[int] = None
        self._entered_at: Optional[float] = None
        self._exited_at: Optional[float] = None
        self._entry_laff: Optional[int] = None
        self._reported_at: Optional[float] = None

    # ---- what the loop reads ----------------------------------------------

    @property
    def last_reading(self) -> Any:
        """The freshest dial reading, for the dashboard (see ``live_laff``)."""
        return self.watch.last_reading

    @property
    def last_reading_at(self) -> Optional[float]:
        return self.watch.last_reading_at

    # ---- lifecycle ---------------------------------------------------------

    def enter(self, snapshot: TickSnapshot) -> None:
        if (
            self._exited_at is not None
            and snapshot.now - self._exited_at >= self.budget_reset_after
        ):
            self.trips = 0
        self._entered_at = snapshot.now
        self._reported_at = None
        self._entry_laff = self.watch.current
        laff = "?" if self._entry_laff is None else str(self._entry_laff)
        plan = (
            "waiting here until it heals"
            if self._where() is True
            else "the toon does not heal here"
        )
        self.log(
            f"laff recovery: laff {laff} below {self.laff_floor} -- {plan}"
        )

    def exit(self, snapshot: TickSnapshot) -> None:
        self._exited_at = snapshot.now
        self._entered_at = None

    # ---- per-tick ----------------------------------------------------------

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        now = snapshot.now
        if self._entered_at is None:  # pragma: no cover - enter() always runs
            self._entered_at = now
        reading = self.watch.read(snapshot.frame, now)
        current = getattr(reading, "current", None)
        if current is not None:
            self._update_target(reading)
            if self.target is not None and current >= self.target:
                # Healed. The budget is refilled here and only here: this is
                # the one outcome that proves the episode is over.
                self.trips = 0
                return HandlerResult.done(
                    f"laff {current}/{self.target} -- resuming the task"
                )

        if self._may_travel() and (
            self._where() is not True
            or now - self._entered_at >= self.heal_timeout_s
        ):
            # Either the toon is demonstrably not in a playground, or it has
            # stood somewhere it believed was one for the whole timeout without
            # healing -- in both cases the belief is worth one book reset, which
            # both moves the toon to a playground and READS which one it is.
            self.trips += 1
            reason = (
                "the toon does not heal here"
                if self._where() is not True
                else f"no recovery in {self.heal_timeout_s:.0f}s"
            )
            return HandlerResult.escalate(
                f"{reason} -- returning to the playground to heal"
            )

        self._report(now)
        return HandlerResult.busy(
            release_keys=True, detail=self._describe()
        )

    # ---- helpers -----------------------------------------------------------

    def _where(self) -> Optional[bool]:
        """Is the toon somewhere it heals? True / False / None (unknown)."""
        if self.heals_here is None:
            return None
        try:
            return self.heals_here()
        except Exception:  # pragma: no cover - a dashboard-side lookup died
            return None

    def _may_travel(self) -> bool:
        return self.trips < self.max_trips

    def _update_target(self, reading: Any) -> None:
        """The laff to resume at: floor + margin, capped by the toon's max."""
        target = self.laff_floor + self.resume_margin
        maximum = getattr(reading, "maximum", None)
        if maximum is not None:
            target = min(target, int(maximum))
        self.target = target

    def _describe(self) -> str:
        current = self.watch.current
        return (
            f"HEALING {current if current is not None else '?'}"
            f"/{self.target if self.target is not None else '?'}"
        )

    def _report(self, now: float) -> None:
        if (
            self._reported_at is not None
            and now - self._reported_at < self.report_every_s
        ):
            return
        self._reported_at = now
        waited = now - (self._entered_at or now)
        self.log(
            f"laff recovery: {self._describe()} after {waited:.0f}s "
            "-- standing still (press STOP to take over)"
        )
