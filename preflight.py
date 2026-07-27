"""The START gate: is the toon fit to run this task, and what first?

Between "the user picked a task and pressed START" and "the mission runner
starts driving" sit two checks, both decided here:

  * **Laff floor** -- below ``laff_floor`` (default 10) the bot REFUSES to
    start.  This is a hard stop, not a detour: the same floor the LOW_LAFF
    watchdog uses to abort a run mid-flight, applied before the run begins.
  * **Gag stock** -- when `GagStock.sufficient` is False the task is not
    refused, it is *deferred*: the bot routes to the gag shop first, waits for
    the user to restock (indoor navigation and the shopkeeper are theirs for
    now), detects the exit back onto the street (`building_exit`, on the door
    blackout alone -- never on a coordinate lock, which cannot come back until
    the bot stops waiting and starts driving again), **re-reads the gag page**
    and only then continues to the task -- a still-short read sends it back to
    waiting.  `RestockTrip` is that whole detour as one pure state machine.
    Unknown stock (no reader wired) never blocks -- it is reported and the run
    proceeds.

:func:`evaluate` is pure: pose/stock/task in, a :class:`PreflightResult` out.
The live loop turns that verdict into either a refusal message on the dashboard
or a gag-shop-then-task plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# Verdicts.
GO = "GO"                    # start the task now
GAG_SHOP = "GAG_SHOP"        # restock first, then the task
REFUSE = "REFUSE"            # do not start at all

DEFAULT_LAFF_FLOOR = 10

# The building name a gag shop door carries in graphs.json.  The TTC playground
# graph does not have one yet -- until it is graphed, a GAG_SHOP verdict cannot
# be routed and degrades to a REFUSE with an explanatory reason (see
# :func:`plan_gag_shop`).
GAG_SHOP_BUILDING = "Gag Shop"


@dataclass
class PreflightResult:
    """What START should do.  ``verdict`` is GO / GAG_SHOP / REFUSE."""

    verdict: str
    reason: str = ""
    laff: Optional[int] = None
    gag_summary: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    @property
    def may_start(self) -> bool:
        return self.verdict in (GO, GAG_SHOP)

    @property
    def needs_gags(self) -> bool:
        return self.verdict == GAG_SHOP

    def describe(self) -> str:
        return self.reason or self.verdict


def evaluate(
    *,
    option: Any = None,
    laff: Any = None,
    gags: Any = None,
    laff_floor: int = DEFAULT_LAFF_FLOOR,
    require_gags: bool = True,
) -> PreflightResult:
    """Decide whether the selected task may start, and what must happen first.

    Checks run in refusal order -- an unrunnable task and a laff floor are both
    hard stops, and neither should be masked by a gag detour that would never
    have helped.
    """
    warnings: list[str] = []

    if option is None:
        return PreflightResult(REFUSE, "no task selected", warnings=warnings)
    if not getattr(option, "runnable", False):
        destination = getattr(option, "destination", None)
        reason = getattr(destination, "reason", "") or "task could not be resolved"
        return PreflightResult(REFUSE, f"task not runnable: {reason}",
                               warnings=warnings)

    current = getattr(laff, "current", None) if laff is not None else None
    if current is None:
        warnings.append("laff unreadable; starting without a laff check")
    elif current < laff_floor:
        return PreflightResult(
            REFUSE,
            f"laff {current} is below the floor of {laff_floor} - heal first",
            laff=current,
            warnings=warnings,
        )

    gag_summary = None
    if gags is None:
        warnings.append("gag stock unknown; starting without a gag check")
    else:
        describe = getattr(gags, "describe", None)
        gag_summary = describe() if callable(describe) else str(gags)
        if not require_gags and not getattr(gags, "sufficient", True):
            # The dashboard's Gags row still says LOW while --no-gag-check is
            # on, so a run that drives straight past a spent inventory looks
            # like a broken detour. Say which it is.
            warnings.append(
                f"gags are LOW ({gag_summary}) but the gag check is OFF "
                "(--no-gag-check): no gag-shop detour will be planned"
            )
        if require_gags and not getattr(gags, "sufficient", True):
            low = getattr(gags, "low_tracks", None) or []
            which = " and ".join(low) if low else "attack gags"
            return PreflightResult(
                GAG_SHOP,
                f"{which} spent ({gag_summary}) - restock first",
                laff=current,
                gag_summary=gag_summary,
                warnings=warnings,
            )

    return PreflightResult(
        GO, "ready", laff=current, gag_summary=gag_summary, warnings=warnings
    )


# ---------------------------------------------------------------------------
# Gag-shop routing
# ---------------------------------------------------------------------------

@dataclass
class GagShopPlan:
    """Where the gag shop is, so the runner can drive to its door."""

    available: bool
    graph_key: Optional[str] = None
    door_node: Any = None
    building: Optional[str] = None
    reason: str = ""


def plan_gag_shop(
    playground_graph: Optional[str],
    graph_path: Any,
    *,
    building: str = GAG_SHOP_BUILDING,
) -> GagShopPlan:
    """Find the gag shop door in the current playground graph.

    Returns ``available=False`` with a reason when the playground is unknown or
    the door has not been graphed yet -- the caller surfaces that on the
    dashboard rather than driving somewhere wrong.
    """
    if not playground_graph:
        return GagShopPlan(False, reason="current playground is unknown or ungraphed")
    try:
        from pathlib import Path

        from graph_io import find_building, load_graph

        graph = load_graph(Path(graph_path), playground_graph)
        node = find_building(graph, building)
    except Exception as exc:
        return GagShopPlan(False, reason=f"could not load graph: {exc!r}")
    if node is None:
        return GagShopPlan(
            False,
            graph_key=playground_graph,
            reason=(
                f"no {building!r} door in graph {playground_graph!r} - "
                "graph it in Graph Studio to enable restock trips"
            ),
        )
    return GagShopPlan(
        True, graph_key=playground_graph, door_node=node, building=building
    )


# ---------------------------------------------------------------------------
# Detecting the return from the shop
# ---------------------------------------------------------------------------

# The shop door and a task's building door are the same problem, so the watcher
# lives in its own module and both flows share it (see building_exit.py for why
# it counts blackouts and never looks at the coordinate lock).
from building_exit import (  # noqa: E402 - re-exported for the trip below
    ENTERING,
    EXITED,
    INSIDE,
    LEAVING,
    OUTSIDE,
    BuildingExitWatcher,
)

# Historic name, kept because the restock flow reads better with it.
ShopExitWatcher = BuildingExitWatcher


# ---------------------------------------------------------------------------
# The restock trip
# ---------------------------------------------------------------------------

# Trip phases.
DRIVING = "DRIVING"      # on the way to the shop door
AT_DOOR = "AT_DOOR"      # parked outside, waiting for the toon to come back out
CHECKING = "CHECKING"    # a fresh gag read is in flight
READY = "READY"          # stocked; the task may run


class RestockTrip:
    """The whole gag-shop detour: drive, wait outside, re-read, resume.

    Pure and clock-injected like the :class:`ShopExitWatcher` it owns; the loop
    supplies the arrival edge, the per-tick coordinate readiness and the gag
    read.  Two things it exists to get right:

    * **The exit watcher is armed only at the door.**  Fed from the moment START
      was pressed it counts the blackout of the tunnel a street-side toon takes
      back into the playground as the trip into the shop, and "confirms" an exit
      from a shop nobody ever entered, abandoning the detour mid-drive.
    * **Coming back out is not coming back stocked.**  The exit only earns a
      fresh gag read; :meth:`restocked` decides, and a still-short read sends
      the trip back to waiting rather than into fights it cannot finish.
    """

    def __init__(self, option: Any, plan: Any, *, confirm_s: float = 1.5) -> None:
        self.option = option
        self.plan = plan
        self.phase = DRIVING
        self.watcher = ShopExitWatcher(confirm_s=confirm_s)
        self.rounds = 0          # completed shop visits (i.e. gag re-reads)
        self.gags: Any = None

    @property
    def waiting(self) -> bool:
        """True while the bot is parked outside expecting the user."""
        return self.phase == AT_DOOR

    @property
    def gag_summary(self) -> str:
        describe = getattr(self.gags, "describe", None)
        return describe() if callable(describe) else "unknown"

    def arrive(self) -> None:
        """The runner reached the shop door -- start watching for the exit.

        Called on the tick the mission reaches DONE, which for a drive-through
        door leg is the first frame of the entry blackout: the watcher is armed
        mid-crossing so the shop interior is not mistaken for the street.
        """
        if self.phase == DRIVING:
            self.phase = AT_DOOR
            self.watcher.arm()

    def update(self, now: float, black_screen: bool) -> bool:
        """Feed one tick; True once the toon is back out and a re-read is due.

        Deliberately inert outside :data:`AT_DOOR`: the drive there ends in a
        tunnel blackout of its own, and that is not a shop visit.
        """
        if self.phase != AT_DOOR:
            return False
        if not self.watcher.update(now, black_screen):
            return False
        self.phase = CHECKING
        return True

    def wait_again(self) -> None:
        """Go back to watching the door, re-armed from OUTSIDE.

        Outside is the honest parity here: the previous crossing was confirmed,
        so the toon is on the street and the next blackout is the way back IN.
        Without the re-arm the watcher would still be holding EXITED and the
        book closing on this check would read as another visit.
        """
        self.watcher.reset()
        self.phase = AT_DOOR

    def restocked(self, gags: Any) -> bool:
        """Feed the post-exit gag read.  True = stocked, resume the task.

        Unknown stock (nothing could be read) does not block, exactly as
        :func:`evaluate` treats it: the trip has already been made and the user
        is standing right there to see the verdict.
        """
        self.gags = gags
        self.rounds += 1
        if gags is None or getattr(gags, "sufficient", True):
            self.phase = READY
            return True
        # Still short: back to the door, re-armed so the book closing on this
        # very check cannot read as another visit.
        self.wait_again()
        return False


# ---------------------------------------------------------------------------
# The per-tick decision the live loop applies
# ---------------------------------------------------------------------------

# Runner state names, duck-typed as literals (the same trick task_executor
# uses) so this module never imports the MissionRunner.
_IDLE = "IDLE"
_DONE = "DONE"

# What the loop should do about the trip this tick.
CONTINUE = "CONTINUE"    # nothing to do
ARRIVED = "ARRIVED"      # just parked at the shop -- announce it, once
RECHECK = "RECHECK"      # back outside -- start the gag re-read
CANCEL = "CANCEL"        # the trip is over (a reset or STOP ate it)
ABORT = "ABORT"          # the drive there failed -- park and say why


def restock_tick(
    trip: "RestockTrip",
    *,
    state: str,
    failure: Any = None,
    now: float = 0.0,
    black_screen: bool = False,
) -> str:
    """One tick of a live restock trip: runner state in, an action out.

    Pure, so the wiring that has bitten this feature twice is testable without
    the game.  Both bites were shapes this function fixes by construction:

    * ``DONE`` is TERMINAL -- the runner reports it on *every* tick the toon is
      parked at the shop, not just the arrival edge.  Chaining the arrival and
      the exit watcher as ``if DONE ... elif watcher`` swallowed every one of
      those ticks, so the exit was never watched for at all.
    * A trip's ``DONE`` is not the end of the run and its ``FAILED`` is not a
      dead bot: the caller must park on :data:`ABORT` rather than let the loop's
      terminal-state break exit the process.
    """
    if failure is not None:
        return ABORT
    if state == _IDLE:
        return CANCEL
    if state != _DONE:
        return CONTINUE                     # still driving there
    arriving = trip.phase == DRIVING
    trip.arrive()                           # no-op once AT_DOOR
    if trip.update(now, black_screen):
        return RECHECK
    return ARRIVED if arriving else CONTINUE
