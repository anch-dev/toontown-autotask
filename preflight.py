"""The START gate: is the toon fit to run this task, and what first?

Between "the user picked a task and pressed START" and "the mission runner
starts driving" sit two checks, both decided here:

  * **Laff floor** -- below ``laff_floor`` (default 10) the bot REFUSES to
    start.  This is a hard stop, not a detour: the same floor the LOW_LAFF
    watchdog uses to abort a run mid-flight, applied before the run begins.
  * **Gag stock** -- when `GagStock.sufficient` is False the task is not
    refused, it is *deferred*: the bot routes to the gag shop first, waits for
    the user to restock (indoor navigation and the shopkeeper are theirs for
    now), detects the exit back onto the street, and then continues to the
    task.  Unknown stock (no reader wired) never blocks -- it is reported and
    the run proceeds.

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

class ShopExitWatcher:
    """Spot the toon coming back OUT of a shop onto the street.

    The bot walks in, the user buys gags, and the bot must notice the exit on
    its own.  Entering a building blacks the screen and kills the F1 panel;
    coming back out does the same in reverse.  So the exit signal is: coordinates
    were lost (we are inside), and then a **stable** coordinate lock returns for
    ``confirm_s`` -- stability matters because the lock flickers during the
    door transition itself.

    Pure and clock-injected: feed it ``(now, coordinates_ready)`` per tick.
    """

    def __init__(self, *, confirm_s: float = 1.5) -> None:
        self.confirm_s = confirm_s
        self._was_inside = False
        self._locked_since: Optional[float] = None
        self.exited = False

    def reset(self) -> None:
        self._was_inside = False
        self._locked_since = None
        self.exited = False

    def update(self, now: float, coordinates_ready: bool) -> bool:
        """Feed one tick; returns True once the exit is confirmed."""
        if self.exited:
            return True
        if not coordinates_ready:
            # Inside the shop (or mid-transition): arm, and drop any partial
            # lock so a flicker cannot be mistaken for the exit.
            self._was_inside = True
            self._locked_since = None
            return False
        if not self._was_inside:
            # Never went in yet -- a lock now is just the street outside.
            return False
        if self._locked_since is None:
            self._locked_since = now
        if now - self._locked_since >= self.confirm_s:
            self.exited = True
        return self.exited
