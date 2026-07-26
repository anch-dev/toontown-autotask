"""Turn a resolved task destination into runnable MissionRunner legs.

:func:`build_task_mission` is the seam between wave-1 task resolution
(:mod:`task_resolver` -> :class:`~task_resolver.ResolvedDestination`) and the
wave-2 mission FSM (:mod:`navigate_mission`).  Given a resolvable destination
it produces a :class:`TaskMissionPlan`: the ``Mission`` (legs) the executor
loads into the runner, plus the metadata the executor needs to drive the task
to completion (door node for the visit-then-exit dance, defeat count + homing
spec for a cog hunt).

Routing is limited by what ``graphs.json`` holds: a street is supported when it
is graphed AND the ttc playground graph has a tunnel node labelled with its key
(``loopylane``, ``sillystreet`` today).  Every other street is refused with a
clear reason, surfaced on the dashboard.  The playground approach is a single
ttc -> tunnel leg; there is still no general (non-ttc) playground router.

Leg shapes
----------
* **DOOR (VISIT)** -- ``[playground?, street -> door (drive-through)]``, a
  NON-cycling mission.  Driving through the door fires the black-screen zone
  transition, so the mission reaches DONE once the toon is inside the building;
  the executor then walks it back out (its own exit phase) to finish the visit.
  The door leg is drive-through, so the ``WrongInteriorDetector`` exempts it
  (its black screen is the intended entry, not an accident).

* **COG (DEFEAT_COG / RECOVER)** -- ``[playground?, shuttle-A, shuttle-B]``
  cycling over the two tunnel-adjacent waypoints (exactly
  ``loopylane_shuttle``'s legs) with cog homing armed on every street leg.  A
  cog mission never ends on its own; the executor counts won battles and stops
  it once ``defeat_count`` is reached.

``start_on_street`` is decided by the executor (it tries to localize the toon
on the street graph first); when True the playground prefix leg is dropped.

Imports stay light: only :mod:`navigate_mission` (for the Leg/target/Mission
dataclasses) and :mod:`task_resolver` constants.  No cv2/torch/paddle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from navigate_mission import (
    AdjacentTarget,
    AnyLabelTarget,
    HomeTarget,
    LabelTarget,
    Leg,
    Mission,
    NodeTarget,
)
import task_resolver as tr


# Streets we can actually route to: graphed, AND reachable by a tunnel node the
# playground graph labels with the street key (see _playground_leg).
SUPPORTED_STREETS: frozenset[str] = frozenset({"loopylane", "sillystreet"})

# Cog hunts shuttle between the two tunnel-adjacent waypoints below, so they
# only work on a street that HAS two tunnels. Silly Street has one (back to
# ttc), so it can be visited but not patrolled.
COG_STREETS: frozenset[str] = frozenset({"loopylane"})

# Playground graphs. A DOOR target on one of these (Toon HQ, and the gag shop
# once it is graphed) is reached WITHOUT a tunnel leg -- the toon is already
# standing in the playground, so the mission is the single door leg. Source of
# truth for the name->key mapping is book_reset.PLAYGROUND_GRAPHS; this is the
# set of its values, kept local so task_missions stays import-light.
PLAYGROUND_GRAPHS: frozenset[str] = frozenset({"ttc"})

# The playground each graphed street hangs off, as graphs.json keys.  Needed in
# both directions: to pick the tunnel leg INTO a street, and to walk a toon that
# is standing on the WRONG street back out to the playground first.
STREET_PLAYGROUND: dict[str, str] = {
    "loopylane": "ttc",
    "sillystreet": "ttc",
    "punchlineplace": "ttc",
}


def _playground_of(graph: str | None) -> str | None:
    """The playground graph ``graph`` belongs to (itself, if it IS one)."""
    if graph is None:
        return None
    if graph in PLAYGROUND_GRAPHS:
        return graph
    return STREET_PLAYGROUND.get(graph)


# The playground approach leg, generalised from ``loopylane_loop``: drive from
# the playground into the target street's tunnel (avoidance off -- the
# playground has no cogs and toon nametags false-positive the detector).  The
# ttc graph labels each tunnel node with the street's graph key, so the street
# key doubles as the label to steer at.
def _playground_leg(street: str) -> Leg:
    return Leg(_playground_of(street) or "ttc", LabelTarget(street),
               drive_through=True, avoidance=False)


def _return_leg(street: str, playground: str) -> Leg:
    """Walk off ``street`` back into its playground through the tunnel.

    The label is ambiguous by history -- Silly Street calls the tunnel ``ttc``,
    Loopy Lane ``ttc-tunnel`` -- so ask for either (AnyLabelTarget).  Avoidance
    is on: this leg runs on a street, where cogs live.
    """
    return Leg(street, AnyLabelTarget((playground, f"{playground}-tunnel")),
               drive_through=True, avoidance=True)


# The two street shuttle waypoints (beside the tunnels), same as
# ``loopylane_shuttle``.
_SHUTTLE_A = "mml-tunnel"
_SHUTTLE_B = "ttc-tunnel"


class UnsupportedTaskError(ValueError):
    """A resolved destination that cannot be turned into a mission.

    Carries a human-readable reason (``str(err)``) the executor surfaces on the
    dashboard and never acks the task for.
    """


@dataclass
class TaskMissionPlan:
    """A task translated into a mission plus the executor's completion data."""

    kind: str                       # "VISIT" | "COG"
    mission: Mission
    describe: str = ""              # ResolvedDestination.describe() for status
    # DOOR / VISIT
    door_node: Any = None
    building: str | None = None
    # COG
    defeat_count: int | None = None
    home_target: HomeTarget | None = None


def _prefix(
    street: str, start_on_street: bool, current_graph: str | None = None
) -> tuple[Leg, ...]:
    """The legs that get the toon from where it IS onto ``street``'s graph.

    ``current_graph`` is where the bot believes the toon is standing (a
    graphs.json key -- ``CurrentArea.graph_key``).  When it is known the prefix
    is derived from it and ``start_on_street`` is ignored; when it is None the
    old ``start_on_street`` guess stands.

    Four cases, and the third is the one this exists for: a toon on a SIBLING
    street (on Silly Street with a Loopy Lane cog task) used to get the bare
    playground leg, which planned ttc-graph routes against Silly Street
    coordinates and drove off the graph.  It now walks back out the tunnel
    first, so every leg runs in the coordinate frame it was planned in.
    """
    if current_graph is None:
        return () if start_on_street else (_playground_leg(street),)
    if current_graph == street:
        return ()                                   # already there
    playground = _playground_of(street)
    if current_graph == playground:
        return (_playground_leg(street),)           # in the playground
    home = _playground_of(current_graph)
    if home is None:
        # An ungraphed / unknown area: no way to route out of it, so assume the
        # playground (the pre-existing behaviour) rather than refuse outright.
        return (_playground_leg(street),)
    if home != playground:
        raise UnsupportedTaskError(
            f"toon is in {home} but the task is in {playground}"
            " (no route between playgrounds yet)"
        )
    return (_return_leg(current_graph, home), _playground_leg(street))


def build_task_mission(
    dest: "tr.ResolvedDestination", *, start_on_street: bool = False,
    current_graph: str | None = None,
) -> TaskMissionPlan:
    """Build a :class:`TaskMissionPlan` from a resolved destination.

    ``current_graph`` (graphs.json key) is where the toon is standing now; when
    given it decides the approach legs outright (see :func:`_prefix`) and
    ``start_on_street`` is ignored.

    Raises :class:`UnsupportedTaskError` (with a dashboard-ready reason) when
    the destination is unresolvable, on an ungraphed/unsupported street, or of
    a target kind that has no executable mission shape.
    """
    if not getattr(dest, "resolvable", False):
        raise UnsupportedTaskError(dest.reason or "task could not be resolved")
    street = dest.street

    # A door in the playground itself (Toon HQ, later the gag shop): the toon is
    # already in that coordinate frame, so there is no tunnel to take and no
    # playground approach leg -- just drive to the door.
    if dest.target_kind == tr.DOOR and street in PLAYGROUND_GRAPHS:
        if dest.door_node is None:
            raise UnsupportedTaskError("door task resolved without a door node")
        # A toon out on a street still has to walk back in through the tunnel
        # before a playground door leg means anything.
        approach: tuple[Leg, ...] = ()
        if current_graph is not None and current_graph != street:
            if _playground_of(current_graph) == street:
                approach = (_return_leg(current_graph, street),)
        mission = Mission(
            name=f"task-visit-{dest.door_node}",
            legs=approach + (
                Leg(
                    street,
                    NodeTarget(dest.door_node, dest.building or ""),
                    drive_through=True,
                    # Playgrounds have no cogs, and toon nametags false-positive
                    # the detector (same reasoning as _PLAYGROUND_LEG).
                    avoidance=False,
                ),
            ),
            cycle_from=None,
        )
        return TaskMissionPlan(
            kind="VISIT",
            mission=mission,
            describe=dest.describe(),
            door_node=dest.door_node,
            building=dest.building,
        )

    if street not in SUPPORTED_STREETS:
        where = dest.street_name or street or "that street"
        raise UnsupportedTaskError(f"no mission route to {where} (not graphed yet)")
    prefix = _prefix(street, start_on_street, current_graph)

    if dest.target_kind == tr.DOOR:
        if dest.door_node is None:
            raise UnsupportedTaskError("visit task resolved without a door node")
        door_leg = Leg(
            street,
            NodeTarget(dest.door_node, dest.building or ""),
            drive_through=True,
            avoidance=True,
        )
        mission = Mission(
            name=f"task-visit-{dest.door_node}",
            legs=prefix + (door_leg,),
            cycle_from=None,
        )
        return TaskMissionPlan(
            kind="VISIT",
            mission=mission,
            describe=dest.describe(),
            door_node=dest.door_node,
            building=dest.building,
        )

    if dest.target_kind == tr.COG:
        if street not in COG_STREETS:
            where = dest.street_name or street
            raise UnsupportedTaskError(
                f"no cog patrol route on {where} (it has only one tunnel)"
            )
        spec = dest.cog_spec
        home = HomeTarget(
            name=getattr(spec, "name", None),
            min_level=getattr(spec, "min_level", None),
            count=getattr(spec, "count", None),
        )
        count = getattr(spec, "count", None) or 1
        legs = prefix + (
            Leg(street, AdjacentTarget(_SHUTTLE_A), avoidance=True, home_target=home),
            Leg(street, AdjacentTarget(_SHUTTLE_B), avoidance=True, home_target=home),
        )
        mission = Mission(
            name=f"task-cog-{home.name or dest.playground or 'cogs'}",
            legs=legs,
            cycle_from=len(prefix),   # cycle over the two shuttle legs
        )
        return TaskMissionPlan(
            kind="COG",
            mission=mission,
            describe=dest.describe(),
            defeat_count=int(count),
            home_target=home,
        )

    raise UnsupportedTaskError(
        f"target kind '{dest.target_kind}' has no executable mission"
    )
