"""Turn a resolved task destination into runnable MissionRunner legs.

:func:`build_task_mission` is the seam between wave-1 task resolution
(:mod:`task_resolver` -> :class:`~task_resolver.ResolvedDestination`) and the
wave-2 mission FSM (:mod:`navigate_mission`).  Given a resolvable destination
it produces a :class:`TaskMissionPlan`: the ``Mission`` (legs) the executor
loads into the runner, plus the metadata the executor needs to drive the task
to completion (door node for the visit-then-exit dance, defeat count + homing
spec for a cog hunt).

Routing is limited by what ``graphs.json`` holds: a street is supported when it
is graphed AND a graphed playground has a tunnel node labelled with its key.
That is read off the graphs (:func:`street_playgrounds`), not hand-listed, so
graphing a new street makes it routable with no code change here.  Every other
street is refused with a clear reason, surfaced on the dashboard.  The
playground approach is a single playground -> tunnel leg; with only ttc graphed
there is still no inter-playground router.

Leg shapes
----------
* **DOOR (VISIT)** -- ``[playground?, street -> door (drive-through)]``, a
  NON-cycling mission.  Driving through the door fires the black-screen zone
  transition, so the mission reaches DONE once the toon is inside the building;
  the executor then walks it back out (its own exit phase) to finish the visit.
  The door leg is drive-through, so the ``WrongInteriorDetector`` exempts it
  (its black screen is the intended entry, not an accident).

* **COG (DEFEAT_COG / RECOVER)** -- ``[playground?, shuttle-A, shuttle-B]``
  cycling over the street's two tunnel-adjacent waypoints (on Loopy Lane,
  exactly ``loopylane_shuttle``'s legs) with cog homing armed on every street
  leg.  The two tunnels are found by TYPE in the street's graph
  (:func:`shuttle_labels`) rather than by name -- streets were graphed at
  different times and label their tunnels differently.  A cog mission never
  ends on its own; the executor counts won battles and stops it once
  ``defeat_count`` is reached.

``start_on_street`` is decided by the executor (it tries to localize the toon
on the street graph first); when True the playground prefix leg is dropped.

Every approach leg that walks a toon OFF a street and back into its playground
(:func:`_return_leg`) is marked ``teleport_to``: the Shticker book's "Back to
Playground" button goes to the same place in one click, so the runner takes it
and only walks the street when no book-reset handler is registered.

Imports stay light: only :mod:`navigate_mission` (for the Leg/target/Mission
dataclasses) and :mod:`task_resolver` constants.  No cv2/torch/paddle.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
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

GRAPHS_JSON = tr.GRAPHS_JSON

# Playground graphs. A DOOR target on one of these (Toon HQ, and the gag shop
# once it is graphed) is reached WITHOUT a tunnel leg -- the toon is already
# standing in the playground, so the mission is the single door leg. Source of
# truth for the name->key mapping is book_reset.PLAYGROUND_GRAPHS; this is the
# set of its values, kept local so task_missions stays import-light.
PLAYGROUND_GRAPHS: frozenset[str] = frozenset({"ttc"})


def _load_graphs(graphs_path: Path | str) -> dict[str, Any]:
    """Raw graphs.json, or {} when it is missing/corrupt (-> nothing routable)."""
    try:
        return json.loads(Path(graphs_path).read_text())
    except (OSError, ValueError):
        return {}


def _tunnel_labels(entry: dict[str, Any]) -> list[str]:
    """Labels of every labelled ``tunnel`` node in one graphs.json entry."""
    return [
        node["label"]
        for node in entry.get("nodes", ())
        if node.get("type") == "tunnel" and node.get("label")
    ]


def street_playgrounds(graphs_path: Path | str = GRAPHS_JSON) -> dict[str, str]:
    """street key -> playground key, read off the graphed playgrounds.

    A playground graph labels each of its tunnel nodes with the graph key of the
    street behind it, so graphs.json already records which streets hang off a
    playground; graphing a new one makes it routable with no table to edit here.
    Needed in both directions: to pick the tunnel leg INTO a street, and to walk
    a toon standing on the WRONG street back out to the playground first.

    A tunnel to something not graphed (ttc's ``goofyspeedway``) is skipped -- an
    approach leg there could be planned but not driven.
    """
    graphs = _load_graphs(graphs_path)
    return {
        street: playground
        for playground in sorted(PLAYGROUND_GRAPHS)
        for street in _tunnel_labels(graphs.get(playground, {}))
        if street in graphs and street not in PLAYGROUND_GRAPHS
    }


def supported_streets(graphs_path: Path | str = GRAPHS_JSON) -> frozenset[str]:
    """Streets a mission can actually route to (graphed + a playground tunnel)."""
    return frozenset(street_playgrounds(graphs_path))


def shuttle_labels(
    street: str, graphs_path: Path | str = GRAPHS_JSON
) -> tuple[str, ...]:
    """``street``'s tunnel labels, the one back to its playground LAST.

    A cog patrol shuttles between the two ends of a street.  Every graphed
    street marks its ends with ``tunnel`` nodes, but the labels are per-street
    history -- ``mml-tunnel``/``ttc-tunnel`` on Loopy Lane, ``dd``/``ttc`` on
    Punchline Place, ``dg``/``ttc`` on Silly Street -- so they are read off the
    graph by node TYPE.  Hard-coding Loopy Lane's pair is what made a cog hunt
    on any other street die on ``Expected one node labelled "mml-tunnel"``.

    The playground tunnel sorts last because the approach leg drops the toon
    beside it: the first shuttle leg should then walk the length of the street.
    Ties break alphabetically, so the order is stable across runs.
    """
    graphs = _load_graphs(graphs_path)
    playground = _playground_of(street, graphs_path)
    home = {playground, f"{playground}-tunnel"} if playground else set()
    labels = _tunnel_labels(graphs.get(street, {}))
    labels.sort(key=lambda label: (label in home, label))
    return tuple(labels)


def _playground_of(
    graph: str | None, graphs_path: Path | str = GRAPHS_JSON
) -> str | None:
    """The playground graph ``graph`` belongs to (itself, if it IS one)."""
    if graph is None:
        return None
    if graph in PLAYGROUND_GRAPHS:
        return graph
    return street_playgrounds(graphs_path).get(graph)


# The playground approach leg, generalised from ``loopylane_loop``: drive from
# the playground into the target street's tunnel (avoidance off -- the
# playground has no cogs and toon nametags false-positive the detector).  The
# playground graph labels each tunnel node with the street's graph key, so the
# street key doubles as the label to steer at.
def _playground_leg(street: str, graphs_path: Path | str = GRAPHS_JSON) -> Leg:
    return Leg(_playground_of(street, graphs_path) or "ttc", LabelTarget(street),
               drive_through=True, avoidance=False)


def _return_leg(street: str, playground: str) -> Leg:
    """Get off ``street`` and back into its playground.

    Preferably by the Shticker book: ``teleport_to`` tells the runner that
    "Back to Playground" ends this leg, which is one click and a load screen
    instead of the whole length of a street -- past every cog and shop door on
    it -- to reach a tunnel that goes to the same place.  Anything the toon
    wants in the playground (a Toon HQ visit, the gag shop, the tunnel to a
    SIBLING street) is on the far side of this leg, so the walk is pure
    overhead.

    It remains a walkable leg, and is driven as one whenever no book-reset
    handler is registered (``--no-watchdogs``): the target is still the tunnel
    home.  The label is ambiguous by history -- Silly Street calls the tunnel
    ``ttc``, Loopy Lane ``ttc-tunnel`` -- so ask for either (AnyLabelTarget).
    Avoidance is on: this leg runs on a street, where cogs live.
    """
    return Leg(street, AnyLabelTarget((playground, f"{playground}-tunnel")),
               drive_through=True, avoidance=True, teleport_to=playground)


def home_target_for(spec: Any) -> HomeTarget:
    """Turn a :class:`task_resolver.CogSpec` into an armable homing spec.

    The vocabulary translation -- card word to classifier name, and the FM-14
    bug it fixes -- lives in :func:`task_resolver.homing_spec`; this is the
    mission-layer wrapper that carries ``min_level`` and ``count`` along with
    it.  The level floor is applied LENIENTLY by the avoider (an unread level
    does not reject a match); see ``CogAvoider.set_home_target``.
    """
    label, names = tr.homing_spec(
        getattr(spec, "name", None), getattr(spec, "dept", None)
    )
    return HomeTarget(
        name=label,
        min_level=getattr(spec, "min_level", None),
        count=getattr(spec, "count", None),
        names=names,
    )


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
    # Does reaching ``defeat_count`` MEAN anything?  A WANTED card prints its
    # requirement ("6 Bloodsuckers") and the tally is real evidence.  A RECOVER
    # card prints no count at all -- the item drops at random -- so the count
    # falls back to 1 purely to trigger a book check after every won fight, and
    # only the book may end the hunt.  The executor reads this to decide whether
    # an unusable read can be resolved by trusting its own count.
    count_known: bool = True


def _prefix(
    street: str, start_on_street: bool, current_graph: str | None = None,
    graphs_path: Path | str = GRAPHS_JSON,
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
        return () if start_on_street else (_playground_leg(street, graphs_path),)
    if current_graph == street:
        return ()                                   # already there
    playground = _playground_of(street, graphs_path)
    if current_graph == playground:
        return (_playground_leg(street, graphs_path),)   # in the playground
    home = _playground_of(current_graph, graphs_path)
    if home is None:
        # An ungraphed / unknown area: no way to route out of it, so assume the
        # playground (the pre-existing behaviour) rather than refuse outright.
        return (_playground_leg(street, graphs_path),)
    if home != playground:
        raise UnsupportedTaskError(
            f"toon is in {home} but the task is in {playground}"
            " (no route between playgrounds yet)"
        )
    return (_return_leg(current_graph, home), _playground_leg(street, graphs_path))


def build_task_mission(
    dest: "tr.ResolvedDestination", *, start_on_street: bool = False,
    current_graph: str | None = None,
    graphs_path: Path | str = GRAPHS_JSON,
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
        # A toon out on a street still has to get back into the playground
        # before a playground door leg means anything -- by the book where it
        # can (see _return_leg), on foot otherwise.
        approach: tuple[Leg, ...] = ()
        if current_graph is not None and current_graph != street:
            if _playground_of(current_graph, graphs_path) == street:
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

    if street not in supported_streets(graphs_path):
        where = dest.street_name or street or "that street"
        raise UnsupportedTaskError(f"no mission route to {where} (not graphed yet)")
    prefix = _prefix(street, start_on_street, current_graph, graphs_path)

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
        # The patrol shuttles between the street's own two tunnel ends, whatever
        # this particular street calls them; a one-tunnel street is a dead end.
        shuttle = shuttle_labels(street, graphs_path)
        if len(shuttle) < 2:
            where = dest.street_name or street
            raise UnsupportedTaskError(
                f"no cog patrol route on {where}"
                f" (a patrol needs two tunnels, its graph labels {len(shuttle)})"
            )
        spec = dest.cog_spec
        home = home_target_for(spec)
        wanted = getattr(spec, "count", None)
        count = wanted or 1
        legs = prefix + tuple(
            Leg(street, AdjacentTarget(label), avoidance=True, home_target=home)
            for label in shuttle[:2]
        )
        mission = Mission(
            # Named for what the CARD asked for, not for the armed spec: a
            # generic hunt arms "any" but reads better in the log as the word
            # the task used.
            name=f"task-cog-{getattr(spec, 'name', None) or dest.playground or 'cogs'}",
            legs=legs,
            cycle_from=len(prefix),   # cycle over the two shuttle legs
        )
        return TaskMissionPlan(
            kind="COG",
            mission=mission,
            describe=dest.describe(),
            defeat_count=int(count),
            home_target=home,
            count_known=wanted is not None,
        )

    raise UnsupportedTaskError(
        f"target kind '{dest.target_kind}' has no executable mission"
    )
