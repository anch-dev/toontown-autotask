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
  NON-cycling mission that ends on the DOORMAT.  Driving through the door fires
  the black-screen zone transition and the mission reaches DONE on its first
  frame; the door leg is drive-through, so the ``WrongInteriorDetector`` exempts
  it (its black screen is the intended entry, not an accident).

  The target is a :class:`~navigate_mission.DoorTarget`, which carries the
  graph node when the hand graph has one AND the extracted approach point when
  ``data/world/`` does, and resolves to the NODE in preference -- so a door
  both sources know is driven exactly as it always was.  A door only the
  extracted world knows (Toontown Central's Library and its neighbours, which
  the playground graph never recorded) is driven to its point instead, and
  carries no interior spawn table, so the visit stops on the doormat and the
  indoor half is the user's.

  **The indoor half is two more missions, built later, not legs on this one.**
  Which interior the toon walked into cannot be known when the visit is
  planned: a street's buildings share a handful of layouts rather than having
  one graph each, so the door cannot name what is behind it and the answer
  comes from the toon's first pose inside (``indoor_visit.match_interior``,
  against the spawn table this plan carries in ``interiors``).  Once it is
  known, :func:`build_approach_mission` walks to the NPC and
  :func:`build_exit_mission` walks back out -- and they stay separate because
  the toon has to WAIT at the NPC for as long as the user needs, which no leg
  can express.  A door with no graphed interior at all carries an empty table,
  the mission simply ends on the doormat, and the user does the indoor half as
  the bot always did.

  Interior legs run with ``avoidance=False`` -- there are no cogs indoors and
  NPC/toon nametags false-positive the detector, the same reasoning as the
  playground legs -- and a tightened ``arrival_radius``, because the graphed
  rooms are 19-40 units deep and the street default would stop the toon well
  short of the counter.

* **COG (DEFEAT_COG / RECOVER)** -- ``[playground?, shuttle-A, shuttle-B]``
  cycling over the street's two tunnel-adjacent waypoints (on Loopy Lane,
  exactly ``loopylane_shuttle``'s legs) with cog homing armed on every street
  leg.  The two tunnels are found by TYPE in the street's graph
  (:func:`shuttle_labels`) rather than by name -- streets were graphed at
  different times and label their tunnels differently.  A cog mission never
  ends on its own; the executor counts won battles and stops it once
  ``defeat_count`` is reached.

* **DOCK (RECOVER_ACTIVITY / Fishing)** -- ``[return-to-playground?, dock]``, a
  non-cycling mission that ends STANDING ON the dock, where the fishing UI
  appears by itself.  Everything after that is the executor's FISHING phase
  driving :mod:`fishing_session`, plus two more missions built here on demand
  (:func:`build_dock_mission` / :func:`build_fisherman_mission`) -- the walk to
  the fisherman when a bucket is full, and the walk back when the book says
  the item still has not dropped.  Same shape as the indoor half of a visit,
  and for the same reason: the toon has to WAIT in each place for as long as
  it takes, which no leg can express.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ttbot.navigation.graph_io import (
    INTERIOR_EXIT_LABEL,
    INTERIOR_NPC_LABEL,
    interior_candidates,
    interior_problems,
)
from ttbot.mission.navigate_mission import (
    AdjacentTarget,
    AnyLabelTarget,
    DoorTarget,
    HomeTarget,
    LabelTarget,
    Leg,
    Mission,
    NodeTarget,
)
from ttbot.tasks import task_resolver as tr
GRAPHS_JSON = tr.GRAPHS_JSON

# Playground graphs. A DOOR target on one of these (Toon HQ, and the gag shop
# once it is graphed) is reached WITHOUT a tunnel leg -- the toon is already
# standing in the playground, so the mission is the single door leg. Source of
# truth for the name->key mapping is book_reset.PLAYGROUND_GRAPHS; this is the
# set of its values, kept local so task_missions stays import-light.
PLAYGROUND_GRAPHS: frozenset[str] = frozenset({"ttc"})

# How close an indoor leg must get before it calls itself arrived. PathFollower
# defaults to 7.0, which is calibrated for streets; the graphed interiors are
# 19-21 units from doormat to NPC, so 7 leaves the toon a third of the room
# away from the shopkeeper the leg exists to stand in front of.
INTERIOR_ARRIVAL_RADIUS = 2.5

# The same problem outdoors, and the same answer. A fishing dock and the
# fisherman beside it are "stand exactly HERE" targets rather than street
# waypoints: the fishing UI only appears with the toon on the boards, and the
# fisherman's sell panel only opens with the toon up against him, so the street
# default of 7.0 would park the toon near both and get neither.
#
# NOW MEASURED (2026-08-04, FM-54), and the borrowed 2.5 was too loose in a way
# that distance alone does not show. An arrival radius is a DISC, and only part
# of this one is boards: over two live runs the toon fished from exactly
# (-77.52, 46.98) for 948 and 7761 consecutive ticks, while the run that never
# fished sat 1.10 units the OTHER side of the node -- closer to it, and on
# grass. So `ttc:16` was re-graphed onto the fished-from spot, and the radius
# tightened to hold the disc inside the boards: the good pose is now 0.0 from
# the node and the grass pose 2.25, so this separates them with room either
# way. A dock the toon cannot reach (another toon standing on it) now fails to
# ARRIVE, honestly, instead of arriving somewhere that will not fish.
STAND_ARRIVAL_RADIUS = 1.25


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


# ---------------------------------------------------------------------------
# Indoors
# ---------------------------------------------------------------------------

def interior_candidates_for_door(
    street: str, door_node: Any, graphs_path: Path | str = GRAPHS_JSON
) -> dict[str, tuple[float, float]]:
    """Which interiors this door could lead to: ``{graph key: spawn point}``.

    A thin wrapper over :func:`graph_io.interior_candidates` so the mission
    layer names the question it is asking.  Empty means "no indoor navigation
    for this door" and the visit parks for the user, exactly as it did before
    interiors were graphed.
    """
    if door_node is None:
        return {}
    return interior_candidates(Path(graphs_path), street, door_node)


def interior_problems_for(entry: dict[str, Any]) -> list[str]:
    """Re-export of :func:`graph_io.interior_problems` for callers here.

    Kept so "is this graph drivable as an interior, and if not why" has one
    answer, reachable from the mission layer without a second import.
    """
    return interior_problems(entry)


def build_approach_mission(interior: str) -> Mission:
    """Walk from the doormat to the NPC, inside ``interior``.

    A mission of its own rather than a leg appended to the visit, because
    WHICH interior this is cannot be known when the visit is planned: a
    street's buildings share a handful of layouts, so the graph is chosen from
    the toon's first indoor pose (``indoor_visit.match_interior``) and the
    mission is built here, at that moment.

    Not drive-through: the NPC is a place to STAND, not a door to cross, so the
    leg ends by arriving and the mission goes DONE with the toon in front of
    whoever it came to see.
    """
    return Mission(
        name=f"interior-npc-{interior}",
        legs=(
            Leg(
                interior,
                LabelTarget(INTERIOR_NPC_LABEL),
                drive_through=False,
                avoidance=False,
                arrival_radius=INTERIOR_ARRIVAL_RADIUS,
            ),
        ),
        cycle_from=None,
    )


def build_exit_mission(interior: str) -> Mission:
    """The walk back out: doormat, then through the door.

    Separate from the approach for the same reason the approach is separate
    from the visit, plus one of its own: the toon must WAIT at the NPC for as
    long as the user needs, and a leg cannot wait -- it would drive straight
    from the counter to the door.  The caller loads this once
    :class:`indoor_visit.IndoorVisit` says the conversation is over.

    Drive-through, so the runner holds forward into the door and the mission
    reaches DONE on the first frame of the exit blackout -- the same shape as
    the door leg that brought the toon in, and what the exit watcher counts.
    """
    return Mission(
        name=f"interior-exit-{interior}",
        legs=(
            Leg(
                interior,
                LabelTarget(INTERIOR_EXIT_LABEL),
                drive_through=True,
                avoidance=False,
            ),
        ),
        cycle_from=None,
    )


# ---------------------------------------------------------------------------
# Fishing
# ---------------------------------------------------------------------------

def _door_target(dest: "tr.ResolvedDestination") -> DoorTarget:
    """The resolved door as a leg target.

    Carries the graph node when the hand graph has one AND the extracted
    approach point when the world does, and :meth:`DoorTarget.resolve` prefers
    the node -- so a door both sources know is driven byte-for-byte as it was,
    and only a door the graph never recorded (the Toontown Central Library and
    its neighbours) is driven off the point.
    """
    return DoorTarget(
        building=dest.building or "",
        node=dest.door_node,
        point=tuple(dest.door_point) if dest.door_point else None,
    )


def _no_door(dest: "tr.ResolvedDestination", what: str) -> None:
    """Refuse a door task that resolved to nowhere to stand."""
    if dest.door_node is None and not dest.door_point:
        raise UnsupportedTaskError(
            f"{what} resolved without a door node or an extracted approach point")


def _stand_leg(playground: str, node: Any, what: str) -> Leg:
    """Walk to a node in a playground and STOP on it.

    Not drive-through: a dock and a fisherman are places to stand, not doors to
    cross, so the leg ends by arriving and the mission goes DONE with the toon
    on the spot.  Avoidance off for the playground's usual reason -- no cogs
    live here and toon nametags false-positive the detector -- and the tight
    arrival radius because both targets only work at contact range
    (:data:`STAND_ARRIVAL_RADIUS`).
    """
    return Leg(
        playground,
        NodeTarget(node, what),
        drive_through=False,
        avoidance=False,
        arrival_radius=STAND_ARRIVAL_RADIUS,
    )


def build_dock_mission(playground: str, dock_node: Any) -> Mission:
    """Walk (back) to the fishing dock.

    Built on its own as well as being the tail of the task's first mission,
    because a fishing task is a LOOP: fish a bucket, sell it, ask the book, and
    if the item has not dropped yet walk back out and do it again.  The
    executor loads this for every lap after the first, exactly as the indoor
    half loads :func:`build_approach_mission` each time it needs it.
    """
    return Mission(
        name=f"fishing-dock-{dock_node}",
        legs=(_stand_leg(playground, dock_node, "the fishing dock"),),
        cycle_from=None,
    )


def build_fisherman_mission(playground: str, fisherman_node: Any) -> Mission:
    """Walk from the dock to the fisherman, to sell the bucket.

    Separate from the dock mission for :func:`build_exit_mission`'s reason: the
    toon has to STAY on the dock for as long as it takes to fill a bucket, and
    a leg cannot wait -- it would walk straight from the boards to the NPC.
    """
    return Mission(
        name=f"fishing-fisherman-{fisherman_node}",
        legs=(_stand_leg(playground, fisherman_node, "the fisherman"),),
        cycle_from=None,
    )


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

    kind: str                       # "VISIT" | "COG" | "FISH"
    mission: Mission
    describe: str = ""              # ResolvedDestination.describe() for status
    # DOOR / VISIT
    door_node: Any = None
    building: str | None = None
    # DOCK / FISH. The graph everything in a fishing trip happens in, plus the
    # two nodes the loop shuttles between: the executor loads
    # `build_fisherman_mission` when a bucket is full and `build_dock_mission`
    # when the book says the item still has not dropped.
    playground_graph: str | None = None
    dock_node: Any = None
    fisherman_node: Any = None
    # Which interiors this door could lead to, ``{graph key: spawn point}``.
    # NOT a decision: a street's buildings share a handful of layouts, so which
    # one the toon walked into is settled indoors, from its first pose
    # (``indoor_visit.match_interior``). Empty means the mission stops on the
    # doormat and the indoor half is the user's, as before interiors existed.
    interiors: dict[str, tuple[float, float]] = field(default_factory=dict)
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


def _refuse_unverified_cast() -> None:
    """Refuse a fishing task while input is POSTED.

    The cast is the only DRAG in the bot and it is the one thing posted input
    cannot do.  Measured live 2026-08-06, in order:

      * posted moves with the real cursor parked away -- the game's pointer
        never moves, so the drag collapses to a press and a release at one
        point: a click on Cast, no pull, no cast.
      * posted moves with the BUTTON HELD -- the same 0.000 no-op.  (A posted
        BUTTON always lands, because Panda3D takes its position from that
        message's own lParam; a posted MOVE never does unless the physical
        cursor is inside the client area.)
      * the real cursor borrowed with ``SetCursorPos`` plus posted buttons --
        the mouse visibly travels to the Cast button and no click lands.
      * the drag routed to the real device (pyautogui) while the rest of the
        run stays posted -- still no cast.

    **And it is background-specific, confirmed**: the identical task under
    ``--input-backend foreground`` casts and fishes normally.  So this is a
    real limitation of posted input rather than a cast that never worked --
    which is what an earlier version of this docstring wrongly left open.

    The mechanism behind the last case is NOT established: the drag verbs
    already go to the device and the key-quiet window already holds the F1
    refresh back across the gesture, so why a device drag inside an otherwise
    posted run still fails is open.  Do not guess at it -- watch the screen,
    which is the only thing that has settled any of this.

    Refusing beats driving: the toon otherwise walks to the pond, casts twelve
    times at nothing and walks back, which reads as a working feature.
    """
    from ttbot.input import backends as input_backends

    if input_backends.current().needs_foreground:
        return
    raise UnsupportedTaskError(
        "fishing needs --input-backend foreground: the cast drag does not "
        "land under posted input, and does under foreground (measured "
        "2026-08-06; see ttbot/input/posted_input.py)"
    )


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
    if dest.target_kind == tr.DOCK:
        _refuse_unverified_cast()
    street = dest.street

    # A door in the playground itself (Toon HQ, later the gag shop): the toon is
    # already in that coordinate frame, so there is no tunnel to take and no
    # playground approach leg -- just drive to the door.
    if dest.target_kind == tr.DOOR and street in PLAYGROUND_GRAPHS:
        _no_door(dest, "door task")
        # A toon out on a street still has to get back into the playground
        # before a playground door leg means anything -- by the book where it
        # can (see _return_leg), on foot otherwise.
        approach: tuple[Leg, ...] = ()
        if current_graph is not None and current_graph != street:
            if _playground_of(current_graph, graphs_path) == street:
                approach = (_return_leg(current_graph, street),)
        mission = Mission(
            name=f"task-visit-{dest.door_node or dest.building}",
            legs=approach + (
                Leg(
                    street,
                    _door_target(dest),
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
            interiors=interior_candidates_for_door(
                street, dest.door_node, graphs_path
            ),
        )

    # A fishing dock is always in a playground, so like a playground DOOR it
    # needs no tunnel leg -- only the walk back IN when the toon is out on a
    # street, which the book teleport does in one click (_return_leg).
    if dest.target_kind == tr.DOCK:
        if dest.dock_node is None or dest.fisherman_node is None:
            raise UnsupportedTaskError(
                "fishing task resolved without a dock and a fisherman node"
            )
        approach: tuple[Leg, ...] = ()
        if current_graph is not None and current_graph != street:
            if _playground_of(current_graph, graphs_path) == street:
                approach = (_return_leg(current_graph, street),)
        mission = Mission(
            name=f"task-fish-{dest.dock_node}",
            legs=approach + (
                _stand_leg(street, dest.dock_node, "the fishing dock"),
            ),
            cycle_from=None,
        )
        return TaskMissionPlan(
            kind="FISH",
            mission=mission,
            describe=dest.describe(),
            playground_graph=street,
            dock_node=dest.dock_node,
            fisherman_node=dest.fisherman_node,
            # A fishing card prints "N of M", but the M is items and the bot
            # cannot count them: what drops is random and the bucket holds
            # fish, not task items. So the tally is not evidence and only the
            # BOOK may end the hunt -- the same rule a RECOVER cog hunt runs
            # under, reached from the other side.
            count_known=False,
        )

    if street not in supported_streets(graphs_path):
        where = dest.street_name or street or "that street"
        raise UnsupportedTaskError(f"no mission route to {where} (not graphed yet)")
    prefix = _prefix(street, start_on_street, current_graph, graphs_path)

    if dest.target_kind == tr.DOOR:
        _no_door(dest, "visit task")
        door_leg = Leg(
            street,
            _door_target(dest),
            drive_through=True,
            avoidance=True,
        )
        mission = Mission(
            name=f"task-visit-{dest.door_node or dest.building}",
            legs=prefix + (door_leg,),
            cycle_from=None,
        )
        return TaskMissionPlan(
            kind="VISIT",
            mission=mission,
            describe=dest.describe(),
            door_node=dest.door_node,
            building=dest.building,
            interiors=interior_candidates_for_door(
                street, dest.door_node, graphs_path
            ),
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
