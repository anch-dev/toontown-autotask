"""Turn a resolved task destination into runnable MissionRunner legs.

:func:`build_task_mission` is the seam between wave-1 task resolution
(:mod:`task_resolver` -> :class:`~task_resolver.ResolvedDestination`) and the
wave-2 mission FSM (:mod:`navigate_mission`).  Given a resolvable destination
it produces a :class:`TaskMissionPlan`: the ``Mission`` (legs) the executor
loads into the runner, plus the metadata the executor needs to drive the task
to completion (door node for the visit-then-exit dance, defeat count + homing
spec for a cog hunt).

Routing reads TWO sources and neither is hand-listed here.  A street is
supported when it hangs off a playground -- which ``graphs.json`` records as a
tunnel node labelled with the street's key, and which the extracted world
derives from the game's own DNA for the twenty-four zones no graph covers
(:func:`street_playgrounds`).  So graphing a street, or merely extracting one,
makes it routable with no code change here; anything neither source knows is
refused with a clear reason, surfaced on the dashboard.

**Transport between hoods is WALKING** (docs/CROSS_TOONTOWN.md).  Toontown is
one connected walking graph and the DNA names every tunnel, so the fifth case
of :func:`_prefix` -- the toon is in another hood -- is a breadth-first search
over that graph (:func:`_cross_hood_legs`) emitting the SAME playground ->
tunnel leg the bot has always driven, once per zone crossed.  Nothing about
steering, the flow field, the gap planner or the door guard changes; every leg
still plans in the coordinate frame it runs in.  A zone with an extracted
region and no hand graph is driven on the field, with the leg aimed at the
extracted tunnel mouth (:class:`~navigate_mission.TunnelTarget`).

Two things a route still cannot do: a COG PATROL needs a hand graph, because
its ends are the waypoints BESIDE the two tunnels and only a graph has those;
and a COG HQ COURTYARD is a one-way door, since the game ships no outbound
tunnel from any of the four.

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
from math import cos as _cos, dist as _point_distance, radians as _radians, sin as _sin
from typing import Any, Optional, Sequence

from ttbot.paths import WORLD_DIR

from ttbot.navigation.graph_io import (
    INTERIOR_EXIT_LABEL,
    INTERIOR_NPC_LABEL,
    INTERIOR_SPAWN_LABEL,
    interior_candidates,
    interior_problems,
    interior_spawn,
)
from ttbot.mission.navigate_mission import (
    AdjacentTarget,
    DoorTarget,
    HomeTarget,
    InteriorLabelTarget,
    Leg,
    Mission,
    StandTarget,
    TunnelTarget,
)
from ttbot.tasks import task_resolver as tr
GRAPHS_JSON = tr.GRAPHS_JSON

# Playground graphs. A DOOR target on one of these (Toon HQ, the gag shop) is
# reached WITHOUT a tunnel leg -- the toon is already standing in the
# playground, so the mission is the single door leg.
#
# DERIVED from the extracted world rather than listed (docs/CROSS_TOONTOWN.md
# §2): ``ttbot.world_index`` reads the ``kind`` and ``name`` every extracted
# zone carries, so a playground becomes routable by being extracted and there
# is no table here to forget. The literal below is the fallback for an install
# with no ``data/world/`` -- exactly what this constant used to be.
_DEFAULT_PLAYGROUND_GRAPHS = frozenset({"ttc"})


def _playground_graphs() -> frozenset[str]:
    from ttbot import world_index

    return world_index.playground_keys() or _DEFAULT_PLAYGROUND_GRAPHS


PLAYGROUND_GRAPHS: frozenset[str] = _playground_graphs()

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
    """street key -> playground key: everything that hangs off a playground.

    **Two sources, graph first** (docs/CROSS_TOONTOWN.md §3).  A playground
    graph labels each of its tunnel nodes with the graph key of the street
    behind it, so graphs.json already records the attachment for the six zones
    it covers; the extracted world records the same fact for all thirty, and
    derives it from the DNA (``tunnel.dest_key``) instead of from a hand label.
    The graph answers first because its labels are what a leg TARGET is
    resolved against and they are inconsistent by history -- Silly Street calls
    the way home ``ttc`` and Loopy Lane calls the same tunnel ``ttc-tunnel``,
    and Alto Avenue calls its LOOPY LANE tunnel ``ttc``.

    Needed in both directions: to pick the tunnel leg INTO a street, and to
    walk a toon standing on the WRONG street back out to the playground first.

    A HUB counts as a street here, deliberately: Goofy Speedway and the golf
    hub hang off a playground by exactly one tunnel and the only question this
    answers is "which way is home".  Goofy Speedway is where FM-66 stranded a
    toon with nothing in the bot able to get it out, and it is now one leg.
    """
    graphs = _load_graphs(graphs_path)
    out = {
        street: playground
        for playground in sorted(PLAYGROUND_GRAPHS)
        for street in _tunnel_labels(graphs.get(playground, {}))
        if street in graphs and street not in PLAYGROUND_GRAPHS
    }
    from ttbot import world_index

    for street, playground in world_index.parent_playgrounds().items():
        out.setdefault(street, playground)
    return out


def supported_streets(graphs_path: Path | str = GRAPHS_JSON) -> frozenset[str]:
    """Streets a mission can route to (graphed, or extracted and attached)."""
    return frozenset(street_playgrounds(graphs_path))


# How much CLOSER a neighbouring door must be than the one the mission aimed
# at before the toon is judged to have walked into the wrong building.
#
# Measured over the EXTRACTED doors of every extracted zone (2026-08-07), which
# is the table this is asked against: the tightest nearest-neighbour pair is
# **18.3 units** (Donald's Dock) and **26.0** on every Toontown Central street.
# So on the worst pair a 6-unit margin needs the toon 3 units PAST the midpoint
# -- about 6.1 units from the neighbour's approach, i.e. standing on its
# doormat. The legitimate case cannot reach that: a street leg arrives within
# 7.0 units of its target, and a toon 7 units off TOWARD the neighbour on that
# same tightest pair still has the target 7.0 away against the neighbour's
# 11.3 -- a difference of 4.3, under the margin.
#
# (The hand graph's doors are tighter still, 15.1 at worst, but they are not
# what this reads: see task_resolver.world_door_points for why.)
#
# The margin is what makes this safe to act on. A bare "which door is nearest"
# would flip on a toon standing between two of them, and refusing a REAL visit
# costs the task, where missing a wrong one costs a walk in and out.
WRONG_DOOR_MARGIN = 6.0


def wrong_door_reason(
    position: tuple[float, float] | None,
    target_point: tuple[float, float] | None,
    doors: Sequence[tuple[float, float]] | None,
    *,
    margin: float = WRONG_DOOR_MARGIN,
) -> str | None:
    """Did the toon walk into a door that is not ``target_id``?  Why, or None.

    THE ONLY PLACE A WRONG BUILDING IS DETECTABLE IS OUTSIDE IT. A street's
    buildings share a handful of interior layouts, so two different doors drop
    the toon on the same spawn in the same graph -- ``indoor_visit`` is asking
    "which LAYOUT is this", and no answer it can give names a building. What
    does distinguish them is where the toon was standing when it crossed the
    threshold, which is ordinary street geometry the graph already holds.

    Everything is a POINT, never a graph node id: the table comes from the
    extracted world (``task_resolver.world_door_points``) and so does the
    target (``ResolvedDestination.door_point``), so the two are the same
    convention by construction and "is the nearest door the one the task
    named" is decided by which table entry each is closest to. Where a door
    exists in both sources they disagree by up to 7.1 units, which is why the
    hand graph may not contribute a single point here.

    None means "no", and it is the answer for every kind of not-knowing too:
    no position, no target, no door table, a target that is nowhere near any
    door in it, or a margin that is not cleared. Silence has to be the
    default, because a false positive refuses a visit the toon really made.
    """
    if position is None or target_point is None or not doors:
        return None
    nearest_gap, nearest = min(
        (_point_distance(position, point), i)
        for i, point in enumerate(doors)
    )
    # Which table entry IS the target? It came from this same table, so the
    # match is exact; anything else means the target is not a door here and
    # there is nothing to compare against.
    target_gap_to_door, target_index = min(
        (_point_distance(target_point, point), i)
        for i, point in enumerate(doors)
    )
    if target_gap_to_door > margin:
        return None
    if nearest == target_index:
        return None
    target_gap = _point_distance(position, doors[target_index])
    if target_gap - nearest_gap < margin:
        return None
    return (
        f"the toon crossed at the door at {doors[nearest]} "
        f"({nearest_gap:.1f} units away), not the one the task named at "
        f"{doors[target_index]} ({target_gap:.1f})"
    )


def area_is_workable(
    graph_key: str | None, graphs_path: Path | str = GRAPHS_JSON
) -> bool:
    """Can the bot plan, route and drive from this graph key?

    The single answer to "is the toon somewhere the run can continue from",
    asked wherever a NEW area is established by observation -- the INIT survey,
    a reset landing, an unplanned zone arrival.  Being GRAPHED is not enough on
    its own: a street with no tunnel back to a graphed playground is a place a
    mission can reach the middle of and never route out of, which is why this
    is ``supported_streets`` (graphed AND attached) rather than a graphs.json
    key test.

    False is not a failure, it is the honest end of a leg: the caller answers
    it by teleporting somewhere workable, and by standing the run down when
    that does not work.  None (area unknown) is False -- an unknown area is
    precisely one nothing may be planned in.
    """
    if not graph_key:
        return False
    if graph_key in PLAYGROUND_GRAPHS:
        return True
    if graph_key in supported_streets(graphs_path):
        return True
    # Neither graphed nor hanging directly off a playground -- but the walking
    # graph may still get out of it in several hops, which is the whole of §4.
    # A COG HQ COURTYARD is where this says False and means it: you enter one
    # from Oak Street / Polar Place / Pajama Place / the golf hub and the game
    # ships no outbound tunnel, so a toon in one cannot walk anywhere.
    from ttbot import world_index

    return any(world_index.route(graph_key, playground) is not None
               for playground in sorted(PLAYGROUND_GRAPHS))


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


def _tunnel_target(zone: str, dest: str,
                   extra_labels: Sequence[str] = ()) -> "TunnelTarget":
    """Aim at the tunnel out of ``zone`` that comes out in ``dest``.

    TWO SOURCES, graph first, exactly as a door has (:func:`_door_target`).
    The labels are tried against the hand graph and the winning NODE is what
    the leg drives to, so every tunnel leg the bot already drives is unchanged
    to the node id; only a zone the graph never recorded falls through to the
    extracted approach point, which the flow field is seeded from.

    The FIRST label is the extraction's own -- inherited by position from the
    nearest hand-graphed tunnel node, i.e. that exact tunnel's real name where
    one exists.  That matters more than it sounds: the historical guesses
    (``dest`` and ``dest-tunnel``) miss on three of the six graphed streets,
    and on Alto Avenue the guess ``ttc`` would land on the wrong tunnel
    entirely -- its graph labels the LOOPY LANE tunnel ``ttc``.  Asking the
    extraction first means the label and the geometry describe the same hole
    in the ground.
    """
    from ttbot import world_index

    place = world_index.zone(zone)
    tunnel = place.tunnel_to(dest) if place is not None else None
    labels = [tunnel.label] if tunnel is not None and tunnel.label else []
    labels += [dest, f"{dest}-tunnel", *extra_labels]
    return TunnelTarget(
        labels=tuple(dict.fromkeys(label for label in labels if label)),
        point=tunnel.approach if tunnel is not None else None,
        dest=dest,
    )


# The playground approach leg, generalised from ``loopylane_loop``: drive from
# the playground into the target street's tunnel (avoidance off -- the
# playground has no cogs and toon nametags false-positive the detector).  The
# playground graph labels each tunnel node with the street's graph key, so the
# street key doubles as the label to steer at.
def _playground_leg(street: str, graphs_path: Path | str = GRAPHS_JSON) -> Leg:
    playground = _playground_of(street, graphs_path) or "ttc"
    return Leg(playground, _tunnel_target(playground, street),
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
    ``ttc``, Loopy Lane ``ttc-tunnel`` -- so :func:`_tunnel_target` asks for
    every spelling and falls back to the extracted mouth.
    Avoidance is on: this leg runs on a street, where cogs live.

    **The shortcut is offered from a STREET and nowhere else.**  Goofy Speedway
    and the golf hub hang off a playground by one tunnel exactly as a street
    does, and the button does not work there: FM-66 is a toon stranded in Goofy
    Speedway, where *Back to Playground* detoured through the estate and came
    back to the zone it had fled.  Walking out is the whole answer for those
    two, so the hint is simply not given and the leg is driven on foot.
    """
    return Leg(street, _tunnel_target(street, playground),
               drive_through=True, avoidance=True,
               teleport_to=playground if _is_street(street) else None)


def _is_street(key: str) -> bool:
    """Is ``key`` one of a playground's STREETS (rather than a hub)?

    Unknown counts as a street, so every zone the extraction has not covered
    behaves exactly as it did before it covered the rest of the game.
    """
    from ttbot import world_index

    place = world_index.zone(key)
    return place is None or place.kind not in world_index.HUB_KINDS


def _crossing_leg(zone: str, dest: str,
                  graphs_path: Path | str = GRAPHS_JSON) -> Leg:
    """One hop of a cross-hood walk: through ``zone`` and into ``dest``.

    The same leg the bot has always driven to reach a street, with the target
    read off the game's own tunnel table instead of a hand label.  Avoidance
    follows the zone it runs IN, not where it is going: a playground has no
    cogs and its toon nametags false-positive the detector, a street has cogs.
    """
    return Leg(zone, _tunnel_target(zone, dest), drive_through=True,
               avoidance=zone not in PLAYGROUND_GRAPHS)


def _cross_hood_legs(
    start: str, goal: str, graphs_path: Path | str = GRAPHS_JSON,
) -> tuple[Leg, ...]:
    """Walk from ``start`` to ``goal`` across hoods, one leg per zone crossed.

    **Transport is WALKING** (docs/CROSS_TOONTOWN.md).  Toontown is one
    connected walking graph -- the DNA names every tunnel -- so a route between
    hoods is not a new kind of travel, it is the ordinary playground->tunnel
    leg the bot drives today, applied more times.  Nothing about steering,
    the flow field, the gap planner or the door guard changes.

    Two properties are load-bearing and both are already true of every other
    prefix here:

    * **Every leg plans in its own zone.**  That is why a toon on a sibling
      street walks back out through its tunnel before anything else is
      planned; a cross-hood route is the same rule applied five times over.
    * **A route that cannot be made REFUSES rather than guessing.**
      :func:`world_index.route` drops any hop into a zone nothing has
      extracted, so a truncated route is impossible; what it can still return
      is None, and that says which end it could not reach.

    The first hop is the book's ``Back to Playground`` where it can be: a toon
    on a street of its own hood is one click from that hood's playground, and
    the walk to the tunnel is pure overhead (see :func:`_return_leg`).  A Cog
    HQ courtyard is the one place with no route out at all -- the game ships
    no outbound tunnel -- and that surfaces here as the refusal.
    """
    from ttbot import world_index

    path = world_index.route(start, goal)
    if path is None:
        raise UnsupportedTaskError(
            f"no walking route from {world_index.display_name(start) or start}"
            f" to {world_index.display_name(goal) or goal}"
            f" ({world_index.unreachable_reason(start, goal)})")
    legs: list[Leg] = []
    for zone, dest in zip(path, path[1:]):
        home = _playground_of(zone, graphs_path)
        if home == dest and zone != dest:
            legs.append(_return_leg(zone, dest))
        else:
            legs.append(_crossing_leg(zone, dest, graphs_path))
    return tuple(legs)


# ---------------------------------------------------------------------------
# Indoors
# ---------------------------------------------------------------------------

# Two derived spawns closer together than this are the SAME spawn.  It exists
# only to absorb the payload's own rounding -- ``door_origins`` and
# ``expected-spawn`` are both written to two decimal places, so the point
# derived from an origin reproduces the label it was derived from to ~0.005 --
# and it sits three orders of magnitude below the 4.14 units separating the two
# closest interiors, so it can never merge two rooms.  A room whose doorways
# genuinely landed the toon within half a unit of each other would be one
# doormat as far as every consumer is concerned.
SPAWN_DEDUPE_UNITS = 0.5


def derived_spawn(
    origin: tuple[float, float], heading: float, inward: float, right: float
) -> tuple[float, float]:
    """Where the toon lands coming in through a door at ``origin``.

    ``tools/extract_world.derived_spawn``'s arithmetic, re-stated here because
    the RUN needs it and nothing on the driving path may import that module (it
    pulls panda3d).  The two offsets are not constants here either -- they ride
    in each payload's ``source`` block, so a re-extraction with a better fit
    changes the answer with no code change.

    The convention is the part to get right.  A Panda node's own forward is
    local +Y, so a heading ``h`` faces ``(-sin h, cos h)``; an interior's
    ``door_origin`` faces OUT at the street, so the room is BEHIND it and
    ``inward`` is the negation, ``(sin h, -cos h)``.  ``right`` is that turned a
    quarter turn clockwise, ``(-cos h, -sin h)`` -- the toon does not land on
    the door's centre line, and the 1.19-unit lateral is as measured as the
    4.82-unit depth.  Checked against ``toonhq``: ``door_origin_0`` at
    ``(-5, -13)`` heading 180 (facing -Y, so inward is +Y and the spawn is at
    GREATER y) gives ``(-3.81, -8.18)``, the shipped ``expected-spawn`` to
    0.003, and ``door_origin_1`` at ``(-5, 73)`` heading 0 (facing +Y, inward
    -Y, spawn at LESSER y) gives ``(-6.19, 68.18)``, which is the pose three
    live runs read and no file records.
    """
    angle = _radians(heading)
    inward_x, inward_y = _sin(angle), -_cos(angle)
    right_x, right_y = -_cos(angle), -_sin(angle)
    return (origin[0] + inward_x * inward + right_x * right,
            origin[1] + inward_y * inward + right_y * right)


def world_spawn_candidates(key: str) -> tuple[tuple[float, float], ...]:
    """Every point the game could drop the toon on, coming into ``key``.

    The shipped ``expected-spawn`` plus one derived per ``door_origin``,
    deduplicated -- so for the six shipped shells that have a single doorway
    this is exactly the one point ``labels`` already carried, and for Toon HQ it
    is two.

    **The extractor writes ONE ``expected-spawn`` and ``HQ_interior`` HAS TWO
    DOORS**, at opposite ends of an 86-unit hall, and that is the whole reason
    this function exists.  It needs no re-extraction to fix, because the
    payload already ships everything the second point is made of: the origins
    themselves and the two offsets in ``source``.  Live, in three different
    hoods, a toon that came in through the other door read 76.4 units from the
    only recorded spawn and ``indoor_visit.match_interior`` refused the building
    it was standing in.

    Reads the payload with stdlib ``json`` rather than through
    ``world_region.load_region``, for two reasons: ``door_origins`` and
    ``source`` are dropped on the way into ``WalkableRegion``, and this keeps
    the whole path free of cv2/numpy, which is what lets an install without
    them plan an indoor visit at all.  Cached like ``load_region`` is -- these
    files are rewritten offline by the extractor, never during a run.
    """
    if not key:
        return ()
    cached = _SPAWN_CANDIDATE_CACHE.get(key)
    if cached is not None:
        return cached
    points: list[tuple[float, float]] = []
    try:
        data = json.loads(
            (WORLD_DIR / f"{key}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _SPAWN_CANDIDATE_CACHE[key] = ()
        return ()
    labelled = (data.get("labels") or {}).get(INTERIOR_SPAWN_LABEL)
    if labelled:
        points.append((float(labelled[0]), float(labelled[1])))
    source = data.get("source") or {}
    inward, right = source.get("spawn_inward"), source.get("spawn_right")
    if inward is not None and right is not None:
        for origin in data.get("door_origins") or ():
            try:
                points.append(derived_spawn(
                    (float(origin["x"]), float(origin["y"])),
                    float(origin["heading"]), float(inward), float(right)))
            except (KeyError, TypeError, ValueError):
                continue
    unique: list[tuple[float, float]] = []
    for point in points:
        if all(_point_distance(point, kept) > SPAWN_DEDUPE_UNITS
               for kept in unique):
            unique.append(point)
    _SPAWN_CANDIDATE_CACHE[key] = tuple(unique)
    return _SPAWN_CANDIDATE_CACHE[key]


_SPAWN_CANDIDATE_CACHE: dict[str, tuple[tuple[float, float], ...]] = {}


def world_interior_spawns(
    candidates: dict[str, Any]
) -> dict[str, Any]:
    """Replace each candidate's spawn with the extracted world's, where there is one.

    WHICH interiors a door could lead to is still the hand graph's answer --
    extraction cannot say what is behind a door, only what a layout looks like
    inside -- but WHERE the toon lands in each is the game's own geometry, a
    fixed offset from the shipped ``door_origin``
    (``extract_world.SPAWN_INWARD``).

    That matters most where the graph has no answer at all.  ``toonhq`` and
    ``gagshop`` never recorded an ``expected-spawn``, so
    :func:`graph_io.interior_spawn` hands back the ``exit`` doormat instead --
    2.4 units out for the gag shop and **8.5** for Toon HQ, which is the number
    ``NAMED_DOOR_MAX_SPAWN_DISTANCE`` is loose enough to absorb and
    ``doormat_keepout`` (6.0, the bound on FM-80's reverse) is not.  Measured
    against every recording on disk, the extracted spawn is where the toon
    lands to **0.01 units** in all five graphed interiors.

    A key with no extracted world keeps the graph's spawn, so this can only add
    precision and never remove a candidate.

    **The value is a point where the room has one door and a TUPLE of points
    where it has several** (:func:`world_spawn_candidates`,
    :data:`indoor_visit.Spawns`).  Polymorphic on purpose: six of the seven
    shipped shells have exactly one doorway, and they come out of here byte-for
    -byte what they always were, so nothing downstream of a one-door interior
    changes at all.  Only ``toonhq`` -- ``HQ_interior``, behind all 47 extracted
    Toon HQ doors -- gets two, and it is the room the single shipped
    ``expected-spawn`` was losing live.
    """
    if not candidates:
        return candidates
    out = dict(candidates)
    for key in list(out):
        points = world_spawn_candidates(key)
        if len(points) == 1:
            out[key] = points[0]
        elif points:
            out[key] = points
    return out


# Does this run believe the extracted world about WHICH layout is behind a
# door (``--interior-from-zone``)?  A module-level install rather than a
# parameter threaded through ``build_task_mission``, for the same reason
# ``input.backends`` holds its choice: it is a property of the RUN, and a run
# that narrowed the pool for a task visit but not for a gag-shop trip would be
# two different bots.  Off by default -- see :func:`interior_shell_for_door`.
INTERIOR_FROM_ZONE = False


def interior_shell_for_door(
    street: str, door_point: Any = None, building: str | None = None
) -> Optional[str]:
    """Which layout the extracted world says is behind this door, or None.

    Derived offline from the building's DNA type and then from its interior
    zone (``tools/extract_world.interior_shell_for_building``), so it is known
    before the toon has moved -- where ``match_interior`` cannot answer until a
    pose has been read, and answers with a 1.07-unit error budget when it does.

    The door is found by POSITION when one is given, never by name alone: a
    building can have two doors and this is a per-DOOR fact.

    **The nearest door is the nearest DOOR, not the nearest door that has a
    shell.**  Shortlisting on ``d.interior_shell`` was harmless while every
    door had one and is not now that a kart shop and Toon Hall answer None
    (their interiors are real models nobody has extracted): it deletes exactly
    the door being asked about and hands back its NEIGHBOUR's layout, which is
    a positive wrong answer where None is the honest one.  Measured on the TTC
    playground, where Toon Hall came back ``indoor0`` -- the Library's shell.
    """
    if not street:
        return None
    try:
        from ttbot.navigation.world_region import load_region
    except ImportError:
        return None
    region = load_region(street)
    if region is None:
        return None
    door = None
    if door_point:
        point = (float(door_point[0]), float(door_point[1]))
        if region.doors:
            door = min(region.doors,
                       key=lambda d: (d.x - point[0]) ** 2 + (d.y - point[1]) ** 2)
    elif building:
        door = region.door_by_building(building)
    return getattr(door, "interior_shell", None)


def interior_candidates_for_door(
    street: str,
    door_node: Any,
    graphs_path: Path | str = GRAPHS_JSON,
    *,
    door_point: Any = None,
    building: str | None = None,
) -> dict[str, tuple[float, float]]:
    """Which interiors this door could lead to: ``{graph key: spawn point}``.

    A thin wrapper over :func:`graph_io.interior_candidates` so the mission
    layer names the question it is asking, plus the extracted world's better
    answer for the spawn itself (:func:`world_interior_spawns`).  Empty means
    "no indoor navigation for this door" and the visit parks for the user,
    exactly as it did before interiors were graphed.

    **With ``INTERIOR_FROM_ZONE`` the pool is NARROWED to one**, which is the
    whole point: ``match_interior`` then has nothing to choose between and
    behaves exactly as it does for a door that names its interior.  The
    narrowing is deliberately a FILTER of the pool the graph offered rather
    than a replacement for it -- a predicted shell that is not among the
    drivable candidates is dropped and the pool is left alone, so a
    half-graphed interior is still refused for the reason
    ``interior_problems`` gives and this can never introduce a key nothing can
    drive.

    **An EMPTY pool falls back to the extracted shell**
    (:func:`extracted_interior_candidate`), and that is not the same question
    as the narrowing above.  The graph pool is empty for every door in a zone
    ``graphs.json`` has no entry for -- there is no ``door_node`` to ask about,
    so the answer used to be "no interior for this door", always.  Live on
    2026-08-09, four runs drove Donald's Dock (ungraphed) to its Pet Shop,
    entered the right door, and stood in the real Pet Shop for 45 s on "no
    graphed interior for this door" while ``data/world/petshop.json`` held the
    spawn the toon was standing on to **0.17 units**.  Nothing is narrowed here
    and nothing is chosen between: an empty pool has nothing to narrow, which
    is why this is not behind ``INTERIOR_FROM_ZONE``, and refusing is the bug.
    """
    pool = (
        world_interior_spawns(
            interior_candidates(Path(graphs_path), street, door_node)
        )
        if door_node is not None
        else {}
    )
    if not pool:
        return extracted_interior_candidate(
            interior_shell_for_door(street, door_point, building), graphs_path
        )
    if INTERIOR_FROM_ZONE and len(pool) > 1:
        shell = interior_shell_for_door(street, door_point, building)
        if shell in pool:
            return {shell: pool[shell]}
    return pool


def extracted_interior_candidate(
    shell: str | None, graphs_path: Path | str = GRAPHS_JSON
) -> dict[str, tuple[float, float]]:
    """``{shell: spawn}`` if that shell can actually be driven, else ``{}``.

    The guard is the whole function: naming an interior nobody can route in
    would swap "the visit parks for the user" for a toon walking at a target
    that does not resolve, which is strictly worse.  Two ways to be drivable
    and they are asked in this order:

    * **The shell has a ``graphs.json`` entry** -- then that entry decides, and
      a half-graphed one is refused for the reason :func:`interior_problems`
      gives, exactly as the graph pool refuses it.  A graph that exists is
      what the leg will be planned against, so an extracted region cannot
      overrule it.
    * **The shell has none, but an extracted region** carrying the two points
      an indoor visit steers at (``npc`` and ``exit``) and a spawn to be
      identified by.  That is the Pet Shop: ``data/world/petshop.json`` and no
      ``graphs.json`` entry.  It is drivable because an interior label resolves
      to a POINT when the graph has no node for it (``InteriorLabelTarget``)
      and ``NavigationResources`` drives an ungraphed zone on the flow field.

    The spawn is the extracted one wherever there is one, for
    :func:`world_interior_spawns`' reason: it is where the toon lands to 0.01
    units, against a hand node's several.  Import stays local and failure
    silent -- this module is on the task-planning path and ``world_region``
    pulls in cv2/numpy, so an install without it must plan exactly as before.
    """
    if not shell:
        return {}
    entry = _load_graphs(graphs_path).get(shell)
    if isinstance(entry, dict):
        if interior_problems(entry):
            return {}
        spawn = interior_spawn(entry)
        return world_interior_spawns({shell: spawn}) if spawn else {}
    try:
        from ttbot.navigation.world_region import load_region
    except ImportError:
        return {}
    region = load_region(shell)
    if region is None:
        return {}
    spawn = region.point_by_label(INTERIOR_SPAWN_LABEL)
    steers_at = all(region.point_by_label(label) is not None
                    for label in (INTERIOR_NPC_LABEL, INTERIOR_EXIT_LABEL))
    if spawn is None or not steers_at:
        return {}
    # Through the same door-origin derivation as the graphed branch above, or
    # a two-doored shell nobody graphed would be identified by one of its
    # doormats and refused at the other.
    return world_interior_spawns({shell: spawn})


def interior_problems_for(entry: dict[str, Any]) -> list[str]:
    """Re-export of :func:`graph_io.interior_problems` for callers here.

    Kept so "is this graph drivable as an interior, and if not why" has one
    answer, reachable from the mission layer without a second import.
    """
    return interior_problems(entry)


def _interior_target(interior: str, label: str) -> InteriorLabelTarget:
    """The interior's labelled spot, carrying the extracted point as a fallback.

    The point is only ever REACHED FOR when the hand graph cannot name the
    label (:class:`InteriorLabelTarget`), so a graphed interior plans against
    the same node id it always did; it is attached here because this is the
    only place that knows which interior the leg is in.  A key with no
    extracted world carries None and behaves exactly as ``LabelTarget`` did.

    Import is local and failure silent for :func:`world_interior_spawns`'
    reason: this module is on the task-planning path and ``world_region``
    pulls in cv2/numpy.
    """
    point = None
    try:
        from ttbot.navigation.world_region import load_region
    except ImportError:
        return InteriorLabelTarget(label)
    region = load_region(interior)
    if region is not None:
        point = region.point_by_label(label)
    return InteriorLabelTarget(label, point)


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
                _interior_target(interior, INTERIOR_NPC_LABEL),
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
                _interior_target(interior, INTERIOR_EXIT_LABEL),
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


def _stand_leg(playground: str, node: Any, what: str,
               point: tuple[float, float] | None = None) -> Leg:
    """Walk to a spot in a playground and STOP on it.

    Not drive-through: a dock and a fisherman are places to stand, not doors to
    cross, so the leg ends by arriving and the mission goes DONE with the toon
    on the spot.  Avoidance off for the playground's usual reason -- no cogs
    live here and toon nametags false-positive the detector -- and the tight
    arrival radius because both targets only work at contact range
    (:data:`STAND_ARRIVAL_RADIUS`).

    ``point`` is the extracted world's answer, for a pond the hand graph never
    labelled.  :class:`StandTarget` prefers the NODE whenever there is one, so
    a graphed dock is driven byte-for-byte as it was.
    """
    return Leg(
        playground,
        StandTarget(name=what, node=node, point=point),
        drive_through=False,
        avoidance=False,
        arrival_radius=STAND_ARRIVAL_RADIUS,
    )


def build_dock_mission(playground: str, dock_node: Any,
                       dock_point: tuple[float, float] | None = None) -> Mission:
    """Walk (back) to the fishing dock.

    Built on its own as well as being the tail of the task's first mission,
    because a fishing task is a LOOP: fish a bucket, sell it, ask the book, and
    if the item has not dropped yet walk back out and do it again.  The
    executor loads this for every lap after the first, exactly as the indoor
    half loads :func:`build_approach_mission` each time it needs it.
    """
    return Mission(
        name=f"fishing-dock-{dock_node if dock_node is not None else dock_point}",
        legs=(_stand_leg(playground, dock_node, "the fishing dock",
                         point=dock_point),),
        cycle_from=None,
    )


def build_fisherman_mission(
    playground: str, fisherman_node: Any,
    fisherman_point: tuple[float, float] | None = None,
) -> Mission:
    """Walk from the dock to the fisherman, to sell the bucket.

    Separate from the dock mission for :func:`build_exit_mission`'s reason: the
    toon has to STAY on the dock for as long as it takes to fill a bucket, and
    a leg cannot wait -- it would walk straight from the boards to the NPC.
    """
    spot = fisherman_node if fisherman_node is not None else fisherman_point
    return Mission(
        name=f"fishing-fisherman-{spot}",
        legs=(_stand_leg(playground, fisherman_node, "the fisherman",
                         point=fisherman_point),),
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
    # The EXTRACTED approach point of the same door, when data/world/ knows it.
    # Carried beside the node because the two are different tables: the node is
    # what the mission drives to, and this is what "did the toon cross at the
    # door the task named" is asked with -- a question the hand graph may not
    # answer, since it is missing seven of the TTC playground's nine doors and
    # disagrees with the extracted ones by up to 7.1 units where it has them.
    door_point: tuple[float, float] | None = None
    building: str | None = None
    # DOCK / FISH. The graph everything in a fishing trip happens in, plus the
    # two nodes the loop shuttles between: the executor loads
    # `build_fisherman_mission` when a bucket is full and `build_dock_mission`
    # when the book says the item still has not dropped.
    playground_graph: str | None = None
    dock_node: Any = None
    fisherman_node: Any = None
    # The same two as world coordinates, for a pond only the extracted world
    # knows -- every playground but Toontown Central. Exclusive with the nodes
    # above; see `task_resolver._fishing_nodes` for why they are not additive.
    dock_point: tuple[float, float] | None = None
    fisherman_point: tuple[float, float] | None = None
    # Which interiors this door could lead to, ``{graph key: spawn point(s)}``.
    # NOT a decision: a street's buildings share a handful of layouts, so which
    # one the toon walked into is settled indoors, from its first pose
    # (``indoor_visit.match_interior``). Empty means the mission stops on the
    # doormat and the indoor half is the user's, as before interiors existed.
    # A value is a POINT, or a tuple of them for a room the game opens more than
    # one door into -- see `world_spawn_candidates` and `indoor_visit.Spawns`.
    interiors: dict[str, Any] = field(default_factory=dict)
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

    Five cases, and the third is the one this exists for: a toon on a SIBLING
    street (on Silly Street with a Loopy Lane cog task) used to get the bare
    playground leg, which planned ttc-graph routes against Silly Street
    coordinates and drove off the graph.  It now walks back out the tunnel
    first, so every leg runs in the coordinate frame it was planned in.

    The fifth -- the toon is in a DIFFERENT HOOD -- used to raise outright.
    It is now a walk over the game's own tunnel graph
    (:func:`_cross_hood_legs`), which is the same rule as the third applied as
    many times as it takes.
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
        return _cross_hood_legs(current_graph, street, graphs_path)
    return (_return_leg(current_graph, home), _playground_leg(street, graphs_path))


def _approach_legs(
    zone: str, current_graph: str | None,
    graphs_path: Path | str = GRAPHS_JSON,
) -> tuple[Leg, ...]:
    """Get the toon into ``zone`` itself, for a target that IS in a playground.

    A playground DOOR (Toon HQ, the gag shop) and a fishing DOCK are both
    "walk into this playground and then a few units more", so neither needs a
    tunnel leg once the toon is standing in the right one.  Both used to
    handle only the one case they could: the toon out on a street of that
    same playground.  A toon in another hood got no approach at all and the
    mission was planned in a frame it was not standing in.
    """
    if current_graph is None or current_graph == zone:
        return ()
    if _playground_of(current_graph, graphs_path) == zone:
        return (_return_leg(current_graph, zone),)
    return _cross_hood_legs(current_graph, zone, graphs_path)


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
        _no_door(dest, "door task")
        # A toon out on a street still has to get back into the playground
        # before a playground door leg means anything -- by the book where it
        # can (see _return_leg), on foot otherwise.
        approach = _approach_legs(street, current_graph, graphs_path)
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
            door_point=(tuple(dest.door_point)
                        if dest.door_point else None),
            building=dest.building,
            interiors=interior_candidates_for_door(
                street, dest.door_node, graphs_path,
                door_point=dest.door_point, building=dest.building,
            ),
        )

    # A fishing dock is always in a playground, so like a playground DOOR it
    # needs no tunnel leg -- only the walk back IN when the toon is out on a
    # street, which the book teleport does in one click (_return_leg).
    if dest.target_kind == tr.DOCK:
        dock = dest.dock_node if dest.dock_node is not None else dest.dock_point
        man = (dest.fisherman_node if dest.fisherman_node is not None
               else dest.fisherman_point)
        if dock is None or man is None:
            raise UnsupportedTaskError(
                "fishing task resolved without a dock and a fisherman"
            )
        approach = _approach_legs(street, current_graph, graphs_path)
        mission = Mission(
            name=f"task-fish-{dock}",
            legs=approach + (
                _stand_leg(street, dest.dock_node, "the fishing dock",
                           point=dest.dock_point),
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
            dock_point=dest.dock_point,
            fisherman_point=dest.fisherman_point,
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
            door_point=(tuple(dest.door_point)
                        if dest.door_point else None),
            building=dest.building,
            interiors=interior_candidates_for_door(
                street, dest.door_node, graphs_path,
                door_point=dest.door_point, building=dest.building,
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
