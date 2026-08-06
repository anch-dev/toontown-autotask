"""Pure graph planning and path-following primitives for Toontown navigation."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin
from typing import Hashable, Iterable

import networkx as nx


Point = tuple[float, float]

NODE_TYPES = ("waypoint", "tunnel", "door")
# Entrances teleport the toon when touched, so routes may only include one
# as the final target, never as an intermediate waypoint.
ENTRANCE_TYPES = ("tunnel", "door")

# Corridor dimensions are world-coordinate units. Graph authors can override
# either value per edge/node; absent values deliberately use fixed defaults so
# navigation geometry is entirely user-authored and never inferred from doors.
DEFAULT_CORRIDOR_WIDTH = 40.0
DEFAULT_NODE_AREA_SIZE = 40.0


def distance(left: Point, right: Point) -> float:
    return hypot(left[0] - right[0], left[1] - right[1])


def project_to_segment(point: Point, start: Point, end: Point) -> tuple[Point, float]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return start, 0.0
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    t = max(0.0, min(1.0, t))
    return (start[0] + t * dx, start[1] + t * dy), t


def _segment_measurement(point: Point, start: Point, end: Point) -> tuple[float, float, float]:
    """Return unclamped along-distance, signed lateral offset, and length."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if length <= 0.0:
        return 0.0, 0.0, 0.0
    ux, uy = dx / length, dy / length
    px, py = point[0] - start[0], point[1] - start[1]
    return px * ux + py * uy, ux * py - uy * px, length


@dataclass(frozen=True)
class CorridorArea:
    """One oriented, possibly asymmetric, walkable edge rectangle."""

    start: Point
    end: Point
    left_width: float
    right_width: float

    @property
    def length(self) -> float:
        return distance(self.start, self.end)

    def measure(self, point: Point) -> tuple[float, float]:
        along, lateral, _ = _segment_measurement(point, self.start, self.end)
        return along, lateral

    def contains(self, point: Point, *, longitudinal_inset: float = 0.0) -> bool:
        length = self.length
        # A zero-length corridor is a point, not a rectangle: it contains
        # nothing. Without this, ``measure`` degenerates to (0, 0) for EVERY
        # point and the area appears to contain the whole world -- which is
        # how a stray self-loop edge in graphs.json won ``_attach_target_door``
        # against every real corridor and straight-lined the route at a door
        # hundreds of units away.
        if length <= 0.0:
            return False
        along, lateral = self.measure(point)
        inset = min(max(0.0, longitudinal_inset), length / 2.0)
        return (
            inset <= along <= length
            and -self.right_width <= lateral <= self.left_width
        )

    def boundary_margin(self, point: Point) -> float:
        """Lateral room to the nearest side; negative means outside."""
        _, lateral = self.measure(point)
        return min(self.left_width - lateral, lateral + self.right_width)


@dataclass(frozen=True)
class NodeArea:
    """Square junction around a route node, in world coordinates."""

    center: Point
    half_size: float

    def contains(self, point: Point) -> bool:
        return (
            abs(point[0] - self.center[0]) <= self.half_size
            and abs(point[1] - self.center[1]) <= self.half_size
        )


def game_heading_to_math(heading: float) -> float:
    """Convert Toontown's 0=+Y clockwise-looking heading to 0=+X CCW."""
    return (heading + 90.0) % 360.0


def signed_angle_error(target: float, current: float) -> float:
    """Shortest signed turn from current to target; positive means left."""
    return (target - current + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Route:
    graph: nx.Graph
    node_ids: tuple[Hashable, ...]
    points: tuple[Point, ...]
    corridors: tuple[CorridorArea, ...]
    node_areas: tuple[NodeArea, ...]
    start_distance: float
    target: Hashable


def corridor_area(start: Point, end: Point, edge_data: dict) -> CorridorArea:
    width = edge_data.get("width")
    width = DEFAULT_CORRIDOR_WIDTH if width is None else float(width)
    half_width = width / 2.0
    return CorridorArea(start, end, half_width, half_width)


def containing_or_nearest_corridor(
    graph: nx.Graph, position: Point, *, backbone_only: bool = False
) -> tuple[Hashable, Hashable, Point, float] | None:
    """The corridor edge to approach ``position`` from: (left, right, projected, t).

    Corridors whose rectangle contains the position win outright; otherwise
    the smallest perpendicular gap decides. Shared by
    :meth:`GraphPlanner._attach_target_door` (routing to an edgeless door)
    and :func:`door_standoff` (deriving the street-side entry direction), so
    both always pick the same corridor and the standoff lies on the route's
    final approach line.

    ``backbone_only`` skips edges touching avoid or entrance nodes -- for
    callers working on the full authored graph rather than a planning copy
    that has already removed them.
    """
    best: tuple[bool, float, Hashable, Hashable, Point, float] | None = None
    for left, right in graph.edges:
        if backbone_only and any(
            graph.nodes[node].get("avoid")
            or graph.nodes[node].get("type", "waypoint") in ENTRANCE_TYPES
            for node in (left, right)
        ):
            continue
        left_pos = tuple(graph.nodes[left]["pos"])
        right_pos = tuple(graph.nodes[right]["pos"])
        if distance(left_pos, right_pos) <= 0.0:
            # Self-loops and coincident-node edges carry no direction, so
            # there is nothing to project onto and their ``t`` is
            # meaningless. Graph editors can author them by accident;
            # skipping is the only sane reading.
            continue
        projected, t = project_to_segment(position, left_pos, right_pos)
        gap = distance(position, projected)
        contains = corridor_area(
            left_pos, right_pos, dict(graph.edges[left, right])
        ).contains(position)
        candidate = (not contains, gap, left, right, projected, t)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        return None
    return best[2], best[3], best[4], best[5]


def door_standoff(
    graph: nx.Graph,
    door: Hashable,
    *,
    standoff_distance: float = 6.0,
    minimum_gap: float = 1.0,
) -> Point | None:
    """The point ``standoff_distance`` units out from ``door`` into the street.

    "Into the street" is never authored on a door node, so it is derived the
    same two ways a route reaches the door:

    * A door with a persisted edge is approached along that edge, so the
      street direction points at its nearest non-coincident neighbour.
    * An edgeless door is approached along the perpendicular that
      :meth:`GraphPlanner._attach_target_door` splices -- the door projected
      onto its containing-or-nearest backbone corridor -- so the same
      projection is reused and the standoff lies ON the route's final
      approach line.

    Returns ``None`` when no direction can be trusted: no usable edges, or a
    projection gap under ``minimum_gap`` (a door authored on the corridor
    centreline has an ill-conditioned perpendicular -- which side of it is
    "the street" is a coin flip). Callers fall back to the plain
    steer-while-walking entry rather than aiming at a guessed point.
    """
    door_position = tuple(graph.nodes[door]["pos"])
    toward: Point | None = None
    if graph.degree(door) > 0:
        best_gap: float | None = None
        for neighbor in graph.neighbors(door):
            neighbor_position = tuple(graph.nodes[neighbor]["pos"])
            gap = distance(neighbor_position, door_position)
            if gap >= minimum_gap and (best_gap is None or gap < best_gap):
                best_gap, toward = gap, neighbor_position
    else:
        corridor = containing_or_nearest_corridor(
            graph, door_position, backbone_only=True
        )
        if corridor is not None:
            projected = corridor[2]
            if distance(projected, door_position) >= minimum_gap:
                toward = projected
    if toward is None:
        return None
    gap = distance(toward, door_position)
    return (
        door_position[0] + (toward[0] - door_position[0]) / gap * standoff_distance,
        door_position[1] + (toward[1] - door_position[1]) / gap * standoff_distance,
    )


def route_geometry(
    graph: nx.Graph, nodes: Iterable[Hashable]
) -> tuple[tuple[Point, ...], tuple[CorridorArea, ...], tuple[NodeArea, ...]]:
    """Points, corridors, and node areas for a node sequence in ``graph``.

    Shared by live planning and offline replay reconstruction, so recorded
    ``route_node_ids`` rebuild exactly the geometry the run drove with.
    """
    nodes = tuple(nodes)
    points = tuple(tuple(graph.nodes[node]["pos"]) for node in nodes)
    corridors = tuple(
        corridor_area(
            points[index],
            points[index + 1],
            dict(graph.edges[nodes[index], nodes[index + 1]]),
        )
        for index in range(len(points) - 1)
    )
    node_areas = tuple(
        NodeArea(
            point,
            (
                float(graph.nodes[nodes[index]]["area_size"])
                if graph.nodes[nodes[index]].get("area_size") is not None
                else (
                    0.0
                    if graph.nodes[nodes[index]].get("type") == "door"
                    else DEFAULT_NODE_AREA_SIZE
                )
            )
            / 2.0,
        )
        for index, point in enumerate(points)
    )
    return points, corridors, node_areas


class OffGraphError(ValueError):
    """The start position is further from the graph than the planner allows.

    A ``ValueError`` subclass on purpose: every existing caller catches
    ``ValueError`` around :meth:`GraphPlanner.plan` and must keep working
    unchanged.  What it adds is the two numbers a *recovery* needs -- how far
    off-graph the position read, and the limit it broke -- so a handler can
    tell "the OCR misread by 400 units" from "the toon is 50 units into a
    corner the graph does not cover" without parsing the message text.
    """

    def __init__(self, message: str, *, distance: float, maximum: float):
        super().__init__(message)
        self.distance = distance
        self.maximum = maximum


class GraphPlanner:
    """Plan from an arbitrary world coordinate without mutating the base graph."""

    START_NODE = "__route_start__"
    # Temporary node spliced onto a corridor when the requested target is a
    # door that carries no persisted edges (see ``_attach_target_door``).
    DOOR_ATTACH_NODE = "__door_attach__"

    def __init__(self, graph: nx.Graph, *, maximum_start_distance: float = 45.0):
        if graph is None or graph.number_of_nodes() == 0:
            raise ValueError("A non-empty graph is required")
        # Doors may sit geometrically on corridor boundaries without persisted
        # edges. They are not part of the street backbone and therefore must
        # not make an otherwise valid graph look disconnected. An edgeless
        # door can still be *targeted*: ``_attach_target_door`` wires it into
        # a per-plan graph copy for that route only (see plan()).
        routable = graph.subgraph(
            node
            for node, data in graph.nodes(data=True)
            if not data.get("avoid")
            and data.get("type", "waypoint") != "door"
        )
        if routable.number_of_nodes() == 0:
            raise ValueError("Navigation graph has no routable street-backbone nodes")
        if not nx.is_connected(routable):
            raise ValueError(
                "Navigation street backbone must be connected once avoid and door "
                "nodes are removed"
            )
        self.graph = graph
        self.maximum_start_distance = maximum_start_distance

    def resolve_target(
        self,
        *,
        target_label: str | None = None,
        target_id: Hashable | None = None,
    ) -> Hashable:
        if (target_label is None) == (target_id is None):
            raise ValueError("Specify exactly one of target_label or target_id")
        if target_id is not None:
            if target_id not in self.graph:
                raise ValueError(f"Unknown target node: {target_id}")
            if self.graph.nodes[target_id].get("avoid"):
                raise ValueError(f"Target node {target_id} is flagged avoid")
            return target_id
        matches = [
            node
            for node, data in self.graph.nodes(data=True)
            if data.get("label") == target_label
        ]
        if len(matches) != 1:
            raise ValueError(
                f'Expected one node labelled "{target_label}", found {len(matches)}'
            )
        if self.graph.nodes[matches[0]].get("avoid"):
            raise ValueError(f'Target "{target_label}" is flagged avoid')
        return matches[0]

    def _planning_graph(self, target: Hashable) -> nx.Graph:
        """Copy of the graph without hazards or entrance cut-throughs.

        Entrances (tunnels, doors) teleport the toon on contact, so a route
        may only reach one as its final target. Leaf entrances are kept: a
        shortest path can never pass through a dead end, and the toon often
        starts on the edge of the tunnel it just exited, which must remain
        available for start projection. Entrances with two or more edges
        could be routed through, so the non-target ones are removed; a graph
        whose only connection between two areas runs through an entrance will
        correctly fail to plan across it.
        """
        graph = self.graph.copy()
        graph.remove_nodes_from(
            [
                node
                for node, data in self.graph.nodes(data=True)
                if node != target
                and (
                    data.get("avoid")
                    or (
                        data.get("type", "waypoint") in ENTRANCE_TYPES
                        and self.graph.degree(node) >= 2
                    )
                )
            ]
        )
        return graph

    def _attach_target_door(self, graph: nx.Graph, target: Hashable) -> None:
        """Virtually connect an edgeless target door to the nearest corridor.

        Doors are commonly authored on a corridor boundary with no persisted
        edge (GRAPH_SCHEMA.md), so they are unreachable by ordinary routing.
        When such a door is the requested target we splice a temporary
        attachment node onto the corridor whose rectangle contains the door
        (or, failing that, the nearest corridor), then run a short final
        approach edge from that attachment point out to the doormat. The
        route therefore reaches the corridor normally and walks the last few
        units into the door.

        Only ``graph`` — a per-plan copy produced by ``_planning_graph`` — is
        touched; ``self.graph`` is never mutated, so other routes planned in
        the same session still see the door as unconnected. Doors that
        already carry an edge (the common degree-1 leaf door) are left alone
        and routed through their authored edge.
        """
        data = self.graph.nodes[target]
        if data.get("type", "waypoint") != "door":
            return
        if self.graph.degree(target) > 0:
            return
        door_position = tuple(data["pos"])
        corridor = containing_or_nearest_corridor(graph, door_position)
        if corridor is None:
            raise ValueError(
                f"Cannot attach door {target}: the graph has no corridor edges"
            )
        left, right, projected, t = corridor
        edge_data = dict(graph.edges[left, right])
        original_weight = float(
            edge_data.get(
                "weight",
                distance(
                    tuple(graph.nodes[left]["pos"]),
                    tuple(graph.nodes[right]["pos"]),
                ),
            )
        )
        split_data = {
            key: value for key, value in edge_data.items() if key != "weight"
        }
        graph.remove_edge(left, right)
        graph.add_node(
            self.DOOR_ATTACH_NODE, pos=projected, label=None, virtual=True
        )
        graph.add_edge(
            left, self.DOOR_ATTACH_NODE, weight=original_weight * t, **split_data
        )
        graph.add_edge(
            self.DOOR_ATTACH_NODE,
            right,
            weight=original_weight * (1.0 - t),
            **split_data,
        )
        # Final-approach edge out to the doormat. It inherits the corridor's
        # width so the walkable rectangle covers the perpendicular hop and the
        # follower's soft-zone / cruise-gate geometry stays sane; the approach
        # is short and falls inside the cruise hold-off range, so precise aim
        # (not the progress gate) drives the last few units into the door.
        graph.add_edge(
            self.DOOR_ATTACH_NODE,
            target,
            weight=distance(projected, door_position),
            **split_data,
        )

    def plan(
        self,
        start: Point,
        *,
        target_label: str | None = None,
        target_id: Hashable | None = None,
    ) -> Route:
        target = self.resolve_target(target_label=target_label, target_id=target_id)
        graph = self._planning_graph(target)
        self._attach_target_door(graph, target)

        closest: tuple[float, Hashable, Hashable, Point, float] | None = None
        for left, right in graph.edges:
            left_pos = tuple(graph.nodes[left]["pos"])
            right_pos = tuple(graph.nodes[right]["pos"])
            if distance(left_pos, right_pos) <= 0.0:
                # Degenerate edge (see _attach_target_door): splitting it would
                # collapse both halves back onto the same undirected edge and
                # leave START dangling off a point.
                continue
            projected, t = project_to_segment(start, left_pos, right_pos)
            candidate = (distance(start, projected), left, right, projected, t)
            if closest is None or candidate[0] < closest[0]:
                closest = candidate
        if closest is None:
            raise ValueError("Navigation graph has no edges of non-zero length")

        start_distance, left, right, projected, t = closest
        if start_distance > self.maximum_start_distance:
            raise OffGraphError(
                f"Position is {start_distance:.1f} units from the navigation graph "
                f"(maximum {self.maximum_start_distance:.1f})",
                distance=start_distance,
                maximum=self.maximum_start_distance,
            )

        graph.add_node(self.START_NODE, pos=projected, label=None, virtual=True)
        edge_data = dict(graph.edges[left, right])
        original_weight = float(
            edge_data.get(
                "weight",
                distance(tuple(graph.nodes[left]["pos"]), tuple(graph.nodes[right]["pos"])),
            )
        )
        graph.remove_edge(left, right)
        split_data = {key: value for key, value in edge_data.items() if key != "weight"}
        graph.add_edge(
            left, self.START_NODE, weight=original_weight * t, **split_data
        )
        graph.add_edge(
            self.START_NODE,
            right,
            weight=original_weight * (1.0 - t),
            **split_data,
        )

        try:
            nodes = tuple(
                nx.shortest_path(
                    graph,
                    source=self.START_NODE,
                    target=target,
                    weight="weight",
                )
            )
        except nx.NetworkXNoPath as error:
            raise ValueError(
                f"No route to {target}: every path crosses an avoided node "
                "or a non-target entrance"
            ) from error
        points, corridors, node_areas = route_geometry(graph, nodes)
        return Route(
            graph, nodes, points, corridors, node_areas, start_distance, target
        )


@dataclass(frozen=True)
class ControlCommand:
    forward: bool
    left: bool
    right: bool
    arrived: bool
    heading_error: float
    lookahead_point: Point
    distance_to_target: float
    segment_index: int
    # Remaining distance ALONG the route (projection -> ... -> final point).
    # ``distance_to_target`` is the straight-line distance to the final
    # point, which is the wrong progress metric on routes with detours: on
    # the danger loops it plateaus or grows for 100+ units of honest driving
    # and used to trip the mission's no-progress fail-stop. Additive with a
    # None default so hand-built commands and old telemetry stay valid.
    route_distance_remaining: float | None = None


class PathFollower:
    """Monotonic area-progressing follower for a route corridor.

    On a clear straight the raw pursuit error hovers near the steering
    deadband, so tiny lateral offsets used to produce bang-bang left/right
    chatter (turn key held ~half the cruise ticks). A geometry-derived
    progress gate suppresses those cosmetic corrections: when a turn key
    would be emitted, the follower first checks that the current facing still
    walks the toon down the corridor with room to spare, and if so keeps
    going straight. The gate passes only when the facing is within
    ``cruise_alignment_degrees`` of the corridor axis, a probe extrapolated
    ``cruise_probe_distance`` ahead stays inside the walkable set with at
    least ``cruise_wall_margin`` lateral clearance, and the target is farther
    than ``cruise_hold_off_distance`` (precise aim is restored on final
    approach). The wall margin is the only hysteresis: once a correction
    starts it keeps correcting until the probe clears the wall WITH margin,
    so there is no tuned angle band. Avoidance is untouched — suppression
    happens before any bias merge and ``street_runtime.apply_heading_bias``
    always re-derives the keys.
    """

    def __init__(
        self,
        points: Iterable[Point],
        *,
        corridors: Iterable[CorridorArea] | None = None,
        node_areas: Iterable[NodeArea] | None = None,
        lookahead_distance: float = 18.0,
        arrival_radius: float = 7.0,
        corridor_transition_depth: float = 2.0,
        boundary_soft_zone: float = 6.0,
        steering_deadband: float = 7.0,
        stop_to_turn_angle: float = 55.0,
        cruise_alignment_degrees: float = 30.0,
        cruise_probe_distance: float = 12.0,
        cruise_wall_margin: float = 2.0,
        cruise_hold_off_distance: float | None = None,
    ) -> None:
        """Build a follower over ``points`` (with optional corridor/node areas).

        Steering parameters:
          ``lookahead_distance`` — pure-pursuit look-ahead along the route.
          ``arrival_radius`` — contact radius when the final node area is
            zero-sized.
          ``corridor_transition_depth`` — longitudinal inset before progress
            advances into the next corridor.
          ``boundary_soft_zone`` — lateral band over which centreline pull
            fades back in near a wall.
          ``steering_deadband`` — |error| below which no turn key is emitted.
          ``stop_to_turn_angle`` — |error| above which forward is vetoed to
            pivot in place.

        Cruise progress gate (suppresses near-aligned turn chatter):
          ``cruise_alignment_degrees`` — max angle between facing and the
            current corridor axis for the gate to engage (default 30).
          ``cruise_probe_distance`` — how far ahead the facing is
            extrapolated to test walkability (default 12).
          ``cruise_wall_margin`` — lateral clearance the probe endpoint must
            keep inside its corridor; the sole hysteresis (default 2).
          ``cruise_hold_off_distance`` — inside this range to the target the
            gate is disabled so precise aim can hit the arrival area
            (default ``1.5 * lookahead_distance``).
        Setting either ``cruise_probe_distance`` or
        ``cruise_alignment_degrees`` to ``0.0`` (or below) disables the gate
        entirely.
        """
        self.points = tuple(points)
        if len(self.points) < 2:
            raise ValueError("A route needs at least two points")
        if corridors is None:
            half_width = DEFAULT_CORRIDOR_WIDTH / 2.0
            self.corridors = tuple(
                CorridorArea(start, end, half_width, half_width)
                for start, end in zip(self.points, self.points[1:])
            )
        else:
            self.corridors = tuple(corridors)
            if len(self.corridors) != len(self.points) - 1:
                raise ValueError("Corridor count must equal point count minus one")
        if node_areas is None:
            self.node_areas = tuple(
                NodeArea(point, arrival_radius) for point in self.points
            )
        else:
            self.node_areas = tuple(node_areas)
            if len(self.node_areas) != len(self.points):
                raise ValueError("Node-area count must equal point count")
        self.lookahead_distance = lookahead_distance
        self.arrival_radius = arrival_radius
        self.corridor_transition_depth = corridor_transition_depth
        self.boundary_soft_zone = boundary_soft_zone
        self.steering_deadband = steering_deadband
        self.stop_to_turn_angle = stop_to_turn_angle
        self.cruise_alignment_degrees = cruise_alignment_degrees
        self.cruise_probe_distance = cruise_probe_distance
        self.cruise_wall_margin = cruise_wall_margin
        self.cruise_hold_off_distance = (
            1.5 * lookahead_distance
            if cruise_hold_off_distance is None
            else cruise_hold_off_distance
        )
        self.segment_index = 0

    def _progress_projection(self, position: Point) -> tuple[Point, int]:
        final_segment = len(self.points) - 2
        # Progress is based on entering the next edge rectangle, not reaching
        # the shared node coordinate. A small longitudinal inset prevents GPS
        # noise at the node boundary from advancing early. Progress is
        # monotonic, so later avoidance never sends the follower backwards.
        while self.segment_index < final_segment and self.corridors[
            self.segment_index + 1
        ].contains(position, longitudinal_inset=self.corridor_transition_depth):
            self.segment_index += 1
        projected, _ = project_to_segment(
            position,
            self.points[self.segment_index],
            self.points[self.segment_index + 1],
        )
        return projected, self.segment_index

    def _route_remaining(self, projected: Point, segment_index: int) -> float:
        """Distance left along the route: projection -> segment end -> final.

        Monotonically decreasing under forward progress even where the route
        detours, unlike the straight-line ``distance_to_target`` (which is
        the wrong stall metric on detour routes — see ControlCommand).
        """
        remaining = distance(projected, self.points[segment_index + 1])
        for index in range(segment_index + 1, len(self.points) - 1):
            remaining += distance(self.points[index], self.points[index + 1])
        return remaining

    def _lookahead(self, projected: Point, segment_index: int) -> tuple[Point, int]:
        remaining = self.lookahead_distance
        cursor = projected
        for index in range(segment_index, len(self.points) - 1):
            end = self.points[index + 1]
            segment_length = distance(cursor, end)
            if segment_length >= remaining and segment_length > 0:
                ratio = remaining / segment_length
                return (
                    (
                        cursor[0] + ratio * (end[0] - cursor[0]),
                        cursor[1] + ratio * (end[1] - cursor[1]),
                    ),
                    index,
                )
            remaining -= segment_length
            cursor = end
        return self.points[-1], len(self.points) - 2

    def _soften_centerline_pull(
        self,
        position: Point,
        lookahead: Point,
        segment_index: int,
        lookahead_segment: int,
    ) -> Point:
        """Preserve lateral freedom in open corridor space.

        On a straight portion the target inherits the toon's lateral offset,
        so avoidance can use the street width without immediately fighting a
        centreline spring. Inside ``boundary_soft_zone`` that freedom fades
        continuously to zero, restoring the ordinary centreline correction.
        Turn lookahead remains centred so corners are still anticipated.
        """
        if lookahead_segment != segment_index:
            return lookahead
        area = self.corridors[segment_index]
        _, lateral = area.measure(position)
        if self.boundary_soft_zone <= 0.0:
            freedom = 0.0
        else:
            freedom = min(
                1.0,
                max(0.0, area.boundary_margin(position) / self.boundary_soft_zone),
            )
        length = area.length
        if length <= 0.0:
            return lookahead
        dx = area.end[0] - area.start[0]
        dy = area.end[1] - area.start[1]
        normal = (-dy / length, dx / length)
        return (
            lookahead[0] + normal[0] * lateral * freedom,
            lookahead[1] + normal[1] * lateral * freedom,
        )

    def _cruise_walkable(self, segment_index: int) -> tuple[
        tuple[CorridorArea, ...], tuple[NodeArea, ...]
    ]:
        """Walkable areas for the progress gate.

        Mirrors ``street_runtime.build_steering_context``: the active
        corridor plus the next one, and the node squares around them that
        actually have area (``half_size > 0``).
        """
        corridors = self.corridors[segment_index : segment_index + 2]
        nodes = tuple(
            area
            for area in self.node_areas[segment_index : segment_index + 3]
            if area.half_size > 0.0
        )
        return corridors, nodes

    def _cruise_gate_passes(
        self,
        position: Point,
        current_angle: float,
        segment_index: int,
        target_distance: float,
    ) -> bool:
        """Whether a near-aligned turn may be suppressed this tick.

        Passes only when the facing still progresses down the corridor with
        margin (see the class docstring). Positive-margin hysteresis lives
        entirely in ``cruise_wall_margin``; there is no tuned angle band.
        """
        if self.cruise_probe_distance <= 0.0 or self.cruise_alignment_degrees <= 0.0:
            return False
        # c. Not on final approach: precise aim is needed to hit the arrival
        # area, so the gate is off inside the hold-off range.
        if target_distance <= self.cruise_hold_off_distance:
            return False
        # a. Alignment against the CURRENT corridor axis (start -> end).
        axis = self.corridors[segment_index]
        axis_angle = degrees(
            atan2(axis.end[1] - axis.start[1], axis.end[0] - axis.start[0])
        )
        if abs(signed_angle_error(axis_angle, current_angle)) > self.cruise_alignment_degrees:
            return False
        # b. Probe stays walkable with margin: extrapolate the facing.
        facing = radians(current_angle)
        dx, dy = cos(facing), sin(facing)
        corridors, nodes = self._cruise_walkable(segment_index)
        midpoint = (
            position[0] + 0.5 * self.cruise_probe_distance * dx,
            position[1] + 0.5 * self.cruise_probe_distance * dy,
        )
        endpoint = (
            position[0] + self.cruise_probe_distance * dx,
            position[1] + self.cruise_probe_distance * dy,
        )

        def walkable(point: Point) -> bool:
            return any(area.contains(point) for area in corridors) or any(
                area.contains(point) for area in nodes
            )

        if not walkable(midpoint) or not walkable(endpoint):
            return False
        containing = [area for area in corridors if area.contains(endpoint)]
        if containing:
            # In a corridor: require lateral clearance. (A point contained
            # only in a NodeArea has no wall to clear, so margin is satisfied.)
            if max(area.boundary_margin(endpoint) for area in containing) < self.cruise_wall_margin:
                return False
        return True

    def walkable_areas(self, command: ControlCommand):
        """Areas the gap planner may steer within, for this command's segment.

        Exists so ``street_runtime.build_steering_context`` can ask the
        follower what is walkable instead of reaching into ``corridors`` and
        ``node_areas`` itself -- which is what lets a follower with no
        corridors at all (``FieldFollower``, whose walkable set is the zone's
        real collision geometry) satisfy the same seam.
        """
        segment = min(command.segment_index, len(self.corridors) - 1)
        return tuple(self.corridors[segment : segment + 2]) + tuple(
            area for area in self.node_areas[segment : segment + 3]
            if area.half_size > 0.0
        )

    def update(self, position: Point, game_heading: float) -> ControlCommand:
        target_distance = distance(position, self.points[-1])
        final_area = self.node_areas[-1]
        if (
            final_area.half_size <= 0.0
            and target_distance <= self.arrival_radius
        ) or (
            final_area.half_size > 0.0
            and final_area.contains(position)
        ):
            return ControlCommand(
                False,
                False,
                False,
                True,
                0.0,
                self.points[-1],
                target_distance,
                self.segment_index,
                route_distance_remaining=target_distance,
            )

        projected, segment_index = self._progress_projection(position)
        route_remaining = self._route_remaining(projected, segment_index)
        lookahead, lookahead_segment = self._lookahead(projected, segment_index)
        lookahead = self._soften_centerline_pull(
            position, lookahead, segment_index, lookahead_segment
        )
        target_angle = degrees(
            atan2(lookahead[1] - position[1], lookahead[0] - position[0])
        )
        current_angle = game_heading_to_math(game_heading)
        error = signed_angle_error(target_angle, current_angle)
        left = error > self.steering_deadband
        right = error < -self.steering_deadband
        forward = abs(error) <= self.stop_to_turn_angle
        # Progress gate: if a turn would fire but the current facing still
        # walks us down the corridor with margin, suppress the turn and keep
        # cruising. Only when ``forward`` is derived on — suppressing a turn
        # while forward is vetoed (a sharp corner where the toon is aligned
        # with the current axis but the lookahead points around the bend)
        # would freeze the toon: no turn, no motion. Avoidance is never
        # affected (this is the raw command, re-derived after any bias merge).
        if (left or right) and forward and self._cruise_gate_passes(
            position, current_angle, segment_index, target_distance
        ):
            left = right = False
        return ControlCommand(
            forward,
            left,
            right,
            False,
            error,
            lookahead,
            target_distance,
            segment_index,
            route_distance_remaining=route_remaining,
        )


def advance_simulation(
    position: Point,
    game_heading: float,
    command: ControlCommand,
    *,
    distance_per_step: float = 2.0,
    turn_per_step: float = 8.0,
) -> tuple[Point, float]:
    """Small deterministic kinematic model used by offline tests."""
    if command.left:
        game_heading = (game_heading + turn_per_step) % 360.0
    elif command.right:
        game_heading = (game_heading - turn_per_step) % 360.0
    if command.forward:
        angle = radians(game_heading_to_math(game_heading))
        position = (
            position[0] + distance_per_step * cos(angle),
            position[1] + distance_per_step * sin(angle),
        )
    return position, game_heading
