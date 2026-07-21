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
    start_distance: float
    target: Hashable


class GraphPlanner:
    """Plan from an arbitrary world coordinate without mutating the base graph."""

    START_NODE = "__route_start__"

    def __init__(self, graph: nx.Graph, *, maximum_start_distance: float = 45.0):
        if graph is None or graph.number_of_nodes() == 0:
            raise ValueError("A non-empty graph is required")
        routable = graph.subgraph(
            node
            for node, data in graph.nodes(data=True)
            if not data.get("avoid")
        )
        if routable.number_of_nodes() == 0:
            raise ValueError("Navigation graph has no routable (non-avoid) nodes")
        if not nx.is_connected(routable):
            raise ValueError(
                "Navigation graph must be connected once avoid nodes are removed"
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

    def plan(
        self,
        start: Point,
        *,
        target_label: str | None = None,
        target_id: Hashable | None = None,
    ) -> Route:
        target = self.resolve_target(target_label=target_label, target_id=target_id)
        graph = self._planning_graph(target)

        closest: tuple[float, Hashable, Hashable, Point, float] | None = None
        for left, right in graph.edges:
            left_pos = tuple(graph.nodes[left]["pos"])
            right_pos = tuple(graph.nodes[right]["pos"])
            projected, t = project_to_segment(start, left_pos, right_pos)
            candidate = (distance(start, projected), left, right, projected, t)
            if closest is None or candidate[0] < closest[0]:
                closest = candidate
        if closest is None:
            raise ValueError("Navigation graph has no edges")

        start_distance, left, right, projected, t = closest
        if start_distance > self.maximum_start_distance:
            raise ValueError(
                f"Position is {start_distance:.1f} units from the navigation graph "
                f"(maximum {self.maximum_start_distance:.1f})"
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
        graph.add_edge(left, self.START_NODE, weight=original_weight * t)
        graph.add_edge(self.START_NODE, right, weight=original_weight * (1.0 - t))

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
        points = tuple(tuple(graph.nodes[node]["pos"]) for node in nodes)
        return Route(graph, nodes, points, start_distance, target)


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


class PathFollower:
    """Monotonic look-ahead follower for a planned world-coordinate polyline."""

    def __init__(
        self,
        points: Iterable[Point],
        *,
        lookahead_distance: float = 18.0,
        arrival_radius: float = 7.0,
        steering_deadband: float = 7.0,
        stop_to_turn_angle: float = 55.0,
    ) -> None:
        self.points = tuple(points)
        if len(self.points) < 2:
            raise ValueError("A route needs at least two points")
        self.lookahead_distance = lookahead_distance
        self.arrival_radius = arrival_radius
        self.steering_deadband = steering_deadband
        self.stop_to_turn_angle = stop_to_turn_angle
        self.segment_index = 0

    def _progress_projection(self, position: Point) -> tuple[Point, int]:
        final_segment = len(self.points) - 2
        candidates = []
        for index in range(
            self.segment_index,
            min(final_segment, self.segment_index + 2) + 1,
        ):
            projected, t = project_to_segment(
                position, self.points[index], self.points[index + 1]
            )
            candidates.append((distance(position, projected), index, projected, t))
        _, index, projected, t = min(candidates, key=lambda item: item[0])
        if t >= 0.96 and index < final_segment:
            index += 1
            projected, _ = project_to_segment(
                position, self.points[index], self.points[index + 1]
            )
        self.segment_index = max(self.segment_index, index)
        return projected, self.segment_index

    def _lookahead(self, projected: Point, segment_index: int) -> Point:
        remaining = self.lookahead_distance
        cursor = projected
        for index in range(segment_index, len(self.points) - 1):
            end = self.points[index + 1]
            segment_length = distance(cursor, end)
            if segment_length >= remaining and segment_length > 0:
                ratio = remaining / segment_length
                return (
                    cursor[0] + ratio * (end[0] - cursor[0]),
                    cursor[1] + ratio * (end[1] - cursor[1]),
                )
            remaining -= segment_length
            cursor = end
        return self.points[-1]

    def update(self, position: Point, game_heading: float) -> ControlCommand:
        target_distance = distance(position, self.points[-1])
        if target_distance <= self.arrival_radius:
            return ControlCommand(
                False,
                False,
                False,
                True,
                0.0,
                self.points[-1],
                target_distance,
                self.segment_index,
            )

        projected, segment_index = self._progress_projection(position)
        lookahead = self._lookahead(projected, segment_index)
        target_angle = degrees(
            atan2(lookahead[1] - position[1], lookahead[0] - position[0])
        )
        current_angle = game_heading_to_math(game_heading)
        error = signed_angle_error(target_angle, current_angle)
        left = error > self.steering_deadband
        right = error < -self.steering_deadband
        forward = abs(error) <= self.stop_to_turn_angle
        return ControlCommand(
            forward,
            left,
            right,
            False,
            error,
            lookahead,
            target_distance,
            segment_index,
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
