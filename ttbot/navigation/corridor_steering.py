"""Small candidate-heading policy for corridor navigation.

The policy deliberately has only three concerns: make longitudinal progress
through the active route corridor, do not step outside the street corridor,
and prefer headings that do not point toward detected cog name tags. Lateral
positions inside the target corridor are equivalent. Door avoidance remains a
separate final guard at the runtime integration seam.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin
from typing import Hashable, Iterable, Protocol, Sequence

from ttbot.navigation.cog_avoidance import DetectionThreat
from corridor_geometry import CorridorSegment
from ttbot.navigation.navigation import (
    ControlCommand,
    Point,
    game_heading_to_math,
    signed_angle_error,
)


class Corridor(Protocol):
    """The small part of :class:`StreetCorridor` needed by this policy."""

    def contains(self, point: Point) -> bool: ...

    def contains_node_square(self, node: Hashable, point: Point) -> bool: ...


@dataclass(frozen=True)
class RouteRegionProgress:
    segment_index: int
    arrived: bool


def advance_route_region(
    corridor: Corridor,
    route_node_ids: Sequence[Hashable],
    segment_index: int,
    position: Point,
) -> RouteRegionProgress:
    """Advance when the toon enters the next route node's square."""
    final_index = len(route_node_ids) - 1
    index = min(max(0, segment_index), max(0, final_index - 1))
    while index < final_index:
        next_index = index + 1
        if not corridor.contains_node_square(
            route_node_ids[next_index], position
        ):
            break
        if next_index == final_index:
            return RouteRegionProgress(index, True)
        index = next_index
    return RouteRegionProgress(index, False)


@dataclass(frozen=True)
class HeadingCandidate:
    """One scored option, exposed for telemetry and visualization."""

    relative_heading: float
    endpoint: Point
    safe: bool
    progress: float
    cog_danger: float
    switch_penalty: float
    score: float | None


@dataclass(frozen=True)
class CorridorDecision:
    """Compact explanation of a policy update."""

    goal: Point
    reference_heading: float
    selected_heading: float | None
    candidates: tuple[HeadingCandidate, ...]
    reason: str  # ``selected``, ``arrived``, or ``no_safe_heading``
    goal_region: str = "point"


class CorridorSteeringPolicy:
    """Choose a short safe step that balances route progress and cog danger."""

    def __init__(
        self,
        corridor: Corridor,
        *,
        candidate_headings: Iterable[float] = (-60, -30, 0, 30, 60),
        projection_distance: float = 10.0,
        arrival_radius: float = 7.0,
        steering_deadband: float = 7.0,
        stop_to_turn_angle: float = 55.0,
        cog_penalty: float = 14.0,
        cog_bearing_scale: float = 110.0,
        cog_danger_width: float = 45.0,
        direction_switch_penalty: float = 0.75,
        track_distance: float = 1.0,
        track_memory: int = 10,
    ) -> None:
        headings = tuple(float(value) for value in candidate_headings)
        if not headings:
            raise ValueError("candidate_headings must not be empty")
        if projection_distance <= 0.0:
            raise ValueError("projection_distance must be positive")
        if arrival_radius < 0.0:
            raise ValueError("arrival_radius must be non-negative")
        if cog_danger_width <= 0.0:
            raise ValueError("cog_danger_width must be positive")
        if track_distance <= 0.0 or track_memory < 2:
            raise ValueError("need track_distance > 0 and track_memory >= 2")
        self.corridor = corridor
        self.candidate_headings = headings
        self.projection_distance = projection_distance
        self.arrival_radius = arrival_radius
        self.steering_deadband = steering_deadband
        self.stop_to_turn_angle = stop_to_turn_angle
        self.cog_penalty = cog_penalty
        self.cog_bearing_scale = cog_bearing_scale
        self.cog_danger_width = cog_danger_width
        self.direction_switch_penalty = direction_switch_penalty
        self.track_distance = track_distance
        self.track_memory = track_memory
        self._last_turn = 0
        self._positions: deque[Point] = deque(maxlen=track_memory)

    def reset(self) -> None:
        self._last_turn = 0
        self._positions.clear()

    def _reference_heading(self, position: Point, game_heading: float) -> float:
        """Motion track while moving; OCR facing while stationary."""
        reference = game_heading
        for previous in reversed(self._positions):
            dx, dy = position[0] - previous[0], position[1] - previous[1]
            if hypot(dx, dy) >= self.track_distance:
                math_heading = degrees(atan2(dy, dx))
                reference = (math_heading - 90.0) % 360.0
                break
        self._positions.append(position)
        return reference

    @staticmethod
    def _turn_side(relative_heading: float, deadband: float = 1e-9) -> int:
        if relative_heading > deadband:
            return 1
        if relative_heading < -deadband:
            return -1
        return 0

    def _danger(self, relative_heading: float, threats: Iterable[DetectionThreat]) -> float:
        danger = 0.0
        for threat in threats:
            # Positive screen offset is right, while positive navigation angle
            # means left, hence the minus sign.
            threat_bearing = -threat.offset * self.cog_bearing_scale
            separation = abs(signed_angle_error(threat_bearing, relative_heading))
            overlap = max(0.0, 1.0 - separation / self.cog_danger_width)
            strength = max(0.0, threat.threat)
            if threat.blocking:
                strength = max(strength, threat.proximity)
            danger += strength * overlap
        return danger

    def _corridor_potential(
        self, point: Point, segment: CorridorSegment
    ) -> tuple[float, float, bool]:
        """Forward potential with no preference for lateral centering."""
        dx = segment.b[0] - segment.a[0]
        dy = segment.b[1] - segment.a[1]
        length = hypot(dx, dy)
        if length <= 0.0:
            return 0.0, 0.0, False
        ux, uy = dx / length, dy / length
        px, py = point[0] - segment.a[0], point[1] - segment.a[1]
        along = px * ux + py * uy
        lateral = ux * py - uy * px
        left = right = segment.width / 2.0
        lateral_excess = max(0.0, lateral - left, -lateral - right)
        longitudinal_excess = max(0.0, -along, along - length)
        outside_distance = hypot(lateral_excess, longitudinal_excess)
        potential = min(length, max(0.0, along)) - outside_distance
        return potential, along / length, lateral_excess == 0.0

    def update(
        self,
        position: Point,
        game_heading: float,
        goal: Point,
        threats: Iterable[DetectionThreat] = (),
        *,
        segment_index: int = 0,
        goal_segment: CorridorSegment | None = None,
    ) -> tuple[ControlCommand, CorridorDecision]:
        """Return a normal control command and its inspectable scoring decision."""
        target_distance = hypot(goal[0] - position[0], goal[1] - position[1])
        reference_heading = self._reference_heading(position, game_heading)
        start_potential = None
        goal_region = "edge" if goal_segment is not None else "point"
        if goal_segment is not None:
            start_potential, _, _ = self._corridor_potential(
                position, goal_segment
            )
            reached = False
        else:
            reached = target_distance <= self.arrival_radius
        if reached:
            self._last_turn = 0
            command = ControlCommand(False, False, False, True, 0.0, goal, target_distance, segment_index)
            return command, CorridorDecision(
                goal, reference_heading, None, (), "arrived", goal_region
            )

        current_angle = game_heading_to_math(reference_heading)
        threats = tuple(threats)
        candidates: list[HeadingCandidate] = []
        for relative in self.candidate_headings:
            angle = radians(current_angle + relative)
            endpoint = (
                position[0] + self.projection_distance * cos(angle),
                position[1] + self.projection_distance * sin(angle),
            )
            safe = self.corridor.contains(endpoint)
            if goal_segment is None:
                endpoint_distance = hypot(
                    goal[0] - endpoint[0], goal[1] - endpoint[1]
                )
                progress = target_distance - endpoint_distance
            else:
                endpoint_potential, _, _ = self._corridor_potential(
                    endpoint, goal_segment
                )
                progress = endpoint_potential - start_potential
            danger = self._danger(relative, threats)
            side = self._turn_side(relative)
            switching = self._last_turn != 0 and side != 0 and side != self._last_turn
            switch_cost = self.direction_switch_penalty if switching else 0.0
            score = progress - self.cog_penalty * danger - switch_cost if safe else None
            candidates.append(
                HeadingCandidate(relative, endpoint, safe, progress, danger, switch_cost, score)
            )

        safe_candidates = [candidate for candidate in candidates if candidate.safe]
        if not safe_candidates:
            command = ControlCommand(False, False, False, False, 0.0, goal, target_distance, segment_index)
            return command, CorridorDecision(
                goal,
                reference_heading,
                None,
                tuple(candidates),
                "no_safe_heading",
                goal_region,
            )

        # Stable tuple order resolves exact ties, which also makes replay output
        # deterministic.
        selected = max(safe_candidates, key=lambda candidate: candidate.score)
        error = selected.relative_heading
        left = error > self.steering_deadband
        right = error < -self.steering_deadband
        forward = abs(error) <= self.stop_to_turn_angle
        side = self._turn_side(error, self.steering_deadband)
        if side:
            self._last_turn = side
        command = ControlCommand(
            forward, left, right, False, error, goal, target_distance, segment_index
        )
        return command, CorridorDecision(
            goal,
            reference_heading,
            error,
            tuple(candidates),
            "selected",
            goal_region,
        )
