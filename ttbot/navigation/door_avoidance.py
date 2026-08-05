"""World-space unnecessary-door avoidance: keep the toon off shop doormats.

Pure logic — no game, capture, or inference imports — mirroring the
cog-avoidance philosophy one layer down: cogs are screen-space hazards the
toon steers around; doors are WORLD-space hazards it must never walk onto.
Touching a shop door's doormat auto-opens the door and irreversibly pulls
the toon inside (zone transition -> mission FAILED). Recording
20260722-110407: after a correct cog-escape arc carried the toon ~25 units
off-route toward the storefronts, route correction drove it across the
doormat of door node 25 ("Sidesplitter's Mending", loopylane-danger) — the
door captured it at ~3.6-4.3 units from the door node and the mission died
on the honest "unexpected zone transition" backstop.

The guard assesses every DOOR node of the active graph EXCEPT the current
leg target (missions may legitimately target doors/buildings; the resolved
target node is exempt) against the toon's smoothed pose:

* **Keep-out veto** — within ``guard_radius`` of a non-target door whose
  bearing sits inside the approach cone, the turn key TOWARD the door is
  suppressed: turning left decreases the bearing of a door on the left, so
  a door at bearing ``(0, cone]`` vetoes the left key and vice versa.
* **Inner block** — within ``block_radius`` with the door inside the
  approach cone, forward is blocked outright and the turn away from the
  door is mandatory — the same never-steer-toward-the-hazard priority the
  cog layer uses. The block latches onto that door and releases with
  distance/cone hysteresis so it cannot flicker at the thresholds.

The gap planner additionally paints these door positions as blocked
bearing-wedges (via the SteeringContext built from this guard's threats),
so avoidance maneuvers are door-aware before this module's key-level veto
ever fires; the veto remains the last irreversible word because it is
track-referenced and survives a frozen OCR facing.

Reference direction: track, not facing
--------------------------------------
Bearings are measured against the toon's direction of MOTION (the track,
derived from recent smoothed positions) whenever it has actually moved,
falling back to the OCR facing only while stationary (e.g. turning in
place). The fatal window is exactly why: from t~32.3 s to t~33.9 s of
recording 20260722-110407 the smoothed OCR heading froze at 172.1 degrees
while the toon arced right and drove straight at door 25 — the facing-based
bearing read the door as behind-right (-70..-140 degrees) for the entire
approach, while the track bearing correctly reads it dead ahead (~-30..0
degrees). While the toon stands still all track samples converge, the
window empties, and the facing (which OCR does refresh during in-place
turns) takes over.

Calibration (loopylane-danger, recordings 20260722-110407 / 20260722-042637)
----------------------------------------------------------------------------
The door capture in the fatal recording engaged at ~3.6-4.3 units from the
door node (the doormat trigger is ~5-8 units in general). Healthy driving
distances to the nearest door: 78 s of clean loopylane-danger driving
(20260722-042637) has a p5 of 15.1 units, with only two sub-12 episodes —
door 34 at 7.7 units and door 35 at 10.4 units, BOTH passed with the door
outside the approach cone (behind / abeam of the track). Hence:

* ``guard_radius`` 13.0 — roughly 2x the doormat trigger, under the
  healthy p5 so ordinary street driving stays outside it almost always,
  and the cone keeps the two closer healthy passes quiet.
* ``block_radius`` 8.5 — the fatal approach crosses it at ~8.4 units with
  the door in the track cone, four-plus units before the mat; the healthy
  door-34 pass bottoms out at 7.7 units with the door far outside the
  cone, so it never blocks.
* ``approach_cone_degrees`` 60 — the fatal approach holds track bearings
  of ~0..-45 degrees inside 13 units; the healthy near passes sit at
  |bearing| >= ~70 degrees at their closest.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import atan2, degrees
from typing import Hashable

import networkx as nx

from ttbot.navigation.navigation import (
    ControlCommand,
    Point,
    distance,
    game_heading_to_math,
    signed_angle_error,
)


@dataclass(frozen=True)
class DoorThreat:
    """One non-target door inside the guard radius."""

    node: Hashable
    building: str | None
    position: Point
    distance: float
    bearing: float  # signed degrees from the reference direction; + = left


@dataclass(frozen=True)
class DoorGuardState:
    """Door-guard assessment for one tick.

    ``veto_left``/``veto_right`` suppress the turn key toward a coned door
    inside the guard radius; ``block_forward`` (with the mandatory
    ``away_direction``, same sign convention as the cog layer: positive =
    steer left) is the inner-radius hard stop. ``door_on_left``/
    ``door_on_right`` are the wider side flags consumed by escape-direction
    shaping. ``reference_from_track`` records whether bearings were
    measured against the motion track or the OCR facing fallback.
    """

    threats: tuple[DoorThreat, ...]
    veto_left: bool
    veto_right: bool
    block_forward: bool
    away_direction: float
    door_on_left: bool
    door_on_right: bool
    reference_from_track: bool

    @property
    def engaged(self) -> bool:
        """True when the guard would modify at least some command."""
        return self.veto_left or self.veto_right or self.block_forward

    @property
    def nearest(self) -> DoorThreat | None:
        if not self.threats:
            return None
        return min(self.threats, key=lambda threat: threat.distance)

    @property
    def escape_direction(self) -> float:
        """A definite rotation side away from the vetoing doors (FM-19).

        ``away_direction`` while the inner block is latched — that one is the
        planner's own committed side. Otherwise the side away from the
        nearest door on a vetoed side: a door vetoes the turn TOWARD it, and
        rotating the other way is what carries it out of the approach cone
        and releases the veto. Falls back to the lone veto flag and finally
        LEFT, so a caller with every key off can always name one (+1 = left,
        -1 = right, as everywhere else).
        """
        if self.block_forward and self.away_direction != 0.0:
            return self.away_direction
        vetoed = [
            threat
            for threat in self.threats
            if (threat.bearing > 0.0 and self.veto_left)
            or (threat.bearing < 0.0 and self.veto_right)
        ]
        if vetoed:
            nearest = min(vetoed, key=lambda threat: threat.distance)
            return -1.0 if nearest.bearing > 0.0 else 1.0
        if self.veto_left != self.veto_right:
            return -1.0 if self.veto_left else 1.0
        return 1.0


class DoorGuard:
    """Stateful world-space door keep-out with track memory and hysteresis.

    All constants are constructor parameters so stress runs can retune
    them; the defaults carry the calibration described in the module
    docstring.

    Parameters
    ----------
    guard_radius:
        Distance (world units) within which a non-target door becomes a
        threat: its toward-turn key is suppressed while it sits inside the
        approach cone, and its side flag feeds escape shaping.
    block_radius:
        The inner hard-stop radius: a coned door this close blocks forward
        and mandates the away-turn.
    approach_cone_degrees:
        Half-angle of the approach cone around the reference direction.
        Doors outside it are being passed tangentially and must not
        trigger — streets are lined with doors.
    side_cone_degrees:
        Half-plane cone for the ``door_on_left``/``door_on_right`` shaping
        flags: wider than the approach cone because an escape arc TURNS
        toward its chosen side, so a door merely abeam of that side is
        still in its future path.
    block_release_distance_factor:
        The block latch releases by distance only beyond
        ``block_radius * factor`` — hysteresis against re-latching jitter
        on the radius boundary.
    block_release_cone_margin_degrees:
        The block latch releases by bearing only beyond
        ``approach_cone + margin`` — the away-turn must rotate the door
        clearly out of the cone, not merely to its edge.
    direction_epsilon_degrees:
        |bearing| below which a blocking door counts as dead ahead and the
        away side is taken from the last committed direction instead of
        the bearing's sign, keeping the escape turn stable.
    track_distance:
        Minimum displacement (world units) between two position samples
        for their difference to define the track direction. At ~0.3 units
        per tick this makes the track ~0.1 s fresh.
    track_memory:
        How many recent positions are remembered. Once the toon has been
        stationary for this many ticks the window holds no displaced
        sample and bearings fall back to the OCR facing.
    target_door_match_distance:
        When a ``target_door`` is given to :meth:`assess` as a *position*
        (a 2-tuple) rather than a node id, a door node counts as the
        whitelisted target when its position is within this many world
        units of it.
    """

    def __init__(
        self,
        *,
        guard_radius: float = 13.0,
        block_radius: float = 8.5,
        approach_cone_degrees: float = 60.0,
        side_cone_degrees: float = 90.0,
        block_release_distance_factor: float = 1.3,
        block_release_cone_margin_degrees: float = 20.0,
        direction_epsilon_degrees: float = 5.0,
        track_distance: float = 1.0,
        track_memory: int = 10,
        target_door_match_distance: float = 2.0,
    ) -> None:
        if not 0.0 < block_radius <= guard_radius:
            raise ValueError("block_radius must be in (0, guard_radius]")
        if not 0.0 < approach_cone_degrees <= side_cone_degrees <= 180.0:
            raise ValueError(
                "need 0 < approach_cone_degrees <= side_cone_degrees <= 180"
            )
        if block_release_distance_factor < 1.0:
            raise ValueError("block_release_distance_factor must be >= 1")
        if block_release_cone_margin_degrees < 0.0:
            raise ValueError("block_release_cone_margin_degrees must be >= 0")
        if track_distance <= 0.0 or track_memory < 2:
            raise ValueError("need track_distance > 0 and track_memory >= 2")
        self.guard_radius = guard_radius
        self.block_radius = block_radius
        self.approach_cone_degrees = approach_cone_degrees
        self.side_cone_degrees = side_cone_degrees
        self.block_release_distance_factor = block_release_distance_factor
        self.block_release_cone_margin_degrees = block_release_cone_margin_degrees
        self.direction_epsilon_degrees = direction_epsilon_degrees
        self.track_distance = track_distance
        self.track_memory = track_memory
        self.target_door_match_distance = target_door_match_distance
        self.reset()

    def reset(self) -> None:
        """Forget track history and the block latch (zone transition)."""
        self._positions: deque[Point] = deque(maxlen=self.track_memory)
        self._block_node: Hashable | None = None
        self._block_direction = 0.0
        self._last_direction = 1.0

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def _reference_direction(
        self, position: Point, heading: float
    ) -> tuple[float, bool]:
        """(math degrees, from_track) — motion track, else the OCR facing.

        The most recent remembered position at least ``track_distance``
        away defines the track. The fatal recording's frozen OCR heading
        (see the module docstring) is why motion outranks facing.
        """
        for previous in reversed(self._positions):
            if distance(previous, position) >= self.track_distance:
                return (
                    degrees(
                        atan2(
                            position[1] - previous[1],
                            position[0] - previous[0],
                        )
                    ),
                    True,
                )
        return game_heading_to_math(heading), False

    @staticmethod
    def _is_position(value: object) -> bool:
        """True when ``value`` looks like a world position (a 2-number tuple)."""
        return (
            isinstance(value, tuple)
            and len(value) == 2
            and all(isinstance(component, (int, float)) for component in value)
        )

    def _is_target_door(
        self,
        node: Hashable,
        data: dict,
        target: Hashable | None,
        target_door: Hashable | Point | None,
    ) -> bool:
        """Whether a door node is the one we are deliberately entering.

        Whitelisted (never a threat, never vetoed, never a wedge) when it is
        the resolved leg ``target`` OR matches ``target_door`` — the latter
        given either as a node id or as a world position within
        ``target_door_match_distance`` of the door.
        """
        if node == target:
            return True
        if target_door is None:
            return False
        if self._is_position(target_door):
            return (
                distance(tuple(data["pos"]), target_door)
                <= self.target_door_match_distance
            )
        return node == target_door

    def _door_nodes(
        self,
        graph: nx.Graph,
        target: Hashable | None,
        target_door: Hashable | Point | None,
    ):
        for node, data in graph.nodes(data=True):
            if data.get("type", "waypoint") != "door":
                continue
            if self._is_target_door(node, data, target, target_door):
                continue
            yield node, data

    def _door_geometry(
        self, position: Point, reference: float, door_position: Point
    ) -> tuple[float, float]:
        """(distance, signed bearing) of a door from the reference direction."""
        door_direction = degrees(
            atan2(
                door_position[1] - position[1],
                door_position[0] - position[0],
            )
        )
        return (
            distance(position, door_position),
            signed_angle_error(door_direction, reference),
        )

    # ------------------------------------------------------------------
    # Assessment
    # ------------------------------------------------------------------

    def _update_block(
        self,
        graph: nx.Graph,
        target: Hashable | None,
        target_door: Hashable | Point | None,
        position: Point,
        reference: float,
        threats: list[DoorThreat],
    ) -> None:
        if self._block_node is not None:
            # Latch maintenance: hold the block until the latched door is
            # clearly released by distance OR rotated clearly out of the
            # cone (both with hysteresis margins) — or stops being a
            # hazard at all (became the target / left the graph).
            node = self._block_node
            if (
                node not in graph
                or self._is_target_door(
                    node, graph.nodes[node], target, target_door
                )
            ):
                self._block_node = None
            else:
                door_distance, bearing = self._door_geometry(
                    position, reference, tuple(graph.nodes[node]["pos"])
                )
                released = (
                    door_distance
                    >= self.block_radius * self.block_release_distance_factor
                    or abs(bearing)
                    >= self.approach_cone_degrees
                    + self.block_release_cone_margin_degrees
                )
                if released:
                    self._block_node = None
        if self._block_node is None:
            candidates = [
                threat
                for threat in threats
                if threat.distance <= self.block_radius
                and abs(threat.bearing) <= self.approach_cone_degrees
            ]
            if candidates:
                worst = min(candidates, key=lambda threat: threat.distance)
                self._block_node = worst.node
                if worst.bearing > self.direction_epsilon_degrees:
                    away = -1.0  # door on the left: turn right
                elif worst.bearing < -self.direction_epsilon_degrees:
                    away = 1.0  # door on the right: turn left
                else:
                    away = self._last_direction  # dead ahead: stay committed
                self._block_direction = away
                self._last_direction = away

    def assess(
        self,
        graph: nx.Graph,
        position: Point,
        heading: float,
        *,
        target: Hashable | None = None,
        target_door: Hashable | Point | None = None,
    ) -> DoorGuardState:
        """Assess every non-target door against the toon's smoothed pose.

        ``heading`` is the game heading from the coordinate panel; the
        caller must only invoke this while coordinates are READY (the
        guard has no meaning on stale or missing pose data). ``target`` is
        the resolved current leg target node — exempt because a mission
        may legitimately walk into its target door.

        ``target_door`` is the door the toon is deliberately entering, given
        as a node id or a world position. It is whitelisted exactly like
        ``target`` (never a threat, never vetoed, never a wedge — since the
        gap planner's door wedges are built from ``threats``), so a mission
        that separates its abstract leg target from the concrete door being
        walked into can whitelist the latter explicitly. Every OTHER door is
        still assessed and hard-avoided.
        """
        reference, from_track = self._reference_direction(position, heading)
        self._positions.append(position)

        threats: list[DoorThreat] = []
        for node, data in self._door_nodes(graph, target, target_door):
            door_position = tuple(data["pos"])
            door_distance, bearing = self._door_geometry(
                position, reference, door_position
            )
            if door_distance <= self.guard_radius:
                threats.append(
                    DoorThreat(
                        node=node,
                        building=data.get("building"),
                        position=door_position,
                        distance=door_distance,
                        bearing=bearing,
                    )
                )
        threats.sort(key=lambda threat: threat.distance)

        veto_left = any(
            0.0 < threat.bearing <= self.approach_cone_degrees
            for threat in threats
        )
        veto_right = any(
            -self.approach_cone_degrees <= threat.bearing < 0.0
            for threat in threats
        )
        door_on_left = any(
            0.0 < threat.bearing <= self.side_cone_degrees
            for threat in threats
        )
        door_on_right = any(
            -self.side_cone_degrees <= threat.bearing < 0.0
            for threat in threats
        )

        self._update_block(graph, target, target_door, position, reference, threats)
        blocked = self._block_node is not None

        return DoorGuardState(
            threats=tuple(threats),
            veto_left=veto_left,
            veto_right=veto_right,
            block_forward=blocked,
            away_direction=self._block_direction if blocked else 0.0,
            door_on_left=door_on_left,
            door_on_right=door_on_right,
            reference_from_track=from_track,
        )


def apply_door_guard(
    command: ControlCommand, guard: DoorGuardState | None
) -> ControlCommand:
    """Mask a merged follower command with the door guard's keep-out.

    Layered AFTER :func:`street_runtime.apply_heading_bias`: the cog layer
    proposes, the door guard disposes. Inside the inner radius the command
    becomes stop-and-turn-away outright; inside the guard radius only the
    turn key toward a coned door is dropped. The guard never ADDS forward
    or re-enables anything the cog layer vetoed. ``guard`` is None while
    coordinates are not ready — the command passes through untouched.

    It does add a TURN, in one case: when the veto removes the last surviving
    key and forward was already off, the result would be a key-free tick and
    a toon standing still until the stall watchdog resets the run (FM-19 —
    the guard's own half of it, reached with a perfectly large bias when the
    gap planner chose the very turn a door forbids). It then commands
    ``escape_direction`` instead. That turn may point at a cog the gap
    planner was steering away from, which is the accepted trade: rotating in
    place cannot walk into a cog, whereas a door is irreversible and a frozen
    toon is a lost run. Forward is still never granted — that part is the
    irreversibility rule (FM-8) and stays absolute.
    """
    if guard is None or command.arrived or not guard.engaged:
        return command
    forward, left, right = command.forward, command.left, command.right
    if guard.block_forward:
        forward = False
        left = guard.away_direction > 0.0
        right = guard.away_direction < 0.0
    else:
        if guard.veto_left:
            left = False
        if guard.veto_right:
            right = False
        if not (forward or left or right):
            direction = guard.escape_direction
            left = direction > 0.0
            right = direction < 0.0
    if (forward, left, right) == (command.forward, command.left, command.right):
        return command
    return replace(command, forward=forward, left=left, right=right)
