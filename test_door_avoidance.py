import unittest

import networkx as nx

from cog_avoidance import AvoidanceState
from door_avoidance import (
    DoorGuard,
    DoorGuardState,
    apply_door_guard,
    shape_away_direction,
)
from navigation import ControlCommand


# Game heading 270 faces math 0 degrees (+X); see game_heading_to_math.
FACING_PLUS_X = 270.0
FACING_MINUS_X = 90.0


def street_graph() -> nx.Graph:
    """A straight +X street with one shop door 10 units north of it."""
    graph = nx.Graph(name="test-street")
    graph.add_node(0, pos=(0.0, 0.0), label="start", type="waypoint")
    graph.add_node(1, pos=(60.0, 0.0), label="end", type="waypoint")
    graph.add_node(
        2, pos=(30.0, 10.0), label=None, type="door", building="North Shop"
    )
    graph.add_node(
        3, pos=(200.0, 10.0), label=None, type="door", building="Far Shop"
    )
    graph.add_edge(0, 1, weight=60.0)
    graph.add_edge(2, 1, weight=31.6)
    return graph


def head_on_graph() -> nx.Graph:
    """A door sitting directly on the +X line, dead ahead of the street."""
    graph = nx.Graph(name="test-head-on")
    graph.add_node(0, pos=(0.0, 0.0), label="start", type="waypoint")
    graph.add_node(
        1, pos=(30.0, 0.0), label=None, type="door", building="Dead Ahead"
    )
    graph.add_edge(0, 1, weight=30.0)
    return graph


def two_door_graph() -> nx.Graph:
    """Doors flanking the street on both sides at the same x."""
    graph = street_graph()
    graph.add_node(
        4, pos=(30.0, -10.0), label=None, type="door", building="South Shop"
    )
    graph.add_edge(4, 1, weight=31.6)
    return graph


def command(
    *,
    forward: bool = True,
    left: bool = False,
    right: bool = False,
    arrived: bool = False,
    heading_error: float = 0.0,
) -> ControlCommand:
    return ControlCommand(
        forward=forward,
        left=left,
        right=right,
        arrived=arrived,
        heading_error=heading_error,
        lookahead_point=(0.0, 0.0),
        distance_to_target=50.0,
        segment_index=0,
    )


def hold_turn_avoidance(away_direction: float) -> AvoidanceState:
    """A cog forward-block committed to an escape side (hold_turn)."""
    return AvoidanceState(
        heading_bias=35.0 * away_direction,
        forward_allowed=False,
        engaged=True,
        blocked=True,
        total_threat=1.0,
        raw_bias=35.0 * away_direction,
        threats=(),
        away_direction=away_direction,
        hold_turn=True,
        escaping=False,
    )


class ApproachVetoTests(unittest.TestCase):
    """Inside the guard radius and approach cone the toward-turn is vetoed."""

    def test_toward_turn_inside_cone_and_radius_is_suppressed(self) -> None:
        guard = DoorGuard()
        # 10 units from the door, door at bearing +36.9 (ahead-left).
        state = guard.assess(
            street_graph(), (22.0, 4.0), FACING_PLUS_X, target=None
        )
        self.assertTrue(state.veto_left)
        self.assertFalse(state.veto_right)
        self.assertFalse(state.block_forward)
        self.assertTrue(state.engaged)
        masked = apply_door_guard(command(left=True), state)
        self.assertFalse(masked.left)
        self.assertTrue(masked.forward)  # only the toward-turn is dropped
        # The away-turn stays available.
        away = apply_door_guard(command(right=True), state)
        self.assertTrue(away.right)

    def test_door_outside_guard_radius_is_ignored(self) -> None:
        guard = DoorGuard()
        # 31.6 units from the door: well outside the keep-out.
        state = guard.assess(
            street_graph(), (0.0, 0.0), FACING_PLUS_X, target=None
        )
        self.assertEqual(state.threats, ())
        self.assertFalse(state.engaged)
        untouched = command(left=True)
        self.assertIs(apply_door_guard(untouched, state), untouched)

    def test_tangential_pass_at_safe_distance_does_not_trigger(self) -> None:
        # Driving straight past the door, 10 units abeam: streets are lined
        # with doors, so a sideways door must never veto or block.
        guard = DoorGuard()
        state = guard.assess(
            street_graph(), (30.0, 0.0), FACING_PLUS_X, target=None
        )
        self.assertEqual(len(state.threats), 1)  # within radius, but abeam
        self.assertAlmostEqual(state.threats[0].bearing, 90.0, places=5)
        self.assertFalse(state.engaged)
        self.assertFalse(state.block_forward)
        untouched = command(forward=True, left=True)
        self.assertIs(apply_door_guard(untouched, state), untouched)


class InnerBlockTests(unittest.TestCase):
    """Inside the block radius with the door in front: stop and turn away."""

    def test_close_front_door_blocks_forward_and_turns_away(self) -> None:
        guard = DoorGuard()
        # 7.2 units, bearing +33.7 (ahead-left): block and turn RIGHT.
        state = guard.assess(
            street_graph(), (24.0, 6.0), FACING_PLUS_X, target=None
        )
        self.assertTrue(state.block_forward)
        self.assertEqual(state.away_direction, -1.0)
        masked = apply_door_guard(command(forward=True, left=True), state)
        self.assertFalse(masked.forward)
        self.assertFalse(masked.left)
        self.assertTrue(masked.right)

    def test_block_latch_holds_through_the_cone_hysteresis_band(self) -> None:
        guard = DoorGuard()
        graph = street_graph()
        position = (24.0, 6.0)
        first = guard.assess(graph, position, FACING_PLUS_X, target=None)
        self.assertTrue(first.block_forward)
        # Turned right by 30 degrees: bearing 63.7 is beyond the 60-degree
        # cone but inside the release margin — the block must hold.
        held = guard.assess(graph, position, 240.0, target=None)
        self.assertTrue(held.block_forward)
        self.assertEqual(held.away_direction, -1.0)
        # Turned right by 60 degrees: bearing 93.7 clears cone + margin.
        released = guard.assess(graph, position, 210.0, target=None)
        self.assertFalse(released.block_forward)

    def test_block_releases_by_distance_with_hysteresis(self) -> None:
        guard = DoorGuard()
        graph = street_graph()
        blocked = guard.assess(graph, (24.0, 6.0), FACING_PLUS_X, target=None)
        self.assertTrue(blocked.block_forward)
        # 15.6 units away: beyond block_radius * release factor.
        released = guard.assess(graph, (18.0, 0.0), FACING_PLUS_X, target=None)
        self.assertFalse(released.block_forward)

    def test_dead_ahead_door_blocks_with_a_stable_turn_side(self) -> None:
        guard = DoorGuard()
        graph = head_on_graph()
        state = guard.assess(graph, (23.0, 0.0), FACING_PLUS_X, target=None)
        self.assertTrue(state.block_forward)
        # Bearing ~0: the side comes from the last committed direction, and
        # it must not dither on the next tick.
        again = guard.assess(graph, (23.0, 0.0), FACING_PLUS_X, target=None)
        self.assertEqual(again.away_direction, state.away_direction)
        self.assertIn(state.away_direction, (-1.0, 1.0))


class TargetExemptionTests(unittest.TestCase):
    """The resolved leg target may legitimately be a door: never guard it."""

    def test_target_door_is_exempt(self) -> None:
        guard = DoorGuard()
        state = guard.assess(
            street_graph(), (24.0, 6.0), FACING_PLUS_X, target=2
        )
        self.assertEqual(state.threats, ())
        self.assertFalse(state.engaged)
        self.assertFalse(state.block_forward)
        untouched = command(forward=True)
        self.assertIs(apply_door_guard(untouched, state), untouched)

    def test_other_doors_still_guard_with_a_target_set(self) -> None:
        guard = DoorGuard()
        state = guard.assess(
            street_graph(), (24.0, 6.0), FACING_PLUS_X, target=3
        )
        self.assertTrue(state.block_forward)

    def test_latched_block_releases_if_the_door_becomes_the_target(
        self,
    ) -> None:
        guard = DoorGuard()
        graph = street_graph()
        blocked = guard.assess(graph, (24.0, 6.0), FACING_PLUS_X, target=None)
        self.assertTrue(blocked.block_forward)
        retargeted = guard.assess(graph, (24.0, 6.0), FACING_PLUS_X, target=2)
        self.assertFalse(retargeted.block_forward)


class TrackReferenceTests(unittest.TestCase):
    """Bearings follow the motion track, not a possibly-frozen OCR facing.

    Recording 20260722-110407, t~32.3-33.9 s: the smoothed heading froze at
    172.1 degrees while the toon arced right and drove straight onto door
    25's doormat — every facing-based bearing read the door as behind. The
    track reference is what makes the guard fire on that exact approach.
    """

    def test_motion_track_overrides_a_stale_facing(self) -> None:
        guard = DoorGuard()
        graph = head_on_graph()
        # March +X toward the dead-ahead door while the (stale) facing
        # claims the toon looks the OTHER way.
        state = None
        for x in (14.0, 16.0, 18.0, 20.0, 22.0):
            state = guard.assess(graph, (x, 0.0), FACING_MINUS_X, target=None)
        self.assertTrue(state.reference_from_track)
        self.assertTrue(state.block_forward)  # 8 units, dead ahead on track
        masked = apply_door_guard(command(forward=True, right=True), state)
        self.assertFalse(masked.forward)

    def test_stationary_toon_uses_the_facing(self) -> None:
        guard = DoorGuard()
        graph = head_on_graph()
        # Standing 8 units from the door but FACING AWAY: harmless, and the
        # facing (which OCR refreshes during in-place turns) is authoritative
        # while there is no motion.
        state = guard.assess(graph, (22.0, 0.0), FACING_MINUS_X, target=None)
        self.assertFalse(state.reference_from_track)
        self.assertFalse(state.engaged)
        self.assertAlmostEqual(abs(state.threats[0].bearing), 180.0, places=5)

    def test_track_expires_once_the_toon_stops(self) -> None:
        guard = DoorGuard(track_memory=4)
        graph = head_on_graph()
        for x in (14.0, 16.0, 18.0, 20.0, 22.0):
            guard.assess(graph, (x, 0.0), FACING_MINUS_X, target=None)
        # Stationary ticks flood the window; the reference falls back to
        # the facing, and with the door behind the block latch releases on
        # the cone hysteresis.
        state = None
        for _ in range(5):
            state = guard.assess(graph, (22.0, 0.0), FACING_MINUS_X, target=None)
        self.assertFalse(state.reference_from_track)
        self.assertFalse(state.block_forward)

    def test_reset_forgets_the_track(self) -> None:
        guard = DoorGuard()
        graph = head_on_graph()
        for x in (14.0, 16.0, 18.0, 20.0):
            guard.assess(graph, (x, 0.0), FACING_MINUS_X, target=None)
        guard.reset()
        # After a zone transition the old track must not leak into the new
        # coordinate frame: first assess falls back to the facing.
        state = guard.assess(graph, (22.0, 0.0), FACING_MINUS_X, target=None)
        self.assertFalse(state.reference_from_track)
        self.assertFalse(state.block_forward)


class EscapeShapingTests(unittest.TestCase):
    """A cog escape must prefer the door-free side at the integration seam."""

    def guard_state(self, graph: nx.Graph) -> DoorGuardState:
        # Driving +X with the graph's doors abeam.
        return DoorGuard().assess(graph, (30.0, 0.0), FACING_PLUS_X, target=None)

    def test_escape_toward_a_doored_side_is_flipped(self) -> None:
        state = self.guard_state(street_graph())
        self.assertTrue(state.door_on_left)
        self.assertFalse(state.door_on_right)
        avoidance = hold_turn_avoidance(1.0)  # cog says: escape LEFT
        shaped = shape_away_direction(avoidance, state)
        self.assertEqual(shaped.away_direction, -1.0)
        self.assertEqual(shaped.heading_bias, -avoidance.heading_bias)
        # The other hold_turn semantics survive the flip.
        self.assertTrue(shaped.hold_turn)
        self.assertFalse(shaped.forward_allowed)

    def test_escape_toward_the_door_free_side_is_kept(self) -> None:
        state = self.guard_state(street_graph())
        avoidance = hold_turn_avoidance(-1.0)  # already escaping RIGHT
        self.assertIs(shape_away_direction(avoidance, state), avoidance)

    def test_cog_geometry_wins_when_both_sides_are_doored(self) -> None:
        state = self.guard_state(two_door_graph())
        self.assertTrue(state.door_on_left)
        self.assertTrue(state.door_on_right)
        avoidance = hold_turn_avoidance(1.0)
        self.assertIs(shape_away_direction(avoidance, state), avoidance)

    def test_no_commitment_passes_through(self) -> None:
        state = self.guard_state(street_graph())
        uncommitted = AvoidanceState(
            heading_bias=4.0,
            forward_allowed=True,
            engaged=True,
            blocked=False,
            total_threat=0.2,
            raw_bias=4.0,
            threats=(),
            away_direction=0.0,
        )
        self.assertIs(shape_away_direction(uncommitted, state), uncommitted)
        self.assertIsNone(shape_away_direction(None, state))

    def test_missing_guard_state_passes_through(self) -> None:
        avoidance = hold_turn_avoidance(1.0)
        self.assertIs(shape_away_direction(avoidance, None), avoidance)


class ApplyDoorGuardTests(unittest.TestCase):
    def test_none_state_passes_through(self) -> None:
        # Coordinates not ready: the loops pass no guard state and the
        # command must flow through untouched.
        untouched = command(left=True)
        self.assertIs(apply_door_guard(untouched, None), untouched)

    def test_arrived_command_is_never_masked(self) -> None:
        guard = DoorGuard()
        state = guard.assess(
            street_graph(), (24.0, 6.0), FACING_PLUS_X, target=None
        )
        self.assertTrue(state.block_forward)
        arrived = command(forward=False, arrived=True)
        self.assertIs(apply_door_guard(arrived, state), arrived)

    def test_veto_without_a_key_change_returns_the_same_command(self) -> None:
        guard = DoorGuard()
        state = guard.assess(
            street_graph(), (22.0, 4.0), FACING_PLUS_X, target=None
        )
        self.assertTrue(state.veto_left)
        # The command never pressed the vetoed key: nothing to mask.
        untouched = command(forward=True, right=True)
        self.assertIs(apply_door_guard(untouched, state), untouched)


class ConstructionValidationTests(unittest.TestCase):
    def test_block_radius_must_not_exceed_guard_radius(self) -> None:
        with self.assertRaises(ValueError):
            DoorGuard(guard_radius=8.0, block_radius=9.0)

    def test_cones_must_be_ordered(self) -> None:
        with self.assertRaises(ValueError):
            DoorGuard(approach_cone_degrees=100.0, side_cone_degrees=90.0)


if __name__ == "__main__":
    unittest.main()
