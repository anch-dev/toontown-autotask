import unittest

import networkx as nx

from ttbot.navigation.door_avoidance import DoorGuard, DoorGuardState, apply_door_guard
from ttbot.navigation.navigation import ControlCommand, PathFollower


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


def two_sided_graph() -> nx.Graph:
    """Doors on BOTH sides of the +X line, both coned, neither in the block
    radius: the toon at the origin has 11.2 units to the left-hand door and
    9.5 to the right-hand one."""
    graph = nx.Graph(name="test-two-sided")
    graph.add_node(0, pos=(0.0, 0.0), label="start", type="waypoint")
    graph.add_node(1, pos=(60.0, 0.0), label="end", type="waypoint")
    graph.add_node(2, pos=(10.0, 5.0), type="door", building="Left Shop")
    graph.add_node(3, pos=(9.0, -3.0), type="door", building="Right Shop")
    graph.add_edge(0, 1, weight=60.0)
    return graph


class KeyFreeTickTests(unittest.TestCase):
    """FM-19: a forward-vetoed tick must never release every key.

    The upstream gap planner has already vetoed forward (a wedge covers dead
    ahead) and chose the one turn this guard forbids -- reachable whenever the
    guard's track-referenced bearings disagree with the planner's
    facing-referenced ones. Dropping that last key left the toon standing
    completely still: nothing moved, so the next tick was identical, and the
    only way out was the stall watchdog's full return-to-playground reset.
    """

    def test_veto_of_the_last_turn_key_commands_the_away_turn(self) -> None:
        guard = DoorGuard()
        # 10 units out, door at bearing +36.9 (ahead-left): veto_left, no block.
        state = guard.assess(
            street_graph(), (22.0, 4.0), FACING_PLUS_X, target=None
        )
        self.assertTrue(state.veto_left)
        self.assertFalse(state.block_forward)
        masked = apply_door_guard(command(forward=False, left=True), state)
        self.assertFalse(masked.forward)  # doors never win forward back
        self.assertFalse(masked.left)  # ...nor the turn toward the door
        self.assertTrue(masked.right)  # door on the left => rotate right

    def test_an_already_key_free_command_gets_a_turn(self) -> None:
        # The planner emitted nothing at all (its own half of FM-19, fixed in
        # apply_heading_bias): the guard must not pass a freeze through either.
        guard = DoorGuard()
        state = guard.assess(
            street_graph(), (22.0, 4.0), FACING_PLUS_X, target=None
        )
        masked = apply_door_guard(command(forward=False), state)
        self.assertFalse(masked.forward)
        self.assertTrue(masked.right)

    def test_both_sides_vetoed_turns_away_from_the_nearest_door(self) -> None:
        guard = DoorGuard()
        state = guard.assess(
            two_sided_graph(), (0.0, 0.0), FACING_PLUS_X, target=None
        )
        self.assertTrue(state.veto_left)
        self.assertTrue(state.veto_right)
        self.assertFalse(state.block_forward)
        self.assertEqual(state.nearest.building, "Right Shop")
        masked = apply_door_guard(command(forward=False, left=True), state)
        self.assertFalse(masked.forward)
        self.assertTrue(masked.left)  # away from the nearer right-hand door
        self.assertFalse(masked.right)

    def test_a_surviving_key_is_left_alone(self) -> None:
        # No freeze to break: the away-turn survived the veto, so the guard
        # must not substitute anything.
        guard = DoorGuard()
        state = guard.assess(
            street_graph(), (22.0, 4.0), FACING_PLUS_X, target=None
        )
        masked = apply_door_guard(command(forward=False, right=True), state)
        self.assertTrue(masked.right)
        self.assertFalse(masked.left)
        self.assertFalse(masked.forward)

    def test_the_escape_turn_never_grants_forward(self) -> None:
        # FM-8: doors are irreversible, so no branch of the guard may hand
        # forward back. Sweep the guard band on the approach to a door.
        guard = DoorGuard()
        graph = street_graph()
        for x in (18.0, 20.0, 22.0, 24.0, 26.0):
            state = guard.assess(graph, (x, 4.0), FACING_PLUS_X, target=None)
            masked = apply_door_guard(command(forward=False, left=True), state)
            self.assertFalse(masked.forward, f"forward granted at x={x}")
            if state.engaged:
                self.assertNotEqual(
                    masked.left, masked.right, f"key-free tick at x={x}"
                )

    def test_escape_direction_defaults_to_left_with_nothing_to_go_on(
        self,
    ) -> None:
        # Hand-built degenerate state (no threats, no block): still a side.
        state = DoorGuardState(
            threats=(),
            veto_left=True,
            veto_right=True,
            block_forward=False,
            away_direction=0.0,
            door_on_left=False,
            door_on_right=False,
            reference_from_track=False,
        )
        self.assertEqual(state.escape_direction, 1.0)


class DoorWedgeSeamTests(unittest.TestCase):
    """Door awareness now lives in the gap planner's SteeringContext.

    Escape-side shaping (the old shape_away_direction) is gone: the
    integration seam feeds the guard's assessed door positions into
    build_steering_context, the planner paints them as blocked wedges,
    and gap choices avoid shopfronts before the key-level veto fires.
    """

    def test_steering_context_carries_the_guarded_door_positions(self) -> None:
        from ttbot.mission.street_runtime import build_steering_context

        graph = street_graph()
        position = (30.0, 0.0)
        state = DoorGuard().assess(graph, position, FACING_PLUS_X, target=None)
        self.assertEqual([threat.node for threat in state.threats], [2])
        follower = PathFollower(((0.0, 0.0), (60.0, 0.0)))
        base = follower.update(position, FACING_PLUS_X)
        context = build_steering_context(
            follower, base, position, FACING_PLUS_X, state
        )
        self.assertEqual(context.door_positions, ((30.0, 10.0),))
        self.assertEqual(context.position, position)
        self.assertEqual(context.route_heading_error, base.heading_error)

    def test_missing_guard_state_yields_no_door_wedges(self) -> None:
        from ttbot.mission.street_runtime import build_steering_context

        follower = PathFollower(((0.0, 0.0), (60.0, 0.0)))
        base = follower.update((30.0, 0.0), FACING_PLUS_X)
        context = build_steering_context(
            follower, base, (30.0, 0.0), FACING_PLUS_X, None
        )
        self.assertEqual(context.door_positions, ())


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


def two_door_graph() -> nx.Graph:
    """A +X street flanked by two doors: A ahead-left, B ahead-right.

    From the origin facing +X, both sit inside the guard radius but beyond
    the block radius, on opposite sides of the approach cone — so A's
    toward-turn is the left key and B's is the right key.
    """
    graph = nx.Graph(name="two-door")
    graph.add_node(0, pos=(0.0, 0.0), label="start", type="waypoint")
    graph.add_node(1, pos=(120.0, 0.0), label="end", type="waypoint")
    graph.add_node(2, pos=(10.0, 6.0), label=None, type="door", building="Door A")
    graph.add_node(3, pos=(11.0, -5.0), label=None, type="door", building="Door B")
    graph.add_edge(0, 1, weight=120.0)
    return graph


class TargetDoorWhitelistTests(unittest.TestCase):
    """The door we deliberately enter is exempt; every other door is not."""

    def test_target_by_node_id_whitelists_only_that_door(self) -> None:
        guard = DoorGuard()
        state = guard.assess(
            two_door_graph(), (0.0, 0.0), FACING_PLUS_X, target_door=2
        )
        threat_nodes = {threat.node for threat in state.threats}
        self.assertNotIn(2, threat_nodes)  # target door A excluded
        self.assertIn(3, threat_nodes)  # hazard door B still assessed
        # A (left) is whitelisted so its toward-turn is not vetoed; B (right)
        # is still a hazard so its toward-turn (right) stays vetoed.
        self.assertFalse(state.veto_left)
        self.assertTrue(state.veto_right)

    def test_target_by_position_whitelists_the_matching_door(self) -> None:
        guard = DoorGuard()
        state = guard.assess(
            two_door_graph(),
            (0.0, 0.0),
            FACING_PLUS_X,
            target_door=(10.0, 6.0),  # Door A's position
        )
        threat_nodes = {threat.node for threat in state.threats}
        self.assertNotIn(2, threat_nodes)
        self.assertIn(3, threat_nodes)

    def test_non_target_door_still_hard_blocks(self) -> None:
        guard = DoorGuard()
        # Close on door B (the hazard) while door A is the target — B must
        # still latch a forward block.
        state = guard.assess(
            two_door_graph(), (5.0, -3.0), FACING_PLUS_X, target_door=2
        )
        self.assertTrue(state.block_forward)
        self.assertEqual(state.nearest.node, 3)

    def test_target_param_and_target_door_both_whitelist(self) -> None:
        guard = DoorGuard()
        # target= keeps working (legacy call); target_door= is additive.
        state = guard.assess(
            two_door_graph(), (0.0, 0.0), FACING_PLUS_X, target=2
        )
        self.assertNotIn(2, {threat.node for threat in state.threats})
        self.assertIn(3, {threat.node for threat in state.threats})


class ConstructionValidationTests(unittest.TestCase):
    def test_block_radius_must_not_exceed_guard_radius(self) -> None:
        with self.assertRaises(ValueError):
            DoorGuard(guard_radius=8.0, block_radius=9.0)

    def test_cones_must_be_ordered(self) -> None:
        with self.assertRaises(ValueError):
            DoorGuard(approach_cone_degrees=100.0, side_cone_degrees=90.0)


if __name__ == "__main__":
    unittest.main()
