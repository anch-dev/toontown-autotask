import unittest

from ttbot.paths import GRAPHS_JSON
from dataclasses import replace
from pathlib import Path

import networkx as nx

from ttbot.navigation.cog_avoidance import AvoidanceState
from ttbot.navigation.door_avoidance import DoorGuard
from ttbot.mission.navigate_street import (
    DEFAULT_TARGET,
    EmergencyStop,
    GlobalHotkeys,
    STREET_GRAPH,
    apply_heading_bias,
    build_parser,
    build_steering_context,
    load_graph,
    resolve_target_node,
)
from ttbot.navigation.navigation import GraphPlanner, PathFollower, advance_simulation


class StreetNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = load_graph(GRAPHS_JSON)

    def labelled(self, label: str) -> tuple[float, float]:
        return next(
            tuple(data["pos"])
            for _, data in self.graph.nodes(data=True)
            if data.get("label") == label
        )

    def test_uses_the_finalized_loopylane_graph(self) -> None:
        self.assertEqual(self.graph.graph["name"], STREET_GRAPH)
        self.assertEqual(STREET_GRAPH, "loopylane")
        doors = [
            node
            for node, data in self.graph.nodes(data=True)
            if data["type"] == "door"
        ]
        self.assertGreaterEqual(len(doors), 30)
        for door in doors:
            self.assertEqual(self.graph.degree(door), 1)

    def test_both_tunnels_are_reachable(self) -> None:
        planner = GraphPlanner(self.graph)
        for start, target in (
            (self.labelled("ttc-tunnel"), "mml-tunnel"),
            (self.labelled("mml-tunnel"), "ttc-tunnel"),
        ):
            with self.subTest(target=target):
                route = planner.plan(start, target_label=target)
                self.assertGreaterEqual(len(route.points), 2)
                self.assertEqual(route.graph.nodes[route.target]["label"], target)

    def test_target_resolution_by_label_building_and_unknown(self) -> None:
        by_label = resolve_target_node(self.graph, "mml-tunnel")
        self.assertEqual(self.graph.nodes[by_label]["label"], "mml-tunnel")

        by_building = resolve_target_node(self.graph, "shortle cafe")
        self.assertEqual(self.graph.nodes[by_building]["building"], "Shortle Cafe")
        self.assertEqual(self.graph.nodes[by_building]["type"], "door")

        with self.assertRaises(ValueError) as caught:
            resolve_target_node(self.graph, "nowhere")
        self.assertIn("Shortle Cafe", str(caught.exception))

    def test_route_to_a_door_ends_at_the_door(self) -> None:
        planner = GraphPlanner(self.graph)
        door = resolve_target_node(self.graph, "Shortle Cafe")
        route = planner.plan(self.labelled("ttc-tunnel"), target_id=door)
        self.assertEqual(route.node_ids[-1], door)
        interior_types = {
            route.graph.nodes[node].get("type")
            for node in route.node_ids[1:-1]
        }
        self.assertEqual(interior_types, {"waypoint"})

    def test_default_route_can_be_followed_without_avoidance(self) -> None:
        position = self.labelled("ttc-tunnel")
        route = GraphPlanner(self.graph).plan(
            position,
            target_label=DEFAULT_TARGET,
        )
        follower = PathFollower(route.points)
        heading = 0.0
        for _ in range(1500):
            command = follower.update(position, heading)
            if command.arrived:
                break
            position, heading = advance_simulation(position, heading, command)

        self.assertTrue(command.arrived)
        self.assertTrue(follower.node_areas[-1].contains(position))

    def test_global_editor_hotkeys_are_edge_triggered(self) -> None:
        states = {}
        hotkeys = GlobalHotkeys(lambda key: states.get(key, 0))

        states[ord("E")] = 0x0001
        self.assertEqual(hotkeys.poll(), [])
        states[ord("E")] = 0x8001
        self.assertEqual(hotkeys.poll(), [ord("e")])
        states[ord("E")] = 0x8000
        self.assertEqual(hotkeys.poll(), [])
        states[ord("E")] = 0
        self.assertEqual(hotkeys.poll(), [])
        states[ord("E")] = 0x8000
        self.assertEqual(hotkeys.poll(), [ord("e")])


def _door_target_graph() -> nx.Graph:
    """A +X corridor with an edgeless target door A and a hazard door B."""
    graph = nx.Graph(name="door-target")
    graph.add_node(0, pos=(0.0, 0.0), type="waypoint", avoid=False)
    graph.add_node(1, pos=(60.0, 0.0), type="waypoint", avoid=False)
    graph.add_node(2, pos=(30.0, 10.0), type="door", building="Door A", avoid=False)
    graph.add_node(3, pos=(36.0, 8.0), type="door", building="Door B", avoid=False)
    graph.add_edge(0, 1, weight=60.0, width=None)
    return graph


class TargetDoorCliTests(unittest.TestCase):
    """--target-door parsing and its exclusivity with the other targets."""

    def test_target_door_parses_with_walk_in_default(self) -> None:
        args = build_parser().parse_args(["--target-door", "36"])
        self.assertEqual(args.target_door, 36)
        self.assertAlmostEqual(args.door_walk_in, 0.7)

    def test_door_walk_in_override(self) -> None:
        args = build_parser().parse_args(["--target-door", "36", "--door-walk-in", "1.5"])
        self.assertAlmostEqual(args.door_walk_in, 1.5)

    def test_target_door_is_mutually_exclusive_with_node_and_target(self) -> None:
        for clash in (["--node", "5"], ["--target", "mml-tunnel"]):
            with self.subTest(clash=clash):
                with self.assertRaises(SystemExit):
                    build_parser().parse_args(["--target-door", "36", *clash])


class SteeringContextDoorFilterTests(unittest.TestCase):
    """The target door must not be painted as a blocked wedge."""

    def test_target_door_absent_from_context_door_positions(self) -> None:
        graph = _door_target_graph()
        route = GraphPlanner(graph).plan((0.0, 0.0), target_id=2)
        follower = PathFollower(
            route.points, corridors=route.corridors, node_areas=route.node_areas
        )
        position, heading = (30.0, 0.0), 270.0
        command = follower.update(position, heading)
        # assess() with the resolved leg target excludes the target door, so
        # the door_positions the gap planner would wedge exclude door A but
        # keep the real hazard door B.
        state = DoorGuard().assess(graph, position, heading, target=route.target)
        context = build_steering_context(
            follower, command, position, heading, state
        )
        self.assertNotIn((30.0, 10.0), context.door_positions)  # target A
        self.assertIn((36.0, 8.0), context.door_positions)  # hazard B


def avoidance_state(bias: float, *, forward_allowed: bool = True) -> AvoidanceState:
    return AvoidanceState(
        heading_bias=bias,
        forward_allowed=forward_allowed,
        engaged=bias != 0.0 or not forward_allowed,
        blocked=not forward_allowed,
        total_threat=abs(bias) / 35.0,
        raw_bias=bias,
        threats=(),
    )


class HeadingBiasTests(unittest.TestCase):
    """apply_heading_bias re-derives steering with the follower's thresholds."""

    def setUp(self) -> None:
        self.follower = PathFollower(((0.0, 0.0), (100.0, 0.0)))
        # Game heading 270 faces +X here, so the raw heading error is 0.
        self.aligned = self.follower.update((0.0, 0.0), 270.0)
        self.assertAlmostEqual(self.aligned.heading_error, 0.0)

    def test_zero_bias_leaves_the_command_unchanged(self) -> None:
        command = apply_heading_bias(
            self.follower, self.aligned, avoidance_state(0.0)
        )
        self.assertIs(command, self.aligned)

    def test_bias_beyond_the_deadband_steers(self) -> None:
        command = apply_heading_bias(
            self.follower, self.aligned, avoidance_state(-12.0)
        )
        self.assertTrue(command.right)
        self.assertFalse(command.left)
        self.assertTrue(command.forward)
        self.assertAlmostEqual(command.heading_error, -12.0)

    def test_bias_within_the_deadband_does_not_steer(self) -> None:
        command = apply_heading_bias(
            self.follower, self.aligned, avoidance_state(5.0)
        )
        self.assertFalse(command.left)
        self.assertFalse(command.right)
        self.assertTrue(command.forward)

    def test_biased_error_past_stop_to_turn_stops_forward(self) -> None:
        # Game heading 295 faces math 25 deg, so the raw error is -25.
        command = self.follower.update((0.0, 0.0), 295.0)
        self.assertAlmostEqual(command.heading_error, -25.0)
        self.assertTrue(command.forward)
        biased = apply_heading_bias(
            self.follower, command, avoidance_state(-35.0)
        )
        self.assertAlmostEqual(biased.heading_error, -60.0)
        self.assertFalse(biased.forward)  # beyond stop_to_turn_angle = 55
        self.assertTrue(biased.right)

    def test_forward_block_vetoes_forward_even_when_aligned(self) -> None:
        command = apply_heading_bias(
            self.follower,
            self.aligned,
            avoidance_state(35.0, forward_allowed=False),
        )
        self.assertFalse(command.forward)
        self.assertTrue(command.left)
        self.assertFalse(command.right)

    def test_forward_block_inside_the_deadband_turns_toward_the_gap(
        self,
    ) -> None:
        # FM-19: a door's wedge covers dead ahead while the free gap beside
        # it sits at 5 degrees, INSIDE the steering deadband. Forward is
        # vetoed and the deadband alone emits no turn, so this tick used to
        # release every key -- and since nothing moved, the next tick was
        # identical: the toon stood still until the stall watchdog reset the
        # whole run. Rotate toward the gap instead; the wedge is painted
        # relative to the facing, so a few degrees of turn clears it.
        command = apply_heading_bias(
            self.follower,
            self.aligned,
            avoidance_state(5.0, forward_allowed=False),
        )
        self.assertFalse(command.forward)
        self.assertTrue(command.left)
        self.assertFalse(command.right)

    def test_forward_block_dead_on_the_route_still_commands_a_turn(
        self,
    ) -> None:
        # The degenerate case: bearing exactly 0 and no committed away side.
        # An arbitrary side is fine; no side at all is the freeze.
        command = apply_heading_bias(
            self.follower,
            self.aligned,
            avoidance_state(0.0, forward_allowed=False),
        )
        self.assertFalse(command.forward)
        self.assertNotEqual(command.left, command.right)

    def test_no_vetoed_forward_tick_ever_releases_every_key(self) -> None:
        # The FM-19 invariant, over the whole deadband band and every
        # away-side commitment: forward vetoed => exactly one turn key held.
        for bias in (-40.0, -12.0, -6.9, -0.5, 0.0, 0.5, 6.9, 12.0, 40.0):
            for away in (-1.0, 0.0, 1.0):
                state = replace(
                    avoidance_state(bias, forward_allowed=False),
                    away_direction=away,
                )
                command = apply_heading_bias(self.follower, self.aligned, state)
                self.assertFalse(command.forward, f"bias={bias} away={away}")
                self.assertNotEqual(
                    command.left,
                    command.right,
                    f"not exactly one turn key at bias={bias} away={away}",
                )

    def test_the_forced_turn_follows_the_committed_side_at_zero_bearing(
        self,
    ) -> None:
        state = replace(
            avoidance_state(0.0, forward_allowed=False), away_direction=-1.0
        )
        command = apply_heading_bias(self.follower, self.aligned, state)
        self.assertTrue(command.right)
        self.assertFalse(command.left)


class EmergencyStopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pressed = False
        self.stop = EmergencyStop(lambda: self.pressed)

    def test_escape_stops_when_no_label_is_being_edited(self) -> None:
        self.assertEqual(self.stop.poll(False), EmergencyStop.RUN)
        self.pressed = True
        self.assertEqual(self.stop.poll(False), EmergencyStop.STOP)

    def test_escape_cancels_label_and_only_stops_after_a_release(self) -> None:
        self.pressed = True
        self.assertEqual(self.stop.poll(True), EmergencyStop.CANCEL_LABEL)
        # The same held press must neither cancel again nor stop the program,
        # even once the label buffer has cleared.
        self.assertEqual(self.stop.poll(True), EmergencyStop.RUN)
        self.assertEqual(self.stop.poll(False), EmergencyStop.RUN)
        self.pressed = False
        self.assertEqual(self.stop.poll(False), EmergencyStop.RUN)
        self.pressed = True
        self.assertEqual(self.stop.poll(False), EmergencyStop.STOP)

    def test_consume_press_disarms_an_escape_handled_by_the_editor(self) -> None:
        # A HighGUI Escape event cancelled the label mid-iteration; the still
        # held key must not trigger the emergency stop at the top of the loop.
        self.pressed = True
        self.stop.consume_press()
        self.assertEqual(self.stop.poll(False), EmergencyStop.RUN)
        self.pressed = False
        self.assertEqual(self.stop.poll(False), EmergencyStop.RUN)
        self.pressed = True
        self.assertEqual(self.stop.poll(False), EmergencyStop.STOP)


if __name__ == "__main__":
    unittest.main()
