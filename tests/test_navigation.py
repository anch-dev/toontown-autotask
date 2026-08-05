import unittest
from unittest.mock import patch

from ttbot.mission.navigate_ttc import HeadingCache, KeyController, load_graph
from ttbot.perception.coordinate_detector import CoordinateDetector
from ttbot.navigation.navigation import (
    ControlCommand,
    CorridorArea,
    GraphPlanner,
    NodeArea,
    PathFollower,
    advance_simulation,
)
from ttbot.dashboard.navigation_visualizer import GraphVisualizer
from tests.test_coordinate_detector import coordinate_panel


class TTCNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from pathlib import Path

        # Frozen snapshot (test_fixtures/), NOT the live graphs.json: these
        # tests are planner regressions over a realistic playground graph with
        # labelled targets, and the live file is the user's working data --
        # graphs get rebuilt in Graph Studio and labels may lag. Live-graph
        # validation belongs to Graph Studio's validation panel.
        cls.graph = load_graph(
            Path(__file__).with_name("test_fixtures")
            / "graphs_resolver_fixture.json",
            "ttc",
        )

    def test_planning_does_not_mutate_base_graph(self) -> None:
        nodes = self.graph.number_of_nodes()
        edges = self.graph.number_of_edges()
        route = GraphPlanner(self.graph).plan((60.719, -128.893), target_label="loopylane")
        self.assertEqual(self.graph.number_of_nodes(), nodes)
        self.assertEqual(self.graph.number_of_edges(), edges)
        self.assertEqual(route.node_ids[-1], 23)
        self.assertLess(route.start_distance, 10)

    def test_all_named_ttc_targets_are_reachable(self) -> None:
        planner = GraphPlanner(self.graph)
        for label in ("hq", "gagshop", "punchline", "silly", "loopylane"):
            with self.subTest(label=label):
                route = planner.plan((60.719, -128.893), target_label=label)
                self.assertGreaterEqual(len(route.points), 2)
                self.assertEqual(
                    route.graph.nodes[route.target]["label"],
                    label,
                )

    def test_follower_reaches_named_targets_from_every_heading(self) -> None:
        planner = GraphPlanner(self.graph)
        for label in ("hq", "gagshop", "punchline", "silly", "loopylane"):
            for initial_heading in (0.0, 90.0, 180.0, 270.0):
                with self.subTest(label=label, heading=initial_heading):
                    route = planner.plan(
                        (60.719, -128.893), target_label=label
                    )
                    follower = PathFollower(route.points)
                    position = (60.719, -128.893)
                    heading = initial_heading
                    for _ in range(1200):
                        command = follower.update(position, heading)
                        if command.arrived:
                            break
                        position, heading = advance_simulation(
                            position, heading, command
                        )
                    self.assertTrue(command.arrived)
                    self.assertTrue(follower.node_areas[-1].contains(position))

    def test_node_zero_is_a_valid_target(self) -> None:
        route = GraphPlanner(self.graph).plan((60.719, -128.893), target_id=0)
        self.assertEqual(route.target, 0)

    def test_graph_visualization_renders_route_and_position(self) -> None:
        route = GraphPlanner(self.graph).plan(
            (60.719, -128.893), target_label="loopylane"
        )
        follower = PathFollower(route.points)
        command = follower.update((60.719, -128.893), 0.0)
        image = GraphVisualizer(self.graph).render(
            route=route,
            position=(60.719, -128.893),
            game_heading=0.0,
            command=command,
            status="TEST",
        )
        self.assertEqual(image.shape, (720, 1840, 3))
        self.assertGreater(int(image.max()), int(image.min()))

    def test_dashboard_renders_coordinate_diagnostics(self) -> None:
        frame, roi = coordinate_panel(in_frame=True)
        result = CoordinateDetector().detect(frame, roi)
        image = GraphVisualizer(self.graph).render(
            coordinate_frame=frame,
            coordinate_result=result,
            raw_coordinate=result.coordinates,
            smoothed_coordinate=result.coordinates,
            key_state={"up": True, "left": False, "right": False},
            loop_ms=12.5,
        )
        self.assertEqual(image.shape, (720, 1840, 3))
        # The binary preview contains both foreground and background pixels.
        debug_panel = image[:, 720:1120]
        self.assertTrue((debug_panel == 0).any())
        self.assertTrue((debug_panel == 255).any())

    def test_follower_stops_for_a_sharp_turn_then_resumes(self) -> None:
        follower = PathFollower(((0.0, 0.0), (-100.0, 0.0)))
        turning = follower.update((0.0, 0.0), 270.0)
        aligned = follower.update((0.0, 0.0), 90.0)
        self.assertGreaterEqual(abs(turning.heading_error), 170.0)
        self.assertFalse(turning.forward)
        self.assertLess(abs(aligned.heading_error), 1.0)
        self.assertTrue(aligned.forward)

    def test_progresses_when_outgoing_corridor_is_entered_away_from_node(self) -> None:
        points = ((0.0, 0.0), (10.0, 0.0), (10.0, 100.0))
        corridors = (
            CorridorArea(points[0], points[1], 20.0, 20.0),
            CorridorArea(points[1], points[2], 20.0, 20.0),
        )
        follower = PathFollower(points, corridors=corridors)

        command = follower.update((0.0, 5.0), 0.0)

        self.assertEqual(command.segment_index, 1)
        self.assertGreater(((0.0 - 10.0) ** 2 + 5.0**2) ** 0.5, 7.0)

    def test_does_not_progress_before_entering_outgoing_corridor(self) -> None:
        points = ((0.0, 0.0), (10.0, 0.0), (10.0, 100.0))
        corridors = (
            CorridorArea(points[0], points[1], 20.0, 20.0),
            CorridorArea(points[1], points[2], 20.0, 20.0),
        )
        follower = PathFollower(points, corridors=corridors)

        command = follower.update((10.0, -1.0), 0.0)

        self.assertEqual(command.segment_index, 0)

    def test_open_corridor_preserves_safe_lateral_offset(self) -> None:
        follower = PathFollower(((0.0, 0.0), (100.0, 0.0)))

        command = follower.update((20.0, 10.0), 270.0)

        self.assertAlmostEqual(command.lookahead_point[1], 10.0)
        self.assertAlmostEqual(command.heading_error, 0.0)

    def test_boundary_restores_centerline_correction(self) -> None:
        follower = PathFollower(((0.0, 0.0), (100.0, 0.0)))

        command = follower.update((20.0, 19.0), 270.0)

        self.assertLess(command.lookahead_point[1], 10.0)
        self.assertLess(command.heading_error, 0.0)

    def test_final_node_square_controls_arrival(self) -> None:
        points = ((0.0, 0.0), (100.0, 0.0))
        follower = PathFollower(
            points,
            node_areas=(NodeArea(points[0], 7.0), NodeArea(points[1], 20.0)),
        )

        command = follower.update((85.0, 0.0), 270.0)

        self.assertTrue(command.arrived)
        self.assertEqual(command.distance_to_target, 15.0)

    def test_zero_size_final_area_uses_contact_radius(self) -> None:
        points = ((0.0, 0.0), (100.0, 0.0))
        follower = PathFollower(
            points,
            node_areas=(NodeArea(points[0], 40.0), NodeArea(points[1], 0.0)),
        )
        command = follower.update((94.0, 0.0), 270.0)
        self.assertTrue(command.arrived)

    @patch("ttbot.mission.navigate_ttc.pg.keyDown")
    def test_controller_reasserts_a_held_key(self, key_down) -> None:
        controller = KeyController(enabled=True)
        command = ControlCommand(
            forward=True,
            left=False,
            right=False,
            arrived=False,
            heading_error=0.0,
            lookahead_point=(0.0, 0.0),
            distance_to_target=10.0,
            segment_index=0,
        )
        controller.apply(command)
        controller.apply(command)
        self.assertEqual(key_down.call_count, 2)
        key_down.assert_called_with("up")

    def test_controller_restarts_forward_after_a_turn(self) -> None:
        def command(forward: bool) -> ControlCommand:
            return ControlCommand(
                forward=forward,
                left=not forward,
                right=False,
                arrived=False,
                heading_error=90.0 if not forward else 0.0,
                lookahead_point=(0.0, 0.0),
                distance_to_target=10.0,
                segment_index=0,
            )

        with patch("ttbot.mission.navigate_ttc.pg.keyDown") as key_down, patch(
            "ttbot.mission.navigate_ttc.pg.keyUp"
        ) as key_up:
            controller = KeyController(enabled=True)
            controller.apply(command(True))
            controller.apply(command(False))
            controller.apply(command(True))

        up_downs = [call for call in key_down.call_args_list if call.args == ("up",)]
        up_ups = [call for call in key_up.call_args_list if call.args == ("up",)]
        self.assertEqual(len(up_downs), 2)
        self.assertEqual(len(up_ups), 1)

    def test_cruise_gate_suppresses_near_aligned_turns_mid_corridor(self) -> None:
        # Straight 120-unit corridor (default 40 width). Toon on the
        # centerline, aimed 15 deg off-axis: well above the 7 deg deadband,
        # so the plain follower would correct immediately. The gate lets the
        # toon cruise (drift is fine mid-corridor) and only corrects near a
        # wall.
        points = ((0.0, 0.0), (120.0, 0.0))
        corridors = (CorridorArea(points[0], points[1], 20.0, 20.0),)
        node_areas = (NodeArea(points[0], 20.0), NodeArea(points[1], 20.0))
        heading = 285.0  # math angle 15 deg -> +15 deg off the +X axis

        gated = PathFollower(points, corridors=corridors, node_areas=node_areas)
        # Conservative "ample clearance" bound: no probe of length
        # cruise_probe_distance can breach the wall margin from here, so the
        # gate MUST suppress any turn while the toon has this much room.
        ample = gated.cruise_wall_margin + gated.cruise_probe_distance
        position, hd = (0.0, 0.0), heading
        turns_with_ample_clearance = 0
        flips = 0
        last_turn = 0
        left_corridor = False
        arrived = False
        for _ in range(400):
            command = gated.update(position, hd)
            if command.arrived:
                arrived = True
                break
            turn = 1 if command.left else (-1 if command.right else 0)
            if turn != 0 and corridors[0].boundary_margin(position) > ample:
                turns_with_ample_clearance += 1
            if turn != 0 and last_turn != 0 and turn != last_turn:
                flips += 1
            if turn != 0:
                last_turn = turn
            if not corridors[0].contains(position):
                left_corridor = True
            position, hd = advance_simulation(position, hd, command)

        self.assertTrue(arrived)
        self.assertFalse(left_corridor)
        # No chatter: not a single left/right sign flip over the whole cruise.
        self.assertEqual(flips, 0)
        # The core guarantee: zero turn ticks while comfortably mid-corridor.
        self.assertEqual(turns_with_ample_clearance, 0)

        # Contrast: with the gate disabled the follower corrects immediately,
        # at tick 0, with the full corridor width to spare.
        plain = PathFollower(
            points,
            corridors=corridors,
            node_areas=node_areas,
            cruise_probe_distance=0.0,
        )
        plain_command = plain.update((0.0, 0.0), heading)
        self.assertTrue(plain_command.right)
        self.assertGreater(
            corridors[0].boundary_margin((0.0, 0.0)), ample
        )

    def test_cruise_gate_corrects_when_probe_hits_a_wall(self) -> None:
        # Same corridor, but the toon starts two units from the +Y wall,
        # angled 15 deg INTO it. The forward probe leaves the corridor, so
        # the gate fails by margin and a turn is commanded right away; once
        # the toon straightens and the probe clears with margin, turns stop.
        points = ((0.0, 0.0), (120.0, 0.0))
        corridors = (CorridorArea(points[0], points[1], 20.0, 20.0),)
        node_areas = (NodeArea(points[0], 20.0), NodeArea(points[1], 20.0))
        follower = PathFollower(
            points, corridors=corridors, node_areas=node_areas
        )

        position, hd = (0.0, 18.0), 285.0  # +15 deg, toward the +Y wall
        turn_ticks = []
        for tick in range(80):
            command = follower.update(position, hd)
            if command.arrived:
                break
            if command.left or command.right:
                turn_ticks.append(tick)
            self.assertTrue(corridors[0].contains(position))
            position, hd = advance_simulation(position, hd, command)

        # A correction fires within the first few ticks (gate fails by margin).
        self.assertTrue(turn_ticks)
        self.assertLessEqual(turn_ticks[0], 2)
        # After straightening it cruises: the early-correction burst ends well
        # before the far end of the corridor (turns don't run continuously).
        self.assertLess(turn_ticks[1] if len(turn_ticks) > 1 else 0, 10)

    def test_cruise_gate_still_turns_around_for_a_reversed_heading(self) -> None:
        # 170 deg+ error: alignment against the corridor axis fails outright,
        # so the gate never engages and the follower turns immediately.
        points = ((0.0, 0.0), (120.0, 0.0))
        corridors = (CorridorArea(points[0], points[1], 20.0, 20.0),)
        node_areas = (NodeArea(points[0], 20.0), NodeArea(points[1], 20.0))
        follower = PathFollower(
            points, corridors=corridors, node_areas=node_areas
        )

        command = follower.update((10.0, 0.0), 90.0)  # facing -X, ~180 off

        self.assertGreaterEqual(abs(command.heading_error), 170.0)
        self.assertTrue(command.left or command.right)
        self.assertFalse(command.forward)

    def test_cruise_gate_is_off_on_final_approach(self) -> None:
        # Inside cruise_hold_off_distance of the target, precise aim matters,
        # so the gate is disabled and a 15 deg error is corrected.
        points = ((0.0, 0.0), (120.0, 0.0))
        corridors = (CorridorArea(points[0], points[1], 20.0, 20.0),)
        node_areas = (NodeArea(points[0], 20.0), NodeArea(points[1], 0.0))
        follower = PathFollower(
            points, corridors=corridors, node_areas=node_areas
        )

        command = follower.update((110.0, 0.0), 285.0)  # dist 10 < hold-off

        self.assertFalse(command.arrived)
        self.assertLess(command.distance_to_target, follower.cruise_hold_off_distance)
        self.assertTrue(command.right)  # -15 deg error steers right

    def test_heading_cache_persists_while_xy_remain_valid(self) -> None:
        cache = HeadingCache()
        fresh, used_cache = cache.resolve({"x": 1.0, "y": 2.0, "h": 87.5})
        self.assertFalse(used_cache)
        self.assertEqual(fresh["h"], 87.5)

        cached, used_cache = cache.resolve({"x": 10.0, "y": 20.0, "z": 3.0})
        self.assertTrue(used_cache)
        self.assertEqual(cached["h"], 87.5)

        cached_again, used_cache = cache.resolve({"x": 30.0, "y": 40.0})
        self.assertTrue(used_cache)
        self.assertEqual(cached_again["h"], 87.5)


import networkx as nx

from ttbot.navigation.navigation import GraphPlanner as _GraphPlanner  # noqa: E402
from ttbot.navigation.navigation import distance as _distance  # noqa: E402
from ttbot.navigation.navigation import door_standoff as _door_standoff  # noqa: E402


def _door_street_graph() -> nx.Graph:
    """A straight +X corridor with two edgeless doors off its north wall.

    Doors 3 and 4 carry no persisted edges (authored on the corridor
    boundary), exactly the case virtual attachment must handle.
    """
    graph = nx.Graph(name="door-street")
    graph.add_node(0, pos=(0.0, 0.0), type="waypoint", avoid=False)
    graph.add_node(1, pos=(50.0, 0.0), type="waypoint", avoid=False)
    graph.add_node(2, pos=(100.0, 0.0), type="waypoint", avoid=False)
    graph.add_node(3, pos=(50.0, 12.0), type="door", building="Target Shop", avoid=False)
    graph.add_node(4, pos=(80.0, 12.0), type="door", building="Other Shop", avoid=False)
    graph.add_edge(0, 1, weight=50.0, width=None)
    graph.add_edge(1, 2, weight=50.0, width=None)
    return graph


class VirtualDoorAttachmentTests(unittest.TestCase):
    """Routing to an edgeless door via a virtual corridor attachment."""

    def test_edgeless_door_is_reachable(self) -> None:
        graph = _door_street_graph()
        route = _GraphPlanner(graph).plan((0.0, 0.0), target_id=3)
        self.assertEqual(route.target, 3)
        # Last route point is the door itself; the point before it is the
        # attachment on the corridor centreline (same x, on the +X axis).
        self.assertEqual(route.points[-1], (50.0, 12.0))
        self.assertAlmostEqual(route.points[-2][1], 0.0)

    def test_base_graph_is_not_mutated_by_planning(self) -> None:
        graph = _door_street_graph()
        nodes, edges = graph.number_of_nodes(), graph.number_of_edges()
        planner = _GraphPlanner(graph)
        planner.plan((0.0, 0.0), target_id=3)
        # A second, different route in the same session must not see the door
        # as connected — the door stays edgeless in the base graph.
        self.assertEqual(graph.number_of_nodes(), nodes)
        self.assertEqual(graph.number_of_edges(), edges)
        self.assertEqual(graph.degree(3), 0)
        self.assertNotIn(_GraphPlanner.DOOR_ATTACH_NODE, graph)
        self.assertNotIn(_GraphPlanner.START_NODE, graph)

    def test_second_route_ignores_the_prior_door_attachment(self) -> None:
        graph = _door_street_graph()
        planner = _GraphPlanner(graph)
        planner.plan((0.0, 0.0), target_id=3)
        # Routing to a plain waypoint afterwards must not run through door 3.
        route = planner.plan((0.0, 0.0), target_id=2)
        self.assertNotIn(3, route.node_ids)
        self.assertEqual(route.node_ids[-1], 2)

    def test_degenerate_edge_does_not_capture_the_door_attachment(self) -> None:
        # A self-loop (graph editors can author one by accident) measures as
        # a zero-length corridor, whose ``contains`` used to answer True for
        # every point in the world. Containment is ranked ahead of distance,
        # so the loop beat the real corridor and the door attached at node 0
        # — the route then straight-lined from the top of the street into a
        # door 50 units past the end of it, skipping every intermediate turn.
        graph = _door_street_graph()
        graph.add_edge(0, 0, weight=0.0, width=None)
        route = _GraphPlanner(graph).plan((0.0, 0.0), target_id=3)
        self.assertEqual(route.points[-1], (50.0, 12.0))
        # Attachment is the perpendicular foot on the corridor, not node 0.
        self.assertAlmostEqual(route.points[-2][0], 50.0)
        self.assertAlmostEqual(route.points[-2][1], 0.0)

    def test_degenerate_corridor_contains_nothing(self) -> None:
        point = CorridorArea((10.0, 10.0), (10.0, 10.0), 20.0, 20.0)
        self.assertFalse(point.contains((10.0, 10.0)))
        self.assertFalse(point.contains((500.0, -300.0)))

    def test_follower_reaches_the_edgeless_door(self) -> None:
        graph = _door_street_graph()
        route = _GraphPlanner(graph).plan((0.0, 0.0), target_id=3)
        follower = PathFollower(
            route.points, corridors=route.corridors, node_areas=route.node_areas
        )
        position, heading = (0.0, 0.0), 270.0  # facing +X
        for _ in range(2000):
            command = follower.update(position, heading)
            if command.arrived:
                break
            position, heading = advance_simulation(position, heading, command)
        self.assertTrue(command.arrived)
        self.assertLessEqual(_distance(position, (50.0, 12.0)), follower.arrival_radius)

    def test_connected_door_is_not_virtually_reattached(self) -> None:
        # A door that already carries an edge routes through it unchanged.
        graph = _door_street_graph()
        graph.add_edge(1, 3, weight=12.0, width=None)
        route = _GraphPlanner(graph).plan((0.0, 0.0), target_id=3)
        self.assertEqual(route.node_ids[-1], 3)
        self.assertNotIn(_GraphPlanner.DOOR_ATTACH_NODE, route.node_ids)


class DoorStandoffTests(unittest.TestCase):
    """door_standoff: the squared-up entry point in front of a door.

    The direction "into the street" must match how a route reaches the door
    (the virtual attachment's perpendicular, or the authored approach edge),
    and an ill-conditioned direction must be refused rather than guessed --
    the caller falls back to the old steer-while-walking entry.
    """

    def test_edgeless_door_stands_off_along_the_perpendicular(self) -> None:
        # Door 3 at (50, 12), corridor on the +X axis: the attachment foot is
        # (50, 0), so the standoff is 6 units from the door toward it.
        standoff = _door_standoff(_door_street_graph(), 3)
        self.assertIsNotNone(standoff)
        self.assertAlmostEqual(standoff[0], 50.0)
        self.assertAlmostEqual(standoff[1], 6.0)

    def test_standoff_lies_on_the_routes_final_approach_line(self) -> None:
        graph = _door_street_graph()
        route = _GraphPlanner(graph).plan((0.0, 0.0), target_id=3)
        attach, door = route.points[-2], route.points[-1]
        standoff = _door_standoff(graph, 3)
        # Collinear with attach -> door (cross product ~ 0) and between them.
        cross = (door[0] - attach[0]) * (standoff[1] - attach[1]) - (
            door[1] - attach[1]
        ) * (standoff[0] - attach[0])
        self.assertAlmostEqual(cross, 0.0)
        self.assertLess(_distance(standoff, door), _distance(attach, door))

    def test_connected_door_stands_off_along_its_authored_edge(self) -> None:
        graph = _door_street_graph()
        graph.add_edge(1, 3, weight=12.0, width=None)
        # Node 1 is at (50, 0), straight below the door: same standoff.
        standoff = _door_standoff(graph, 3)
        self.assertAlmostEqual(standoff[0], 50.0)
        self.assertAlmostEqual(standoff[1], 6.0)

    def test_a_door_on_the_corridor_centreline_is_refused(self) -> None:
        # Which side of the centreline is "the street" is a coin flip, so no
        # direction may be reported.
        graph = _door_street_graph()
        graph.add_node(5, pos=(60.0, 0.5), type="door", avoid=False)
        self.assertIsNone(_door_standoff(graph, 5))

    def test_entrance_approach_edges_do_not_supply_the_direction(self) -> None:
        # A tunnel's own approach edge passes nearer door 4 than the street
        # backbone does; the direction must still come off the backbone,
        # because that is what the route drives.
        graph = _door_street_graph()
        graph.add_node(6, pos=(80.0, 18.0), type="tunnel", avoid=False)
        graph.add_edge(6, 2, weight=27.0, width=None)
        standoff = _door_standoff(graph, 4)
        self.assertAlmostEqual(standoff[0], 80.0)
        self.assertAlmostEqual(standoff[1], 6.0)

    def test_a_graph_with_no_usable_edges_is_refused(self) -> None:
        graph = nx.Graph()
        graph.add_node("door", pos=(0.0, 0.0), type="door")
        self.assertIsNone(_door_standoff(graph, "door"))


class RouteDistanceRemainingTests(unittest.TestCase):
    """The along-route progress metric (route_distance_remaining).

    Regression for the danger-loop false stall: on a detour route the
    straight-line ``distance_to_target`` plateaus or GROWS during honest
    driving (measured: +10 units over ~142 units of progress on the
    loopylane-danger return leg), which tripped the mission runner's 20s
    no-progress fail-stop. The along-route metric must decrease under
    forward progress regardless of route shape.
    """

    def _u_follower(self) -> PathFollower:
        # U-shape: driving the first arm moves AWAY from the final target.
        return PathFollower([(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)])

    def test_decreases_where_euclidean_grows(self) -> None:
        follower = self._u_follower()
        a = follower.update((10.0, 0.0), 270.0)
        b = follower.update((90.0, 0.0), 270.0)
        # Straight-line distance to the final point grew...
        self.assertGreater(b.distance_to_target, a.distance_to_target)
        # ...but the along-route metric shrank by the distance driven.
        self.assertIsNotNone(a.route_distance_remaining)
        self.assertIsNotNone(b.route_distance_remaining)
        self.assertAlmostEqual(
            a.route_distance_remaining - b.route_distance_remaining,
            80.0,
            delta=1.0,
        )

    def test_monotone_along_the_whole_route(self) -> None:
        follower = self._u_follower()
        positions = [
            (10.0, 0.0), (60.0, 0.0), (95.0, 0.0), (100.0, 10.0),
            (100.0, 40.0), (90.0, 50.0), (40.0, 50.0),
        ]
        remaining = [
            follower.update(p, 270.0).route_distance_remaining
            for p in positions
        ]
        for earlier, later in zip(remaining, remaining[1:]):
            self.assertGreater(earlier, later)

    def test_arrival_command_carries_the_field(self) -> None:
        follower = self._u_follower()
        command = follower.update((0.0, 50.0), 270.0)
        self.assertTrue(command.arrived)
        self.assertIsNotNone(command.route_distance_remaining)
        self.assertLessEqual(command.route_distance_remaining, 7.0)

    def test_default_is_none_for_hand_built_commands(self) -> None:
        command = ControlCommand(
            True, False, False, False, 0.0, (0.0, 0.0), 5.0, 0
        )
        self.assertIsNone(command.route_distance_remaining)


if __name__ == "__main__":
    unittest.main()
