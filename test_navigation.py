import unittest
from unittest.mock import patch

from navigate_ttc import HeadingCache, KeyController, load_graph
from coordinate_detector import CoordinateDetector
from navigation import ControlCommand, GraphPlanner, PathFollower, advance_simulation
from navigation_visualizer import GraphVisualizer
from test_coordinate_detector import coordinate_panel


class TTCNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from pathlib import Path

        cls.graph = load_graph(Path("graphs.json"), "ttc")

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
                    self.assertLess(command.distance_to_target, 7.0)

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

    @patch("navigate_ttc.pg.keyDown")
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

        with patch("navigate_ttc.pg.keyDown") as key_down, patch(
            "navigate_ttc.pg.keyUp"
        ) as key_up:
            controller = KeyController(enabled=True)
            controller.apply(command(True))
            controller.apply(command(False))
            controller.apply(command(True))

        up_downs = [call for call in key_down.call_args_list if call.args == ("up",)]
        up_ups = [call for call in key_up.call_args_list if call.args == ("up",)]
        self.assertEqual(len(up_downs), 2)
        self.assertEqual(len(up_ups), 1)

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


if __name__ == "__main__":
    unittest.main()
