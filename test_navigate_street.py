import unittest
from pathlib import Path

from navigate_street import (
    DEFAULT_TARGET,
    GlobalHotkeys,
    STREET_GRAPH,
    load_graph,
)
from navigation import GraphPlanner, PathFollower, advance_simulation


class StreetNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = load_graph(Path("graphs.json"))

    def test_uses_loopy_lane_graph(self) -> None:
        self.assertEqual(self.graph.graph["name"], STREET_GRAPH)
        self.assertEqual(self.graph.number_of_nodes(), 15)
        self.assertEqual(self.graph.number_of_edges(), 14)

    def test_both_tunnels_are_reachable(self) -> None:
        planner = GraphPlanner(self.graph)
        for start, target in (
            ((-67.1, 101.9), "mml-tunnel"),
            ((-585.2, -38.5), "ttc-tunnel"),
        ):
            with self.subTest(target=target):
                route = planner.plan(start, target_label=target)
                self.assertGreaterEqual(len(route.points), 2)
                self.assertEqual(route.graph.nodes[route.target]["label"], target)

    def test_default_route_can_be_followed_without_avoidance(self) -> None:
        position = (-67.1, 101.9)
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
        self.assertLess(command.distance_to_target, 7.0)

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


if __name__ == "__main__":
    unittest.main()
