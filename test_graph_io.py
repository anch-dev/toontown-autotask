import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from graph_io import find_building, hazard_nodes, load_graph, save_graph
from live_graph_editor import LiveGraphEditor
from navigation import GraphPlanner
from navigation_visualizer import GraphVisualizer


def street_fixture() -> nx.Graph:
    """A straight street: tunnel - w1 - w2 - w3 - tunnel, with side nodes.

           hazard(avoid, isolated at (5, 30))
    t0 -- 1 -- 2 -- 3 -- t4
                |
               d5 (door "Toy Shop")
    """
    graph = nx.Graph(name="street")
    positions = {
        0: (0.0, 0.0),
        1: (10.0, 0.0),
        2: (20.0, 0.0),
        3: (30.0, 0.0),
        4: (40.0, 0.0),
        5: (20.0, 10.0),
        6: (5.0, 30.0),
    }
    for node, pos in positions.items():
        graph.add_node(
            node, pos=pos, label=None, type="waypoint", building=None, avoid=False
        )
    graph.nodes[0].update(label="ttc-tunnel", type="tunnel")
    graph.nodes[4].update(label="mml-tunnel", type="tunnel")
    graph.nodes[5].update(type="door", building="Toy Shop")
    graph.nodes[6].update(avoid=True)
    for left, right in ((0, 1), (1, 2), (2, 3), (3, 4), (2, 5)):
        graph.add_edge(
            left,
            right,
            weight=abs(positions[left][0] - positions[right][0])
            + abs(positions[left][1] - positions[right][1]),
        )
    return graph


class GraphIOTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary_directory.name) / "graphs.json"
        self.path.write_text(json.dumps({"other": {"nodes": [], "edges": []}}))

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_round_trip_preserves_v2_fields(self) -> None:
        save_graph(self.path, "street", street_fixture())
        loaded = load_graph(self.path, "street")

        self.assertEqual(loaded.nodes[0]["type"], "tunnel")
        self.assertEqual(loaded.nodes[0]["label"], "ttc-tunnel")
        self.assertEqual(loaded.nodes[5]["type"], "door")
        self.assertEqual(loaded.nodes[5]["building"], "Toy Shop")
        self.assertTrue(loaded.nodes[6]["avoid"])
        self.assertEqual(loaded.nodes[1]["type"], "waypoint")
        self.assertFalse(loaded.nodes[1]["avoid"])

    def test_serialised_json_omits_default_fields(self) -> None:
        save_graph(self.path, "street", street_fixture())
        raw = json.loads(self.path.read_text())
        self.assertEqual(raw["other"], {"nodes": [], "edges": []})
        by_id = {node["id"]: node for node in raw["street"]["nodes"]}
        self.assertNotIn("type", by_id[1])
        self.assertNotIn("avoid", by_id[1])
        self.assertNotIn("building", by_id[1])
        self.assertEqual(by_id[0]["type"], "tunnel")
        self.assertEqual(by_id[5]["building"], "Toy Shop")
        self.assertTrue(by_id[6]["avoid"])

    def test_v1_graphs_load_with_defaults(self) -> None:
        self.path.write_text(
            json.dumps(
                {
                    "old": {
                        "nodes": [
                            {"id": 0, "x": 0.0, "y": 0.0, "label": None},
                            {"id": 1, "x": 5.0, "y": 0.0, "label": "goal"},
                        ],
                        "edges": [{"start": 0, "end": 1, "distance": 5.0}],
                    }
                }
            )
        )
        graph = load_graph(self.path, "old")
        self.assertEqual(graph.nodes[0]["type"], "waypoint")
        self.assertFalse(graph.nodes[0]["avoid"])
        self.assertIsNone(graph.nodes[0]["building"])

    def test_explicit_corridor_width_round_trips(self) -> None:
        graph = street_fixture()
        graph.edges[1, 2]["width"] = 32.0
        graph.nodes[1]["area_size"] = 28.0

        save_graph(self.path, "street", graph)
        loaded = load_graph(self.path, "street")

        self.assertEqual(loaded.edges[1, 2]["width"], 32.0)
        self.assertIsNone(loaded.edges[2, 3]["width"])
        self.assertEqual(loaded.nodes[1]["area_size"], 28.0)
        self.assertIsNone(loaded.nodes[2]["area_size"])

    def test_planner_uses_explicit_corridor_width(self) -> None:
        graph = street_fixture()
        graph.edges[1, 2]["width"] = 32.0
        route = GraphPlanner(graph).plan((11.0, 0.0), target_label="mml-tunnel")

        explicit = next(
            area
            for area in route.corridors
            if area.start == (11.0, 0.0) and area.end == (20.0, 0.0)
        )
        self.assertEqual(explicit.left_width, 16.0)
        self.assertEqual(explicit.right_width, 16.0)

    def test_helpers_find_hazards_and_buildings(self) -> None:
        graph = street_fixture()
        self.assertEqual(hazard_nodes(graph), [6])
        self.assertEqual(find_building(graph, "toy shop"), 5)
        self.assertIsNone(find_building(graph, "Not A Shop"))


class SchemaAwarePlannerTests(unittest.TestCase):
    def test_isolated_avoid_node_does_not_break_connectivity(self) -> None:
        GraphPlanner(street_fixture())

    def test_isolated_non_avoid_door_does_not_break_connectivity(self) -> None:
        graph = street_fixture()
        graph.remove_edge(2, 5)
        GraphPlanner(graph)

    def test_disconnected_waypoint_still_breaks_connectivity(self) -> None:
        graph = street_fixture()
        graph.add_node(
            7,
            pos=(100.0, 100.0),
            label=None,
            type="waypoint",
            building=None,
            avoid=False,
            area_size=None,
        )
        with self.assertRaises(ValueError):
            GraphPlanner(graph)

    def test_avoid_node_cannot_be_a_target(self) -> None:
        planner = GraphPlanner(street_fixture())
        with self.assertRaises(ValueError):
            planner.plan((10.0, 0.0), target_id=6)

    def test_route_to_tunnel_passes_only_waypoints(self) -> None:
        planner = GraphPlanner(street_fixture())
        route = planner.plan((11.0, 1.0), target_label="mml-tunnel")
        interior = route.node_ids[1:-1]
        for node in interior:
            self.assertEqual(route.graph.nodes[node].get("type"), "waypoint")
        self.assertEqual(route.node_ids[-1], 4)

    def test_start_next_to_a_leaf_entrance_still_snaps(self) -> None:
        planner = GraphPlanner(street_fixture())
        route = planner.plan((1.0, 1.0), target_label="mml-tunnel")
        self.assertLess(route.start_distance, 2.0)

    def test_avoided_waypoint_forces_failure_when_it_cuts_the_street(self) -> None:
        graph = street_fixture()
        graph.nodes[2]["avoid"] = True
        with self.assertRaises(ValueError):
            GraphPlanner(graph)

    def test_pass_through_entrance_is_removed_from_routes(self) -> None:
        graph = street_fixture()
        # Make the door a potential shortcut: 1 - d5 - 3 would be shorter
        # than 1 - 2 - 3 if routing through a door were allowed.
        graph.add_edge(1, 5, weight=1.0)
        graph.add_edge(5, 3, weight=1.0)
        planner = GraphPlanner(graph)
        route = planner.plan((10.0, 0.0), target_label="mml-tunnel")
        self.assertNotIn(5, route.node_ids)


class EditorSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = street_fixture()
        self.visualizer = GraphVisualizer(self.graph)
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary_directory.name) / "graphs.json"
        self.path.write_text(json.dumps({"street": {"nodes": [], "edges": []}}))
        self.editor = LiveGraphEditor(
            self.graph, self.visualizer, self.path, "street", active=True
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def type_text(self, text: str) -> None:
        for character in text:
            self.editor.handle_key(ord(character), None)
        self.editor.handle_key(13, None)

    def test_type_cycle_and_avoid_toggle(self) -> None:
        self.editor.selected = 1
        self.editor.handle_key(ord("t"), None)
        self.assertEqual(self.graph.nodes[1]["type"], "tunnel")
        self.editor.handle_key(ord("t"), None)
        self.assertEqual(self.graph.nodes[1]["type"], "door")
        self.editor.handle_key(ord("t"), None)
        self.assertEqual(self.graph.nodes[1]["type"], "waypoint")

        self.editor.handle_key(ord("a"), None)
        self.assertTrue(self.graph.nodes[1]["avoid"])
        self.editor.handle_key(ord("a"), None)
        self.assertFalse(self.graph.nodes[1]["avoid"])

    def test_building_name_entry_and_save_round_trip(self) -> None:
        self.editor.selected = 1
        self.editor.handle_key(ord("b"), None)
        self.assertEqual(self.editor.label_target, "building")
        self.type_text("Joke Shop")
        self.assertEqual(self.graph.nodes[1]["building"], "Joke Shop")

        self.editor.save()
        loaded = load_graph(self.path, "street")
        self.assertEqual(loaded.nodes[1]["building"], "Joke Shop")
        self.assertEqual(loaded.nodes[5]["building"], "Toy Shop")
        self.assertTrue(loaded.nodes[6]["avoid"])

    def test_label_entry_still_targets_labels(self) -> None:
        self.editor.selected = 2
        self.editor.handle_key(ord("l"), None)
        self.assertEqual(self.editor.label_target, "label")
        self.type_text("mid")
        self.assertEqual(self.graph.nodes[2]["label"], "mid")
        self.assertIsNone(self.graph.nodes[2]["building"])


if __name__ == "__main__":
    unittest.main()
