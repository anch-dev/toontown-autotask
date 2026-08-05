import json
import tempfile
import unittest

from ttbot.paths import GRAPHS_JSON
from pathlib import Path

import networkx as nx

from ttbot.navigation.graph_io import (
    find_building,
    hazard_nodes,
    interior_candidates,
    interior_problems,
    interior_spawn,
    load_graph,
    resolve_interior,
    save_graph,
)
from ttbot.navigation.live_graph_editor import LiveGraphEditor
from ttbot.navigation.navigation import GraphPlanner
from ttbot.dashboard.navigation_visualizer import GraphVisualizer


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


class InteriorContractTests(unittest.TestCase):
    """What makes a graph drivable as an interior, and why each rule exists."""

    def _entry(self, npc_type=None, spawn=True, spawn_avoid=True):
        nodes = [
            {"id": 0, "x": 0.0, "y": 0.0, "label": "exit", "type": "door"},
            {"id": 1, "x": 0.0, "y": 19.0, "label": "npc", "area_size": 0.0},
        ]
        if npc_type is not None:
            nodes[1]["type"] = npc_type
        if spawn:
            node = {"id": 2, "x": 1.0, "y": 2.0, "label": "expected-spawn",
                    "area_size": 0.0}
            if spawn_avoid:
                node["avoid"] = True
            nodes.append(node)
        return {"nodes": nodes,
                "edges": [{"start": 0, "end": 1, "distance": 19.0}]}

    def test_a_complete_interior_has_no_problems(self) -> None:
        self.assertEqual(interior_problems(self._entry()), [])

    def test_a_missing_label_is_a_problem(self) -> None:
        for missing in ("exit", "npc"):
            with self.subTest(missing=missing):
                entry = self._entry()
                for node in entry["nodes"]:
                    if node["label"] == missing:
                        node["label"] = None
                self.assertTrue(
                    any(missing in p for p in interior_problems(entry))
                )

    def test_an_npc_typed_door_is_a_problem(self) -> None:
        """A graph of only doors has no routable backbone -- GraphPlanner
        refuses it outright, and only at the first plan()."""
        problems = interior_problems(self._entry(npc_type="door"))
        self.assertTrue(any("waypoint" in p for p in problems))

    def test_a_spawn_marker_that_is_not_avoid_is_a_problem(self) -> None:
        """Left as topology it either fails the connectivity check (isolated
        waypoint) or paints a DoorGuard keep-out across the doormat."""
        problems = interior_problems(self._entry(spawn_avoid=False))
        self.assertTrue(any("avoid" in p for p in problems))

    def test_the_spawn_falls_back_to_the_doormat(self) -> None:
        self.assertEqual(interior_spawn(self._entry(spawn=False)), (0.0, 0.0))
        self.assertEqual(interior_spawn(self._entry()), (1.0, 2.0))


class InteriorCandidateTests(unittest.TestCase):
    """Which interiors a door could lead to."""

    def _write(self, graphs: dict) -> Path:
        path = Path(self.tmp.name) / "graphs.json"
        path.write_text(json.dumps(graphs))
        return path

    def _interior(self, spawn):
        return {
            "nodes": [
                {"id": 0, "x": 0.0, "y": 0.0, "label": "exit", "type": "door"},
                {"id": 1, "x": 0.0, "y": 19.0, "label": "npc",
                 "area_size": 0.0},
                {"id": 2, "x": spawn[0], "y": spawn[1],
                 "label": "expected-spawn", "avoid": True, "area_size": 0.0},
            ],
            "edges": [{"start": 0, "end": 1, "distance": 19.0}],
        }

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.outside = {
            "nodes": [
                {"id": 0, "x": 0.0, "y": 0.0, "label": None},
                {"id": 7, "x": 5.0, "y": 5.0, "label": None, "type": "door",
                 "building": "Gag Shop", "interior": "shop"},
                {"id": 8, "x": 9.0, "y": 9.0, "label": None, "type": "door",
                 "building": "Joke Shop"},
            ],
            "edges": [{"start": 0, "end": 7, "distance": 7.1}],
        }
        self.graphs = {
            "pg": self.outside,
            "shop": self._interior((1.0, 2.0)),
            "layoutA": self._interior((4.0, 4.0)),
            "layoutB": self._interior((-9.0, -9.0)),
        }

    def test_a_named_door_offers_only_what_it_names(self) -> None:
        path = self._write(self.graphs)
        self.assertEqual(resolve_interior(path, "pg", 7), "shop")
        self.assertEqual(set(interior_candidates(path, "pg", 7)), {"shop"})

    def test_an_unnamed_door_offers_the_unclaimed_layouts(self) -> None:
        """'shop' is claimed by a door, so it must not also be offered here.

        The gag shop's doormat is 2.6 units from an NPC layout's spawn -- no
        matcher can separate them, so the named ones are kept out of the pool.
        """
        path = self._write(self.graphs)
        self.assertIsNone(resolve_interior(path, "pg", 8))
        candidates = interior_candidates(path, "pg", 8)
        self.assertEqual(set(candidates), {"layoutA", "layoutB"})
        self.assertEqual(candidates["layoutA"], (4.0, 4.0))

    def test_a_layout_without_a_recorded_spawn_is_not_offered(self) -> None:
        """The doormat fallback cannot separate one layout from another."""
        graphs = json.loads(json.dumps(self.graphs))
        graphs["layoutA"]["nodes"] = [
            n for n in graphs["layoutA"]["nodes"]
            if n["label"] != "expected-spawn"
        ]
        path = self._write(graphs)
        self.assertEqual(set(interior_candidates(path, "pg", 8)), {"layoutB"})

    def test_a_broken_layout_is_not_offered(self) -> None:
        graphs = json.loads(json.dumps(self.graphs))
        for node in graphs["layoutB"]["nodes"]:
            if node["label"] == "npc":
                node["label"] = None
        path = self._write(graphs)
        self.assertEqual(set(interior_candidates(path, "pg", 8)), {"layoutA"})

    def test_a_missing_interior_graph_resolves_to_nothing(self) -> None:
        path = self._write({"pg": self.outside})
        self.assertIsNone(resolve_interior(path, "pg", 7))
        self.assertEqual(interior_candidates(path, "pg", 7), {})

    def test_a_missing_or_corrupt_file_resolves_to_nothing(self) -> None:
        missing = Path(self.tmp.name) / "nope.json"
        self.assertIsNone(resolve_interior(missing, "pg", 7))
        self.assertEqual(interior_candidates(missing, "pg", 7), {})
        corrupt = Path(self.tmp.name) / "bad.json"
        corrupt.write_text("{not json")
        self.assertIsNone(resolve_interior(corrupt, "pg", 7))

    def test_the_field_survives_a_load_save_round_trip(self) -> None:
        path = self._write(self.graphs)
        graph = load_graph(path, "pg")
        self.assertEqual(graph.nodes[7]["interior"], "shop")
        self.assertIsNone(graph.nodes[8]["interior"])
        save_graph(path, "pg", graph)
        self.assertEqual(load_graph(path, "pg").nodes[7]["interior"], "shop")
        # Omitted at its default, so unbound doors stay diff-clean.
        saved = json.loads(path.read_text())["pg"]["nodes"]
        self.assertNotIn("interior", next(n for n in saved if n["id"] == 8))


class ShippedInteriorTests(unittest.TestCase):
    """The interiors in graphs.json obey the contract this all rests on."""

    def setUp(self) -> None:
        self.path = GRAPHS_JSON
        self.graphs = json.loads(self.path.read_text())

    def test_the_playground_doors_name_their_interiors(self) -> None:
        graph = load_graph(self.path, "ttc")
        for building, key in (("Toon HQ", "toonhq"), ("Gag Shop", "gagshop")):
            with self.subTest(building=building):
                node = find_building(graph, building)
                self.assertIsNotNone(node)
                self.assertEqual(resolve_interior(self.path, "ttc", node), key)

    # Interiors that have been STARTED but are not finished, and exactly what
    # is missing. Pinned rather than skipped so that finishing one makes this
    # test say so, and so that a REGRESSION in a finished one still fails.
    # Empty since 2026-07-29: indoor1's NPC node was labelled but left typed
    # 'door' (from graphing it as one), which refused the whole layout -- an
    # NPC stand is a WAYPOINT, and a graph of only doors has no backbone for
    # GraphPlanner to route on. All three NPC layouts are drivable now.
    KNOWN_INCOMPLETE: dict[str, list[str]] = {}

    def test_every_graph_with_interior_labels_is_complete(self) -> None:
        """A half-graphed interior is silently un-drivable; say so here."""
        for key, entry in self.graphs.items():
            labels = {n.get("label") for n in entry.get("nodes", ())}
            if not labels & {"npc", "expected-spawn"}:
                continue                    # not an interior at all
            with self.subTest(graph=key):
                self.assertEqual(
                    interior_problems(entry),
                    self.KNOWN_INCOMPLETE.get(key, []),
                    f"{key} looks like an interior but cannot be driven",
                )

    def test_an_incomplete_interior_is_never_offered_as_a_candidate(self) -> None:
        """Which is what makes leaving one half-graphed safe."""
        street = load_graph(self.path, "sillystreet")
        door = next(
            node for node, data in street.nodes(data=True)
            if data.get("type") == "door" and not data.get("interior")
        )
        candidates = interior_candidates(self.path, "sillystreet", door)
        for key in self.KNOWN_INCOMPLETE:
            self.assertNotIn(key, candidates)

    def test_the_npc_layouts_are_offered_to_an_unnamed_door(self) -> None:
        street = load_graph(self.path, "sillystreet")
        door = next(
            node for node, data in street.nodes(data=True)
            if data.get("type") == "door" and not data.get("interior")
        )
        candidates = interior_candidates(self.path, "sillystreet", door)
        self.assertTrue(candidates)
        # ...and never the two the playground doors already claim.
        self.assertNotIn("gagshop", candidates)
        self.assertNotIn("toonhq", candidates)

    def test_the_offered_spawns_are_far_enough_apart_to_tell_apart(self) -> None:
        """The whole NPC-building scheme rests on this being true.

        indoor0 and indoor1 sit ~4 units apart, which is the tightest pair and
        the reason ``match_interior`` refuses an ambiguous read rather than
        guessing.  If a newly graphed layout lands on top of another, this
        fails here rather than driving the toon through the wrong room.
        """
        from ttbot.indoor import indoor_visit
        street = load_graph(self.path, "sillystreet")
        door = next(
            node for node, data in street.nodes(data=True)
            if data.get("type") == "door" and not data.get("interior")
        )
        spawns = interior_candidates(self.path, "sillystreet", door)
        for key, spawn in spawns.items():
            with self.subTest(interior=key):
                self.assertEqual(indoor_visit.match_interior(spawn, spawns)[0],
                                 key)


if __name__ == "__main__":
    unittest.main()
