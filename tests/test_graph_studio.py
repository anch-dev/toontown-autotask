import json
import tempfile
import unittest
from pathlib import Path

from ttbot.navigation.graph_io import load_graph
from tools.graph_studio_state import StudioState


def write_fixture_file(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "street": {
                    "nodes": [
                        {"id": 0, "x": 0.0, "y": 0.0, "label": "ttc-tunnel", "type": "tunnel"},
                        {"id": 1, "x": 10.0, "y": 0.0, "label": None},
                        {"id": 2, "x": 20.0, "y": 0.0, "label": None},
                    ],
                    "edges": [
                        {"start": 0, "end": 1, "distance": 10.0},
                        {"start": 1, "end": 2, "distance": 10.0},
                    ],
                },
                "alley": {
                    "nodes": [{"id": 0, "x": 5.0, "y": 5.0, "label": None}],
                    "edges": [],
                },
            }
        )
    )


class StudioStateBase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary_directory.name) / "graphs.json"
        write_fixture_file(self.path)
        self.state = StudioState(self.path, "street")

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()


class NodeEdgeMutationTests(StudioStateBase):
    def test_initial_load(self) -> None:
        self.assertEqual(self.state.name, "street")
        self.assertEqual(self.state.graph.number_of_nodes(), 3)
        self.assertFalse(self.state.dirty)
        self.assertEqual(self.state.names(), ["alley", "street"])

    def test_add_node_selects_it_and_marks_dirty(self) -> None:
        node = self.state.add_node(30.0, 0.0)
        self.assertEqual(node, 3)
        self.assertEqual(self.state.selected, 3)
        self.assertTrue(self.state.dirty)
        self.assertEqual(self.state.graph.degree(3), 0)

    def test_add_node_with_connect_chains_from_selection(self) -> None:
        self.state.select(2)
        node = self.state.add_node(20.0, 15.0, connect=True)
        self.assertTrue(self.state.graph.has_edge(2, node))
        self.assertAlmostEqual(self.state.graph.edges[2, node]["weight"], 15.0)

    def test_move_node_updates_incident_edge_weights(self) -> None:
        self.state.move_node(1, 10.0, 10.0)
        self.assertEqual(self.state.graph.nodes[1]["pos"], (10.0, 10.0))
        self.assertAlmostEqual(
            self.state.graph.edges[0, 1]["weight"], (200.0) ** 0.5
        )
        self.assertAlmostEqual(
            self.state.graph.edges[1, 2]["weight"], (200.0) ** 0.5
        )

    def test_delete_node_clears_selection(self) -> None:
        self.state.select(1)
        self.state.delete_node(1)
        self.assertNotIn(1, self.state.graph)
        self.assertIsNone(self.state.selected)

    def test_toggle_edge_adds_then_removes(self) -> None:
        self.state.toggle_edge(0, 2)
        self.assertTrue(self.state.graph.has_edge(0, 2))
        self.assertAlmostEqual(self.state.graph.edges[0, 2]["weight"], 20.0)
        self.state.toggle_edge(0, 2)
        self.assertFalse(self.state.graph.has_edge(0, 2))

    def test_toggle_edge_rejects_self_loop(self) -> None:
        with self.assertRaises(ValueError):
            self.state.toggle_edge(1, 1)

    def test_unknown_nodes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.state.move_node(99, 0.0, 0.0)
        with self.assertRaises(ValueError):
            self.state.delete_node(99)
        with self.assertRaises(ValueError):
            self.state.select(99)

    def test_set_field_type_label_building_avoid(self) -> None:
        self.state.set_field(1, "type", "door")
        self.state.set_field(1, "building", "  Toy Shop  ")
        self.state.set_field(1, "label", "shop")
        self.state.set_field(1, "avoid", True)
        data = self.state.graph.nodes[1]
        self.assertEqual(data["type"], "door")
        self.assertEqual(data["building"], "Toy Shop")
        self.assertEqual(data["label"], "shop")
        self.assertTrue(data["avoid"])
        self.state.set_field(1, "label", "   ")
        self.assertIsNone(self.state.graph.nodes[1]["label"])

    def test_set_field_rejects_bad_type_and_field(self) -> None:
        with self.assertRaises(ValueError):
            self.state.set_field(1, "type", "portal")
        with self.assertRaises(ValueError):
            self.state.set_field(1, "pos", (0, 0))


class EdgeSelectionTests(StudioStateBase):
    def test_select_edge_and_clear(self) -> None:
        self.state.select_edge((0, 1))
        self.assertEqual(self.state.selected_edge, (0, 1))
        self.state.select_edge(None)
        self.assertIsNone(self.state.selected_edge)

    def test_select_edge_accepts_either_order(self) -> None:
        self.state.select_edge((1, 0))
        self.assertEqual(self.state.selected_edge, (1, 0))

    def test_select_edge_rejects_missing_edge(self) -> None:
        with self.assertRaises(ValueError):
            self.state.select_edge((0, 2))

    def test_node_and_edge_selection_are_exclusive(self) -> None:
        self.state.select(2)
        self.state.select_edge((0, 1))
        self.assertIsNone(self.state.selected)
        self.state.select(2)
        self.assertIsNone(self.state.selected_edge)

    def test_delete_edge_removes_and_is_undoable(self) -> None:
        self.state.select_edge((0, 1))
        self.state.delete_edge(0, 1)
        self.assertFalse(self.state.graph.has_edge(0, 1))
        self.assertIsNone(self.state.selected_edge)
        self.assertTrue(self.state.dirty)
        self.state.undo()
        self.assertTrue(self.state.graph.has_edge(0, 1))
        self.assertEqual(self.state.selected_edge, (0, 1))

    def test_delete_edge_rejects_missing_edge(self) -> None:
        with self.assertRaises(ValueError):
            self.state.delete_edge(0, 2)

    def test_toggle_edge_off_clears_matching_selection(self) -> None:
        self.state.select_edge((1, 0))
        self.state.toggle_edge(0, 1)
        self.assertIsNone(self.state.selected_edge)

    def test_delete_node_clears_incident_edge_selection(self) -> None:
        self.state.select_edge((0, 1))
        self.state.delete_node(0)
        self.assertIsNone(self.state.selected_edge)

    def test_toggle_edge_weight_is_euclidean(self) -> None:
        self.state.move_node(2, 20.0, 15.0)
        self.state.toggle_edge(0, 2)
        self.assertAlmostEqual(self.state.graph.edges[0, 2]["weight"], 25.0)

    def test_view_reports_selected_edge(self) -> None:
        self.state.select_edge((0, 1))
        view = json.loads(json.dumps(self.state.view()))
        self.assertEqual(view["selected_edge"], [0, 1])
        self.state.select(2)
        self.assertIsNone(self.state.view()["selected_edge"])

    def test_edge_corridor_width_is_editable_and_undoable(self) -> None:
        self.state.set_edge_width(0, 1, 34.0)
        self.assertEqual(self.state.graph.edges[0, 1]["width"], 34.0)
        self.assertTrue(self.state.undo())
        self.assertIsNone(self.state.graph.edges[0, 1].get("width"))

    def test_blank_edge_width_restores_default(self) -> None:
        self.state.set_edge_width(0, 1, 34.0)
        self.state.set_edge_width(0, 1, None)
        edge = next(
            edge
            for edge in self.state.view()["edges"]
            if {edge["start"], edge["end"]} == {0, 1}
        )
        self.assertNotIn("width", edge)
        self.assertEqual(edge["effective_width"], 40.0)

    def test_edge_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            self.state.set_edge_width(0, 1, 0)

    def test_load_clears_edge_selection(self) -> None:
        self.state.select_edge((0, 1))
        self.state.load("alley")
        self.assertIsNone(self.state.selected_edge)


class UndoRedoTests(StudioStateBase):
    def test_undo_and_redo_add_node(self) -> None:
        self.state.add_node(30.0, 0.0)
        self.assertTrue(self.state.undo())
        self.assertNotIn(3, self.state.graph)
        self.assertTrue(self.state.redo())
        self.assertIn(3, self.state.graph)

    def test_undo_restores_selection(self) -> None:
        self.state.select(2)
        self.state.add_node(30.0, 0.0, connect=True)
        self.assertEqual(self.state.selected, 3)
        self.state.undo()
        self.assertEqual(self.state.selected, 2)

    def test_redo_cleared_by_new_mutation(self) -> None:
        self.state.add_node(30.0, 0.0)
        self.state.undo()
        self.state.add_node(40.0, 0.0)
        self.assertFalse(self.state.redo())

    def test_undo_depth_at_least_100(self) -> None:
        for index in range(120):
            self.state.add_node(float(index), 100.0)
        undone = 0
        while self.state.undo():
            undone += 1
        self.assertGreaterEqual(undone, 100)

    def test_text_edits_coalesce_into_one_undo_step(self) -> None:
        self.state.set_field(1, "label", "m")
        self.state.set_field(1, "label", "mm")
        self.state.set_field(1, "label", "mml")
        self.state.undo()
        self.assertIsNone(self.state.graph.nodes[1]["label"])

    def test_coalescing_stops_across_other_mutations(self) -> None:
        self.state.set_field(1, "label", "a")
        self.state.move_node(1, 11.0, 0.0)
        self.state.set_field(1, "label", "ab")
        self.state.undo()
        self.assertEqual(self.state.graph.nodes[1]["label"], "a")

    def test_noop_set_field_creates_no_undo_step(self) -> None:
        self.state.set_field(1, "type", "waypoint")
        self.assertFalse(self.state.can_undo)

    def test_undo_empty_returns_false(self) -> None:
        self.assertFalse(self.state.undo())
        self.assertFalse(self.state.redo())


class RecordTests(StudioStateBase):
    def test_record_chains_from_previous_record(self) -> None:
        self.state.select(2)
        first = self.state.record((25.0, 0.0))
        second = self.state.record((30.0, 0.0))
        self.assertTrue(self.state.graph.has_edge(2, first))
        self.assertTrue(self.state.graph.has_edge(first, second))
        self.assertEqual(self.state.selected, second)

    def test_record_without_selection_starts_a_new_chain(self) -> None:
        self.state.select(None)
        node = self.state.record((50.0, 50.0))
        self.assertEqual(self.state.graph.degree(node), 0)

    def test_auto_record_disabled_never_drops(self) -> None:
        self.state.select(2)
        self.assertIsNone(self.state.maybe_auto_record((100.0, 100.0)))

    def test_auto_record_waits_for_spacing(self) -> None:
        self.state.set_auto_record(enabled=True, spacing=20.0)
        self.state.select(2)  # anchor at (20, 0)
        self.assertIsNone(self.state.maybe_auto_record((30.0, 0.0)))
        self.assertIsNone(self.state.maybe_auto_record((39.9, 0.0)))
        node = self.state.maybe_auto_record((40.0, 0.0))
        self.assertIsNotNone(node)
        self.assertTrue(self.state.graph.has_edge(2, node))
        self.assertEqual(self.state.selected, node)
        # The new node becomes the anchor: no drop until 20 further units.
        self.assertIsNone(self.state.maybe_auto_record((50.0, 0.0)))
        self.assertIsNotNone(self.state.maybe_auto_record((60.0, 0.0)))

    def test_auto_record_uses_distance_not_displacement_history(self) -> None:
        self.state.set_auto_record(enabled=True, spacing=20.0)
        self.state.select(2)
        # Walking away and back near the anchor must not drop a node.
        self.assertIsNone(self.state.maybe_auto_record((35.0, 0.0)))
        self.assertIsNone(self.state.maybe_auto_record((21.0, 1.0)))

    def test_auto_record_without_anchor_drops_immediately(self) -> None:
        self.state.set_auto_record(enabled=True)
        self.state.select(None)
        self.assertIsNotNone(self.state.maybe_auto_record((0.0, 0.0)))

    def test_auto_record_spacing_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.state.set_auto_record(spacing=0)
        self.state.set_auto_record(spacing=12.5)
        self.assertEqual(self.state.auto_record_spacing, 12.5)


class GraphManagementTests(StudioStateBase):
    def test_switch_graph_resets_state(self) -> None:
        self.state.add_node(30.0, 0.0)
        self.state.load("alley")
        self.assertEqual(self.state.name, "alley")
        self.assertFalse(self.state.dirty)
        self.assertFalse(self.state.can_undo)
        self.assertIsNone(self.state.selected)

    def test_new_graph_is_empty_and_unsaved(self) -> None:
        self.state.new_graph("fresh")
        self.assertEqual(self.state.graph.number_of_nodes(), 0)
        self.assertIn("fresh", self.state.names())
        self.assertNotIn("fresh", self.state.disk_names())

    def test_duplicate_keeps_edits_under_new_name(self) -> None:
        self.state.add_node(30.0, 0.0)
        self.state.duplicate("street-danger")
        self.assertEqual(self.state.name, "street-danger")
        self.assertIn(3, self.state.graph)
        self.assertTrue(self.state.dirty)
        self.assertNotIn("street-danger", self.state.disk_names())
        self.state.save()
        loaded = load_graph(self.path, "street-danger")
        self.assertIn(3, loaded)
        # The original stays intact on disk.
        self.assertEqual(load_graph(self.path, "street").number_of_nodes(), 3)

    def test_duplicate_and_new_reject_existing_names(self) -> None:
        with self.assertRaises(ValueError):
            self.state.duplicate("alley")
        with self.assertRaises(ValueError):
            self.state.new_graph("street")
        with self.assertRaises(ValueError):
            self.state.new_graph("   ")

    def test_rename_moves_the_disk_entry(self) -> None:
        self.state.rename("mainstreet")
        self.assertEqual(self.state.name, "mainstreet")
        self.assertIn("mainstreet", self.state.disk_names())
        self.assertNotIn("street", self.state.disk_names())

    def test_rename_unsaved_graph_touches_no_file(self) -> None:
        self.state.new_graph("draft")
        before = self.path.read_text()
        self.state.rename("draft2")
        self.assertEqual(self.path.read_text(), before)
        self.assertEqual(self.state.name, "draft2")

    def test_delete_current_graph_switches_to_another(self) -> None:
        self.state.delete_graph("street")
        self.assertNotIn("street", self.state.disk_names())
        self.assertEqual(self.state.name, "alley")

    def test_delete_last_graph_leaves_an_empty_untitled(self) -> None:
        self.state.delete_graph("alley")
        self.state.delete_graph("street")
        self.assertEqual(self.state.name, "untitled")
        self.assertEqual(self.state.graph.number_of_nodes(), 0)

    def test_save_round_trips_through_graph_io(self) -> None:
        self.state.select(2)
        node = self.state.record((30.0, 0.0))
        self.state.set_field(node, "type", "tunnel")
        self.state.set_field(node, "label", "mml-tunnel")
        self.state.save()
        self.assertFalse(self.state.dirty)
        loaded = load_graph(self.path, "street")
        self.assertEqual(loaded.nodes[node]["label"], "mml-tunnel")
        self.assertEqual(loaded.nodes[node]["type"], "tunnel")
        raw = json.loads(self.path.read_text())
        self.assertNotIn("type", raw["street"]["nodes"][1])  # defaults omitted
        self.assertEqual(raw["alley"]["nodes"][0]["x"], 5.0)  # untouched entry


class ValidationTests(StudioStateBase):
    def test_clean_graph_has_no_warnings(self) -> None:
        self.assertEqual(self.state.validate(), [])

    def test_empty_graph_warns(self) -> None:
        self.state.new_graph("empty")
        self.assertEqual(self.state.validate(), ["Graph is empty"])

    def test_disconnected_graph_reports_planner_error(self) -> None:
        self.state.select(None)
        self.state.add_node(100.0, 100.0)
        warnings = self.state.validate()
        self.assertTrue(any("Planner" in warning for warning in warnings))
        self.assertTrue(any("isolated" in warning for warning in warnings))

    def test_avoid_cut_reports_planner_error(self) -> None:
        self.state.set_field(1, "avoid", True)
        warnings = self.state.validate()
        self.assertTrue(any("connected" in warning for warning in warnings))

    def test_isolated_avoid_node_is_fine(self) -> None:
        self.state.select(None)
        node = self.state.add_node(100.0, 100.0)
        self.state.set_field(node, "avoid", True)
        self.assertEqual(self.state.validate(), [])

    def test_tunnel_without_label_and_door_without_building(self) -> None:
        self.state.set_field(1, "type", "tunnel")
        self.state.set_field(2, "type", "door")
        warnings = self.state.validate()
        self.assertIn("Node 1: tunnel without a label", warnings)
        self.assertIn("Node 2: door without a building name", warnings)

    def test_zero_length_edge_warns(self) -> None:
        self.state.select(2)
        self.state.add_node(20.0, 0.0, connect=True)
        warnings = self.state.validate()
        self.assertTrue(any("zero length" in warning for warning in warnings))

    def test_validation_never_blocks_saving(self) -> None:
        self.state.select(None)
        self.state.add_node(500.0, 500.0)  # disconnects the graph
        self.state.save()  # must not raise
        self.assertIn(3, load_graph(self.path, "street"))


class CreateModeTests(StudioStateBase):
    def _size_of(self, node: int) -> object:
        return self.state.graph.nodes[node].get("area_size")

    def _effective(self, node: int) -> float:
        view = self.state.view()
        return next(n for n in view["nodes"] if n["id"] == node)[
            "effective_area_size"
        ]

    def test_default_mode_is_waypoint(self) -> None:
        self.assertEqual(self.state.create_mode, "waypoint")
        node = self.state.add_node(30.0, 0.0)
        self.assertEqual(self.state.graph.nodes[node]["type"], "waypoint")
        # Waypoint size equals the effective default, so it stays omitted.
        self.assertIsNone(self._size_of(node))
        self.assertEqual(self._effective(node), 40.0)

    def test_set_create_mode_rejects_unknown(self) -> None:
        with self.assertRaises(ValueError):
            self.state.set_create_mode("portal")

    def test_setting_mode_is_not_a_graph_mutation(self) -> None:
        self.state.set_create_mode("tunnel")
        self.assertFalse(self.state.dirty)
        self.assertFalse(self.state.can_undo)

    def test_tunnel_mode_stamps_type_and_explicit_ten_size(self) -> None:
        self.state.set_create_mode("tunnel")
        node = self.state.add_node(30.0, 0.0)
        self.assertEqual(self.state.graph.nodes[node]["type"], "tunnel")
        self.assertEqual(self._size_of(node), 10.0)
        self.assertEqual(self._effective(node), 10.0)

    def test_door_mode_stamps_type_and_zero_size_diff_clean(self) -> None:
        self.state.set_create_mode("door")
        node = self.state.add_node(30.0, 0.0)
        self.assertEqual(self.state.graph.nodes[node]["type"], "door")
        # Door size equals its effective default (0), so it stays omitted.
        self.assertIsNone(self._size_of(node))
        self.assertEqual(self._effective(node), 0.0)

    def test_mode_persists_across_multiple_placements(self) -> None:
        self.state.set_create_mode("tunnel")
        first = self.state.add_node(30.0, 0.0)
        second = self.state.add_node(40.0, 0.0)
        third = self.state.add_node(50.0, 0.0)
        for node in (first, second, third):
            self.assertEqual(self.state.graph.nodes[node]["type"], "tunnel")
            self.assertEqual(self._size_of(node), 10.0)

    def test_record_and_auto_record_honor_mode(self) -> None:
        self.state.set_create_mode("door")
        self.state.select(2)
        recorded = self.state.record((30.0, 0.0))
        self.assertEqual(self.state.graph.nodes[recorded]["type"], "door")
        self.state.set_create_mode("tunnel")
        self.state.set_auto_record(enabled=True, spacing=20.0)
        auto = self.state.maybe_auto_record((60.0, 0.0))
        self.assertIsNotNone(auto)
        self.assertEqual(self.state.graph.nodes[auto]["type"], "tunnel")
        self.assertEqual(self._size_of(auto), 10.0)

    def test_mode_survives_undo_redo(self) -> None:
        self.state.set_create_mode("tunnel")
        node = self.state.add_node(30.0, 0.0)
        self.assertTrue(self.state.undo())
        self.assertNotIn(node, self.state.graph)
        # Undoing a placement never reverts the active create mode.
        self.assertEqual(self.state.create_mode, "tunnel")
        self.assertTrue(self.state.redo())
        self.assertEqual(self.state.graph.nodes[node]["type"], "tunnel")
        self.assertEqual(self._size_of(node), 10.0)

    def test_mode_does_not_touch_existing_node_editing(self) -> None:
        # Changing a node's type after the fact leaves its size alone.
        self.state.set_create_mode("tunnel")
        self.state.set_field(1, "type", "door")
        self.assertIsNone(self.state.graph.nodes[1].get("area_size"))

    def test_tunnel_node_round_trips_size_through_disk(self) -> None:
        self.state.set_create_mode("tunnel")
        self.state.select(2)
        node = self.state.record((30.0, 0.0))
        self.state.save()
        loaded = load_graph(self.path, "street")
        self.assertEqual(loaded.nodes[node]["type"], "tunnel")
        self.assertEqual(loaded.nodes[node]["area_size"], 10.0)
        raw = json.loads(self.path.read_text())
        tunnel_entry = next(
            n for n in raw["street"]["nodes"] if n["id"] == node
        )
        self.assertEqual(tunnel_entry["area_size"], 10.0)
        # A pre-existing untouched waypoint still omits area_size on disk.
        self.assertNotIn("area_size", raw["street"]["nodes"][1])

    def test_view_reports_create_mode(self) -> None:
        self.state.set_create_mode("door")
        view = json.loads(json.dumps(self.state.view()))
        self.assertEqual(view["create_mode"], "door")


class StickySizeTests(StudioStateBase):
    """The last square/width the user set is what new nodes and edges get."""

    def _size_of(self, node: int) -> object:
        return self.state.graph.nodes[node].get("area_size")

    def test_placed_node_reuses_the_last_square_set(self) -> None:
        self.state.set_field(1, "area_size", 25.0)
        node = self.state.add_node(30.0, 0.0)
        self.assertEqual(self._size_of(node), 25.0)

    def test_recorded_node_reuses_the_last_square_set(self) -> None:
        self.state.set_field(1, "area_size", 25.0)
        self.state.select(2)
        recorded = self.state.record((30.0, 0.0))
        self.assertEqual(self._size_of(recorded), 25.0)
        self.state.set_auto_record(enabled=True, spacing=20.0)
        auto = self.state.maybe_auto_record((60.0, 0.0))
        self.assertEqual(self._size_of(auto), 25.0)

    def test_square_is_remembered_per_type(self) -> None:
        # A waypoint's square must not follow the create mode to a tunnel.
        self.state.set_field(1, "area_size", 25.0)
        self.state.set_create_mode("tunnel")
        tunnel = self.state.add_node(30.0, 0.0)
        self.assertEqual(self._size_of(tunnel), 10.0)
        self.state.set_field(tunnel, "area_size", 6.0)
        self.assertEqual(self._size_of(self.state.add_node(40.0, 0.0)), 6.0)
        self.state.set_create_mode("waypoint")
        self.assertEqual(self._size_of(self.state.add_node(50.0, 0.0)), 25.0)

    def test_blank_square_restores_the_type_default_diff_clean(self) -> None:
        self.state.set_field(1, "area_size", 25.0)
        self.state.set_field(1, "area_size", None)
        # Back to the type's effective default, so it stays omitted on disk.
        self.assertIsNone(self._size_of(self.state.add_node(30.0, 0.0)))

    def test_created_edges_reuse_the_last_width_set(self) -> None:
        self.state.set_edge_width(0, 1, 18.0)
        self.state.select(2)
        node = self.state.add_node(30.0, 0.0, connect=True)
        self.assertEqual(self.state.graph.edges[2, node]["width"], 18.0)
        self.state.toggle_edge(1, node)
        self.assertEqual(self.state.graph.edges[1, node]["width"], 18.0)

    def test_blank_width_restores_the_default_diff_clean(self) -> None:
        self.state.set_edge_width(0, 1, 18.0)
        self.state.set_edge_width(0, 1, None)
        self.state.select(2)
        node = self.state.add_node(30.0, 0.0, connect=True)
        # No explicit width means the planner's fixed default, omitted on disk.
        self.assertNotIn("width", self.state.graph.edges[2, node])

    def test_untouched_graph_stays_diff_clean(self) -> None:
        self.state.select(2)
        node = self.state.add_node(30.0, 0.0, connect=True)
        self.state.save()
        raw = json.loads(self.path.read_text())["street"]
        entry = next(e for e in raw["edges"] if node in (e["start"], e["end"]))
        self.assertNotIn("width", entry)
        self.assertNotIn(
            "area_size", next(n for n in raw["nodes"] if n["id"] == node)
        )

    def test_sticky_sizes_survive_undo_and_are_not_graph_state(self) -> None:
        self.state.set_field(1, "area_size", 25.0)
        self.state.set_edge_width(0, 1, 18.0)
        self.assertTrue(self.state.undo())
        self.assertTrue(self.state.undo())
        self.assertEqual(self.state.create_area_size["waypoint"], 25.0)
        self.assertEqual(self.state.create_edge_width, 18.0)

    def test_repeating_the_current_value_still_arms_it(self) -> None:
        # Typing the size a node already has is the user stating it, even
        # though the graph does not change.
        self.state.set_field(1, "area_size", 25.0)
        self.state.set_edge_width(0, 1, 18.0)
        depth = len(self.state._undo)
        self.state.set_field(1, "area_size", 25.0)
        self.state.set_edge_width(0, 1, 18.0)
        # The repeats changed nothing, so they are not extra undo steps...
        self.assertEqual(len(self.state._undo), depth)
        # ...and the memory is armed all the same.
        self.assertEqual(self.state.create_area_size["waypoint"], 25.0)
        self.assertEqual(self.state.create_edge_width, 18.0)

    def test_view_reports_the_sticky_sizes(self) -> None:
        self.state.set_field(1, "area_size", 25.0)
        self.state.set_edge_width(0, 1, 18.0)
        view = json.loads(json.dumps(self.state.view()))
        self.assertEqual(view["create_area_size"]["waypoint"], 25.0)
        self.assertEqual(view["create_area_size"]["tunnel"], 10.0)
        self.assertEqual(view["create_edge_width"], 18.0)


class ViewTests(StudioStateBase):
    def test_view_is_json_serialisable_and_complete(self) -> None:
        self.state.select(1)
        self.state.set_auto_record(enabled=True, spacing=15.0)
        view = json.loads(json.dumps(self.state.view()))
        self.assertEqual(view["name"], "street")
        self.assertEqual(view["names"], ["alley", "street"])
        self.assertEqual(view["selected"], 1)
        self.assertEqual(len(view["nodes"]), 3)
        self.assertEqual(len(view["edges"]), 2)
        self.assertEqual(view["auto_record"], {"enabled": True, "spacing": 15.0})
        self.assertFalse(view["dirty"])
        self.assertFalse(view["can_undo"])
        self.assertEqual(view["warnings"], [])

    def test_view_nodes_use_graph_io_serialisation(self) -> None:
        self.state.set_field(1, "avoid", True)
        view = self.state.view()
        by_id = {node["id"]: node for node in view["nodes"]}
        self.assertTrue(by_id[1]["avoid"])
        self.assertNotIn("avoid", by_id[2])  # defaults omitted, like on disk

    def test_node_square_size_is_editable_and_exposed_effectively(self) -> None:
        self.state.set_field(1, "area_size", 26.0)
        view = self.state.view()
        by_id = {node["id"]: node for node in view["nodes"]}
        self.assertEqual(by_id[1]["area_size"], 26.0)
        self.assertEqual(by_id[1]["effective_area_size"], 26.0)
        self.assertNotIn("area_size", by_id[2])
        self.assertEqual(by_id[2]["effective_area_size"], 40.0)

    def test_node_square_size_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            self.state.set_field(1, "area_size", -1)

    def test_door_default_square_is_zero(self) -> None:
        self.state.set_field(1, "type", "door")
        view = self.state.view()
        node = next(node for node in view["nodes"] if node["id"] == 1)
        self.assertEqual(node["effective_area_size"], 0.0)


if __name__ == "__main__":
    unittest.main()
