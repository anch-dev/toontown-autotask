import json
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import networkx as nx

from ttbot.navigation.live_graph_editor import LiveGraphEditor
from ttbot.dashboard.navigation_visualizer import GraphVisualizer


class LiveGraphEditorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = nx.Graph(name="street")
        self.graph.add_node(0, pos=(0.0, 0.0), label="start")
        self.graph.add_node(1, pos=(100.0, 0.0), label="end")
        self.graph.add_edge(0, 1, weight=100.0)
        self.visualizer = GraphVisualizer(self.graph)
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.graph_path = Path(self.temporary_directory.name) / "graphs.json"
        self.graph_path.write_text(
            json.dumps({"street": {"nodes": [], "edges": []}, "untouched": {"x": 1}})
        )
        self.editor = LiveGraphEditor(
            self.graph,
            self.visualizer,
            self.graph_path,
            "street",
            active=True,
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_recorded_nodes_chain_from_the_selection(self) -> None:
        self.editor.selected = 1
        self.editor.handle_key(ord("n"), (140.0, 10.0))
        self.editor.handle_key(ord("n"), (180.0, 10.0))

        self.assertEqual(self.editor.selected, 3)
        self.assertTrue(self.graph.has_edge(1, 2))
        self.assertTrue(self.graph.has_edge(2, 3))
        self.assertAlmostEqual(self.graph.edges[1, 2]["weight"], 41.231, places=3)

    def test_click_select_drag_and_right_click_toggle_edge(self) -> None:
        node_zero = self.visualizer.viewport.transform((0.0, 0.0))
        node_one = self.visualizer.viewport.transform((100.0, 0.0))
        self.editor.mouse_callback(cv.EVENT_LBUTTONDOWN, *node_zero, 0)
        self.editor.mouse_callback(cv.EVENT_RBUTTONDOWN, *node_one, 0)
        self.assertFalse(self.graph.has_edge(0, 1))

        self.editor.mouse_callback(cv.EVENT_RBUTTONDOWN, *node_one, 0)
        self.assertTrue(self.graph.has_edge(0, 1))

        moved = (node_zero[0] + 20, node_zero[1] - 10)
        self.editor.mouse_callback(cv.EVENT_MOUSEMOVE, *moved, cv.EVENT_FLAG_LBUTTON)
        self.editor.mouse_callback(cv.EVENT_LBUTTONUP, *moved, 0)
        self.assertNotEqual(self.graph.nodes[0]["pos"], (0.0, 0.0))
        self.assertNotEqual(self.graph.edges[0, 1]["weight"], 100.0)

    def test_save_preserves_other_graphs(self) -> None:
        self.editor.selected = 1
        self.editor.add_node((150.0, 25.0))
        self.editor.save()

        saved = json.loads(self.graph_path.read_text())
        self.assertEqual(saved["untouched"], {"x": 1})
        self.assertEqual(len(saved["street"]["nodes"]), 3)
        self.assertFalse(self.editor.dirty)

    def test_clickable_mode_and_record_buttons_work_without_keyboard(self) -> None:
        self.editor.active = False
        rectangles = self.editor._button_rectangles()
        mode = rectangles["mode"]
        self.editor.mouse_callback(
            cv.EVENT_LBUTTONDOWN,
            (mode[0] + mode[2]) // 2,
            (mode[1] + mode[3]) // 2,
            0,
        )
        self.assertTrue(self.editor.active)

        self.editor.selected = 1
        self.editor.current_position = (150.0, 25.0)
        record = rectangles["record"]
        self.editor.mouse_callback(
            cv.EVENT_LBUTTONDOWN,
            (record[0] + record[2]) // 2,
            (record[1] + record[3]) // 2,
            0,
        )
        self.assertEqual(self.editor.selected, 2)
        self.assertEqual(self.graph.nodes[2]["pos"], (150.0, 25.0))
        self.assertTrue(self.graph.has_edge(1, 2))


if __name__ == "__main__":
    unittest.main()
