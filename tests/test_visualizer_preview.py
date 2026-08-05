"""The coordinate-crop preview must fit the canvas, whatever the ROI is.

FM-51: standing on the fishing dock grew the F1 panel's ROI from 126x97 to
171x169, the preview was scaled a hardcoded 2x with only its WIDTH capped, and
two 338 px previews do not fit a 720 px canvas -- so the blit raised and took
the live run down from the dashboard.

These tests are deliberately about the two primitives rather than a whole
render: the failure was arithmetic, and `test_navigation_visualizer` cannot
host them (it fails at import on inherited state, see CLAUDE.md).
"""

from __future__ import annotations

import unittest

import networkx as nx
import numpy as np

from ttbot.dashboard.navigation_visualizer import GraphVisualizer


def _visualizer(**kwargs) -> GraphVisualizer:
    graph = nx.Graph()
    graph.add_node("a", pos=(0.0, 0.0))
    graph.add_node("b", pos=(10.0, 10.0))
    graph.add_edge("a", "b")
    return GraphVisualizer(graph, **kwargs)


class PreviewSizeTests(unittest.TestCase):
    def test_ordinary_panel_still_doubles(self):
        """The familiar 126x97 driving panel must render exactly as before."""
        self.assertEqual(_visualizer()._preview_size(126, 97), (252, 194))

    def test_tall_dock_panel_fits_the_canvas(self):
        """The live FM-51 geometry: 171x169 on the fishing dock."""
        vis = _visualizer()
        width, height = vis._preview_size(171, 169)
        budget = (vis.height - vis.PREVIEW_CHROME_HEIGHT) // 2
        self.assertLessEqual(height, budget)
        self.assertLessEqual(width, vis.PREVIEW_MAX_WIDTH)

    def test_scaling_preserves_aspect(self):
        vis = _visualizer()
        for size in ((171, 169), (600, 40), (40, 600), (1000, 1000)):
            with self.subTest(size=size):
                width, height = vis._preview_size(*size)
                self.assertAlmostEqual(
                    width / height, size[0] / size[1], delta=0.05
                )

    def test_never_upscales_past_two(self):
        self.assertEqual(_visualizer()._preview_size(10, 10), (20, 20))

    def test_short_canvas_still_yields_a_positive_size(self):
        width, height = _visualizer(height=200)._preview_size(171, 169)
        self.assertGreaterEqual(width, 1)
        self.assertGreaterEqual(height, 1)


class BlitTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((20, 20, 3), np.uint8)
        self.patch = np.full((8, 8, 3), 255, np.uint8)

    def test_pastes_in_full_when_it_fits(self):
        GraphVisualizer._blit(self.image, self.patch, 4, 4)
        self.assertTrue((self.image[4:12, 4:12] == 255).all())
        self.assertEqual(int(self.image.sum()), 8 * 8 * 3 * 255)

    def test_clips_at_the_bottom_right_instead_of_raising(self):
        GraphVisualizer._blit(self.image, self.patch, 16, 16)
        self.assertTrue((self.image[16:20, 16:20] == 255).all())
        self.assertEqual(int(self.image.sum()), 4 * 4 * 3 * 255)

    def test_clips_at_the_top_left(self):
        GraphVisualizer._blit(self.image, self.patch, -3, -3)
        self.assertTrue((self.image[0:5, 0:5] == 255).all())
        self.assertEqual(int(self.image.sum()), 5 * 5 * 3 * 255)

    def test_wholly_outside_is_a_no_op(self):
        for point in ((20, 0), (0, 20), (-8, 0), (0, -8), (99, 99)):
            with self.subTest(point=point):
                GraphVisualizer._blit(self.image, self.patch, *point)
        self.assertEqual(int(self.image.sum()), 0)


if __name__ == "__main__":
    unittest.main()
