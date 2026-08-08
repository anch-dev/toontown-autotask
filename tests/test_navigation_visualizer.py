"""What the dashboard's MAP COLUMN draws, and at what zoom.

This file used to test a steering-decision overlay
(``SteeringDecisionVisual``/``_draw_frame_steering_decision``) that was removed
from the visualizer long ago; it had been failing at IMPORT ever since, on a
``FRAME_TOON_ANCHOR`` that no longer exists. Nothing in ``ttbot`` or ``tools``
references any of those names, so there was nothing to restore -- what replaces
it is coverage of the map the visualizer draws TODAY:

* the viewport fits the extracted region when there is one and the hand graph
  when there is not (the "wayy too zoomed in indoors" report: an interior graph
  is three hand-placed points inside a room ten times their spread, so fitting
  the graph ran the room off every edge of the panel);
* a model-nav render draws NO hand-graph geometry; and
* nothing world-space escapes the map column into the panels beside it.
"""

import unittest

import networkx as nx
import numpy as np

from ttbot.dashboard.navigation_visualizer import (
    GraphVisualizer,
    region_bounds,
)


def _graph(spread: float = 100.0):
    graph = nx.Graph()
    graph.add_node("a", pos=(0.0, 0.0), label="doormat")
    graph.add_node("b", pos=(spread, spread), label="npc")
    graph.add_edge("a", "b")
    return graph


class _FakeRegion:
    """A duck-typed WalkableRegion: only what the visualizer reads."""

    def __init__(self, bounds, *, key="zone", kind="street", labels=None):
        self.key = key
        self.kind = kind
        self.bounds = bounds
        x0, y0, x1, y1 = bounds
        self.polygons = [
            {"exterior": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "holes": []}
        ]
        self.doors = ()
        self.tunnels = ()
        self.labels = dict(labels or {})


def _interior():
    """indoor1's real proportions: a 15x19 room, graphed by three points."""
    return _FakeRegion(
        (-8.0, -10.0, 7.0, 9.0), key="indoor1", kind="interior",
        labels={"exit": (-2.0, -9.0), "npc": (5.0, 7.0),
                "expected-spawn": (-3.0, -4.0)},
    )


class ViewportFitTests(unittest.TestCase):
    def test_no_region_fits_the_hand_graph(self) -> None:
        visualizer = GraphVisualizer(_graph())
        top_left = visualizer.viewport.transform((0.0, 100.0))
        self.assertEqual(top_left, (visualizer.margin, visualizer.margin))

    def test_a_region_fits_the_region_not_the_graph(self) -> None:
        """The interior graph's nodes span a fraction of the room.

        Fitting them is what put the room off the panel. After a render with the
        region, every CORNER of the region must land inside the map column.
        """
        visualizer = GraphVisualizer(_graph(spread=4.0))
        region = _interior()
        visualizer.render(region=region)
        x0, y0, x1, y1 = region.bounds
        for corner in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            px, py = visualizer.viewport.transform(corner)
            self.assertTrue(0 <= px < visualizer.graph_width, corner)
            self.assertTrue(0 <= py < visualizer.height, corner)

    def test_the_room_fills_the_panel(self) -> None:
        """Fitted, not merely contained: a 15x19 room must not render tiny."""
        visualizer = GraphVisualizer(_graph(spread=4.0))
        region = _interior()
        visualizer.render(region=region)
        x0, y0, x1, y1 = region.bounds
        left, top = visualizer.viewport.transform((x0, y1))
        right, bottom = visualizer.viewport.transform((x1, y0))
        usable = visualizer.height - 2 * visualizer.margin
        self.assertGreater(bottom - top, 0.8 * usable)

    def test_a_street_and_a_room_get_very_different_scales(self) -> None:
        street = GraphVisualizer(_graph())
        street.render(region=_FakeRegion((-200.0, -300.0, 235.0, 308.0)))
        room = GraphVisualizer(_graph())
        room.render(region=_interior())
        self.assertGreater(room.viewport.scale, 10.0 * street.viewport.scale)

    def test_switching_back_to_no_region_restores_the_graph_fit(self) -> None:
        visualizer = GraphVisualizer(_graph())
        graph_scale = visualizer.viewport.scale
        visualizer.render(region=_interior())
        self.assertNotAlmostEqual(visualizer.viewport.scale, graph_scale)
        visualizer.render()
        self.assertAlmostEqual(visualizer.viewport.scale, graph_scale)

    def test_region_bounds_falls_back_to_the_polygons(self) -> None:
        region = _FakeRegion((0.0, 0.0, 10.0, 20.0))
        del region.bounds
        self.assertEqual(region_bounds(region), (0.0, 0.0, 10.0, 20.0))


class HandGraphIsNotDrawnOverTheModelTests(unittest.TestCase):
    """Request: "I don't want to see the old hand graph style any more."

    The hand graph is a second, older opinion about the same street -- it
    disagrees with the extracted world by up to 7 units where both know a door
    -- and its building captions cover the region the map exists to show. Under
    model nav it is not drawn at all; with no region it IS what is being driven
    (``--nav graph``, an unextracted zone, Graph Studio) and is drawn as before.
    """

    def _map(self, image, visualizer):
        return image[38:, : visualizer.graph_width]

    def test_model_nav_renders_the_same_with_any_graph(self) -> None:
        """The strongest statement of "the graph is not drawn": swapping in a
        graph full of doors, tunnels, avoid-nodes and building captions must not
        change one pixel of a model-nav render."""
        region = _FakeRegion((-50.0, -50.0, 50.0, 50.0))
        busy = nx.Graph()
        for index in range(6):
            busy.add_node(index, pos=(index * 8.0, index * 6.0), type="door",
                          building=f"Shop {index}", label=f"n{index}", avoid=True)
            if index:
                busy.add_edge(index - 1, index)
        with_graph = GraphVisualizer(busy).render(region=region)
        with_none = GraphVisualizer(nx.Graph()).render(region=region)
        self.assertTrue(np.array_equal(with_graph, with_none))

    def test_no_region_still_draws_the_graph(self) -> None:
        visualizer = GraphVisualizer(_graph())
        image = visualizer.render()
        self.assertTrue(
            np.any(np.all(self._map(image, visualizer) == (95, 100, 110), axis=2))
        )

    def test_a_graph_route_is_not_drawn_on_a_model_map(self) -> None:
        from ttbot.navigation.navigation import GraphPlanner

        graph = nx.Graph()
        graph.add_node(0, pos=(0.0, 0.0))
        graph.add_node(1, pos=(40.0, 0.0))
        graph.add_edge(0, 1)
        route = GraphPlanner(graph).plan((0.0, 0.0), target_id=1)
        visualizer = GraphVisualizer(graph)
        region = _FakeRegion((-50.0, -50.0, 50.0, 50.0))
        image = visualizer.render(route=route, region=region)
        # The route polyline's inactive green.
        self.assertFalse(
            np.any(np.all(self._map(image, visualizer) == (40, 190, 80), axis=2))
        )

    def test_the_interior_labels_are_drawn(self) -> None:
        visualizer = GraphVisualizer(_graph())
        image = visualizer.render(region=_interior())
        column = self._map(image, visualizer)
        for colour in ((176, 0, 176), (0, 112, 224), (208, 112, 0)):
            self.assertTrue(np.any(np.all(column == colour, axis=2)), colour)


class MapColumnClippingTests(unittest.TestCase):
    """A pose outside the fitted zone falls off the MAP, not into the panels."""

    def test_a_far_off_toon_does_not_paint_the_panels(self) -> None:
        visualizer = GraphVisualizer(_graph())
        region = _FakeRegion((-50.0, -50.0, 50.0, 50.0))
        empty = visualizer.render(region=region)
        far = visualizer.render(region=region, position=(5000.0, 0.0),
                                game_heading=270.0)
        panels = slice(visualizer.graph_width, None)
        self.assertTrue(np.array_equal(empty[:, panels], far[:, panels]))


class RegionLayerCacheTests(unittest.TestCase):
    """Re-shading a region costs a fillPoly per polygon and a blend.

    It is cached on the region OBJECT's identity because a region is loaded once
    per zone; the dashboard render is on the loop thread and the loop's budget is
    ~33 ms (docs/DASHBOARD.md).
    """

    def test_the_layer_is_reused_across_ticks(self) -> None:
        visualizer = GraphVisualizer(_graph())
        region = _FakeRegion((-50.0, -50.0, 50.0, 50.0))
        visualizer.render(region=region, position=(0.0, 0.0))
        layer = visualizer._route_layer
        self.assertIsNotNone(layer)
        visualizer.render(region=region, position=(1.0, 0.0))
        self.assertIs(visualizer._route_layer, layer)

    def test_a_new_region_redraws_and_refits(self) -> None:
        visualizer = GraphVisualizer(_graph())
        visualizer.render(region=_FakeRegion((-50.0, -50.0, 50.0, 50.0)))
        layer = visualizer._route_layer
        visualizer.render(region=_interior())
        self.assertIsNot(visualizer._route_layer, layer)

    def test_a_cache_hit_renders_what_a_fresh_draw_would(self) -> None:
        visualizer = GraphVisualizer(_graph())
        region = _interior()
        cached = visualizer.render(region=region, position=(0.0, 0.0))
        cached = visualizer.render(region=region, position=(0.0, 0.0))
        visualizer._route_layer = None
        visualizer._route_layer_key = (None, None)
        fresh = visualizer.render(region=region, position=(0.0, 0.0))
        self.assertTrue(np.array_equal(cached, fresh))


if __name__ == "__main__":
    unittest.main()
