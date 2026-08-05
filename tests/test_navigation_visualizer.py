import unittest

import networkx as nx
import numpy as np

from ttbot.dashboard.navigation_visualizer import (
    FRAME_TOON_ANCHOR,
    GraphVisualizer,
    SteeringCandidateVisual,
    SteeringDecisionVisual,
)


def _graph():
    graph = nx.Graph()
    graph.add_node("a", pos=(0.0, 0.0), corridor_size=30.0)
    graph.add_node("b", pos=(100.0, 100.0), corridor_size=30.0)
    graph.add_edge("a", "b", corridor_width=24.0)
    return graph


class GraphVisualizerSteeringTests(unittest.TestCase):
    def test_frame_overlay_projects_relative_headings_from_toon_anchor(self):
        visualizer = GraphVisualizer(_graph())
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        decision = SteeringDecisionVisual(
            selected_heading=0.0,
            candidates=(
                SteeringCandidateVisual(-45.0, score=-2.0),
                SteeringCandidateVisual(45.0, score=3.0),
                SteeringCandidateVisual(90.0, viable=False, reason="corridor"),
            ),
        )

        visualizer._draw_frame_steering_decision(frame, decision=decision)

        anchor = (
            round(frame.shape[1] * FRAME_TOON_ANCHOR[0]),
            round(frame.shape[0] * FRAME_TOON_ANCHOR[1]),
        )
        # The selected cyan arrow owns the anchor and points straight upward.
        self.assertTrue(np.all(frame[anchor[1], anchor[0]] == (255, 220, 30)))
        self.assertTrue(
            np.any(np.all(frame[: anchor[1], anchor[0]] == (255, 220, 30), axis=1))
        )
        self.assertTrue(np.any(np.all(frame == (70, 70, 235), axis=2)))
        # Highest-scoring viable candidate uses the green endpoint of the ramp.
        self.assertTrue(np.any(np.all(frame == (20, 220, 0), axis=2)))

    def test_camera_panel_draws_steering_without_cog_state(self):
        visualizer = GraphVisualizer(
            _graph(), width=1100, height=400, graph_width=400,
            coordinate_width=250,
        )
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        decision = SteeringDecisionVisual(
            selected_heading=15.0,
            candidates=(SteeringCandidateVisual(15.0, score=1.0),),
        )

        rendered = visualizer.render(
            cog_frame=frame,
            cog_state=None,
            cog_mode="OFF",
            steering_decision=decision,
        )

        self.assertTrue(np.any(np.all(rendered == (255, 220, 30), axis=2)))

    def test_render_draws_typed_steering_decision(self):
        visualizer = GraphVisualizer(
            _graph(), width=720, height=400, graph_width=500
        )
        baseline = visualizer.render(position=(50.0, 50.0))
        decision = SteeringDecisionVisual(
            selected_heading=90.0,
            candidates=(
                SteeringCandidateVisual(60.0, score=2.5),
                SteeringCandidateVisual(120.0, viable=False, reason="corridor"),
            ),
        )

        rendered = visualizer.render(
            position=(50.0, 50.0),
            game_heading=30.0,
            steering_decision=decision,
        )

        self.assertEqual(rendered.shape, baseline.shape)
        self.assertTrue(np.any(rendered != baseline))
        # Chosen heading is cyan; OpenCV stores colours as BGR.
        self.assertTrue(np.any(np.all(rendered == (255, 220, 30), axis=2)))

    def test_render_accepts_duck_typed_mapping_decision(self):
        visualizer = GraphVisualizer(
            _graph(), width=720, height=400, graph_width=500
        )
        decision = {
            "selected_heading": 0.0,
            "candidates": [
                {
                    "relative_heading": -25.0,
                    "endpoint": (60.0, 55.0),
                    "safe": True,
                    "score": 1.0,
                },
                {
                    "relative_heading": 25.0,
                    "endpoint": (60.0, 45.0),
                    "safe": False,
                    "rejection_reason": "corridor",
                },
            ],
        }

        rendered = visualizer.render(
            position=(50.0, 50.0),
            game_heading=90.0,
            steering_decision=decision,
        )

        self.assertTrue(np.any(np.all(rendered == (85, 205, 105), axis=2)))
        self.assertTrue(np.any(np.all(rendered == (70, 70, 235), axis=2)))


if __name__ == "__main__":
    unittest.main()
