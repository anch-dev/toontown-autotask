import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from cog_avoidance import CogAvoider
from navigation_visualizer import GraphVisualizer


FRAME = (800, 600)


def tag(cx_fraction: float, height_fraction: float, *, width: float = 80.0):
    """Build a (box, confidence) detection centred at cx_fraction of FRAME."""
    frame_width, frame_height = FRAME
    cx = cx_fraction * frame_width
    height = height_fraction * frame_height
    y0 = 200.0
    return ((cx - width / 2, y0, cx + width / 2, y0 + height), 0.9)


def steady(avoider: CogAvoider, detections, frames: int = 15):
    state = avoider.update(detections, FRAME)
    for _ in range(frames - 1):
        state = avoider.update(detections, FRAME)
    return state


class CogAvoiderTests(unittest.TestCase):
    def test_cog_on_left_biases_right(self) -> None:
        state = steady(CogAvoider(), [tag(0.25, 0.07)])
        self.assertTrue(state.engaged)
        self.assertLess(state.heading_bias, 0.0)  # negative error = steer right
        self.assertTrue(state.forward_allowed)

    def test_cog_on_right_biases_left(self) -> None:
        state = steady(CogAvoider(), [tag(0.75, 0.07)])
        self.assertTrue(state.engaged)
        self.assertGreater(state.heading_bias, 0.0)  # positive error = steer left
        self.assertTrue(state.forward_allowed)

    def test_small_far_tag_produces_negligible_bias(self) -> None:
        state = steady(CogAvoider(), [tag(0.4, 0.012)])
        self.assertFalse(state.engaged)
        self.assertEqual(state.heading_bias, 0.0)
        self.assertAlmostEqual(state.total_threat, 0.0)
        self.assertTrue(state.forward_allowed)

    def test_close_center_tag_blocks_forward_with_stable_turn(self) -> None:
        avoider = CogAvoider()
        first = avoider.update([tag(0.5, 0.09)], FRAME)
        self.assertTrue(first.blocked)
        self.assertFalse(first.forward_allowed)
        self.assertAlmostEqual(
            abs(first.heading_bias), avoider.maximum_bias_degrees
        )
        direction = np.sign(first.heading_bias)
        for _ in range(10):
            state = avoider.update([tag(0.5, 0.09)], FRAME)
            self.assertFalse(state.forward_allowed)
            self.assertEqual(np.sign(state.heading_bias), direction)

    def test_block_turns_away_from_an_off_center_tag(self) -> None:
        # Tag right of center: escape turn is left (positive bias), and
        # mirrored for a tag left of center.
        right_state = CogAvoider().update([tag(0.58, 0.09)], FRAME)
        self.assertTrue(right_state.blocked)
        self.assertGreater(right_state.heading_bias, 0.0)

        left_state = CogAvoider().update([tag(0.42, 0.09)], FRAME)
        self.assertTrue(left_state.blocked)
        self.assertLess(left_state.heading_bias, 0.0)

    def test_hysteresis_engage_midband_release(self) -> None:
        avoider = CogAvoider()
        strong = [tag(0.3, 0.07)]
        # Steady-state raw bias of this tag sits between the release and
        # engage thresholds (about -3.6 degrees with the defaults).
        weak = [tag(0.25, 0.03)]

        # A weak tag alone never engages.
        fresh = steady(CogAvoider(), weak, frames=30)
        self.assertFalse(fresh.engaged)
        self.assertEqual(fresh.heading_bias, 0.0)

        # A strong tag engages; dropping to the mid-band keeps it engaged.
        state = steady(avoider, strong)
        self.assertTrue(state.engaged)
        state = steady(avoider, weak, frames=30)
        self.assertTrue(state.engaged)
        self.assertLess(state.heading_bias, 0.0)
        mid_band = abs(state.heading_bias)
        self.assertGreater(mid_band, avoider.release_threshold_degrees)
        self.assertLess(mid_band, avoider.engage_threshold_degrees)

        # With the tags gone the bias decays and releases to exactly zero.
        state = steady(avoider, [], frames=20)
        self.assertFalse(state.engaged)
        self.assertEqual(state.heading_bias, 0.0)

    def test_bias_clamp_with_many_large_detections(self) -> None:
        avoider = CogAvoider()
        # Many close tags outside the block lane: raw bias saturates.
        swarm = [tag(0.20 + 0.01 * index, 0.07) for index in range(8)]
        state = steady(avoider, swarm, frames=25)
        self.assertFalse(state.blocked)
        self.assertLessEqual(abs(state.raw_bias), avoider.maximum_bias_degrees)
        self.assertLessEqual(
            abs(state.heading_bias), avoider.maximum_bias_degrees + 1e-9
        )
        self.assertGreater(abs(state.heading_bias), 30.0)

        # Huge central tags: blocked, still clamped.
        blocked = steady(CogAvoider(), [tag(0.5, 0.3), tag(0.55, 0.25)])
        self.assertTrue(blocked.blocked)
        self.assertFalse(blocked.forward_allowed)
        self.assertAlmostEqual(
            abs(blocked.heading_bias), avoider.maximum_bias_degrees
        )


class CogPanelRenderTests(unittest.TestCase):
    @staticmethod
    def _graph() -> nx.Graph:
        graph = nx.Graph(name="test")
        graph.add_node(0, pos=(0.0, 0.0), label="a", type="waypoint")
        graph.add_node(1, pos=(100.0, 50.0), label="b", type="waypoint")
        graph.add_edge(0, 1, weight=111.8)
        return graph

    def test_cog_panel_renders_detections_and_state(self) -> None:
        state = steady(CogAvoider(), [tag(0.3, 0.07), tag(0.7, 0.03)])
        frame = np.full((600, 800, 3), 40, np.uint8)
        image = GraphVisualizer(self._graph()).render(
            cog_frame=frame,
            cog_state=state,
            cog_inference_ms=8.5,
            cog_mode="AVOID",
        )
        self.assertEqual(image.shape, (620, 1470, 3))
        panel = image[38:, 1120:]
        # Thumbnail plus text rows leave the panel far from uniform.
        self.assertGreater(int(panel.max()), int(panel.min()))
        self.assertGreater(int((panel.max(axis=2) > 100).sum()), 100)

    def test_cog_panel_off_mode_renders_placeholder(self) -> None:
        image = GraphVisualizer(self._graph()).render(cog_mode="OFF")
        self.assertEqual(image.shape, (620, 1470, 3))
        panel = image[38:, 1120:]
        self.assertGreater(int(panel.max()), int(panel.min()))


def _tracker_runtime_available() -> bool:
    if not Path("models/nametag_yolo26n_ttc.onnx").exists():
        return False
    try:
        import onnxruntime  # noqa: F401
        import torch
        from ultralytics import YOLO  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means unavailable
        return False
    return torch.cuda.is_available()


@unittest.skipUnless(
    _tracker_runtime_available(),
    "ONNX/CUDA YOLO runtime or nametag weights unavailable",
)
class CogTrackerSmokeTests(unittest.TestCase):
    """Detector-level smoke test on recorded stills (no full-loop replay)."""

    @classmethod
    def setUpClass(cls) -> None:
        from cog_tracker import CogTracker

        cls.tracker = CogTracker()

    def test_recorded_frames_produce_plausible_detections(self) -> None:
        import cv2 as cv

        paths = sorted(Path("debug_frames").glob("rec_*.png"))
        self.assertGreater(len(paths), 0)
        samples = paths[:: max(1, len(paths) // 12)][:12]
        total = 0
        inference_times = []
        for path in samples:
            frame = cv.imread(str(path))
            self.assertIsNotNone(frame, f"unreadable frame: {path}")
            detections = self.tracker.detect(frame)
            self.assertIsNotNone(self.tracker.inference_ms)
            inference_times.append(self.tracker.inference_ms)
            height, width = frame.shape[:2]
            for detection in detections:
                x0, y0, x1, y1 = detection.box
                self.assertLess(x0, x1)
                self.assertLess(y0, y1)
                self.assertGreaterEqual(x0, 0.0)
                self.assertGreaterEqual(y0, 0.0)
                self.assertLessEqual(x1, width)
                self.assertLessEqual(y1, height)
                self.assertGreater(detection.confidence, 0.2)
                self.assertLessEqual(detection.confidence, 1.0)
            total += len(detections)
        self.assertGreater(total, 0, "expected at least one cog across samples")
        print(
            f"\n[smoke] frames={len(samples)} detections={total} "
            f"yolo mean={np.mean(inference_times):.1f} ms "
            f"min={min(inference_times):.1f} max={max(inference_times):.1f}"
        )

    def test_every_n_returns_cached_detections_on_skipped_frames(self) -> None:
        import cv2 as cv

        paths = sorted(Path("debug_frames").glob("rec_*.png"))
        first = cv.imread(str(paths[0]))
        second = cv.imread(str(paths[len(paths) // 2]))
        try:
            self.tracker.every = 2
            self.tracker.reset()
            ran = self.tracker.detect(first)
            skipped = self.tracker.detect(second)
            self.assertEqual(ran, skipped)
        finally:
            self.tracker.every = 1
            self.tracker.reset()


if __name__ == "__main__":
    unittest.main()
