"""Reusable cog nametag detector extracted from demo_nametag_yolo.py.

Wraps the ONNX YOLO nametag model behind a simple frame-in, detections-out
interface so the navigation loop can consume it. Heavy imports (torch,
ultralytics) happen inside ``CogTracker.__init__`` so importing this module
stays cheap and so callers can construct the tracker *after* DXCam has bound
Desktop Duplication (required on hybrid Intel/NVIDIA laptops — see the note
in demo_nametag_yolo.py).

Toontown Rewritten renders nametags through occluding geometry, so a tag-only
detection means a real cog behind an obstacle and is reported like any other.
Tags pinned to the frame edge are the game's off-screen-cog indicators, not
cogs in front of the toon; they are filtered out by default.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_WEIGHTS = Path("models/nametag_yolo26n_ttc.onnx")

Box = tuple[float, float, float, float]


class CogTrackerError(RuntimeError):
    """Detector could not be initialized (missing runtime, CUDA, or weights).

    The navigator catches this to warn once and continue without avoidance.
    """


def is_edge_indicator(box: Box, width: int, height: int) -> bool:
    """True when a detection matches TTR's off-screen-cog indicator geometry.

    Indicators hug the left/right frame edge or sit at a fixed inset above the
    bottom edge; a real nametag never renders pinned there.
    """
    x0, _, x1, y1 = box
    side_limit = width * 0.03
    expected_bottom_inset = height * 0.05
    bottom_tolerance = height * 0.008
    bottom_inset = height - y1
    return (
        x0 <= side_limit
        or x1 >= width - side_limit
        or abs(bottom_inset - expected_bottom_inset) <= bottom_tolerance
    )


@dataclass(frozen=True)
class CogDetection:
    """One detected nametag: xyxy pixel box plus YOLO confidence."""

    box: Box
    confidence: float


class CogTracker:
    """ONNX YOLO nametag detector with edge filtering and frame skipping.

    ``every`` runs inference only on every Nth ``detect`` call; skipped calls
    return the most recent detections so the avoidance logic always has input.
    ``inference_ms`` holds the wall-clock cost of the last real inference.
    """

    def __init__(
        self,
        weights: Path | str = DEFAULT_WEIGHTS,
        *,
        imgsz: int = 800,
        confidence: float = 0.25,
        filter_edge_indicators: bool = True,
        every: int = 1,
    ) -> None:
        if every < 1:
            raise ValueError("every must be at least 1")
        self.imgsz = imgsz
        self.confidence = confidence
        self.filter_edge_indicators = filter_edge_indicators
        self.every = every
        self.inference_ms: float | None = None
        self._frame_index = 0
        self._last: list[CogDetection] = []

        weights = Path(weights)
        if not weights.exists():
            raise CogTrackerError(f"nametag weights not found: {weights}")
        try:
            import torch
            from ultralytics import YOLO
        except Exception as error:  # noqa: BLE001 - any import failure disables avoidance
            raise CogTrackerError(f"YOLO runtime unavailable: {error}") from error
        if not torch.cuda.is_available():
            raise CogTrackerError(
                "CUDA is unavailable; real-time nametag detection needs the GPU"
            )
        try:
            self._detector = YOLO(str(weights), task="detect")
            # Warm-up initializes the CUDA execution provider outside the
            # navigation loop so the first driving frame is not slow.
            self._predict(np.zeros((600, 800, 3), dtype=np.uint8))
        except Exception as error:  # noqa: BLE001 - any init failure disables avoidance
            raise CogTrackerError(
                f"nametag detector failed to initialize: {error}"
            ) from error

    def _predict(self, frame: np.ndarray):
        return self._detector.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.confidence,
            device=0,
            quantize=16,
            verbose=False,
        )[0]

    def reset(self) -> None:
        """Clear cached detections and restart the every-Nth frame counter."""
        self._frame_index = 0
        self._last = []

    def detect(self, frame: np.ndarray) -> list[CogDetection]:
        """Detect nametags in a BGR frame; cached results on skipped frames."""
        run_inference = self._frame_index % self.every == 0
        self._frame_index += 1
        if not run_inference:
            return list(self._last)

        started = time.perf_counter()
        result = self._predict(frame)
        self.inference_ms = (time.perf_counter() - started) * 1000.0

        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        height, width = frame.shape[:2]
        detections: list[CogDetection] = []
        for raw_box, confidence in zip(boxes, confidences):
            box = tuple(float(value) for value in raw_box)
            if self.filter_edge_indicators and is_edge_indicator(box, width, height):
                continue
            detections.append(CogDetection(box, float(confidence)))
        self._last = detections
        return list(detections)
