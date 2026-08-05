"""Reusable cog nametag detector extracted from tools/demo_nametag_yolo.py.

Wraps the ONNX YOLO nametag model behind a simple frame-in, detections-out
interface so the navigation loop can consume it. Heavy imports (torch,
ultralytics) happen inside ``CogTracker.__init__`` so importing this module
stays cheap and so callers can construct the tracker *after* DXCam has bound
Desktop Duplication (required on hybrid Intel/NVIDIA laptops — see the note
in tools/demo_nametag_yolo.py).

Toontown Rewritten renders nametags through occluding geometry, so a tag-only
detection means a real cog behind an obstacle and is reported like any other.
Tags pinned to the frame edge are the game's off-screen-cog indicators, not
cogs in front of the toon; they are filtered out by default.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from ttbot.paths import MODELS

import numpy as np


# v2 retrain (occlusion + scale augmented, 2026-07-22): fixes the
# size-locked misses on close cogs and bubble-occlusion flicker (FM-2).
# The original models/nametag_yolo26n_ttc.onnx is kept for comparisons.
DEFAULT_WEIGHTS = MODELS / "nametag_yolo26n_ttc_occl.onnx"

Box = tuple[float, float, float, float]


class CogTrackerError(RuntimeError):
    """Detector could not be initialized (missing runtime, CUDA, or weights).

    The navigator catches this to warn once and continue without avoidance.
    """


def is_edge_indicator(
    box: Box,
    width: int,
    height: int,
    *,
    side_band_fraction: float = 0.05,
    max_indicator_height_fraction: float = 0.10,
) -> bool:
    """True when a detection matches TTR's off-screen-cog indicator geometry.

    Indicators hug the left/right frame edge or sit at a fixed inset above the
    bottom edge; a real nametag never renders pinned there.

    ``side_band_fraction`` is the width of the left/right indicator band as a
    fraction of the frame width. Side indicators are NOT pinned at the exact
    margin: recording 20260722-025914 (800x600) shows them near-stationary
    for long stretches at x0 = 31..33 (left) and x1 = 762..772 (right) —
    inset ~3.5-4% of the frame width, past the old 3% band. The default 5%
    band (40 px at 800) catches every observed indicator box. The tradeoff
    is quantified on that recording: 11 genuine (moving-track) detections of
    528 fall inside the band, all hugging the edge with |offset| >= 0.4, so
    their threat tops out at 0.12 (mean 0.065) — negligible steering input,
    and far outside the forward-block lane (|offset| <= 0.18) — while the
    indicator boxes the old band leaked contributed persistent phantom
    threat during the fatal collision approach.

    ``max_indicator_height_fraction`` is a size guard: the indicator graphic
    is fixed-size screen-space UI (every observed indicator box across the
    recordings is 50-51 px tall at 600, height fraction ~0.085), while a
    real tag grows as the cog closes. A box at or above this height
    fraction (0.10 = 60 px at 600 — 20% above the indicator graphic) can
    only be a very close real cog and is NEVER classified as an indicator,
    no matter where it sits — a point-blank cog drifting into the side
    band or across the bottom-inset line must not have its tag eaten by
    the filter at exactly the moment it matters most.
    """
    x0, y0, x1, y1 = box
    if y1 - y0 >= height * max_indicator_height_fraction:
        return False  # close-cog scale: never an indicator
    side_limit = width * side_band_fraction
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
        side_band_fraction: float = 0.05,
        max_indicator_height_fraction: float = 0.10,
        every: int = 1,
    ) -> None:
        if every < 1:
            raise ValueError("every must be at least 1")
        self.imgsz = imgsz
        self.confidence = confidence
        self.filter_edge_indicators = filter_edge_indicators
        self.side_band_fraction = side_band_fraction
        self.max_indicator_height_fraction = max_indicator_height_fraction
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
            if self.filter_edge_indicators and is_edge_indicator(
                box,
                width,
                height,
                side_band_fraction=self.side_band_fraction,
                max_indicator_height_fraction=(
                    self.max_indicator_height_fraction
                ),
            ):
                continue
            detections.append(CogDetection(box, float(confidence)))
        self._last = detections
        return list(detections)
