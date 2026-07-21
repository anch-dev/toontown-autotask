"""Screen-space cog avoidance: nametag detections in, steering modifier out.

Pure logic — no game, capture, or inference imports — so it is fully unit
testable. The navigator feeds it ``(box, confidence)`` tuples from the
nametag detector plus the frame size, and receives an :class:`AvoidanceState`
whose ``heading_bias`` (degrees) is ADDED to the path follower's heading
error before the deadband / stop-to-turn booleans are re-derived, and whose
``forward_allowed`` can veto the forward key entirely.

The model is intentionally screen-space only: tag bbox HEIGHT approximates
proximity, horizontal center offset approximates bearing. The planned route
is never replanned — the bias makes the toon bow around a cog and the
follower's path projection re-converges afterwards.

Sign convention matches ``PathFollower``: positive heading error steers LEFT.
A cog on the right half of the screen therefore produces a positive bias
(steer left, away from it) and vice versa.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class DetectionThreat:
    """Per-detection threat breakdown, kept for visualization and tuning."""

    box: Box
    confidence: float
    height_fraction: float  # tag height / frame height (proximity proxy)
    offset: float  # horizontal center offset: -0.5 left edge .. +0.5 right edge
    proximity: float  # 0..1 weight from height_fraction
    centrality: float  # 0..1 weight from |offset|
    threat: float  # proximity * centrality


@dataclass(frozen=True)
class AvoidanceState:
    """Steering modifier for one frame.

    ``heading_bias`` is in degrees and already smoothed, clamped, and gated
    by hysteresis; ``0.0`` means no steering effect. ``forward_allowed`` is
    False while a close, central tag blocks the lane. ``engaged`` is True
    whenever avoidance is actively modifying steering (bias or block).
    """

    heading_bias: float
    forward_allowed: bool
    engaged: bool
    blocked: bool
    total_threat: float
    raw_bias: float
    threats: tuple[DetectionThreat, ...]


class CogAvoider:
    """Stateful threat-weighted steering bias with smoothing and hysteresis.

    All constants are constructor parameters so stress runs can retune them.

    Parameters
    ----------
    far_height_fraction:
        Tag height (as a fraction of frame height) at or below which a cog is
        considered too far to matter; proximity weight is 0 there.
    near_height_fraction:
        Tag height fraction at which proximity saturates to 1 (cog is close).
        Proximity ramps linearly between ``far`` and ``near``.
    edge_offset:
        |center offset| (0.5 = frame edge) at which centrality reaches 0.
        Centrality ramps linearly from 1 at dead center to 0 here, so cogs
        near the screen edge barely steer.
    bias_gain_degrees:
        Degrees of raw bias per unit of signed threat. Each detection pushes
        ``threat`` in its away direction; the signed sum times this gain is
        the raw bias before clamping.
    maximum_bias_degrees:
        Hard clamp on the bias magnitude (also the bias used while forward is
        blocked). Kept below ``PathFollower.stop_to_turn_angle`` = 55 so bias
        alone cannot stop a well-aligned toon.
    smoothing:
        Exponential smoothing factor per update (0..1). Higher = smoother
        and slower: ``bias = smoothing * bias + (1 - smoothing) * raw``.
    engage_threshold_degrees:
        Smoothed |bias| must exceed this before avoidance engages, so a
        single-frame flicker never wobbles the steering.
    release_threshold_degrees:
        Once engaged, avoidance keeps steering until the smoothed |bias|
        falls below this (must be lower than the engage threshold).
    block_height_fraction:
        Tag height fraction at which a sufficiently central cog blocks the
        forward key (stop and turn away instead of walking into it).
    block_center_offset:
        |center offset| within which a close tag counts as "in the lane" and
        can trigger the forward block.
    block_release_margin:
        Hysteresis factor (0..1) for releasing the block: the block persists
        while any tag exceeds ``block_height_fraction * margin`` height inside
        ``block_center_offset / margin`` — so the block does not flicker as a
        tag hovers at the threshold.
    center_direction_epsilon:
        |offset| below which a tag is treated as dead-center and its away
        direction is taken from the last committed direction instead of the
        offset's sign, keeping the escape turn stable across frames.
    """

    def __init__(
        self,
        *,
        far_height_fraction: float = 0.02,
        near_height_fraction: float = 0.075,
        edge_offset: float = 0.45,
        bias_gain_degrees: float = 45.0,
        maximum_bias_degrees: float = 35.0,
        smoothing: float = 0.6,
        engage_threshold_degrees: float = 5.0,
        release_threshold_degrees: float = 2.0,
        block_height_fraction: float = 0.06,
        block_center_offset: float = 0.18,
        block_release_margin: float = 0.85,
        center_direction_epsilon: float = 0.04,
    ) -> None:
        if not far_height_fraction < near_height_fraction:
            raise ValueError("far_height_fraction must be below near_height_fraction")
        if not release_threshold_degrees < engage_threshold_degrees:
            raise ValueError("release threshold must be below engage threshold")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        if not 0.0 < block_release_margin <= 1.0:
            raise ValueError("block_release_margin must be in (0, 1]")
        self.far_height_fraction = far_height_fraction
        self.near_height_fraction = near_height_fraction
        self.edge_offset = edge_offset
        self.bias_gain_degrees = bias_gain_degrees
        self.maximum_bias_degrees = maximum_bias_degrees
        self.smoothing = smoothing
        self.engage_threshold_degrees = engage_threshold_degrees
        self.release_threshold_degrees = release_threshold_degrees
        self.block_height_fraction = block_height_fraction
        self.block_center_offset = block_center_offset
        self.block_release_margin = block_release_margin
        self.center_direction_epsilon = center_direction_epsilon
        self.reset()

    def reset(self) -> None:
        """Forget smoothed bias, engagement, block latch, and direction."""
        self._bias = 0.0
        self._engaged = False
        self._blocked = False
        self._block_direction = 1.0
        self._last_direction = 1.0

    def _assess(
        self, box: Box, confidence: float, width: float, height: float
    ) -> DetectionThreat:
        x0, y0, x1, y1 = box
        height_fraction = max(0.0, y1 - y0) / height
        offset = (x0 + x1) / 2.0 / width - 0.5
        proximity = (height_fraction - self.far_height_fraction) / (
            self.near_height_fraction - self.far_height_fraction
        )
        proximity = min(1.0, max(0.0, proximity))
        centrality = min(1.0, max(0.0, 1.0 - abs(offset) / self.edge_offset))
        return DetectionThreat(
            box=box,
            confidence=confidence,
            height_fraction=height_fraction,
            offset=offset,
            proximity=proximity,
            centrality=centrality,
            threat=proximity * centrality,
        )

    def _away_direction(self, offset: float) -> float:
        """+1 to steer left (cog on the right), -1 to steer right.

        Dead-center tags reuse the last committed direction so the chosen
        escape side stays stable frame to frame.
        """
        if abs(offset) <= self.center_direction_epsilon:
            return self._last_direction
        direction = 1.0 if offset > 0 else -1.0
        self._last_direction = direction
        return direction

    def update(
        self,
        detections: Sequence[tuple[Box, float]],
        frame_size: tuple[int, int],
    ) -> AvoidanceState:
        """Fold one frame of detections into the smoothed avoidance state.

        ``detections`` are ``(xyxy_box, confidence)`` tuples in frame pixels;
        ``frame_size`` is ``(width, height)``. Confidence is carried through
        for display but does not weight the threat — detections are already
        confidence-filtered upstream.
        """
        width, height = frame_size
        threats = tuple(
            self._assess(box, confidence, float(width), float(height))
            for box, confidence in detections
        )

        raw = sum(
            item.threat * self._away_direction(item.offset) for item in threats
        ) * self.bias_gain_degrees
        raw = min(self.maximum_bias_degrees, max(-self.maximum_bias_degrees, raw))
        self._bias = self.smoothing * self._bias + (1.0 - self.smoothing) * raw

        if self._engaged:
            if abs(self._bias) < self.release_threshold_degrees:
                self._engaged = False
        elif abs(self._bias) >= self.engage_threshold_degrees:
            self._engaged = True

        if self._blocked:
            still_blocking = any(
                item.height_fraction
                >= self.block_height_fraction * self.block_release_margin
                and abs(item.offset)
                <= self.block_center_offset / self.block_release_margin
                for item in threats
            )
            if not still_blocking:
                self._blocked = False
        else:
            blockers = [
                item
                for item in threats
                if item.height_fraction >= self.block_height_fraction
                and abs(item.offset) <= self.block_center_offset
            ]
            if blockers:
                worst = max(blockers, key=lambda item: item.threat)
                self._blocked = True
                self._block_direction = self._away_direction(worst.offset)

        if self._blocked:
            heading_bias = self._block_direction * self.maximum_bias_degrees
            forward_allowed = False
        elif self._engaged:
            heading_bias = self._bias
            forward_allowed = True
        else:
            heading_bias = 0.0
            forward_allowed = True

        return AvoidanceState(
            heading_bias=heading_bias,
            forward_allowed=forward_allowed,
            engaged=self._engaged or self._blocked,
            blocked=self._blocked,
            total_threat=sum(item.threat for item in threats),
            raw_bias=raw,
            threats=threats,
        )
