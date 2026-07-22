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

Detection memory (ghost-threats and the blind-spot rule)
--------------------------------------------------------
The nametag detector flickers, and it flickers WORST exactly when a cog is
most dangerous: a closing, centered cog's tag rises into the F1 info bubble
(the big white thought-bubble debug overlay) and detection dies while the
cog is still there. Recording ``recordings/20260722-025914`` shows the
forward block flickering on/off four times during a fatal approach, with the
bias collapsing between flickers, because the avoider had no memory.

Two mitigations, both handled by lightweight in-avoider tracking:

* **Ghost-threats** — when a detection whose threat was meaningful (or that
  was blocking) disappears, a decaying "ghost" threat is retained at its
  last box for ``ghost_lifetime_seconds``. Ghosts contribute to the bias and
  a blocking ghost LATCHES ``forward_allowed=False`` until it expires or a
  fresh detection supersedes it (associates with its position).
* **Blind-spot pessimism** — a tracked tag that disappears while touching
  the info-bubble zone AND whose height had been growing (a closing cog)
  becomes a blocking ghost positioned AT the zone with the longer
  ``blind_spot_lifetime_seconds``: the worst-case assumption is "still
  there, dead ahead". Tags that left sideways (fast horizontal motion away
  from the zone) never trigger this.

Ghost threats appear in ``AvoidanceState.threats`` with ``ghost=True`` so
the visualizer and offline replay can render them distinctly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Sequence


Box = tuple[float, float, float, float]


# The F1 info-bubble blind-spot zone, as fractions of the frame size
# (x0, y0, x1, y1). Measured on recording 20260722-025914 (800x600): the
# bubble body — the largest near-white connected component containing the
# coordinate text — spans x 411..617, y 57..256 across sampled frames
# (rec_15879015 / rec_15921000 / rec_15924593 / rec_15924687), with the
# trailing thought-circles extending down-left to about (425, 275). The zone
# adds ~20 px of margin on each side because detection already degrades when
# a tag merely BORDERS the bubble: the fatal tag [314,132,413,185] died with
# only a 2 px overlap of the bubble body. At 800x600 the zone is pixels
# (390, 45, 635, 275).
INFO_BUBBLE_ZONE_FRACTION: Box = (390 / 800, 45 / 600, 635 / 800, 275 / 600)


# |screen offset| (0.5 = frame edge) the dominant blocker must exceed before
# a forward block releases into the escape arc (forward again, away-turn
# held). Sized from the fatal window of recording 20260722-034922: the block
# used to release at |offset| ~0.21 with a still-closing cog at height 0.084,
# and the route error immediately steered the toon back into it. This is the
# BASE margin; it widens with proximity by the same amount as the block lane
# (see ``block_offset_widen``) so the escape hysteresis gap stays constant.
ESCAPE_OFFSET_MARGIN = 0.30


def info_bubble_zone(frame_size: tuple[float, float]) -> Box:
    """:data:`INFO_BUBBLE_ZONE_FRACTION` scaled to ``(width, height)`` pixels."""
    width, height = frame_size
    x0, y0, x1, y1 = INFO_BUBBLE_ZONE_FRACTION
    return (x0 * width, y0 * height, x1 * width, y1 * height)


def _boxes_touch(a: Box, b: Box) -> bool:
    """True when two boxes overlap or share an edge/corner."""
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _box_iou(a: Box, b: Box) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _center_x(box: Box) -> float:
    return (box[0] + box[2]) / 2.0


def _center_distance(a: Box, b: Box) -> float:
    ax = _center_x(a)
    ay = (a[1] + a[3]) / 2.0
    bx = _center_x(b)
    by = (b[1] + b[3]) / 2.0
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


@dataclass(frozen=True)
class DetectionThreat:
    """Per-detection threat breakdown, kept for visualization and tuning.

    ``ghost`` is True for retained memory of a disappeared detection (see
    the module docstring); ghost threats decay over their lifetime and are
    rendered dashed/dimmed by the visualizer and replay overlays.
    """

    box: Box
    confidence: float
    height_fraction: float  # tag height / frame height (proximity proxy)
    offset: float  # horizontal center offset: -0.5 left edge .. +0.5 right edge
    proximity: float  # 0..1 weight from height_fraction
    centrality: float  # 0..1 weight from |offset|
    threat: float  # proximity * centrality
    blocking: bool  # meets the close-and-central forward-block criteria
    ghost: bool = False  # retained memory of a vanished detection


@dataclass(frozen=True)
class AvoidanceState:
    """Steering modifier for one frame.

    ``heading_bias`` is in degrees and already smoothed, clamped, and gated
    by hysteresis; ``0.0`` means no steering effect. ``forward_allowed`` is
    False while a close, central tag blocks the lane. ``engaged`` is True
    whenever avoidance is actively modifying steering (bias or block).
    ``threats`` contains live detections first, then any active ghosts
    (``ghost=True``).

    ``away_direction`` is the commanded escape side derived from the threat
    GEOMETRY (dominant threat's screen-offset sign / the raw bias sign), not
    from any summed heading error: ``+1.0`` = steer left (threat on the
    right), ``-1.0`` = steer right, ``0.0`` = no commitment. While it is
    nonzero the merged command must never emit a turn toward the opposite
    side — the route error may weaken or zero the away-turn but can never
    flip it (the recorded positive-feedback collision of recording
    20260722-034922).

    ``hold_turn`` is True while the away-turn key must be HELD outright:
    either the forward block is active (never freeze — turn away instead)
    or the post-block escape arc is running (``escaping``: the dominant
    blocker cleared :data:`ESCAPE_OFFSET_MARGIN`, forward is re-allowed,
    and the turn is kept so the toon arcs past the cog before the follower
    re-converges on the route).
    """

    heading_bias: float
    forward_allowed: bool
    engaged: bool
    blocked: bool
    total_threat: float
    raw_bias: float
    threats: tuple[DetectionThreat, ...]
    # Defaults keep hand-built states (tests, tooling) on the legacy
    # additive semantics: no committed side, no mandatory turn.
    away_direction: float = 0.0
    hold_turn: bool = False
    escaping: bool = False


@dataclass
class _TrackedTag:
    """Internal per-tag memory: last assessment, motion trends, ghost state.

    ``live_box`` is the last box an actual DETECTION had (a blind-spot
    ghost's ``threat.box`` is repositioned to the zone, so trends are always
    measured live-box to live-box — a flickering closing cog keeps its
    growth trend across the gaps).
    """

    threat: DetectionThreat  # last assessment (frozen while a ghost)
    live_box: Box  # last box seen from a real detection
    height_trend: float = 0.0  # smoothed box-height delta, px per update
    x_trend: float = 0.0  # smoothed center-x delta, px per update
    ghost_since: float | None = None  # None while live; else vanish time
    ghost_lifetime: float = 0.0  # seconds this ghost survives
    ghost_blocking: bool = False  # latched forward-block while a ghost

    @property
    def is_ghost(self) -> bool:
        return self.ghost_since is not None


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
        |center offset| (0.5 = frame edge) at which centrality reaches 0
        for a FAR cog. Centrality ramps linearly from 1 at dead center to 0
        here, so distant cogs near the screen edge barely steer. For close
        cogs the falloff scale WIDENS (see ``edge_offset_widen``): recording
        20260722-042637 shows 33 ticks where a turn key was held toward a
        close cog (height >= 0.045) because the fixed 0.45 falloff crushed
        its threat to ~0.1-0.17 regardless of proximity — e.g. the t~22.8 s
        cog at offset +0.38, height 0.078 scored 0.17 and avoidance never
        engaged. Cogs are physically wide; a very close cog at offset ~0.38
        is a collision course even without turning toward it.
    lane_widen_start_height:
        Tag height fraction at which the proximity widening ramp starts
        (0 there), rising linearly to 1 at ``near_height_fraction``. The
        widening ramp scales ``edge_offset_widen``, ``block_offset_widen``,
        and the ghost-threshold relaxation. Below this height nothing
        changes, so far-away behavior is untouched.
    edge_offset_widen:
        How much the centrality falloff scale grows at full proximity
        widening: effective edge offset = ``edge_offset + edge_offset_widen
        * widen``. The default doubles the falloff (0.45 -> 0.90) for a
        point-blank cog: the recorded t~22.8 s cog (height 0.078, offset
        +0.38) then scores ~0.58 and engages decisively, while the same
        offset at height 0.03 still scores ~0.03 and stays ignorable.
    block_offset_widen:
        How much the forward-block lane half-width grows at full proximity
        widening: effective lane = ``block_center_offset +
        block_offset_widen * widen`` (0.18 -> 0.32 at the default), so a
        very close cog at offset ~0.3 blocks forward instead of being
        walked into. The escape margin widens by the SAME amount, keeping
        the block/escape hysteresis gap (0.12 by default) constant so the
        two never flip-flop.
    bias_gain_degrees:
        Degrees of raw bias per unit of signed threat. Each detection pushes
        ``threat`` in its away direction; the signed sum times this gain is
        the raw bias before clamping. Raised 45 -> 60 after the recorded
        collisions: with 45 a genuinely closing cog spent seconds with a
        bias below the follower's 7-degree steering deadband, so the bias
        now clears the deadband at threat ~0.12 instead of ~0.16.
    maximum_bias_degrees:
        Hard clamp on the bias magnitude (also the bias used while forward is
        blocked). Kept below ``PathFollower.stop_to_turn_angle`` = 55 so bias
        alone cannot stop a well-aligned toon.
    smoothing:
        Exponential smoothing factor per update (0..1). Higher = smoother
        and slower: ``bias = smoothing * bias + (1 - smoothing) * raw``.
        Lowered 0.6 -> 0.5 alongside the gain change so a closing cog
        produces an actionable turn roughly one tick sooner.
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
        Hysteresis factor (0..1) for the block: a tag still counts as a
        close blocker while its height exceeds
        ``block_height_fraction * margin`` — so the block does not flicker
        as a tag hovers at the threshold.
    escape_offset_margin:
        BASE |screen offset| the dominant close blocker must exceed before
        the forward block releases into the escape arc (forward re-allowed,
        the away-turn still held until the blocker recedes). The effective
        margin widens with the blocker's proximity by the same amount as
        the block lane (see ``block_offset_widen``), keeping the
        block/escape hysteresis gap constant. While blocked the
        away-turn key is always emitted — a blocked state never releases
        every key. Blocking GHOSTS have frozen geometry, so they never
        escape by offset; they release on expiry as before.
    center_direction_epsilon:
        |offset| below which a tag is treated as dead-center and its away
        direction is taken from the last committed direction instead of the
        offset's sign, keeping the escape turn stable across frames.
    ghost_threat_threshold:
        Minimum threat a FAR detection must have carried for its
        disappearance to leave a ghost (blocking detections always leave
        one). Detections below this simply vanish, as before.
    ghost_close_threat_threshold:
        The ghost threshold for a fully CLOSE detection; the effective
        threshold interpolates from ``ghost_threat_threshold`` to this
        along the proximity widening ramp. In the fatal approach of
        recording 20260722-042637 (t~66-69 s) the closing cog's tag
        flickered at instantaneous threat 0.14-0.31, so the flat 0.3
        threshold left no memory across the gaps and the response never
        built — exactly the cogs that most need flicker-smoothing.
    ghost_lifetime_seconds:
        How long an ordinary ghost survives after its detection disappears.
        Its threat decays linearly to zero over this window. Sized to bridge
        the sub-second detector dropouts observed in the fatal approach of
        recording 20260722-025914 (block flicker gaps of 1-4 ticks).
    blind_spot_lifetime_seconds:
        Ghost lifetime for the blind-spot escalation (a closing tag that
        vanished into the info-bubble zone). Longer than the ordinary ghost
        lifetime because the occlusion persists as long as the cog stays
        dead ahead; the recorded fatal dropout lasted ~1 s from last
        sighting to impact.
    blind_spot_zone_fraction:
        The info-bubble blind-spot zone as fractions of the frame
        (:data:`INFO_BUBBLE_ZONE_FRACTION` by default; see its measurement
        notes).
    blind_spot_growth_trend:
        Smoothed height-growth (pixels per update) at or above which a tag
        counts as a closing cog for the blind-spot escalation. The fatal
        track grew 1-3 px per sighting.
    blind_spot_exit_trend:
        Smoothed |center-x motion| (pixels per update) DIRECTED AWAY from
        the zone center at or above which a vanishing tag is treated as a
        sideways exit and never escalated. Tags drifting toward the zone or
        moving slower than this still escalate.
    trend_smoothing:
        Exponential smoothing factor for the per-track height/x trends:
        ``trend = trend_smoothing * trend + (1 - trend_smoothing) * delta``.
    ghost_match_iou:
        Minimum IoU for a fresh detection to associate with (and supersede)
        a tracked tag or ghost.
    ghost_match_distance_fraction:
        Fallback association gate: center distance below this fraction of
        the frame width also matches. Sized to the observed tag jumps across
        detection gaps in recording 20260722-025914: the fatal closing cog
        re-appeared 104 px (at 800 wide) from its pre-dropout box, so the
        gate must exceed that or the track loses its growth history exactly
        when the blind-spot escalation needs it.
    """

    def __init__(
        self,
        *,
        far_height_fraction: float = 0.02,
        near_height_fraction: float = 0.075,
        edge_offset: float = 0.45,
        lane_widen_start_height: float = 0.045,
        edge_offset_widen: float = 0.45,
        block_offset_widen: float = 0.14,
        bias_gain_degrees: float = 60.0,
        maximum_bias_degrees: float = 35.0,
        smoothing: float = 0.5,
        engage_threshold_degrees: float = 5.0,
        release_threshold_degrees: float = 2.0,
        block_height_fraction: float = 0.06,
        block_center_offset: float = 0.18,
        block_release_margin: float = 0.85,
        escape_offset_margin: float = ESCAPE_OFFSET_MARGIN,
        center_direction_epsilon: float = 0.04,
        ghost_threat_threshold: float = 0.3,
        ghost_close_threat_threshold: float = 0.1,
        ghost_lifetime_seconds: float = 0.9,
        blind_spot_lifetime_seconds: float = 1.5,
        blind_spot_zone_fraction: Box = INFO_BUBBLE_ZONE_FRACTION,
        blind_spot_growth_trend: float = 0.5,
        blind_spot_exit_trend: float = 6.0,
        trend_smoothing: float = 0.5,
        ghost_match_iou: float = 0.1,
        ghost_match_distance_fraction: float = 0.15,
    ) -> None:
        if not far_height_fraction < near_height_fraction:
            raise ValueError("far_height_fraction must be below near_height_fraction")
        if not lane_widen_start_height < near_height_fraction:
            raise ValueError(
                "lane_widen_start_height must be below near_height_fraction"
            )
        if edge_offset_widen < 0.0 or block_offset_widen < 0.0:
            raise ValueError("lane widening amounts must be non-negative")
        if not 0.0 <= ghost_close_threat_threshold <= ghost_threat_threshold:
            raise ValueError(
                "ghost_close_threat_threshold must be in "
                "[0, ghost_threat_threshold]"
            )
        if not release_threshold_degrees < engage_threshold_degrees:
            raise ValueError("release threshold must be below engage threshold")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        if not 0.0 < block_release_margin <= 1.0:
            raise ValueError("block_release_margin must be in (0, 1]")
        if not 0.0 < escape_offset_margin <= 0.5:
            raise ValueError("escape_offset_margin must be in (0, 0.5]")
        if ghost_lifetime_seconds < 0.0 or blind_spot_lifetime_seconds < 0.0:
            raise ValueError("ghost lifetimes must be non-negative")
        if not 0.0 <= trend_smoothing < 1.0:
            raise ValueError("trend_smoothing must be in [0, 1)")
        self.far_height_fraction = far_height_fraction
        self.near_height_fraction = near_height_fraction
        self.edge_offset = edge_offset
        self.lane_widen_start_height = lane_widen_start_height
        self.edge_offset_widen = edge_offset_widen
        self.block_offset_widen = block_offset_widen
        self.bias_gain_degrees = bias_gain_degrees
        self.maximum_bias_degrees = maximum_bias_degrees
        self.smoothing = smoothing
        self.engage_threshold_degrees = engage_threshold_degrees
        self.release_threshold_degrees = release_threshold_degrees
        self.block_height_fraction = block_height_fraction
        self.block_center_offset = block_center_offset
        self.block_release_margin = block_release_margin
        self.escape_offset_margin = escape_offset_margin
        self.center_direction_epsilon = center_direction_epsilon
        self.ghost_threat_threshold = ghost_threat_threshold
        self.ghost_close_threat_threshold = ghost_close_threat_threshold
        self.ghost_lifetime_seconds = ghost_lifetime_seconds
        self.blind_spot_lifetime_seconds = blind_spot_lifetime_seconds
        self.blind_spot_zone_fraction = blind_spot_zone_fraction
        self.blind_spot_growth_trend = blind_spot_growth_trend
        self.blind_spot_exit_trend = blind_spot_exit_trend
        self.trend_smoothing = trend_smoothing
        self.ghost_match_iou = ghost_match_iou
        self.ghost_match_distance_fraction = ghost_match_distance_fraction
        self.reset()

    def reset(self) -> None:
        """Forget bias, engagement, block/escape latches, direction, tracks."""
        self._bias = 0.0
        self._engaged = False
        self._blocked = False
        self._escaping = False
        self._block_direction = 1.0
        self._last_direction = 1.0
        self._tracks: list[_TrackedTag] = []

    def _lane_widening(self, height_fraction: float) -> float:
        """Proximity widening ramp: 0 at/below ``lane_widen_start_height``,
        1 at/above ``near_height_fraction``.

        Cogs are physically wide, so the closer one is the wider the screen
        wedge it occupies: the danger lane (centrality falloff), the forward
        block lane, the escape margin, and the ghost-threshold relaxation
        all scale with this ramp. Far-away geometry is untouched.
        """
        ramp = (height_fraction - self.lane_widen_start_height) / (
            self.near_height_fraction - self.lane_widen_start_height
        )
        return min(1.0, max(0.0, ramp))

    def _block_lane_offset(self, height_fraction: float) -> float:
        """The forward-block lane half-width for a tag of this height."""
        return (
            self.block_center_offset
            + self.block_offset_widen * self._lane_widening(height_fraction)
        )

    def _escape_margin(self, height_fraction: float) -> float:
        """The escape |offset| for a blocker of this height.

        Widens by the same amount as the block lane so the hysteresis gap
        between "entering the lane" and "escaped past it" never shrinks.
        """
        return (
            self.escape_offset_margin
            + self.block_offset_widen * self._lane_widening(height_fraction)
        )

    def _ghost_threshold(self, height_fraction: float) -> float:
        """Ghost-qualifying threat for this height: relaxed for close cogs."""
        widen = self._lane_widening(height_fraction)
        return (
            self.ghost_threat_threshold
            + (self.ghost_close_threat_threshold - self.ghost_threat_threshold)
            * widen
        )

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
        effective_edge = (
            self.edge_offset
            + self.edge_offset_widen * self._lane_widening(height_fraction)
        )
        centrality = min(1.0, max(0.0, 1.0 - abs(offset) / effective_edge))
        return DetectionThreat(
            box=box,
            confidence=confidence,
            height_fraction=height_fraction,
            offset=offset,
            proximity=proximity,
            centrality=centrality,
            threat=proximity * centrality,
            blocking=(
                height_fraction >= self.block_height_fraction
                and abs(offset) <= self._block_lane_offset(height_fraction)
            ),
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

    # ------------------------------------------------------------------
    # Ghost-threat tracking
    # ------------------------------------------------------------------

    def _associate(
        self, threats: Sequence[DetectionThreat], width: float
    ) -> tuple[dict[int, int], set[int]]:
        """Greedy detection<->track association (IoU first, then distance).

        Returns ``(track_index -> threat_index, matched_threat_indices)``.
        """
        distance_gate = self.ghost_match_distance_fraction * width
        candidates: list[tuple[float, float, int, int]] = []
        for track_index, track in enumerate(self._tracks):
            for threat_index, threat in enumerate(threats):
                overlap = _box_iou(track.threat.box, threat.box)
                distance = _center_distance(track.threat.box, threat.box)
                if overlap >= self.ghost_match_iou or distance <= distance_gate:
                    candidates.append((-overlap, distance, track_index, threat_index))
        candidates.sort()
        matches: dict[int, int] = {}
        matched_threats: set[int] = set()
        for _, _, track_index, threat_index in candidates:
            if track_index in matches or threat_index in matched_threats:
                continue
            matches[track_index] = threat_index
            matched_threats.add(threat_index)
        return matches, matched_threats

    def _begin_ghost(
        self, track: _TrackedTag, now: float, width: float, height: float
    ) -> bool:
        """Turn a just-vanished live track into a ghost; False = drop it.

        Blind-spot escalation first: a closing tag (growing height trend)
        that vanished while touching the info-bubble zone — and was not
        exiting sideways — becomes a BLOCKING ghost positioned at the zone
        with the longer lifetime. Otherwise a meaningful threat (or a
        blocking one) leaves an ordinary decaying ghost at its last box.
        """
        threat = track.threat
        zone = tuple(
            value * scale
            for value, scale in zip(
                self.blind_spot_zone_fraction, (width, height, width, height)
            )
        )
        zone_center_x = (zone[0] + zone[2]) / 2.0
        moving_away = abs(track.x_trend) >= self.blind_spot_exit_trend and (
            (track.x_trend > 0) == (_center_x(threat.box) > zone_center_x)
        )
        if (
            _boxes_touch(threat.box, zone)
            and track.height_trend >= self.blind_spot_growth_trend
            and not moving_away
        ):
            assumed = self._assess(zone, threat.confidence, width, height)
            track.threat = replace(assumed, blocking=True, ghost=True)
            track.ghost_since = now
            track.ghost_lifetime = self.blind_spot_lifetime_seconds
            track.ghost_blocking = True
            return True
        if (
            threat.threat >= self._ghost_threshold(threat.height_fraction)
            or threat.blocking
        ):
            track.threat = replace(threat, ghost=True)
            track.ghost_since = now
            track.ghost_lifetime = self.ghost_lifetime_seconds
            track.ghost_blocking = threat.blocking
            return True
        return False

    def _ghost_threats(self, now: float) -> list[DetectionThreat]:
        """Active ghosts as decayed :class:`DetectionThreat` entries."""
        ghosts: list[DetectionThreat] = []
        for track in self._tracks:
            if not track.is_ghost:
                continue
            age = now - track.ghost_since
            if track.ghost_lifetime <= 0.0:
                continue
            decay = max(0.0, 1.0 - age / track.ghost_lifetime)
            ghosts.append(replace(track.threat, threat=track.threat.threat * decay))
        return ghosts

    def update(
        self,
        detections: Sequence[tuple[Box, float]],
        frame_size: tuple[int, int],
        now: float | None = None,
    ) -> AvoidanceState:
        """Fold one frame of detections into the smoothed avoidance state.

        ``detections`` are ``(xyxy_box, confidence)`` tuples in frame pixels;
        ``frame_size`` is ``(width, height)``. Confidence is carried through
        for display but does not weight the threat — detections are already
        confidence-filtered upstream. ``now`` is a monotonic timestamp in
        seconds (defaults to ``time.monotonic()``); offline replay passes the
        recorded tick time so ghost lifetimes match the recording.
        """
        if now is None:
            now = time.monotonic()
        width, height = frame_size
        threats = [
            self._assess(box, confidence, float(width), float(height))
            for box, confidence in detections
        ]

        # -- track bookkeeping: match, supersede ghosts, spawn, expire ------
        matches, matched_threats = self._associate(threats, float(width))
        survivors: list[_TrackedTag] = []
        for track_index, track in enumerate(self._tracks):
            threat_index = matches.get(track_index)
            if threat_index is not None:
                # Fresh detection: update trends (live-box to live-box, so a
                # superseded ghost keeps its motion history across the gap)
                # and return the track to live.
                fresh = threats[threat_index]
                delta_height = (fresh.box[3] - fresh.box[1]) - (
                    track.live_box[3] - track.live_box[1]
                )
                delta_x = _center_x(fresh.box) - _center_x(track.live_box)
                keep = self.trend_smoothing
                track.height_trend = (
                    keep * track.height_trend + (1.0 - keep) * delta_height
                )
                track.x_trend = keep * track.x_trend + (1.0 - keep) * delta_x
                track.threat = fresh
                track.live_box = fresh.box
                track.ghost_since = None
                track.ghost_blocking = False
                survivors.append(track)
            elif track.is_ghost:
                if now - track.ghost_since < track.ghost_lifetime:
                    survivors.append(track)
            elif self._begin_ghost(track, now, float(width), float(height)):
                survivors.append(track)
        for threat_index, threat in enumerate(threats):
            if threat_index not in matched_threats:
                survivors.append(_TrackedTag(threat=threat, live_box=threat.box))
        self._tracks = survivors

        ghosts = self._ghost_threats(now)
        combined = threats + ghosts

        raw = sum(
            item.threat * self._away_direction(item.offset) for item in combined
        ) * self.bias_gain_degrees
        raw = min(self.maximum_bias_degrees, max(-self.maximum_bias_degrees, raw))
        self._bias = self.smoothing * self._bias + (1.0 - self.smoothing) * raw

        if self._engaged:
            if abs(self._bias) < self.release_threshold_degrees:
                self._engaged = False
        elif abs(self._bias) >= self.engage_threshold_degrees:
            self._engaged = True

        # -- forward block / escape-arc state machine ----------------------
        # While blocked the toon turns away (never freezes) until the
        # dominant close blocker's screen offset clears escape_offset_margin;
        # then it ESCAPES: forward returns but the away-turn is held so the
        # toon arcs past the cog, re-converging to the route only once the
        # blocker has receded (or its ghost expired).
        blocking_ghosts = [item for item in ghosts if item.blocking]
        close_live = [
            item
            for item in threats
            if item.height_fraction
            >= self.block_height_fraction * self.block_release_margin
        ]
        entering_blockers = [
            item
            for item in threats
            if item.height_fraction >= self.block_height_fraction
            and abs(item.offset) <= self._block_lane_offset(item.height_fraction)
        ] + blocking_ghosts

        if self._blocked:
            candidates = close_live + blocking_ghosts
            if not candidates:
                # The blocker receded (or its ghost expired): fully release.
                self._blocked = False
                self._escaping = False
            else:
                dominant = max(candidates, key=lambda item: item.threat)
                self._block_direction = self._away_direction(dominant.offset)
                if (
                    not dominant.ghost
                    and abs(dominant.offset)
                    >= self._escape_margin(dominant.height_fraction)
                ):
                    self._blocked = False
                    self._escaping = True
        elif self._escaping:
            if entering_blockers:
                # The blocker swung back into the lane: block again.
                worst = max(entering_blockers, key=lambda item: item.threat)
                self._blocked = True
                self._escaping = False
                self._block_direction = self._away_direction(worst.offset)
            else:
                candidates = close_live + blocking_ghosts
                if not candidates:
                    self._escaping = False
                else:
                    dominant = max(candidates, key=lambda item: item.threat)
                    self._block_direction = self._away_direction(
                        dominant.offset
                    )
        elif entering_blockers:
            worst = max(entering_blockers, key=lambda item: item.threat)
            self._blocked = True
            self._block_direction = self._away_direction(worst.offset)

        if self._blocked:
            heading_bias = self._block_direction * self.maximum_bias_degrees
            forward_allowed = False
        elif self._escaping:
            heading_bias = self._block_direction * self.maximum_bias_degrees
            forward_allowed = True
        elif self._engaged:
            heading_bias = self._bias
            forward_allowed = True
        else:
            heading_bias = 0.0
            forward_allowed = True

        # The commanded escape side comes from the threat geometry (block
        # direction, else the raw/smoothed bias sign) — never from any
        # route-error superposition downstream.
        if self._blocked or self._escaping:
            away_direction = self._block_direction
        elif self._engaged:
            reference = raw if raw != 0.0 else self._bias
            away_direction = (
                0.0 if reference == 0.0 else (1.0 if reference > 0.0 else -1.0)
            )
        else:
            away_direction = 0.0

        return AvoidanceState(
            heading_bias=heading_bias,
            forward_allowed=forward_allowed,
            engaged=self._engaged or self._blocked or self._escaping,
            blocked=self._blocked,
            total_threat=sum(item.threat for item in combined),
            raw_bias=raw,
            threats=tuple(combined),
            away_direction=away_direction,
            hold_turn=self._blocked or self._escaping,
            escaping=self._escaping,
        )
