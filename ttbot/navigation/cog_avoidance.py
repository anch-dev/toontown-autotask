"""Screen-space cog perception: nametag detections in, steering modifier out.

Pure logic — no game, capture, or inference imports — so it is fully unit
testable. The navigator feeds it ``(box, confidence)`` tuples from the
nametag detector plus the frame size (and, when driving, a
``gap_planner.SteeringContext`` with the toon's pose and corridor geometry),
and receives an :class:`AvoidanceState` whose ``heading_bias`` (degrees) is
ADDED to the path follower's heading error before the deadband /
stop-to-turn booleans are re-derived, and whose ``forward_allowed`` can veto
the forward key entirely.

This module owns the PERCEPTION side: per-detection threat assessment (tag
bbox HEIGHT approximates proximity, horizontal center offset approximates
bearing) and detection memory (ghosts, below). Steering itself is delegated
to :class:`gap_planner.GapPlanner`: live and ghost threats paint blocked
bearing-wedges into a histogram — alongside corridor walls and shop doors
when context is available — and the planner picks the free gap closest to
the route pull. ``heading_bias`` is defined as ``chosen_target_bearing -
route_heading_error``, so adding it to the follower's error reproduces the
planner's chosen bearing exactly; the planned route is never replanned, and
the follower's path projection re-converges after the maneuver. When no
admissible gap exists the state is ``blocked``: forward is vetoed and a
definite away-turn is commanded (``hold_turn``) — never a key-free freeze.

Sign convention matches ``PathFollower``: positive heading error steers LEFT.
A cog on the right half of the screen blocks negative bearings, so the
surviving gaps produce a positive bias (steer left, away from it).

Detection memory (ghost-threats and the blind-spot rule) — opt-in
-------------------------------------------------------------------
The nametag detector flickers, and it flickers WORST exactly when a cog is
most dangerous: a closing, centered cog's tag rises into the F1 info bubble
(the big white thought-bubble debug overlay) and detection dies while the
cog is still there. Recording ``recordings/20260722-025914`` shows the
forward block flickering on/off four times during a fatal approach, with the
bias collapsing between flickers, because the avoider had no memory.

Ghost memory is OFF by default (``CogAvoider(ghost_memory=False)``): by user
preference, the decaying "still might be there" assumption — including the
blind-spot escalation below — causes more unwanted steering than the flicker
it mitigates. Pass ``ghost_memory=True`` (``--ghost-danger`` on the
navigator CLIs) to opt back in. When disabled, a vanished detection is
simply dropped: no ghost is created, no blind-spot escalation runs, and
``forward_allowed`` releases immediately once the last live detection is
gone.

Two mitigations, both handled by lightweight in-avoider tracking when
``ghost_memory`` is enabled:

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

Homing mode (opt-in) — deliberately steer INTO a cog
----------------------------------------------------
:meth:`CogAvoider.set_home_target` arms the inverse of avoidance: instead of
routing around cogs the toon drives into a chosen one to start a battle (for
defeat-cog tasks). Target selection needs N-consecutive-frame agreement with
the spec (``"any"``, one name, or an explicit ``names`` allow-list — a whole
department, say — plus an optional min level) before locking — the
classifier is unreliable — then tracks the locked cog by detection
association, unlocking after M frames without a sighting. While a target is
locked and live its wedge is NOT painted and its bearing becomes the steering
pull (overriding the route), so the planner walks toward it while STILL
avoiding every other cog, wall and door on the way in; only the target's own
dead-ahead forward-veto is relaxed. Battle entry (the collision transition
itself) is the mission FSM's job — homing ends at "steer into it, hold
forward". Homing state surfaces additively on :class:`AvoidanceState` via
``homing_locked`` / ``homing_target_bearing``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Sequence

from ttbot.navigation.gap_planner import GapPlanner, SteeringContext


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


# Degrees of |heading_bias| beyond which the state commits to an away side
# for telemetry (matches PathFollower's steering deadband, so a committed
# side always corresponds to an actual turn key).
AWAY_DIRECTION_COMMIT_DEGREES = 7.0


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
    # Optional classifier identity (from the tracker's classify path), used
    # only by homing target selection; None when classification isn't plumbed
    # or the classifier abstained (the common case — see NAMETAG_YOLO.md).
    name: str | None = None
    level: int | None = None
    # Set on the single live detection the avoider is homing INTO this frame;
    # the gap planner reads it (duck-typed) to exempt the target's wedge and
    # pull toward it. Never set on ghosts.
    is_home_target: bool = False


@dataclass(frozen=True)
class AvoidanceState:
    """Steering modifier for one frame.

    ``heading_bias`` is ``chosen_target_bearing - route_heading_error`` in
    degrees: adding it to the follower's heading error reproduces the gap
    planner's chosen bearing exactly. ``0.0`` means the route pull itself
    was chosen (no steering effect). ``raw_bias`` is the same delta for the
    tick's ideal gap before commit hysteresis. ``forward_allowed`` is False
    exactly while ``blocked`` (no admissible free gap). ``engaged`` is True
    whenever avoidance is actively modifying steering (bias or block).
    ``threats`` contains live detections first, then any active ghosts
    (``ghost=True``).

    ``away_direction`` is the commanded rotation side while ``blocked``
    (``+1.0`` = left, ``-1.0`` = right, from the planner's blocked-rotation
    choice), else the bias sign once |bias| clears
    :data:`AWAY_DIRECTION_COMMIT_DEGREES`; ``0.0`` = no commitment.
    ``hold_turn`` is True while the away-turn key must be HELD outright
    (== ``blocked``: never freeze — rotate toward free space instead).
    ``escaping`` is retained for recording-schema compatibility and is
    always False: gap commitment now does the old escape arc's job.

    ``gaps`` lists the planner's free bearing intervals (degrees relative
    to the current facing), ``target_bearing`` the chosen bearing itself
    (``route_heading_error + heading_bias``; the blocked-rotation aim while
    no gap exists), and ``context_used`` whether corridor / door geometry
    participated — for telemetry, replay validation, and the dashboard's
    histogram strip.
    """

    heading_bias: float
    forward_allowed: bool
    engaged: bool
    blocked: bool
    total_threat: float
    raw_bias: float
    threats: tuple[DetectionThreat, ...]
    # Defaults keep hand-built states (tests, tooling) valid: no committed
    # side, no mandatory turn.
    away_direction: float = 0.0
    hold_turn: bool = False
    escaping: bool = False
    gaps: tuple[tuple[float, float], ...] = ()
    target_bearing: float = 0.0
    context_used: bool = False
    # Homing (opt-in via CogAvoider.set_home_target): ``homing_locked`` is
    # True while a target cog is locked AND live this frame (the planner is
    # pulling toward it instead of the route); ``homing_target_bearing`` is
    # that target's bearing (signed degrees, positive = left) or None.
    # Defaults keep every hand-built state / old recording valid.
    homing_locked: bool = False
    homing_target_bearing: float | None = None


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
    track_id: int = -1  # stable id for homing lock association
    home_streak: int = 0  # consecutive LIVE frames matching the home spec

    @property
    def is_ghost(self) -> bool:
        return self.ghost_since is not None


class CogAvoider:
    """Stateful threat assessment + detection memory, steering via GapPlanner.

    This class owns perception state (per-tag tracking, ghosts, blind-spot
    pessimism) and threat scoring; each update it hands the combined live +
    ghost threats to its :class:`gap_planner.GapPlanner` and converts the
    resulting :class:`gap_planner.GapDecision` into an
    :class:`AvoidanceState`. All constants are constructor parameters so
    stress runs can retune them.

    Parameters
    ----------
    far_height_fraction:
        Tag height (as a fraction of frame height) at or below which a cog is
        considered too far to matter; proximity weight is 0 there, so the
        cog scores zero threat and paints no wedge — no steering response
        at all. Calibrated 2026-07-24 from a user-provided decision-boundary
        screenshot (Bottom Feeder mid-street, tag ~27 px at 600 = 0.045):
        cogs at that distance or farther need no avoidance. Raised from the
        original 0.02 after live runs showed far cogs bending the path
        (recording 20260724-011748: every far-only engagement came through
        soft wedge cost). Equals ``lane_widen_start_height``, so the
        proximity and lane-widening ramps now start together.
    near_height_fraction:
        Tag height fraction at which proximity saturates to 1 (cog is close).
        Proximity ramps linearly between ``far`` and ``near``.
    edge_offset:
        |center offset| (0.5 = frame edge) at which centrality reaches 0
        for a FAR cog. Centrality ramps linearly from 1 at dead center to 0
        here, so distant cogs near the screen edge barely score. For close
        cogs the falloff scale WIDENS (see ``edge_offset_widen``): recording
        20260722-042637 shows a close cog at offset +0.38 whose threat was
        crushed to 0.17 by the fixed falloff (FM-7). Threat no longer sums
        into a steering bias directly, but it still sets wedge cost /
        hardness in the planner and the ghost-memory thresholds.
    lane_widen_start_height:
        Tag height fraction at which the proximity widening ramp starts
        (0 there), rising linearly to 1 at ``near_height_fraction``. The
        widening ramp scales ``edge_offset_widen`` and the ghost-threshold
        relaxation. Below this height nothing changes, so far-away behavior
        is untouched.
    edge_offset_widen:
        How much the centrality falloff scale grows at full proximity
        widening: effective edge offset = ``edge_offset + edge_offset_widen
        * widen``. The default doubles the falloff (0.45 -> 0.90) for a
        point-blank cog: the recorded FM-7 cog (height 0.078, offset +0.38)
        then scores ~0.58 — a hard wedge — while the same offset at height
        0.03 still scores ~0.03 and stays ignorable.
    block_height_fraction:
        Tag height fraction at which a sufficiently central cog is flagged
        ``blocking``: it paints a HARD wedge in the planner regardless of
        its scalar threat, and its disappearance always leaves a ghost.
    block_center_offset:
        |center offset| within which a close tag counts as "in the lane"
        for the ``blocking`` flag. Off-lane close cogs still harden via
        their widened threat score (>= the planner's ``hard_wedge_threat``)
        but only ``blocking`` threats may veto the forward key.
    block_offset_widen:
        How much the blocking lane half-width grows at full proximity
        widening: effective lane = ``block_center_offset +
        block_offset_widen * widen`` (0.18 -> 0.32 at the default), so a
        very close cog at offset ~0.3 still counts as a forward-vetoing
        blocker instead of being walked into (FM-7).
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
    planner:
        The :class:`gap_planner.GapPlanner` performing gap selection; a
        default-configured one is built when omitted.
    ghost_memory:
        Opt-in switch for ghost-threats and the blind-spot escalation (see
        the module docstring). ``False`` by default: a vanished track is
        simply dropped from tracking, never becomes a ghost, and
        ``forward_allowed`` releases the moment the live detection is gone.
        Live-track bookkeeping (association, height/x trend smoothing)
        always runs regardless of this flag, since it costs nothing when
        idle and is needed immediately if ghosts are turned on mid-run.
        Set ``True`` (or pass ``--ghost-danger`` on the navigator CLIs) to
        restore the decaying-memory behavior.
    """

    def __init__(
        self,
        *,
        far_height_fraction: float = 0.045,
        near_height_fraction: float = 0.075,
        edge_offset: float = 0.45,
        lane_widen_start_height: float = 0.045,
        edge_offset_widen: float = 0.45,
        block_height_fraction: float = 0.06,
        block_center_offset: float = 0.18,
        block_offset_widen: float = 0.14,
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
        planner: GapPlanner | None = None,
        ghost_memory: bool = False,
        home_lock_frames: int = 3,
        home_unlock_frames: int = 5,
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
        if ghost_lifetime_seconds < 0.0 or blind_spot_lifetime_seconds < 0.0:
            raise ValueError("ghost lifetimes must be non-negative")
        if not 0.0 <= trend_smoothing < 1.0:
            raise ValueError("trend_smoothing must be in [0, 1)")
        self.far_height_fraction = far_height_fraction
        self.near_height_fraction = near_height_fraction
        self.edge_offset = edge_offset
        self.lane_widen_start_height = lane_widen_start_height
        self.edge_offset_widen = edge_offset_widen
        self.block_height_fraction = block_height_fraction
        self.block_center_offset = block_center_offset
        self.block_offset_widen = block_offset_widen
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
        self.planner = planner if planner is not None else GapPlanner()
        self.ghost_memory = ghost_memory
        if home_lock_frames < 1 or home_unlock_frames < 1:
            raise ValueError("home_lock/unlock_frames must be >= 1")
        self.home_lock_frames = home_lock_frames
        self.home_unlock_frames = home_unlock_frames
        # Homing spec (set via set_home_target): None = homing OFF. Persists
        # across reset(); only the per-track lock is cleared on reset.
        # ``_home_names`` is the lowercased set of acceptable identity names;
        # EMPTY means "any name" (``_home_name`` is then just the label shown
        # in logs). Keeping the label and the match set apart is what lets a
        # department spec ("Lawbot") match eight cog names none of which is
        # the word the task said.
        self._home_name: str | None = None
        self._home_names: frozenset[str] = frozenset()
        self._home_min_level: int | None = None
        self.reset()

    def reset(self) -> None:
        """Forget detection tracks and the planner's committed maneuver.

        The homing *spec* (set_home_target) survives a reset — it is an
        intent, not per-frame state — but the per-track lock cannot: track
        ids are gone, so the lock and its missing-frame counter clear.
        """
        self._tracks: list[_TrackedTag] = []
        self._next_track_id = 0
        self._home_lock_id: int | None = None
        self._home_missing = 0
        self.planner.reset()

    # ------------------------------------------------------------------
    # Homing (opt-in): deliberately steer INTO a chosen cog to start a battle
    # ------------------------------------------------------------------

    def set_home_target(
        self,
        name: str | None = "any",
        *,
        min_level: int | None = None,
        names: Sequence[str] | None = None,
    ) -> None:
        """Arm homing: steer into a cog matching the spec.

        ``name`` is a TTC cog name (e.g. ``"Flunky"``) matched case-
        insensitively against the classifier identity, or ``"any"`` to home on
        whichever cog is largest/nearest regardless of type (needs no
        classification at all). ``names`` is an explicit allow-list — pass it
        for a spec that is not one cog and not every cog, a whole department
        being the case that exists (``name="Lawbot", names=[...]``); ``name``
        is then only the label. An EMPTY ``names`` and a non-``"any"`` ``name``
        mean the same thing they always did: that one name.

        ``min_level`` is a floor on the read level, applied **leniently**: a
        detection is rejected only when its level was actually READ and is
        below the floor. Level digits sit at the template-matching noise floor
        (NAMETAG_YOLO.md), so requiring a positive read rejected nearly every
        detection and homing simply never locked (FM-14). An unread level is
        therefore a maybe, not a no — but a *confirmed* match still outranks it
        when both are on screen (:meth:`_spec_confirmed`), and a maybe that
        later reads as a NO releases the lock: the spec is re-checked against
        the locked track every frame, because the level typically arrives after
        the lock was taken (FM-18).

        Changing the spec clears any existing lock so the next lock respects
        the new spec. ``None`` is equivalent to :meth:`clear_home_target`.
        """
        if name is None and not names:
            self.clear_home_target()
            return
        label = (name or "").strip()
        allowed = frozenset(n.lower() for n in (names or ()) if n)
        # An empty label with no allow-list is "any", never a match set of one
        # empty string -- that would arm a spec no detection can satisfy, which
        # is the failure this whole path exists to make unrepresentable.
        if not allowed and label and label.lower() != "any":
            allowed = frozenset({label.lower()})
        self._home_name = label or "any"
        self._home_names = allowed
        self._home_min_level = min_level
        self._home_lock_id = None
        self._home_missing = 0

    def clear_home_target(self) -> None:
        """Disarm homing and drop any lock; plain avoidance resumes."""
        self._home_name = None
        self._home_names = frozenset()
        self._home_min_level = None
        self._home_lock_id = None
        self._home_missing = 0

    @property
    def homing(self) -> bool:
        """True while a homing spec is armed (locked or still searching)."""
        return self._home_name is not None

    def _spec_match(self, threat: DetectionThreat) -> bool:
        """Could this detection be the cog we want? (lenient — see below)

        A criterion the classifier could not read does NOT reject: the name
        gate needs a positive match (we cannot home on a specific cog without
        reading its tag), but an unread LEVEL passes. See
        :meth:`set_home_target` for why, and :meth:`_spec_confirmed` for how
        the two are ranked against each other.
        """
        if self._home_name is None:
            return False
        if self._home_names:
            if threat.name is None or threat.name.lower() not in self._home_names:
                return False
        if self._home_min_level is not None:
            if threat.level is not None and threat.level < self._home_min_level:
                return False
        return True

    def _spec_confirmed(self, threat: DetectionThreat) -> bool:
        """Did this detection satisfy every armed criterion by a real READ?

        Only meaningful for matches. It separates "this is the cog we want"
        from "this might be" so lock selection can prefer the former; with no
        level floor armed every match is confirmed and ranking is by size
        alone, exactly as before.
        """
        if self._home_min_level is not None and threat.level is None:
            return False
        return True

    def _lane_widening(self, height_fraction: float) -> float:
        """Proximity widening ramp: 0 at/below ``lane_widen_start_height``,
        1 at/above ``near_height_fraction``.

        Cogs are physically wide, so the closer one is the wider the screen
        wedge it occupies: the centrality falloff and the ghost-threshold
        relaxation scale with this ramp (the planner widens its wedges from
        ``proximity`` for the same reason). Far-away geometry is untouched.
        """
        ramp = (height_fraction - self.lane_widen_start_height) / (
            self.near_height_fraction - self.lane_widen_start_height
        )
        return min(1.0, max(0.0, ramp))

    def _block_lane_offset(self, height_fraction: float) -> float:
        """The forward-vetoing blocking-lane half-width for this height."""
        return (
            self.block_center_offset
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
        self,
        box: Box,
        confidence: float,
        width: float,
        height: float,
        name: str | None = None,
        level: int | None = None,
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
            name=name,
            level=level,
        )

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
        """Active ghosts as decayed :class:`DetectionThreat` entries.

        Empty whenever ``ghost_memory`` is disabled: with it off no track
        ever becomes a ghost (see :meth:`update`), so this is a defensive
        no-op rather than the sole gate.
        """
        if not self.ghost_memory:
            return []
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

    def _update_home_lock(self) -> _TrackedTag | None:
        """Advance the homing lock over the freshly-updated tracks.

        Returns the ``_TrackedTag`` the avoider is homing INTO this frame (a
        live, spec-matching, locked track) or ``None`` — homing off, still
        searching, or the locked target is missing this frame. Must run after
        ``self._tracks`` is rebuilt so streaks and ghost/live status are
        current.
        """
        if self._home_name is None:
            self._home_lock_id = None
            self._home_missing = 0
            return None

        home_target: _TrackedTag | None = None
        if self._home_lock_id is not None:
            locked = next(
                (t for t in self._tracks if t.track_id == self._home_lock_id), None
            )
            if locked is not None and not locked.is_ghost:
                if self._spec_match(locked.threat):
                    self._home_missing = 0
                    home_target = locked
                else:
                    # The lock is CONTRADICTED, not missing: the identity log
                    # re-reads a tag as it grows, so the level a distant cog
                    # never showed usually arrives AFTER the lock was taken
                    # (the level pass needs a ~30 px tag). Locking leniently and
                    # then never re-checking is how a "level 3+" hunt walked
                    # into a level 2 it had by then correctly read (FM-18).
                    # Drop it at once -- no flicker tolerance, this is new
                    # information rather than a gap -- and let the search below
                    # pick a fresh candidate in the same frame. The rejected
                    # track's streak is already 0, so it cannot immediately
                    # re-lock.
                    self._home_lock_id = None
                    self._home_missing = 0
            else:
                # Locked track absent (dropped) or only a ghost this frame:
                # tolerate up to home_unlock_frames of flicker before letting
                # go, so a briefly-lost target isn't abandoned.
                self._home_missing += 1
                if self._home_missing >= self.home_unlock_frames:
                    self._home_lock_id = None
                    self._home_missing = 0

        if self._home_lock_id is None:
            candidates = [
                t
                for t in self._tracks
                if not t.is_ghost
                and t.home_streak >= self.home_lock_frames
                and self._spec_match(t.threat)
            ]
            if candidates:
                # Largest tag == nearest cog is the best thing to walk into --
                # but a detection that CONFIRMS the whole spec outranks one
                # that only fails to contradict it (an unread level), however
                # close the latter is.
                best = max(
                    candidates,
                    key=lambda t: (
                        self._spec_confirmed(t.threat),
                        t.threat.height_fraction,
                    ),
                )
                self._home_lock_id = best.track_id
                self._home_missing = 0
                home_target = best
        return home_target

    def update(
        self,
        detections: Sequence[tuple[Box, float]],
        frame_size: tuple[int, int],
        now: float | None = None,
        context: SteeringContext | None = None,
        identities: Sequence[object] | None = None,
    ) -> AvoidanceState:
        """Fold one frame of detections into the avoidance state.

        ``detections`` are ``(xyxy_box, confidence)`` tuples in frame pixels;
        ``frame_size`` is ``(width, height)``. Confidence is carried through
        for display but does not weight the threat — detections are already
        confidence-filtered upstream. ``now`` is a monotonic timestamp in
        seconds (defaults to ``time.monotonic()``); offline replay passes the
        recorded tick time so ghost lifetimes match the recording.
        ``context`` supplies the toon's pose, route pull, corridor geometry,
        and nearby doors; without it the planner runs cogs-only with a
        straight-ahead route pull (dashboards, degraded replay).

        ``identities`` (optional, parallel to ``detections``) carries the
        classifier result per detection — any object with ``.name`` /
        ``.level`` (e.g. ``NametagIdentity``), or ``None`` where classification
        was skipped/abstained. Only homing consumes it; plain avoidance
        ignores it entirely.
        """
        if now is None:
            now = time.monotonic()
        width, height = frame_size

        def identity_of(index: int) -> tuple[str | None, int | None]:
            if identities is None or index >= len(identities):
                return None, None
            ident = identities[index]
            if ident is None:
                return None, None
            return getattr(ident, "name", None), getattr(ident, "level", None)

        threats = [
            self._assess(
                box, confidence, float(width), float(height), *identity_of(index)
            )
            for index, (box, confidence) in enumerate(detections)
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
                # Homing agreement streak: consecutive LIVE frames this track
                # matched the spec (reset on a live miss; frozen while ghost).
                track.home_streak = (
                    track.home_streak + 1 if self._spec_match(fresh) else 0
                )
                survivors.append(track)
            elif track.is_ghost:
                if now - track.ghost_since < track.ghost_lifetime:
                    survivors.append(track)
            elif self.ghost_memory and self._begin_ghost(
                track, now, float(width), float(height)
            ):
                survivors.append(track)
            # else: ghost_memory is off (or the vanished track didn't
            # qualify) — the track is simply dropped, no ghost retained.
        for threat_index, threat in enumerate(threats):
            if threat_index not in matched_threats:
                new_track = _TrackedTag(
                    threat=threat,
                    live_box=threat.box,
                    track_id=self._next_track_id,
                    home_streak=1 if self._spec_match(threat) else 0,
                )
                self._next_track_id += 1
                survivors.append(new_track)
        self._tracks = survivors

        ghosts = self._ghost_threats(now)
        combined = threats + ghosts

        # -- homing target lock: pick/keep the cog to steer INTO -------------
        # A track locks once it has matched the spec for home_lock_frames
        # consecutive live frames (the classifier is unreliable, so agreement
        # must persist). Once locked we track it by detection association and
        # unlock only after home_unlock_frames without a live sighting. The
        # locked track's live threat is flagged so the planner exempts its
        # wedge and pulls toward it.
        home_target = self._update_home_lock()
        if home_target is not None:
            combined = [
                replace(item, is_home_target=True)
                if item is home_target.threat
                else item
                for item in combined
            ]

        # -- steering: delegate to the gap planner --------------------------
        # Live + ghost threats paint blocked wedges; with context the
        # corridor walls and nearby doors join them, and the route pull is
        # the follower's own (unbiased) heading error. The bias is defined
        # as target - route so the downstream additive merge reproduces the
        # chosen bearing exactly.
        decision = self.planner.plan(combined, context)
        route_bearing = 0.0 if context is None else context.route_heading_error
        heading_bias = decision.target_bearing - route_bearing
        # Forward is vetoed while no gap exists (hold_turn: pure rotation)
        # or while a veto wedge — blocking cog, wall, door — covers dead
        # ahead; rotation clears the latter geometrically.
        forward_allowed = not (decision.blocked or decision.forward_blocked)
        if decision.blocked:
            away_direction = decision.turn_direction
        elif abs(heading_bias) > AWAY_DIRECTION_COMMIT_DEGREES:
            away_direction = 1.0 if heading_bias > 0.0 else -1.0
        else:
            away_direction = 0.0

        return AvoidanceState(
            heading_bias=heading_bias,
            forward_allowed=forward_allowed,
            engaged=not forward_allowed or heading_bias != 0.0,
            blocked=not forward_allowed,
            total_threat=sum(item.threat for item in combined),
            raw_bias=decision.raw_target_bearing - route_bearing,
            threats=tuple(combined),
            away_direction=away_direction,
            hold_turn=decision.blocked,
            escaping=False,
            gaps=decision.gaps,
            target_bearing=decision.target_bearing,
            context_used=decision.context_used,
            homing_locked=decision.homing_locked,
            homing_target_bearing=decision.homing_target_bearing,
        )
