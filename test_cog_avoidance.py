import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from cog_avoidance import CogAvoider, info_bubble_zone
from cog_tracker import is_edge_indicator
from navigation import ControlCommand, PathFollower
from navigation_visualizer import GraphVisualizer
from street_runtime import apply_heading_bias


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
        # Close cog well outside the (proximity-widened) block lane: steer,
        # don't block.
        state = steady(CogAvoider(), [tag(0.15, 0.07)])
        self.assertTrue(state.engaged)
        self.assertFalse(state.blocked)
        self.assertLess(state.heading_bias, 0.0)  # negative error = steer right
        self.assertTrue(state.forward_allowed)

    def test_cog_on_right_biases_left(self) -> None:
        state = steady(CogAvoider(), [tag(0.85, 0.07)])
        self.assertTrue(state.engaged)
        self.assertFalse(state.blocked)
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
        # Strong but below the block height (0.06) so hysteresis is tested
        # on pure bias engagement, not the block latch.
        strong = [tag(0.3, 0.055)]
        # Steady-state raw bias of this tag sits between the release and
        # engage thresholds (about -4.8 degrees with the defaults).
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
        # Many close tags outside the (proximity-widened) block lane: raw
        # bias saturates.
        swarm = [tag(0.10 + 0.01 * index, 0.07) for index in range(8)]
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


class ProximityWidenedLaneTests(unittest.TestCase):
    """The danger/block lanes widen with proximity (recording 20260722-042637).

    The fixed 0.45 centrality falloff crushed the threat of CLOSE but
    off-center cogs — e.g. the t~22.8 s cog at offset +0.38, height 0.078
    scored 0.17, avoidance never engaged, and route steering held the turn
    key straight into it. Close cogs are wide: the falloff scale and the
    forward-block lane now grow as height_fraction rises above
    ``lane_widen_start_height``.
    """

    def test_close_off_center_cog_engages_decisively(self) -> None:
        # The recorded collision geometry: height 0.075, offset +0.38.
        state = steady(CogAvoider(), [tag(0.88, 0.075)])
        self.assertTrue(state.engaged)
        self.assertGreater(state.heading_bias, 0.0)  # steer left, away
        self.assertEqual(state.away_direction, 1.0)
        # Decisive: the away-turn is actionable on its own (beyond the
        # follower's 7-degree steering deadband).
        self.assertGreater(abs(state.heading_bias), 7.0)

    def test_same_offset_far_away_stays_ignorable(self) -> None:
        # Identical offset, distant cog: the widening must not make the
        # avoider jumpy about far-away edge cogs.
        state = steady(CogAvoider(), [tag(0.88, 0.03)], frames=30)
        self.assertFalse(state.engaged)
        self.assertEqual(state.heading_bias, 0.0)
        self.assertLess(state.total_threat, 0.05)

    def test_very_close_cog_blocks_at_offset_point_three(self) -> None:
        # A very close cog (height 0.09) at offset +0.30 sits inside the
        # widened block lane (0.18 -> 0.32 at full proximity): forward is
        # vetoed and the turn goes away from it.
        state = CogAvoider().update([tag(0.8, 0.09)], FRAME)
        self.assertTrue(state.blocked)
        self.assertFalse(state.forward_allowed)
        self.assertTrue(state.hold_turn)
        self.assertEqual(state.away_direction, 1.0)

    def test_moderately_close_cog_does_not_block_at_offset_point_three(
        self,
    ) -> None:
        # At the block-height threshold (0.06) the lane has widened only to
        # ~0.25: the same offset steers but does not block.
        state = steady(CogAvoider(), [tag(0.8, 0.06)])
        self.assertFalse(state.blocked)
        self.assertTrue(state.forward_allowed)
        self.assertTrue(state.engaged)

    def test_widened_block_still_escapes_without_flapping(self) -> None:
        # The escape margin widens by the same amount as the block lane, so
        # a blocker released by offset cannot immediately re-enter the lane.
        avoider = CogAvoider()
        blocked = avoider.update([tag(0.8, 0.09)], FRAME, now=0.0)
        self.assertTrue(blocked.blocked)
        # Offset 0.38 clears the block lane (0.32) but not the widened
        # escape margin (0.44): still blocked, still turning away.
        held = avoider.update([tag(0.88, 0.09)], FRAME, now=0.05)
        self.assertTrue(held.blocked)
        # Offset 0.45 clears the widened escape margin: escape arc.
        escaped = avoider.update([tag(0.95, 0.09)], FRAME, now=0.10)
        self.assertFalse(escaped.blocked)
        self.assertTrue(escaped.escaping)
        self.assertTrue(escaped.forward_allowed)
        # The next frame at the same offset must NOT re-block (hysteresis
        # gap): the arc continues.
        stable = avoider.update([tag(0.95, 0.09)], FRAME, now=0.15)
        self.assertFalse(stable.blocked)
        self.assertTrue(stable.escaping)


def box_tag(box, confidence=0.9):
    """A (box, confidence) detection from an explicit pixel box."""
    return (tuple(float(value) for value in box), confidence)


def route_command(heading_error: float, *, forward: bool = True) -> ControlCommand:
    """A follower command with the given unbiased route heading error."""
    return ControlCommand(
        forward=forward,
        left=heading_error > 7.0,
        right=heading_error < -7.0,
        arrived=False,
        heading_error=heading_error,
        lookahead_point=(0.0, 0.0),
        distance_to_target=50.0,
        segment_index=0,
    )


class PrioritySteeringTests(unittest.TestCase):
    """The route error must never steer the merged command INTO the threat.

    Recordings 20260722-034922 / 20260722-025914: as the toon turned away
    from a cog, the growing route heading error overpowered the clamped
    avoidance bias in the additive merge and REVERSED the turn — steering
    the toon back into the cog (a positive feedback loop ending in battle).
    These tests pin the corrected semantics of AvoidanceState.away_direction
    / hold_turn and apply_heading_bias.
    """

    def setUp(self) -> None:
        self.follower = PathFollower(((0.0, 0.0), (100.0, 0.0)))

    def test_route_error_cannot_flip_turn_toward_left_threat(self) -> None:
        # Cog on the LEFT: away = steer right (away_direction -1). A route
        # error pulling hard LEFT may weaken or zero the away-turn but must
        # never emit the left key (the recorded fatal reversal). Offset is
        # outside the proximity-widened block lane so this exercises the
        # engaged (non-blocked) path.
        state = steady(CogAvoider(), [tag(0.15, 0.07)])
        self.assertTrue(state.engaged)
        self.assertFalse(state.blocked)
        self.assertLess(state.heading_bias, 0.0)
        self.assertEqual(state.away_direction, -1.0)
        # This bias is actionable on its own (beyond the 7-degree deadband),
        # so the away-turn is also HELD, not merely protected from flipping.
        self.assertGreater(abs(state.heading_bias), 7.0)
        for route_error in (10.0, 40.0, 60.0, 170.0):
            merged = apply_heading_bias(
                self.follower, route_command(route_error), state
            )
            self.assertFalse(
                merged.left, f"turned toward the threat at err={route_error}"
            )
            self.assertTrue(
                merged.right, f"away-turn dropped at err={route_error}"
            )

    def test_route_error_cannot_flip_turn_toward_right_threat(self) -> None:
        state = steady(CogAvoider(), [tag(0.85, 0.07)])
        self.assertTrue(state.engaged)
        self.assertGreater(state.heading_bias, 0.0)
        self.assertEqual(state.away_direction, 1.0)
        for route_error in (-10.0, -40.0, -60.0, -170.0):
            merged = apply_heading_bias(
                self.follower, route_command(route_error), state
            )
            self.assertFalse(
                merged.right, f"turned toward the threat at err={route_error}"
            )
            self.assertTrue(
                merged.left, f"away-turn dropped at err={route_error}"
            )

    def test_mild_bias_can_be_zeroed_but_never_flipped(self) -> None:
        # A weak threat inside the deadband: the route error may zero the
        # away-turn (no forced key) but still may not turn toward the cog.
        avoider = CogAvoider()
        strong = [tag(0.3, 0.055)]
        weak = [tag(0.25, 0.03)]
        steady(avoider, strong)
        state = steady(avoider, weak, frames=30)  # engaged, mid-band bias
        self.assertTrue(state.engaged)
        self.assertLess(abs(state.heading_bias), 7.0)
        self.assertEqual(state.away_direction, -1.0)
        merged = apply_heading_bias(self.follower, route_command(40.0), state)
        self.assertFalse(merged.left)  # never toward the threat
        self.assertFalse(merged.right)  # mild bias: turn zeroed is fine
        self.assertTrue(merged.forward)

    def test_blocked_state_always_emits_the_away_turn_key(self) -> None:
        # While forward is blocked the away-turn key is held outright: no
        # route error may zero the keys (the recorded frozen ticks) or flip
        # the turn (the recorded .L. tick with route error +44).
        state = CogAvoider().update([tag(0.42, 0.09)], FRAME)
        self.assertTrue(state.blocked)
        self.assertFalse(state.forward_allowed)
        self.assertTrue(state.hold_turn)
        self.assertEqual(state.away_direction, -1.0)  # cog left of centre
        for route_error in (44.0, 33.0, 0.0, -44.0):
            merged = apply_heading_bias(
                self.follower, route_command(route_error), state
            )
            self.assertFalse(merged.forward)
            self.assertTrue(merged.right, f"no away-turn at err={route_error}")
            self.assertFalse(merged.left)

    def test_escape_margin_releases_forward_but_holds_the_turn(self) -> None:
        avoider = CogAvoider()
        blocked = avoider.update([tag(0.42, 0.09)], FRAME, now=0.0)
        self.assertTrue(blocked.blocked)

        # Blocker slides outward (toon turning away) but stays close and
        # inside the escape margin: still blocked.
        held = avoider.update([tag(0.30, 0.09)], FRAME, now=0.05)
        self.assertTrue(held.blocked)
        self.assertFalse(held.forward_allowed)
        self.assertEqual(held.away_direction, -1.0)
        still_held = avoider.update([tag(0.18, 0.09)], FRAME, now=0.10)
        self.assertTrue(still_held.blocked)

        # |offset| reaches the (proximity-widened) escape margin: forward
        # returns, the away turn is still mandatory (the arc past the cog).
        # At height 0.09 the effective margin is escape_offset_margin +
        # block_offset_widen = 0.44, so the blocker must slide almost to
        # the frame edge before the arc starts.
        escaped = avoider.update([tag(0.05, 0.09)], FRAME, now=0.15)
        self.assertGreaterEqual(0.30, avoider.escape_offset_margin)
        self.assertFalse(escaped.blocked)
        self.assertTrue(escaped.escaping)
        self.assertTrue(escaped.forward_allowed)
        self.assertTrue(escaped.hold_turn)
        self.assertEqual(escaped.away_direction, -1.0)
        merged = apply_heading_bias(
            self.follower, route_command(40.0), escaped
        )
        self.assertTrue(merged.forward)
        self.assertTrue(merged.right)
        self.assertFalse(merged.left)

        # Blocker gone: the escape arc ends and the route reconverges.
        released = avoider.update([], FRAME, now=0.20)
        self.assertFalse(released.escaping)
        self.assertFalse(released.hold_turn)
        self.assertTrue(released.forward_allowed)

    def test_ghost_block_turns_away_with_remembered_geometry(self) -> None:
        # A blocking detection that vanishes latches a blocking ghost; the
        # ghost's remembered offset still drives a mandatory away-turn.
        avoider = CogAvoider()
        avoider.update([tag(0.42, 0.09)], FRAME, now=0.0)
        ghosted = avoider.update([], FRAME, now=0.1)
        self.assertTrue(ghosted.blocked)
        self.assertTrue(any(t.ghost and t.blocking for t in ghosted.threats))
        self.assertTrue(ghosted.hold_turn)
        self.assertEqual(ghosted.away_direction, -1.0)
        merged = apply_heading_bias(
            self.follower, route_command(44.0), ghosted
        )
        self.assertFalse(merged.forward)
        self.assertTrue(merged.right)
        self.assertFalse(merged.left)

    def test_blind_spot_ghost_block_turns_away(self) -> None:
        # The info-bubble blind-spot escalation: a closing cog vanishing
        # into the zone blocks forward AND commands a turn away from the
        # zone's geometry (zone centre is right of screen centre -> left).
        avoider = CogAvoider()
        now = 0.0
        for box in BlindSpotTests.growing_boxes():
            avoider.update([box_tag(box)], FRAME, now=now)
            now += 0.1
        state = avoider.update([], FRAME, now=now)
        self.assertTrue(state.blocked)
        self.assertTrue(state.hold_turn)
        self.assertEqual(state.away_direction, 1.0)
        merged = apply_heading_bias(
            self.follower, route_command(-40.0), state
        )
        self.assertFalse(merged.forward)
        self.assertTrue(merged.left)
        self.assertFalse(merged.right)


class GhostThreatTests(unittest.TestCase):
    """Detection memory: decaying ghosts, block latch, supersede."""

    # A strong but non-blocking tag: threat ~0.42 (>= the ghost threshold),
    # height 0.055 below block_height_fraction so it can never block.
    STRONG = tag(0.3, 0.055)
    # A weak tag: threat ~0.08, below the ghost threshold at any distance.
    WEAK = tag(0.25, 0.03)

    def test_qualifying_dropout_leaves_decaying_ghost(self) -> None:
        avoider = CogAvoider()
        for step in range(5):
            avoider.update([self.STRONG], FRAME, now=step * 0.05)
        vanished = avoider.update([], FRAME, now=0.3)
        self.assertEqual(len(vanished.threats), 1)
        ghost = vanished.threats[0]
        self.assertTrue(ghost.ghost)
        self.assertEqual(ghost.box, self.STRONG[0])
        self.assertGreater(ghost.threat, 0.0)
        self.assertGreater(vanished.total_threat, 0.0)
        self.assertTrue(vanished.forward_allowed)

        # The ghost decays over its lifetime...
        halfway = avoider.update([], FRAME, now=0.3 + 0.45)
        self.assertEqual(len(halfway.threats), 1)
        self.assertLess(halfway.threats[0].threat, ghost.threat)
        self.assertGreater(halfway.threats[0].threat, 0.0)
        # ... and is gone after ghost_lifetime_seconds.
        expired = avoider.update(
            [], FRAME, now=0.3 + avoider.ghost_lifetime_seconds + 0.05
        )
        self.assertEqual(expired.threats, ())
        self.assertEqual(expired.total_threat, 0.0)

    def test_ghost_keeps_bias_engaged_through_dropout(self) -> None:
        avoider = CogAvoider()
        for step in range(10):
            state = avoider.update([self.STRONG], FRAME, now=step * 0.05)
        self.assertTrue(state.engaged)
        dropped = avoider.update([], FRAME, now=0.55)
        self.assertTrue(dropped.engaged)
        self.assertLess(dropped.heading_bias, 0.0)

    def test_weak_dropout_leaves_no_ghost(self) -> None:
        avoider = CogAvoider()
        for step in range(5):
            avoider.update([self.WEAK], FRAME, now=step * 0.05)
        vanished = avoider.update([], FRAME, now=0.3)
        self.assertEqual(vanished.threats, ())

    def test_blocking_ghost_latches_forward_block_until_expiry(self) -> None:
        avoider = CogAvoider()
        blocker = tag(0.42, 0.09)  # off-center so no blind-spot ambiguity
        state = avoider.update([blocker], FRAME, now=0.0)
        self.assertTrue(state.blocked)
        # Single-frame dropout: the block must NOT release.
        dropped = avoider.update([], FRAME, now=0.1)
        self.assertTrue(dropped.blocked)
        self.assertFalse(dropped.forward_allowed)
        self.assertTrue(any(t.ghost and t.blocking for t in dropped.threats))
        # Still latched close to the lifetime...
        held = avoider.update(
            [], FRAME, now=0.1 + avoider.ghost_lifetime_seconds - 0.1
        )
        self.assertTrue(held.blocked)
        # ... released after the ghost expires.
        released = avoider.update(
            [], FRAME, now=0.1 + avoider.ghost_lifetime_seconds + 0.05
        )
        self.assertFalse(released.blocked)
        self.assertTrue(released.forward_allowed)

    def test_block_does_not_flicker_across_intermittent_detection(self) -> None:
        # The recorded fatal approach: blocking detections interleaved with
        # single-frame dropouts released the block 4 times. With ghosts the
        # block must hold across every gap.
        avoider = CogAvoider()
        blocker = tag(0.42, 0.09)
        now = 0.0
        blocked_states = []
        for present in (1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0):
            state = avoider.update(
                [blocker] if present else [], FRAME, now=now
            )
            blocked_states.append(state.blocked)
            now += 0.08
        self.assertTrue(all(blocked_states))

    def test_close_cog_latches_ghost_below_flat_threshold(self) -> None:
        # Recording 20260722-042637, t~66-69 s: the closing cog's flickering
        # tag scored 0.14-0.31, under the flat 0.3 ghost threshold, so every
        # dropout erased the memory and no stable response ever built. A
        # CLOSE cog (height >= lane_widen_start_height) now latches a ghost
        # at the relaxed proximity-scaled threshold.
        avoider = CogAvoider()
        close_weak = tag(0.10, 0.06)  # offset -0.40, threat ~0.30
        state = None
        for step in range(5):
            state = avoider.update([close_weak], FRAME, now=step * 0.05)
        live_threat = state.threats[0].threat
        self.assertLess(live_threat, avoider.ghost_threat_threshold)
        vanished = avoider.update([], FRAME, now=0.3)
        self.assertEqual(len(vanished.threats), 1)
        ghost = vanished.threats[0]
        self.assertTrue(ghost.ghost)
        self.assertGreater(ghost.threat, 0.0)

    def test_far_cog_below_flat_threshold_still_leaves_no_ghost(self) -> None:
        # Same sub-0.3 threat from a FAR tag (below the widening ramp): the
        # relaxed threshold must not apply — it vanishes without memory.
        avoider = CogAvoider()
        far_weak = tag(0.6, 0.0405)  # threat ~0.29 but height < 0.045
        state = None
        for step in range(5):
            state = avoider.update([far_weak], FRAME, now=step * 0.05)
        self.assertLess(state.threats[0].threat, avoider.ghost_threat_threshold)
        vanished = avoider.update([], FRAME, now=0.3)
        self.assertEqual(vanished.threats, ())

    def test_fresh_detection_supersedes_ghost(self) -> None:
        avoider = CogAvoider()
        for step in range(5):
            avoider.update([self.STRONG], FRAME, now=step * 0.05)
        avoider.update([], FRAME, now=0.3)
        # A detection near the ghost's position replaces it: one live threat,
        # no ghosts.
        moved = (
            self.STRONG[0][0] + 15,
            self.STRONG[0][1],
            self.STRONG[0][2] + 15,
            self.STRONG[0][3],
        )
        state = avoider.update([box_tag(moved)], FRAME, now=0.4)
        self.assertEqual(len(state.threats), 1)
        self.assertFalse(state.threats[0].ghost)
        self.assertEqual(state.threats[0].box, moved)


class BlindSpotTests(unittest.TestCase):
    """A closing cog vanishing into the info-bubble zone is assumed present."""

    @staticmethod
    def growing_boxes(cx=460.0, width=70.0, heights=(36.0, 42.0, 48.0, 54.0)):
        """Boxes rising toward the bubble zone with growing height."""
        boxes = []
        for height in heights:
            y1 = 260.0
            boxes.append((cx - width / 2, y1 - height, cx + width / 2, y1))
        return boxes

    def test_growing_tag_vanishing_in_zone_becomes_blocking_ghost(self) -> None:
        avoider = CogAvoider()
        now = 0.0
        for box in self.growing_boxes():
            avoider.update([box_tag(box)], FRAME, now=now)
            now += 0.1
        state = avoider.update([], FRAME, now=now)
        self.assertTrue(state.blocked)
        self.assertFalse(state.forward_allowed)
        ghosts = [t for t in state.threats if t.ghost]
        self.assertEqual(len(ghosts), 1)
        self.assertTrue(ghosts[0].blocking)
        # Worst case: the ghost sits AT the blind-spot zone, dead ahead.
        self.assertEqual(ghosts[0].box, info_bubble_zone(FRAME))

    def test_blind_spot_ghost_has_longer_lifetime(self) -> None:
        avoider = CogAvoider()
        now = 0.0
        for box in self.growing_boxes():
            avoider.update([box_tag(box)], FRAME, now=now)
            now += 0.1
        vanish = now
        avoider.update([], FRAME, now=vanish)
        # Beyond the ordinary ghost lifetime the block is still held...
        held = avoider.update(
            [], FRAME, now=vanish + avoider.ghost_lifetime_seconds + 0.2
        )
        self.assertTrue(held.blocked)
        # ... and releases only after blind_spot_lifetime_seconds.
        released = avoider.update(
            [], FRAME, now=vanish + avoider.blind_spot_lifetime_seconds + 0.05
        )
        self.assertFalse(released.blocked)

    def test_shrinking_tag_in_zone_is_not_escalated(self) -> None:
        avoider = CogAvoider()
        now = 0.0
        # Same zone-overlapping tag but RECEDING (height shrinking): a
        # normal ghost at its own box, no forward block, ordinary lifetime.
        # Heights stay below the 36 px block threshold so the live tag never
        # latches the (proximity-widened) forward block on its own.
        cx = 560.0
        for height in (34.0, 32.0, 30.0):
            box = (cx - 35, 260.0 - height, cx + 35, 260.0)
            avoider.update([box_tag(box)], FRAME, now=now)
            now += 0.1
        state = avoider.update([], FRAME, now=now)
        ghosts = [t for t in state.threats if t.ghost]
        self.assertEqual(len(ghosts), 1)
        self.assertFalse(ghosts[0].blocking)
        self.assertNotEqual(ghosts[0].box, info_bubble_zone(FRAME))
        self.assertFalse(state.blocked)
        expired = avoider.update(
            [], FRAME, now=now + avoider.ghost_lifetime_seconds + 0.05
        )
        self.assertEqual(expired.threats, ())

    def test_sideways_exit_is_not_escalated(self) -> None:
        avoider = CogAvoider()
        now = 0.0
        # Growing AND touching the zone, but panning fast away from the zone
        # center (a cog crossing the screen): must not become a blind-spot
        # ghost. Heights stay below the 36 px block threshold so no live
        # forward block muddies the assertion.
        for cx, height in ((500.0, 28.0), (560.0, 31.0), (620.0, 34.0)):
            box = (cx - 35, 260.0 - height, cx + 35, 260.0)
            avoider.update([box_tag(box)], FRAME, now=now)
            now += 0.1
        state = avoider.update([], FRAME, now=now)
        self.assertFalse(state.blocked)
        for ghost in (t for t in state.threats if t.ghost):
            self.assertNotEqual(ghost.box, info_bubble_zone(FRAME))
            self.assertFalse(ghost.blocking)
        # Any ordinary ghost is gone after the SHORT lifetime — proof the
        # 1.5 s blind-spot escalation did not fire.
        expired = avoider.update(
            [], FRAME, now=now + avoider.ghost_lifetime_seconds + 0.05
        )
        self.assertEqual(expired.threats, ())


class EdgeIndicatorFilterTests(unittest.TestCase):
    """Inset off-screen-cog indicator boxes from recording 20260722-025914."""

    WIDTH, HEIGHT = 800, 600

    def flagged(self, box) -> bool:
        return is_edge_indicator(box, self.WIDTH, self.HEIGHT)

    def test_recorded_inset_indicator_boxes_are_filtered(self) -> None:
        # Near-stationary indicator tracks observed for long stretches while
        # world tags moved: left at x0 = 31..33, right at x1 = 762..772.
        for box in (
            (32.0, 287.0, 103.0, 337.0),
            (31.0, 287.0, 103.0, 337.0),
            (33.0, 287.0, 103.0, 337.0),
            (699.0, 155.0, 770.0, 205.0),
            (698.0, 155.0, 772.0, 206.0),
            (662.0, 155.0, 762.0, 205.0),
        ):
            self.assertTrue(self.flagged(box), box)

    def test_recorded_genuine_cog_boxes_survive(self) -> None:
        # Real moving-cog detections from the collision window, including
        # the fatal tag bordering the info bubble.
        for box in (
            (156.0, 204.0, 215.0, 246.0),
            (354.0, 216.0, 415.0, 255.0),
            (259.0, 150.0, 377.0, 199.0),
            (314.0, 132.0, 413.0, 185.0),
            (172.0, 158.0, 244.0, 211.0),
            (45.0, 241.0, 88.0, 273.0),  # genuine cog just outside the band
        ):
            self.assertFalse(self.flagged(box), box)

    def test_documented_tradeoff_band_eats_edge_hugging_genuine_cog(self) -> None:
        # (32,193,98,239) was a REAL moving cog; the 5% band eats it. Its
        # threat is negligible (|offset| ~= 0.42 -> centrality ~= 0.07,
        # threat ~= 0.07) so this is the accepted cost of removing the
        # persistent indicator phantoms — locked in here deliberately.
        self.assertTrue(self.flagged((32.0, 193.0, 98.0, 239.0)))

    def test_bottom_inset_indicator_rule_unchanged(self) -> None:
        # Bottom indicators sit at a 5%-of-height inset above the bottom.
        self.assertTrue(self.flagged((300.0, 520.0, 380.0, 570.0)))
        self.assertFalse(self.flagged((300.0, 400.0, 380.0, 450.0)))

    def test_large_box_is_never_an_indicator(self) -> None:
        # Size guard: the indicator graphic is fixed-size (50-51 px at 600
        # across the recordings); a box at close-cog scale (>= 10% of the
        # frame height) must never be classified as an indicator no matter
        # where it sits — left band, right band, or the bottom-inset line.
        for box in (
            (0.0, 200.0, 90.0, 280.0),  # 80 px tall, hugging the left edge
            (770.0, 150.0, 800.0, 240.0),  # 90 px tall, right edge
            (300.0, 440.0, 420.0, 570.0),  # 130 px tall, bottom-inset line
            (10.0, 100.0, 200.0, 400.0),  # point-blank tag over the corner
        ):
            self.assertFalse(self.flagged(box), box)

    def test_indicator_sized_box_in_band_is_still_filtered(self) -> None:
        # Just below the size guard the band rules still apply: the
        # observed 50 px indicator boxes stay filtered (58 px = 0.097 of
        # the frame height, under the 0.10 guard).
        self.assertTrue(self.flagged((32.0, 287.0, 103.0, 345.0)))
        # ... and the guard threshold itself frees the box.
        self.assertFalse(self.flagged((32.0, 287.0, 103.0, 347.0)))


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
        self.assertEqual(image.shape, (720, 1840, 3))
        panel = image[38:, 1120:]
        # Thumbnail plus text rows leave the panel far from uniform.
        self.assertGreater(int(panel.max()), int(panel.min()))
        self.assertGreater(int((panel.max(axis=2) > 100).sum()), 100)

    def test_cog_panel_renders_ghost_threats(self) -> None:
        avoider = CogAvoider()
        for step in range(5):
            avoider.update([tag(0.3, 0.055)], FRAME, now=step * 0.05)
        state = avoider.update([], FRAME, now=0.3)
        self.assertTrue(any(item.ghost for item in state.threats))
        frame = np.full((600, 800, 3), 40, np.uint8)
        image = GraphVisualizer(self._graph()).render(
            cog_frame=frame,
            cog_state=state,
            cog_inference_ms=8.5,
            cog_mode="AVOID",
        )
        self.assertEqual(image.shape, (720, 1840, 3))

    def test_cog_panel_off_mode_renders_placeholder(self) -> None:
        image = GraphVisualizer(self._graph()).render(cog_mode="OFF")
        self.assertEqual(image.shape, (720, 1840, 3))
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
