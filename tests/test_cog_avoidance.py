import unittest

from ttbot.paths import MODELS
from pathlib import Path

import networkx as nx
import numpy as np

from ttbot.navigation.cog_avoidance import CogAvoider, info_bubble_zone
from ttbot.perception.cog_tracker import is_edge_indicator
from ttbot.navigation.gap_planner import GapPlanner, SteeringContext
from ttbot.navigation.navigation import ControlCommand, PathFollower
from ttbot.mission.street_runtime import apply_heading_bias
from ttbot.dashboard import navigation_visualizer as viz
from ttbot.dashboard.navigation_visualizer import GraphVisualizer


def plain_context(route_heading_error: float) -> SteeringContext:
    """Pose-only context: a route pull with no corridor/door geometry."""
    return SteeringContext(
        position=(0.0, 0.0),
        heading=0.0,
        route_heading_error=route_heading_error,
        walkable=(),
    )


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
        # The chosen gap sits decisively outside the point-blank wedge.
        self.assertGreater(abs(first.heading_bias), 20.0)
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

    def test_response_is_immediate_and_releases_cleanly(self) -> None:
        # No smoothing/engage-threshold lag anymore: a threatening tag
        # steers on its first frame; flicker-bridging is the ghost layer's
        # job (opt-in) and gap commitment keeps the maneuver side stable.
        avoider = CogAvoider(ghost_memory=True)
        first = avoider.update([tag(0.85, 0.07)], FRAME, now=0.0)
        self.assertTrue(first.engaged)
        self.assertGreater(first.heading_bias, 0.0)
        # Dropout: the ghost keeps steering engaged...
        gone = avoider.update([], FRAME, now=0.1)
        self.assertTrue(gone.engaged)
        self.assertGreater(gone.heading_bias, 0.0)
        # ... and after the ghost expires the bias is exactly zero.
        cleared = avoider.update(
            [], FRAME, now=0.1 + avoider.ghost_lifetime_seconds + 0.05
        )
        self.assertFalse(cleared.engaged)
        self.assertEqual(cleared.heading_bias, 0.0)

    def test_left_swarm_steers_right_and_central_pair_blocks(self) -> None:
        # A swarm of close tags on the left paints one merged wedge: the
        # planner steers right of it, forward stays allowed (none of them
        # is in the blocking lane).
        swarm = [tag(0.10 + 0.01 * index, 0.07) for index in range(8)]
        state = steady(CogAvoider(), swarm)
        self.assertFalse(state.blocked)
        self.assertTrue(state.forward_allowed)
        self.assertLess(state.heading_bias, 0.0)

        # Huge central tags: dead ahead is veto-painted, forward blocked.
        blocked = steady(CogAvoider(), [tag(0.5, 0.3), tag(0.55, 0.25)])
        self.assertTrue(blocked.blocked)
        self.assertFalse(blocked.forward_allowed)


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
        # widened blocking lane (0.18 -> 0.32 at full proximity): its veto
        # wedge covers dead ahead, so forward stops and the turn goes away.
        state = CogAvoider().update([tag(0.8, 0.09)], FRAME)
        self.assertTrue(state.blocked)
        self.assertFalse(state.forward_allowed)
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

    def test_rotation_geometrically_escapes_the_block(self) -> None:
        # The old escape-margin machinery is replaced by geometry: as the
        # toon rotates away, the cog slides across the screen, its veto
        # wedge slides off dead-ahead, and forward returns — while the
        # committed gap keeps the turn on the same side throughout.
        avoider = CogAvoider()
        first = avoider.update([tag(0.42, 0.09)], FRAME, now=0.00)
        self.assertTrue(first.blocked)
        self.assertFalse(first.forward_allowed)
        self.assertLess(first.heading_bias, 0.0)  # cog slightly left: go right
        mid = avoider.update([tag(0.30, 0.09)], FRAME, now=0.05)
        self.assertTrue(mid.blocked)
        self.assertLess(mid.heading_bias, 0.0)
        more = avoider.update([tag(0.18, 0.09)], FRAME, now=0.10)
        self.assertTrue(more.blocked)
        # Facing clears the blocking wedge: forward returns and the arc
        # continues on the same side (no flip, no re-block).
        escaped = avoider.update([tag(0.05, 0.09)], FRAME, now=0.15)
        self.assertFalse(escaped.blocked)
        self.assertTrue(escaped.forward_allowed)
        self.assertLessEqual(escaped.heading_bias, 0.0)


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


class GapSteeringMergeTests(unittest.TestCase):
    """The merged keys must never steer INTO a threat wedge (FM-4).

    Recordings 20260722-034922 / 20260722-025914: as the toon turned away
    from a cog, the growing route heading error overpowered the clamped
    avoidance bias in the additive merge and REVERSED the turn — steering
    the toon back into the cog. With the gap planner this is structural:
    the bias is defined as ``target - route_error``, so the merged error IS
    the chosen bearing, gaps requiring a sweep through the wedge pay a
    crossing penalty, and blocking wedges veto the forward key while they
    cover dead ahead. These tests feed the SAME route error to the planner
    (via context) and to the merge, as the live seam does.
    """

    def setUp(self) -> None:
        self.follower = PathFollower(((0.0, 0.0), (100.0, 0.0)))

    def merged_for(self, detections, route_error, avoider=None):
        avoider = avoider or CogAvoider()
        state = avoider.update(
            detections, FRAME, now=0.0, context=plain_context(route_error)
        )
        return state, apply_heading_bias(
            self.follower, route_command(route_error), state
        )

    def test_route_error_cannot_flip_turn_toward_left_threat(self) -> None:
        # Cog on the LEFT: the near-side gap is on the right. A route error
        # pulling LEFT (toward/through the wedge) must not produce the left
        # key — the sweep penalty keeps the right gap chosen (the recorded
        # fatal reversal, now decided by scoring instead of a key veto).
        for route_error in (10.0, 40.0, 60.0):
            state, merged = self.merged_for([tag(0.15, 0.07)], route_error)
            self.assertFalse(state.blocked)
            self.assertLess(state.heading_bias, 0.0)
            self.assertFalse(
                merged.left, f"turned toward the threat at err={route_error}"
            )
            self.assertTrue(
                merged.right, f"away-turn dropped at err={route_error}"
            )

    def test_route_error_cannot_flip_turn_toward_right_threat(self) -> None:
        for route_error in (-10.0, -40.0, -60.0):
            state, merged = self.merged_for([tag(0.85, 0.07)], route_error)
            self.assertGreater(state.heading_bias, 0.0)
            self.assertFalse(
                merged.right, f"turned toward the threat at err={route_error}"
            )
            self.assertTrue(
                merged.left, f"away-turn dropped at err={route_error}"
            )

    def test_merged_error_is_exactly_the_planner_target(self) -> None:
        # bias := target - route  =>  route + bias == target: the merge
        # reconstructs the chosen bearing with no residual route tug.
        for route_error in (-30.0, 0.0, 25.0):
            state, merged = self.merged_for([tag(0.5, 0.09)], route_error)
            self.assertAlmostEqual(
                merged.heading_error, route_error + state.heading_bias
            )
            gaps = state.gaps
            self.assertTrue(
                any(low <= merged.heading_error <= high for low, high in gaps)
            )

    def test_no_gap_always_emits_exactly_one_turn_key(self) -> None:
        # Full-span coverage: no admissible gap, so the state holds a pure
        # rotation — never a key-free tick, no route error can zero it.
        avoider = CogAvoider(planner=GapPlanner(span_degrees=40.0))
        wall = [tag(0.3, 0.12), tag(0.5, 0.12), tag(0.7, 0.12)]
        for route_error in (0.0, 44.0, -44.0):
            state = avoider.update(
                wall, FRAME, now=0.0, context=plain_context(route_error)
            )
            self.assertTrue(state.blocked)
            self.assertTrue(state.hold_turn)
            self.assertIn(state.away_direction, (-1.0, 1.0))
            merged = apply_heading_bias(
                self.follower, route_command(route_error), state
            )
            self.assertFalse(merged.forward)
            self.assertTrue(
                merged.left != merged.right,
                f"not exactly one turn key at err={route_error}",
            )

    def test_suppressed_follower_turn_does_not_suppress_avoidance(self) -> None:
        # The cruise progress gate can suppress a follower's turn keys
        # (left=right=False) while a small heading error remains. apply_
        # heading_bias must still re-derive the keys from the avoidance bias,
        # so a gated follower tick can never swallow an avoidance turn.
        from ttbot.navigation.cog_avoidance import AvoidanceState

        suppressed = ControlCommand(
            forward=True,
            left=False,
            right=False,
            arrived=False,
            heading_error=0.0,  # gate zeroed the turn keys
            lookahead_point=(0.0, 0.0),
            distance_to_target=50.0,
            segment_index=0,
        )
        avoidance = AvoidanceState(
            heading_bias=30.0,  # positive => steer left
            forward_allowed=True,
            engaged=True,
            blocked=False,
            total_threat=1.0,
            raw_bias=30.0,
            threats=(),
        )
        merged = apply_heading_bias(self.follower, suppressed, avoidance)
        self.assertTrue(merged.left)
        self.assertFalse(merged.right)
        self.assertAlmostEqual(merged.heading_error, 30.0)

    def test_ghost_block_turns_away_with_remembered_geometry(self) -> None:
        # A blocking detection that vanishes latches a blocking ghost; the
        # ghost's remembered wedge still vetoes forward and steers away.
        avoider = CogAvoider(ghost_memory=True)
        avoider.update([tag(0.42, 0.09)], FRAME, now=0.0)
        ghosted = avoider.update([], FRAME, now=0.1)
        self.assertTrue(ghosted.blocked)
        self.assertTrue(any(t.ghost and t.blocking for t in ghosted.threats))
        self.assertLess(ghosted.heading_bias, 0.0)  # cog left of centre
        merged = apply_heading_bias(
            self.follower, route_command(0.0), ghosted
        )
        self.assertFalse(merged.forward)
        self.assertTrue(merged.right)
        self.assertFalse(merged.left)

    def test_blind_spot_ghost_block_turns_away(self) -> None:
        # The info-bubble blind-spot escalation: a closing cog vanishing
        # into the zone blocks forward AND commands a turn away from the
        # zone's geometry (zone centre is right of screen centre -> left).
        avoider = CogAvoider(ghost_memory=True)
        now = 0.0
        for box in BlindSpotTests.growing_boxes():
            avoider.update([box_tag(box)], FRAME, now=now)
            now += 0.1
        state = avoider.update([], FRAME, now=now)
        self.assertTrue(state.blocked)
        self.assertEqual(state.away_direction, 1.0)
        merged = apply_heading_bias(
            self.follower, route_command(0.0), state
        )
        self.assertFalse(merged.forward)
        self.assertTrue(merged.left)
        self.assertFalse(merged.right)


class GhostThreatTests(unittest.TestCase):
    """Detection memory: decaying ghosts, block latch, supersede."""

    # A solid non-blocking tag: threat ~0.30 (>= the proximity-relaxed ghost
    # threshold), height 0.058 below block_height_fraction so it can never
    # block. (Heights sit above the calibrated 0.045 no-steering cutoff.)
    STRONG = tag(0.3, 0.058)
    # A weak tag below the 0.045 cutoff: zero threat, no memory ever.
    WEAK = tag(0.25, 0.03)

    def test_qualifying_dropout_leaves_decaying_ghost(self) -> None:
        avoider = CogAvoider(ghost_memory=True)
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
        avoider = CogAvoider(ghost_memory=True)
        for step in range(10):
            state = avoider.update([self.STRONG], FRAME, now=step * 0.05)
        self.assertTrue(state.engaged)
        dropped = avoider.update([], FRAME, now=0.55)
        self.assertTrue(dropped.engaged)
        self.assertLess(dropped.heading_bias, 0.0)

    def test_weak_dropout_leaves_no_ghost(self) -> None:
        avoider = CogAvoider(ghost_memory=True)
        for step in range(5):
            avoider.update([self.WEAK], FRAME, now=step * 0.05)
        vanished = avoider.update([], FRAME, now=0.3)
        self.assertEqual(vanished.threats, ())

    def test_blocking_ghost_latches_forward_block_until_expiry(self) -> None:
        avoider = CogAvoider(ghost_memory=True)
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
        avoider = CogAvoider(ghost_memory=True)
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
        avoider = CogAvoider(ghost_memory=True)
        close_weak = tag(0.10, 0.062)  # offset -0.40, threat ~0.25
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
        # A FAR tag below the calibrated 0.045 cutoff scores zero threat,
        # so it can never qualify for memory — it vanishes without a ghost.
        avoider = CogAvoider(ghost_memory=True)
        far_weak = tag(0.6, 0.0405)  # below the cutoff: threat 0
        state = None
        for step in range(5):
            state = avoider.update([far_weak], FRAME, now=step * 0.05)
        self.assertLess(state.threats[0].threat, avoider.ghost_threat_threshold)
        vanished = avoider.update([], FRAME, now=0.3)
        self.assertEqual(vanished.threats, ())

    def test_fresh_detection_supersedes_ghost(self) -> None:
        avoider = CogAvoider(ghost_memory=True)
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


class GhostMemoryDefaultOffTests(unittest.TestCase):
    """Pins the opt-in default (2026-07-24): ghosts off unless requested."""

    STRONG = tag(0.3, 0.058)  # would leave an ordinary ghost if enabled
    BLOCKER = tag(0.42, 0.09)  # would leave a blocking ghost if enabled

    def test_default_drops_vanished_strong_detection_with_no_ghost(self) -> None:
        avoider = CogAvoider()
        self.assertFalse(avoider.ghost_memory)
        for step in range(5):
            avoider.update([self.STRONG], FRAME, now=step * 0.05)
        vanished = avoider.update([], FRAME, now=0.3)
        self.assertEqual(vanished.threats, ())
        self.assertEqual(vanished.total_threat, 0.0)

    def test_default_releases_forward_block_immediately_on_dropout(self) -> None:
        avoider = CogAvoider()
        state = avoider.update([self.BLOCKER], FRAME, now=0.0)
        self.assertTrue(state.blocked)
        self.assertFalse(state.forward_allowed)
        # A single-frame dropout releases the block immediately: no ghost
        # latches it, unlike the ghost_memory=True case (see GhostThreatTests
        # test_blocking_ghost_latches_forward_block_until_expiry).
        released = avoider.update([], FRAME, now=0.1)
        self.assertFalse(released.blocked)
        self.assertTrue(released.forward_allowed)
        self.assertEqual(released.threats, ())

    def test_explicit_ghost_memory_true_still_latches(self) -> None:
        avoider = CogAvoider(ghost_memory=True)
        self.assertTrue(avoider.ghost_memory)
        state = avoider.update([self.BLOCKER], FRAME, now=0.0)
        self.assertTrue(state.blocked)
        held = avoider.update([], FRAME, now=0.1)
        self.assertTrue(held.blocked)
        self.assertFalse(held.forward_allowed)
        self.assertTrue(any(t.ghost and t.blocking for t in held.threats))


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
        avoider = CogAvoider(ghost_memory=True)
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
        avoider = CogAvoider(ghost_memory=True)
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
        avoider = CogAvoider(ghost_memory=True)
        now = 0.0
        # Same zone-overlapping tag but RECEDING (height shrinking): a
        # normal ghost at its own box, no forward block, ordinary lifetime.
        # Heights stay below the 36 px block threshold so the live tag never
        # latches the (proximity-widened) forward block on its own.
        cx = 560.0
        for height in (35.8, 34.8, 33.8):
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
        avoider = CogAvoider(ghost_memory=True)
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
        avoider = CogAvoider(ghost_memory=True)
        for step in range(5):
            avoider.update([tag(0.3, 0.058)], FRAME, now=step * 0.05)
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

    def test_cog_panel_renders_the_gap_strip(self) -> None:
        # A close cog paints a wedge: the strip must show both free (green)
        # and blocked (red) bearings in the planner's exact strip colors.
        state = steady(CogAvoider(), [tag(0.5, 0.09)])
        self.assertTrue(state.gaps)
        frame = np.full((600, 800, 3), 40, np.uint8)
        image = GraphVisualizer(self._graph()).render(
            cog_frame=frame,
            cog_state=state,
            cog_inference_ms=8.5,
            cog_mode="AVOID",
        )
        self.assertTrue(np.all(image == (72, 168, 72), axis=2).any())
        self.assertTrue(np.all(image == (48, 48, 168), axis=2).any())

    def test_cog_panel_renders_legacy_states_without_gap_data(self) -> None:
        # Hand-built / recorded pre-planner states carry no gaps: the strip
        # is skipped and the panel still renders.
        from ttbot.navigation.cog_avoidance import AvoidanceState

        legacy = AvoidanceState(
            heading_bias=-12.0,
            forward_allowed=True,
            engaged=True,
            blocked=False,
            total_threat=0.4,
            raw_bias=-12.0,
            threats=(),
        )
        frame = np.full((600, 800, 3), 40, np.uint8)
        image = GraphVisualizer(self._graph()).render(
            cog_frame=frame,
            cog_state=legacy,
            cog_inference_ms=8.5,
            cog_mode="AVOID",
        )
        self.assertEqual(image.shape, (720, 1840, 3))

    def test_cog_panel_off_mode_renders_placeholder(self) -> None:
        image = GraphVisualizer(self._graph()).render(cog_mode="OFF")
        self.assertEqual(image.shape, (720, 1840, 3))
        panel = image[38:, 1120:]
        self.assertGreater(int(panel.max()), int(panel.min()))

    def test_the_thumbnail_labels_a_classified_cog_by_name(self) -> None:
        """A named detection must be readable ON the box, not just in the log."""
        from dataclasses import replace as _replace

        base = steady(CogAvoider(), [tag(0.5, 0.07)])
        threat = base.threats[0]
        frame = np.full((600, 800, 3), 40, np.uint8)
        visualizer = GraphVisualizer(self._graph())

        def render(**identity):
            return visualizer.render(
                cog_frame=frame,
                cog_state=_replace(base, threats=(_replace(threat, **identity),)),
                cog_mode="AVOID",
            )

        labelled = render(name="Flunky", level=3)
        anonymous = render(name=None, level=None)
        # The identity text is extra ink inside the cog panel, nowhere else.
        panel = slice(1120, 1840 - viz.COG_LOG_WIDTH)
        self.assertGreater(
            int((labelled[38:, panel] != anonymous[38:, panel]).sum()), 0
        )
        self.assertEqual(viz.cog_identity_label(_replace(threat, name="Flunky",
                                                         level=3)), "Flunky L3?")
        self.assertIsNone(viz.cog_identity_label(threat))

    def test_identity_labels_read_recorded_threat_dicts_too(self) -> None:
        """replay_recording passes the telemetry dict straight to the labeller."""
        self.assertEqual(
            viz.cog_identity_label({"name": "Yesman", "level": 2}), "Yesman L2?"
        )
        self.assertEqual(viz.cog_identity_label({"name": "Yesman"}), "Yesman")
        # Pre-classification recordings carry neither key.
        self.assertIsNone(viz.cog_identity_label({"box": [0, 0, 1, 1]}))
        self.assertIsNone(viz.cog_identity_label({"name": None, "level": None}))


class CogLogPanelTests(unittest.TestCase):
    """The rightmost column: the last cogs seen and how they were classified."""

    @staticmethod
    def _sightings(*names):
        from ttbot.perception.cog_identity_log import CogSighting

        return tuple(
            CogSighting(
                track_id=index,
                name=name,
                dept="s",
                level=3 if name else None,
                score=0.71 if name else 0.48,
                margin=0.09 if name else 0.01,
                first_seen=100.0,
                last_seen=110.0 - index,
                frames=12,
                reads=2,
                height_fraction=0.058,
                live=index == 0,
            )
            for index, name in enumerate(names)
        )

    def _log_column(self, image):
        return image[38:, 1840 - viz.COG_LOG_WIDTH :]

    def test_the_column_is_drawn_and_names_the_cogs(self) -> None:
        graph = CogPanelRenderTests._graph()
        empty = GraphVisualizer(graph).render(cog_mode="OFF")
        filled = GraphVisualizer(graph).render(
            cog_mode="OFF",
            cog_sightings=self._sightings("Flunky", None, "Yesman"),
        )
        self.assertGreater(
            int((self._log_column(filled) != self._log_column(empty)).sum()), 0
        )

    def test_it_holds_at_most_five_rows(self) -> None:
        image = GraphVisualizer(CogPanelRenderTests._graph()).render(
            cog_mode="AVOID",
            cog_sightings=self._sightings(*["Flunky"] * 5),
        )
        # Five entries must fit inside the column's height, not run off it.
        column = self._log_column(image)
        self.assertGreater(int(column.max()), int(column.min()))

    def test_the_battle_panel_leaves_the_column_alone(self) -> None:
        """Mid-fight the log is the most useful thing on screen; keep it."""
        image = GraphVisualizer(CogPanelRenderTests._graph()).render(
            battle_active=True,
            battle_summary="outcome=exited | rounds=2",
            cog_sightings=self._sightings("Flunky"),
        )
        self.assertEqual(image.shape, (720, 1840, 3))
        self.assertGreater(int(self._log_column(image).max()), 0)

    def test_it_says_so_when_classification_is_off(self) -> None:
        image = GraphVisualizer(CogPanelRenderTests._graph()).render(
            cog_mode="AVOID", cog_sightings=(), cog_classify_enabled=False
        )
        self.assertGreater(int(self._log_column(image).max()), 0)


def _tracker_runtime_available() -> bool:
    if not (MODELS / "nametag_yolo26n_ttc.onnx").exists():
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
        from ttbot.perception.cog_tracker import CogTracker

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


class _Ident:
    """Duck-typed classifier identity (name/level) for homing tests."""

    def __init__(self, name=None, level=None):
        self.name = name
        self.level = level


class HomingTests(unittest.TestCase):
    def _lock(self, avoider, detections, frames, **kwargs):
        state = None
        for index in range(frames):
            state = avoider.update(detections, FRAME, now=index * 0.1, **kwargs)
        return state

    def test_off_by_default_and_additive_fields_default_compatible(self) -> None:
        # A plain avoider never homes; the new state fields default cleanly.
        state = steady(CogAvoider(), [tag(0.85, 0.07)])
        self.assertFalse(state.homing_locked)
        self.assertIsNone(state.homing_target_bearing)
        # Hand-built AvoidanceState (tooling/tests) still constructs without
        # the homing fields.
        from ttbot.navigation.cog_avoidance import AvoidanceState

        bare = AvoidanceState(
            heading_bias=0.0,
            forward_allowed=True,
            engaged=False,
            blocked=False,
            total_threat=0.0,
            raw_bias=0.0,
            threats=(),
        )
        self.assertFalse(bare.homing_locked)
        self.assertIsNone(bare.homing_target_bearing)

    def test_any_locks_after_n_frames_and_pulls_toward_target(self) -> None:
        avoider = CogAvoider(home_lock_frames=3)
        avoider.set_home_target("any")
        cog = [tag(0.85, 0.07)]  # right of center
        # Before N agreeing frames: not locked, avoiding (steer left, away).
        first = avoider.update(cog, FRAME, now=0.0)
        self.assertFalse(first.homing_locked)
        self.assertGreater(first.heading_bias, 0.0)
        avoider.update(cog, FRAME, now=0.1)
        locked = avoider.update(cog, FRAME, now=0.2)
        self.assertTrue(locked.homing_locked)
        # Now the pull is the cog's bearing (right => negative), so we steer
        # INTO it: bias flips negative.
        self.assertLess(locked.heading_bias, 0.0)
        self.assertLess(locked.homing_target_bearing, 0.0)

    def test_unlocks_after_m_missing_frames(self) -> None:
        avoider = CogAvoider(home_lock_frames=2, home_unlock_frames=3)
        cog = [tag(0.85, 0.07)]
        avoider.set_home_target("any")
        self._lock(avoider, cog, 3)
        self.assertTrue(avoider._home_lock_id is not None)
        # Two missing frames: still locked (bridging flicker).
        avoider.update([], FRAME, now=1.0)
        avoider.update([], FRAME, now=1.1)
        self.assertIsNotNone(avoider._home_lock_id)
        # Third missing frame: unlock.
        state = avoider.update([], FRAME, now=1.2)
        self.assertIsNone(avoider._home_lock_id)
        self.assertFalse(state.homing_locked)

    def test_named_target_selected_over_other_cog(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Flunky")
        detections = [tag(0.2, 0.07), tag(0.8, 0.07)]  # left, right
        identities = [_Ident("Flunky"), _Ident("Cold Caller")]
        state = self._lock(avoider, detections, 3, identities=identities)
        self.assertTrue(state.homing_locked)
        # Flunky is on the LEFT (negative offset => positive bearing), so the
        # pull and bias steer left toward it.
        self.assertGreater(state.homing_target_bearing, 0.0)
        self.assertGreater(state.heading_bias, 0.0)

    def test_named_spec_ignores_unmatching_detection(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Flunky")
        detections = [tag(0.85, 0.07)]
        identities = [_Ident("Cold Caller")]  # never matches Flunky
        state = self._lock(avoider, detections, 6, identities=identities)
        self.assertFalse(state.homing_locked)
        self.assertIsNone(avoider._home_lock_id)

    def test_min_level_gate_rejects_low_level(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any", min_level=5)
        detections = [tag(0.85, 0.07)]
        low = self._lock(avoider, detections, 5, identities=[_Ident("Flunky", 3)])
        self.assertFalse(low.homing_locked)
        avoider.set_home_target("any", min_level=5)  # reset lock/state
        high = self._lock(avoider, detections, 3, identities=[_Ident("Flunky", 6)])
        self.assertTrue(high.homing_locked)

    def test_min_level_gate_accepts_an_UNREAD_level(self) -> None:
        # FM-14: the level digits sit at the classifier's noise floor, so
        # requiring a positive read meant a level-gated hunt never locked onto
        # anything. An unread level is a maybe, not a no.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any", min_level=5)
        state = self._lock(
            avoider, [tag(0.85, 0.07)], 3, identities=[_Ident("Flunky", None)]
        )
        self.assertTrue(state.homing_locked)

    def test_confirmed_level_outranks_an_unread_one(self) -> None:
        # Both match leniently; the one that actually READ a passing level is
        # the better bet even though it is the smaller (further) tag.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any", min_level=5)
        detections = [tag(0.2, 0.05), tag(0.8, 0.09)]   # left far, right near
        identities = [_Ident("Flunky", 6), _Ident("Flunky", None)]
        state = self._lock(avoider, detections, 3, identities=identities)
        self.assertTrue(state.homing_locked)
        # The confirmed cog is on the LEFT => positive bearing.
        self.assertGreater(state.homing_target_bearing, 0.0)

    def test_a_read_level_below_the_floor_still_rejects(self) -> None:
        # Leniency is only about the UNREAD case; a confident low read is a no.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any", min_level=5)
        state = self._lock(
            avoider, [tag(0.85, 0.07)], 5, identities=[_Ident("Flunky", 2)]
        )
        self.assertFalse(state.homing_locked)

    def test_a_late_level_read_below_the_floor_releases_the_lock(self) -> None:
        # FM-18, the live bug: the level pass needs a ~30 px tag, so a cog
        # locked at distance with level=None routinely resolves to a real level
        # only as the toon closes on it. Re-checking the spec against the
        # LOCKED track is what turns that read into a course change instead of
        # a fight the hunt did not want.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any", min_level=3)
        cog = [tag(0.85, 0.07)]
        locked = self._lock(avoider, cog, 3, identities=[_Ident("Flunky", None)])
        self.assertTrue(locked.homing_locked)
        # The classifier finally reads the level: it is a 2.
        released = avoider.update(
            cog, FRAME, now=1.0, identities=[_Ident("Flunky", 2)]
        )
        self.assertFalse(released.homing_locked)
        self.assertIsNone(avoider._home_lock_id)
        # And it does not come straight back: the contradicted track's
        # agreement streak restarted from zero and can never satisfy the spec.
        for index in range(6):
            state = avoider.update(
                cog, FRAME, now=1.1 + index * 0.1, identities=[_Ident("Flunky", 2)]
            )
            self.assertFalse(state.homing_locked)
        # Released means avoided again, not merely un-pulled.
        self.assertGreater(state.heading_bias, 0.0)

    def test_a_late_name_read_outside_the_allow_list_releases_the_lock(self) -> None:
        # Same rule for the name half of the spec: a department hunt that
        # locked on an unclassified tag lets go once the tag is read as a cog
        # the allow-list does not contain.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Lawbot", names=["Bloodsucker", "Big Wig"])
        cog = [tag(0.85, 0.07)]
        locked = self._lock(avoider, cog, 3, identities=[_Ident("Bloodsucker")])
        self.assertTrue(locked.homing_locked)
        released = avoider.update(
            cog, FRAME, now=1.0, identities=[_Ident("Cold Caller")]
        )
        self.assertFalse(released.homing_locked)

    def test_the_lock_survives_a_read_that_only_fails_to_confirm(self) -> None:
        # Leniency is unchanged in the other direction: an identity that goes
        # BACK to unread (or never had a level) contradicts nothing, so a
        # locked target is not thrown away over it -- that would be FM-14 again.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any", min_level=3)
        cog = [tag(0.85, 0.07)]
        self._lock(avoider, cog, 3, identities=[_Ident("Flunky", 6)])
        still = avoider.update(cog, FRAME, now=1.0, identities=[_Ident("Flunky", None)])
        self.assertTrue(still.homing_locked)

    def test_a_contradicted_lock_hands_over_to_a_matching_cog(self) -> None:
        # Two cogs, both locked-on-able while unread; the one we locked reads
        # as a 2 and the other as a 6 -- the hunt must transfer, not stall.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any", min_level=3)
        detections = [tag(0.85, 0.07), tag(0.15, 0.07)]  # right (near), left
        unread = [_Ident("Flunky", None), _Ident("Flunky", None)]
        locked = self._lock(avoider, detections, 3, identities=unread)
        self.assertTrue(locked.homing_locked)
        self.assertLess(locked.homing_target_bearing, 0.0)  # the right-hand cog
        read = [_Ident("Flunky", 2), _Ident("Flunky", 6)]
        state = None
        for index in range(3):
            state = avoider.update(
                detections, FRAME, now=1.0 + index * 0.1, identities=read
            )
        self.assertTrue(state.homing_locked)
        self.assertGreater(state.homing_target_bearing, 0.0)  # the left one now

    def test_names_allow_list_matches_any_member(self) -> None:
        # A department spec: the label is "Lawbot", which no nametag ever says.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Lawbot", names=["Bloodsucker", "Big Wig"])
        state = self._lock(
            avoider, [tag(0.85, 0.07)], 3, identities=[_Ident("Big Wig")]
        )
        self.assertTrue(state.homing_locked)

    def test_names_allow_list_rejects_a_non_member(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Lawbot", names=["Bloodsucker", "Big Wig"])
        state = self._lock(
            avoider, [tag(0.85, 0.07)], 6, identities=[_Ident("Cold Caller")]
        )
        self.assertFalse(state.homing_locked)
        self.assertIsNone(avoider._home_lock_id)

    def test_allow_list_picks_its_member_over_a_stranger(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Lawbot", names=list(("Bloodsucker", "Big Wig")))
        detections = [tag(0.2, 0.07), tag(0.8, 0.07)]   # left, right
        identities = [_Ident("Bloodsucker"), _Ident("Cold Caller")]
        state = self._lock(avoider, detections, 3, identities=identities)
        self.assertTrue(state.homing_locked)
        self.assertGreater(state.homing_target_bearing, 0.0)  # left one

    def test_any_needs_no_identities_at_all(self) -> None:
        # The "any" sentinel must not depend on classification -- that is the
        # whole point of routing a generic hunt through it.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any")
        state = self._lock(avoider, [tag(0.85, 0.07)], 3)
        self.assertTrue(state.homing_locked)

    def test_names_only_arms_without_a_label(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target(None, names=["Bloodsucker"])
        self.assertTrue(avoider.homing)
        state = self._lock(
            avoider, [tag(0.85, 0.07)], 3, identities=[_Ident("Bloodsucker")]
        )
        self.assertTrue(state.homing_locked)

    def test_none_with_no_names_still_disarms(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any")
        avoider.set_home_target(None)
        self.assertFalse(avoider.homing)

    def test_an_empty_label_arms_any_rather_than_nothing(self) -> None:
        # A blank --home-cog must not build a match set of one empty string,
        # which no detection could ever satisfy.
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("  ")
        self.assertTrue(avoider.homing)
        self.assertTrue(self._lock(avoider, [tag(0.85, 0.07)], 3).homing_locked)

    def test_rearming_replaces_the_allow_list(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Lawbot", names=["Bloodsucker"])
        avoider.set_home_target("Flunky")
        state = self._lock(
            avoider, [tag(0.85, 0.07)], 6, identities=[_Ident("Bloodsucker")]
        )
        self.assertFalse(state.homing_locked)

    def test_forward_veto_relaxed_only_for_locked_target(self) -> None:
        # A close central cog normally blocks forward; homing INTO it must
        # release forward so the toon walks in.
        baseline = CogAvoider().update([tag(0.5, 0.09)], FRAME)
        self.assertFalse(baseline.forward_allowed)
        avoider = CogAvoider(home_lock_frames=1)
        avoider.set_home_target("any")
        state = self._lock(avoider, [tag(0.5, 0.09)], 2)
        self.assertTrue(state.homing_locked)
        self.assertTrue(state.forward_allowed)

    def test_non_target_cog_still_avoided_while_homing(self) -> None:
        # Home a Flunky far on the left; a Cold Caller close and central is
        # NOT the target, so it must still block forward (not walked into).
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("Flunky")
        detections = [tag(0.15, 0.05), tag(0.5, 0.09)]
        identities = [_Ident("Flunky"), _Ident("Cold Caller")]
        state = self._lock(avoider, detections, 4, identities=identities)
        self.assertTrue(state.homing_locked)
        # The central Cold Caller is a blocking non-target: forward stays
        # vetoed even though we are homing.
        self.assertFalse(state.forward_allowed)

    def test_clear_home_target_resumes_plain_avoidance(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any")
        cog = [tag(0.85, 0.07)]
        locked = self._lock(avoider, cog, 3)
        self.assertTrue(locked.homing_locked)
        avoider.clear_home_target()
        resumed = avoider.update(cog, FRAME, now=1.0)
        self.assertFalse(resumed.homing_locked)
        self.assertGreater(resumed.heading_bias, 0.0)  # avoiding again

    def test_reset_clears_lock_but_keeps_spec(self) -> None:
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target("any")
        self._lock(avoider, [tag(0.85, 0.07)], 3)
        self.assertIsNotNone(avoider._home_lock_id)
        avoider.reset()
        self.assertIsNone(avoider._home_lock_id)
        self.assertTrue(avoider.homing)  # spec survived


if __name__ == "__main__":
    unittest.main()
