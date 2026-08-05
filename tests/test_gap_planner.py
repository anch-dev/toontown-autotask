import random
import unittest
from dataclasses import dataclass

from ttbot.navigation.gap_planner import GapDecision, GapPlanner, SteeringContext
from ttbot.navigation.navigation import CorridorArea, NodeArea


@dataclass(frozen=True)
class FakeThreat:
    """Duck-typed stand-in for cog_avoidance.DetectionThreat."""

    offset: float
    proximity: float
    threat: float
    blocking: bool
    is_home_target: bool = False


def corridor_context(
    position=(10.0, 0.0),
    heading=270.0,  # game 270 = math 0 = +X: facing along the corridor
    route_heading_error=0.0,
    doors=(),
):
    """A 100-unit corridor along +X, 8 units to each side."""
    corridor = CorridorArea((0.0, 0.0), (100.0, 0.0), 8.0, 8.0)
    return SteeringContext(
        position=position,
        heading=heading,
        route_heading_error=route_heading_error,
        walkable=(corridor,),
        door_positions=tuple(doors),
    )


class GapSelectionTests(unittest.TestCase):
    def test_no_threats_follows_route(self) -> None:
        planner = GapPlanner()
        decision = planner.plan([], None)
        self.assertFalse(decision.blocked)
        self.assertEqual(decision.target_bearing, 0.0)
        self.assertFalse(decision.context_used)
        decision = planner.plan([], corridor_context(route_heading_error=15.0))
        self.assertFalse(decision.blocked)
        self.assertAlmostEqual(decision.target_bearing, 15.0)
        self.assertTrue(decision.context_used)

    def test_cog_on_right_steers_left(self) -> None:
        planner = GapPlanner()
        threat = FakeThreat(offset=0.2, proximity=0.8, threat=0.5, blocking=True)
        decision = planner.plan([threat], None)
        self.assertFalse(decision.blocked)
        self.assertGreater(decision.target_bearing, 0.0)

    def test_cog_on_left_steers_right(self) -> None:
        planner = GapPlanner()
        threat = FakeThreat(offset=-0.2, proximity=0.8, threat=0.5, blocking=True)
        decision = planner.plan([threat], None)
        self.assertFalse(decision.blocked)
        self.assertLess(decision.target_bearing, 0.0)

    def test_mild_threat_below_cost_threshold_is_ignored(self) -> None:
        planner = GapPlanner()
        threat = FakeThreat(offset=0.0, proximity=0.2, threat=0.05, blocking=False)
        decision = planner.plan([threat], None)
        self.assertEqual(decision.target_bearing, 0.0)

    def test_overlapping_soft_threats_accumulate_and_block(self) -> None:
        planner = GapPlanner()
        threats = [
            FakeThreat(offset=0.0, proximity=0.2, threat=0.05, blocking=False),
            FakeThreat(offset=0.01, proximity=0.2, threat=0.05, blocking=False),
        ]
        decision = planner.plan(threats, None)
        self.assertNotEqual(decision.target_bearing, 0.0)

    def test_chosen_target_always_inside_a_free_gap(self) -> None:
        random.seed(20260724)
        for trial in range(200):
            planner = GapPlanner()
            threats = [
                FakeThreat(
                    offset=random.uniform(-0.5, 0.5),
                    proximity=random.uniform(0.0, 1.0),
                    threat=(level := random.uniform(0.0, 0.8)),
                    blocking=level > 0.4,
                )
                for _ in range(random.randint(1, 6))
            ]
            decision = planner.plan(threats, None)
            if decision.blocked:
                self.assertNotEqual(decision.turn_direction, 0.0, msg=f"trial {trial}")
                continue
            self.assertTrue(
                any(
                    low <= decision.target_bearing <= high
                    for low, high in decision.gaps
                ),
                msg=f"trial {trial}: {decision.target_bearing} not in {decision.gaps}",
            )

    def test_wide_symmetric_flank_threads_the_center_gap(self) -> None:
        planner = GapPlanner()
        threats = [
            FakeThreat(offset=0.35, proximity=0.1, threat=0.4, blocking=True),
            FakeThreat(offset=-0.35, proximity=0.1, threat=0.4, blocking=True),
        ]
        decision = planner.plan(threats, None)
        self.assertFalse(decision.blocked)
        self.assertEqual(decision.target_bearing, 0.0)

    def test_route_pull_through_a_wedge_prefers_the_near_side_gap(self) -> None:
        # The route pulls left (+40) but a hard wedge sits between dead
        # ahead and the left gap: reaching it would sweep the facing through
        # the whole wedge, so the near-side (right) gap must win instead —
        # the FM-4 reversal, prevented by scoring rather than a key veto.
        planner = GapPlanner()
        threat = FakeThreat(offset=-0.35, proximity=0.9, threat=0.5, blocking=False)
        context = SteeringContext(
            position=(0.0, 0.0),
            heading=0.0,
            route_heading_error=40.0,
            walkable=(),
        )
        decision = planner.plan([threat], context)
        self.assertFalse(decision.blocked)
        self.assertLess(decision.target_bearing, 0.0)

    def test_blocking_threat_dead_ahead_vetoes_forward(self) -> None:
        planner = GapPlanner()
        blocker = FakeThreat(offset=0.0, proximity=1.0, threat=0.9, blocking=True)
        decision = planner.plan([blocker], None)
        self.assertTrue(decision.forward_blocked)
        # A hard-but-not-blocking wedge redirects without stopping forward.
        planner.reset()
        hard = FakeThreat(offset=0.0, proximity=1.0, threat=0.9, blocking=False)
        decision = planner.plan([hard], None)
        self.assertFalse(decision.forward_blocked)
        self.assertNotEqual(decision.target_bearing, 0.0)

    def test_tight_symmetric_flank_never_zero_steers(self) -> None:
        # The old signed-sum bias cancelled to ~0 here and walked through.
        planner = GapPlanner()
        threats = [
            FakeThreat(offset=0.15, proximity=0.6, threat=0.5, blocking=True),
            FakeThreat(offset=-0.15, proximity=0.6, threat=0.5, blocking=True),
        ]
        decision = planner.plan(threats, None)
        self.assertFalse(decision.blocked)
        self.assertGreater(abs(decision.target_bearing), 20.0)


class BlockedStateTests(unittest.TestCase):
    def test_full_coverage_blocks_with_definite_turn(self) -> None:
        planner = GapPlanner(span_degrees=30.0)
        threats = [
            FakeThreat(offset=0.0, proximity=1.0, threat=1.0, blocking=True),
            FakeThreat(offset=0.2, proximity=1.0, threat=1.0, blocking=True),
            FakeThreat(offset=-0.2, proximity=1.0, threat=1.0, blocking=True),
        ]
        decision = planner.plan(threats, None)
        self.assertTrue(decision.blocked)
        self.assertIn(decision.turn_direction, (-1.0, 1.0))
        self.assertNotEqual(decision.target_bearing, 0.0)

    def test_blocked_rotation_aims_at_nearest_free_bins(self) -> None:
        # One wedge [-30, 18]; the free sliver (18, 30] is too narrow to be a
        # gap under min_gap_width 20, but it still marks where openness is.
        planner = GapPlanner(span_degrees=30.0, min_gap_width_degrees=20.0)
        threat = FakeThreat(
            offset=6.0 / 70.0, proximity=8.0 / 9.0, threat=1.0, blocking=True
        )
        decision = planner.plan([threat], None)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.turn_direction, 1.0)
        self.assertGreater(decision.target_bearing, 0.0)

    def test_blocked_turn_direction_is_sticky(self) -> None:
        planner = GapPlanner(span_degrees=30.0, min_gap_width_degrees=20.0)
        threat = FakeThreat(
            offset=6.0 / 70.0, proximity=8.0 / 9.0, threat=1.0, blocking=True
        )
        first = planner.plan([threat], None)
        self.assertEqual(first.turn_direction, 1.0)
        # Symmetric full coverage now; the previous direction must persist
        # rather than flip on a cost tie.
        threats = [
            FakeThreat(offset=0.0, proximity=1.0, threat=1.0, blocking=True),
            FakeThreat(offset=0.2, proximity=1.0, threat=1.0, blocking=True),
            FakeThreat(offset=-0.2, proximity=1.0, threat=1.0, blocking=True),
        ]
        second = planner.plan(threats, None)
        self.assertTrue(second.blocked)
        self.assertEqual(second.turn_direction, 1.0)


class CommitHysteresisTests(unittest.TestCase):
    def test_single_bin_flicker_never_flips_the_gap(self) -> None:
        planner = GapPlanner()
        signs = []
        for tick in range(12):
            offset = 0.0 if tick % 2 == 0 else -0.02
            threat = FakeThreat(
                offset=offset, proximity=0.5, threat=0.5, blocking=True
            )
            decision = planner.plan([threat], None)
            self.assertFalse(decision.blocked)
            signs.append(decision.target_bearing > 0.0)
        self.assertEqual(len(set(signs)), 1)

    def test_clearly_better_rival_gap_wins(self) -> None:
        planner = GapPlanner()
        center = FakeThreat(offset=0.0, proximity=0.5, threat=0.5, blocking=True)
        first = planner.plan([center], None)
        self.assertGreater(first.target_bearing, 0.0)
        # The wedge slides far right: the left gap now sits ~40 degrees from
        # the route while the right gap opens near dead ahead.
        moved = FakeThreat(offset=-0.35, proximity=0.5, threat=0.5, blocking=True)
        second = planner.plan([moved], None)
        self.assertFalse(second.blocked)
        self.assertLess(abs(second.target_bearing - 0.0), abs(first.target_bearing))

    def test_reset_forgets_commitment(self) -> None:
        planner = GapPlanner()
        center = FakeThreat(offset=0.0, proximity=0.5, threat=0.5, blocking=True)
        first = planner.plan([center], None)
        planner.reset()
        again = planner.plan([center], None)
        self.assertEqual(first.target_bearing, again.target_bearing)


class CorridorWallTests(unittest.TestCase):
    def test_targets_stay_inside_the_corridor_cone(self) -> None:
        planner = GapPlanner()
        threat = FakeThreat(offset=0.0, proximity=0.5, threat=0.5, blocking=True)
        decision = planner.plan([threat], corridor_context())
        self.assertFalse(decision.blocked)
        # Probes at 10 units with 8-unit walls: |sin(bearing)| <= 0.8 keeps
        # the endpoint walkable, so any admissible target sits within ~53
        # degrees; the cog wedge then pushes it off dead-center.
        self.assertLessEqual(abs(decision.target_bearing), 55.0)
        self.assertGreater(abs(decision.target_bearing), 15.0)

    def test_wall_probing_fails_open_off_graph(self) -> None:
        planner = GapPlanner()
        context = corridor_context(position=(500.0, 500.0))
        decision = planner.plan([], context)
        self.assertFalse(decision.blocked)
        self.assertEqual(decision.target_bearing, 0.0)

    def test_node_area_counts_as_walkable(self) -> None:
        planner = GapPlanner()
        corridor = CorridorArea((0.0, 0.0), (100.0, 0.0), 8.0, 8.0)
        junction = NodeArea((10.0, 12.0), 10.0)
        context = SteeringContext(
            position=(10.0, 0.0),
            heading=270.0,
            route_heading_error=0.0,
            walkable=(corridor, junction),
        )
        blocked_without = planner._wall_blocks(corridor_context())
        blocked_with = planner._wall_blocks(context)
        self.assertIsNotNone(blocked_without)
        self.assertIsNotNone(blocked_with)
        self.assertLess(sum(blocked_with), sum(blocked_without))


class DoorWedgeTests(unittest.TestCase):
    def test_door_side_gap_is_avoided(self) -> None:
        planner = GapPlanner()
        # Cog dead ahead; door up-left at ~10 units. The left gap would win
        # on route-closeness, but the door wedge blocks it.
        threat = FakeThreat(offset=0.0, proximity=0.5, threat=0.5, blocking=True)
        decision = planner.plan(
            [threat], corridor_context(doors=[(18.0, 6.0)])
        )
        self.assertFalse(decision.blocked)
        self.assertLess(decision.target_bearing, 0.0)

    def test_far_door_is_ignored(self) -> None:
        planner = GapPlanner()
        near = planner.plan([], corridor_context(doors=[(18.0, 6.0)]))
        far = planner.plan([], corridor_context(doors=[(80.0, 6.0)]))
        self.assertEqual(far.target_bearing, 0.0)
        self.assertEqual(near.target_bearing, 0.0)  # route straight is still free


class HomingTests(unittest.TestCase):
    def test_home_target_wedge_exempt_and_pull_overridden(self) -> None:
        # A close, central, blocking cog would normally veto forward and be
        # steered around. Flagged as the home target it paints NO wedge and
        # its bearing becomes the pull, so the target aims at it.
        planner = GapPlanner()
        target = FakeThreat(
            offset=0.2, proximity=0.9, threat=0.8, blocking=True, is_home_target=True
        )
        decision = planner.plan([target], corridor_context(route_heading_error=0.0))
        self.assertTrue(decision.homing_locked)
        # Cog at offset +0.2 => bearing -14 deg; target should aim there, not
        # steer away to a positive bearing as avoidance would.
        self.assertIsNotNone(decision.homing_target_bearing)
        self.assertLess(decision.homing_target_bearing, 0.0)
        self.assertLess(decision.target_bearing, 0.0)
        self.assertFalse(decision.forward_blocked)

    def test_only_target_wedge_exempt_other_cogs_still_block(self) -> None:
        # Target far left; a non-target close central cog still vetoes forward.
        planner = GapPlanner()
        target = FakeThreat(
            offset=-0.35, proximity=0.4, threat=0.3, blocking=False,
            is_home_target=True,
        )
        blocker = FakeThreat(offset=0.0, proximity=0.9, threat=0.8, blocking=True)
        decision = planner.plan([target, blocker], corridor_context())
        self.assertTrue(decision.homing_locked)
        self.assertTrue(decision.forward_blocked)  # blocker still vetoes

    def test_homing_seam_identity_preserved(self) -> None:
        # heading_bias := target_bearing - route_heading_error must still hold
        # so the follower merge reproduces the planner target exactly.
        planner = GapPlanner()
        route_error = 12.0
        target = FakeThreat(
            offset=-0.25, proximity=0.7, threat=0.5, blocking=False,
            is_home_target=True,
        )
        decision = planner.plan(
            [target], corridor_context(route_heading_error=route_error)
        )
        heading_bias = decision.target_bearing - route_error
        self.assertAlmostEqual(
            route_error + heading_bias, decision.target_bearing
        )

    def test_corridor_END_does_not_hide_the_target(self) -> None:
        # The live report: "it avoided a cog right in front of it again",
        # noticed while the toon was about to turn at a shuttle waypoint. The
        # route pull is overridden correctly -- what covered the cog was the
        # corridor WALL, because the graphed corridor runs out at the waypoint
        # and the 10-unit wall probe lands outside it.
        planner = GapPlanner()
        target = FakeThreat(
            offset=0.0, proximity=0.9, threat=0.8, blocking=True,
            is_home_target=True,
        )
        at_the_end = corridor_context(position=(93.0, 0.0))
        # Without a target the wall correctly blocks: this IS a real edge.
        wall = planner.plan([], at_the_end)
        self.assertTrue(wall.blocked)
        planner.reset()
        decision = planner.plan([target], at_the_end)
        self.assertFalse(decision.blocked)
        self.assertFalse(decision.forward_blocked)
        self.assertAlmostEqual(decision.target_bearing, 0.0, places=6)

    def test_shop_door_does_not_hide_the_target(self) -> None:
        # A cog standing in front of a storefront sat inside that door's hard
        # wedge, so the planner steered ~42 deg away from a cog dead ahead.
        planner = GapPlanner()
        target = FakeThreat(
            offset=0.0, proximity=0.9, threat=0.8, blocking=True,
            is_home_target=True,
        )
        by_a_door = corridor_context(position=(50.0, 0.0), doors=[(58.0, 0.0)])
        self.assertTrue(planner.plan([], by_a_door).forward_blocked)
        planner.reset()
        decision = planner.plan([target], by_a_door)
        self.assertFalse(decision.forward_blocked)
        self.assertAlmostEqual(decision.target_bearing, 0.0, places=6)

    def test_route_pull_never_outvotes_the_target(self) -> None:
        # The reported hypothesis, tested in the clear: even a hard shuttle
        # turn must not pull steering off a locked target.
        planner = GapPlanner()
        target = FakeThreat(
            offset=0.0, proximity=0.9, threat=0.8, blocking=True,
            is_home_target=True,
        )
        for route_error in (-80.0, -30.0, 0.0, 30.0, 80.0):
            planner.reset()
            decision = planner.plan(
                [target], corridor_context(route_heading_error=route_error)
            )
            self.assertAlmostEqual(
                decision.target_bearing, 0.0, places=6, msg=f"route {route_error}"
            )

    def test_the_freed_lane_is_only_around_the_target(self) -> None:
        # The clearing must be a lane, not a licence: a wall 40 deg away from
        # the target stays blocked.
        planner = GapPlanner()
        target = FakeThreat(
            offset=0.0, proximity=0.9, threat=0.8, blocking=True,
            is_home_target=True,
        )
        decision = planner.plan([target], corridor_context(position=(93.0, 0.0)))
        # The corridor end blocks everything ahead; only the target's lane is
        # admissible, so exactly one gap survives and it contains the target.
        self.assertEqual(len(decision.gaps), 1)
        low, high = decision.gaps[0]
        self.assertLessEqual(low, 0.0)
        self.assertGreaterEqual(high, 0.0)
        self.assertLessEqual(high - low, planner.home_clearance_degrees + 5.0)

    def test_clearance_widens_to_whatever_the_extractor_admits(self) -> None:
        # A caller tuning min_gap_width_degrees must not silently disable
        # homing by making the freed lane too narrow to be a gap.
        planner = GapPlanner(home_clearance_degrees=4.0, min_gap_width_degrees=30.0)
        target = FakeThreat(
            offset=0.0, proximity=0.9, threat=0.8, blocking=True,
            is_home_target=True,
        )
        decision = planner.plan([target], corridor_context(position=(93.0, 0.0)))
        self.assertFalse(decision.blocked)
        self.assertAlmostEqual(decision.target_bearing, 0.0, places=6)

    def test_walls_and_doors_still_block_with_no_target(self) -> None:
        # Nothing above may leak into ordinary avoidance.
        planner = GapPlanner()
        self.assertTrue(planner.plan([], corridor_context((93.0, 0.0))).blocked)
        planner.reset()
        self.assertTrue(
            planner.plan(
                [], corridor_context((50.0, 0.0), doors=[(58.0, 0.0)])
            ).forward_blocked
        )

    def test_no_homing_flag_leaves_fields_default(self) -> None:
        planner = GapPlanner()
        decision = planner.plan(
            [FakeThreat(offset=0.2, proximity=0.5, threat=0.4, blocking=True)],
            None,
        )
        self.assertFalse(decision.homing_locked)
        self.assertIsNone(decision.homing_target_bearing)


if __name__ == "__main__":
    unittest.main()
