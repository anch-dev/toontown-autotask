import unittest

from ttbot.navigation.cog_avoidance import DetectionThreat
from corridor_geometry import CorridorNodeSquare, CorridorSegment, StreetCorridor
from ttbot.navigation.corridor_steering import CorridorSteeringPolicy, advance_route_region


def threat(*, offset=0.0, strength=1.0, blocking=False):
    return DetectionThreat(
        box=(0, 0, 10, 20), confidence=1.0, height_fraction=0.2,
        offset=offset, proximity=strength, centrality=1.0,
        threat=strength, blocking=blocking,
    )


def straight_corridor(half_width=20.0):
    return StreetCorridor(
        [CorridorSegment((0, 0), (100, 0), half_width * 2.0)],
    )


class CorridorSteeringPolicyTests(unittest.TestCase):
    # Game heading 270 faces +X.
    def test_no_threat_selects_heading_with_most_goal_progress(self):
        policy = CorridorSteeringPolicy(straight_corridor())
        command, decision = policy.update((10, 0), 270, (80, 0))
        self.assertEqual(command.heading_error, 0)
        self.assertTrue(command.forward)
        self.assertEqual(decision.reason, "selected")

    def test_central_cog_makes_an_offset_heading_win(self):
        policy = CorridorSteeringPolicy(straight_corridor())
        command, decision = policy.update((10, 0), 270, (80, 0), [threat()])
        self.assertIn(abs(command.heading_error), (30, 60))
        self.assertGreater(max(c.cog_danger for c in decision.candidates), 0)

    def test_cog_on_right_prefers_left(self):
        policy = CorridorSteeringPolicy(straight_corridor())
        command, _ = policy.update((10, 0), 270, (80, 0), [threat(offset=0.25)])
        self.assertGreater(command.heading_error, 0)

    def test_rejects_endpoint_outside_corridor(self):
        policy = CorridorSteeringPolicy(straight_corridor(half_width=4))
        command, decision = policy.update((10, 3), 270, (80, 10))
        left = next(c for c in decision.candidates if c.relative_heading == 60)
        self.assertFalse(left.safe)
        self.assertLessEqual(command.heading_error, 0)

    def test_no_safe_endpoint_stops(self):
        class EmptyCorridor:
            def contains(self, point):
                return False

        policy = CorridorSteeringPolicy(EmptyCorridor())
        command, decision = policy.update((0, 0), 270, (20, 0))
        self.assertFalse(command.forward or command.left or command.right)
        self.assertEqual(decision.reason, "no_safe_heading")

    def test_direction_switch_penalty_breaks_symmetric_choice(self):
        policy = CorridorSteeringPolicy(straight_corridor(), direction_switch_penalty=2.0)
        first, _ = policy.update((10, 0), 270, (80, 0), [threat(offset=0.25)])
        self.assertGreater(first.heading_error, 0)
        second, _ = policy.update((10, 0), 270, (80, 0), [threat()])
        self.assertGreater(second.heading_error, 0)

    def test_arrival_emits_arrived_command(self):
        policy = CorridorSteeringPolicy(straight_corridor(), arrival_radius=7)
        command, decision = policy.update((10, 0), 270, (15, 0))
        self.assertTrue(command.arrived)
        self.assertEqual(decision.reason, "arrived")

    def test_motion_track_overrides_frozen_ocr_heading(self):
        policy = CorridorSteeringPolicy(straight_corridor(half_width=30))
        policy.update((10, 0), 270, (80, 0))
        command, decision = policy.update((10, 2), 270, (10, 25))
        self.assertAlmostEqual(decision.reference_heading, 0.0)
        self.assertEqual(command.heading_error, 0.0)

    def test_corridor_progress_does_not_pull_toward_node_center(self):
        corridor = straight_corridor()
        segment = corridor.segments[0]
        policy = CorridorSteeringPolicy(corridor)
        command, decision = policy.update(
            (10, 12),
            270,
            (100, 0),
            goal_segment=segment,
        )
        self.assertEqual(command.heading_error, 0.0)
        left = next(c for c in decision.candidates if c.relative_heading == 30)
        right = next(c for c in decision.candidates if c.relative_heading == -30)
        self.assertAlmostEqual(left.progress, right.progress)

    def test_route_progresses_by_entering_node_squares(self):
        corridor = StreetCorridor(
            [
                CorridorSegment((0, 0), (50, 0), 40),
                CorridorSegment((50, 0), (100, 0), 40),
            ],
            nodes=(
                CorridorNodeSquare(1, (50, 0), 20),
                CorridorNodeSquare(2, (100, 0), 20),
            ),
        )
        middle = advance_route_region(
            corridor, ("virtual", 1, 2), 0, (45, 8)
        )
        self.assertEqual(middle.segment_index, 1)
        self.assertFalse(middle.arrived)
        final = advance_route_region(
            corridor, ("virtual", 1, 2), 1, (95, -8)
        )
        self.assertTrue(final.arrived)


if __name__ == "__main__":
    unittest.main()
