"""The stop-to-turn cone: how wide a turn the field follower takes.

``tests/test_field_planner.FollowerTests`` covers the follower's contract --
the sign convention, arrival, the progress metric, driving a corridor.  This
file is only about the cone, because that constant is what decides whether the
toon ARCS round to the bearing or TURNS onto it, and the two ends of it want
opposite answers: out on the road an arc is wasted distance spent nearer the
shopfronts, and close to the goal the field bearing swings for a step of
displacement, so a tight cone there is a stop-and-rotate per swing.
"""

import unittest

from ttbot.navigation.field_follower import (
    FieldFollower, FieldFollowerConfig, STOP_TO_TURN_ANGLE,
    STOP_TO_TURN_NEAR_ANGLE, STOP_TO_TURN_NEAR_DISTANCE,
)
from ttbot.navigation.navigation import advance_simulation
from ttbot.navigation.world_region import WalkableRegion


def open_region(size=200.0, cell=1.0):
    poly = {"exterior": [[0, 0], [size, 0], [size, size], [0, size]], "holes": []}
    return WalkableRegion(key="open", polygons=[poly], bounds=[0, 0, size, size],
                          cell=cell)


class ConeTests(unittest.TestCase):
    """A 45-degree error is walked through far out and stopped for near in."""

    def follower(self, goal, **kwargs):
        return FieldFollower(open_region(), goal,
                             config=FieldFollowerConfig(**kwargs))

    def test_the_shipped_cone_is_tighter_far_out_than_close_in(self) -> None:
        self.assertLess(STOP_TO_TURN_ANGLE, STOP_TO_TURN_NEAR_ANGLE)
        self.assertGreater(STOP_TO_TURN_NEAR_DISTANCE, 0.0)

    def test_far_from_the_goal_a_wide_error_stops_the_toon(self) -> None:
        # Goal due north, 100 units away, toon facing east: 90 degrees off,
        # which is outside the far cone.  Turn onto the bearing, do not arc.
        follower = self.follower((100.0, 180.0),
                                 stop_to_turn_angle=50.0,
                                 stop_to_turn_near_angle=85.0,
                                 stop_to_turn_near_distance=12.0)
        command = follower.update((100.0, 80.0), 270.0)
        self.assertGreater(abs(command.heading_error), 50.0)
        self.assertLess(abs(command.heading_error), 85.0 + 10.0)
        self.assertFalse(command.forward)
        self.assertTrue(command.left or command.right)

    def test_close_to_the_goal_the_same_error_keeps_walking(self) -> None:
        # Same 90-degree error, goal 8 units away: inside the near radius, so
        # the wider cone governs and the toon arcs in rather than stopping.
        follower = self.follower((100.0, 88.0),
                                 stop_to_turn_angle=50.0,
                                 stop_to_turn_near_angle=95.0,
                                 stop_to_turn_near_distance=12.0)
        command = follower.update((100.0, 80.0), 270.0)
        # The error is between the two cones -- which is the whole point of
        # the test, and is asserted rather than the exact bearing because the
        # field's traced bearing at 8 units out is not exactly the goal's.
        self.assertGreater(abs(command.heading_error), 50.0)
        self.assertLess(abs(command.heading_error), 95.0)
        self.assertTrue(command.forward)

    def test_the_near_cone_can_only_widen_it(self) -> None:
        # A config asking for a NARROWER near cone is refused: everything
        # downstream reasons about "wide close in", and a caller who inverts
        # it by accident would get a stop-and-rotate per bearing swing at the
        # one place the bearing swings most.
        follower = self.follower((100.0, 88.0),
                                 stop_to_turn_angle=50.0,
                                 stop_to_turn_near_angle=10.0,
                                 stop_to_turn_near_distance=12.0)
        follower.update((100.0, 80.0), 270.0)
        self.assertEqual(follower.stop_to_turn_angle, 50.0)

    def test_a_zero_near_distance_turns_the_whole_thing_off(self) -> None:
        follower = self.follower((100.0, 88.0),
                                 stop_to_turn_angle=50.0,
                                 stop_to_turn_near_angle=95.0,
                                 stop_to_turn_near_distance=0.0)
        command = follower.update((100.0, 80.0), 270.0)
        self.assertFalse(command.forward)
        self.assertEqual(follower.stop_to_turn_angle, 50.0)


class BiasSeamTests(unittest.TestCase):
    """``street_runtime.apply_heading_bias`` reads this off the FOLLOWER.

    It runs immediately after ``update`` on the same tick and re-derives the
    forward key from the threshold, so the property must report the tick's own
    value.  Reporting the far-field constant while the toon is two units from
    its goal would let avoidance hold forward through a turn the follower had
    just refused -- two authorities disagreeing about one key, which is the
    shape of both deadlocks recorded in ``FieldFollower.update``.
    """

    def test_the_property_tracks_the_last_update(self) -> None:
        region = open_region()
        follower = FieldFollower(
            region, (100.0, 180.0),
            config=FieldFollowerConfig(stop_to_turn_angle=50.0,
                                       stop_to_turn_near_angle=85.0,
                                       stop_to_turn_near_distance=12.0))
        follower.update((100.0, 80.0), 270.0)          # 100 units out
        self.assertEqual(follower.stop_to_turn_angle, 50.0)
        follower.update((100.0, 172.0), 270.0)         # 8 units out
        self.assertEqual(follower.stop_to_turn_angle, 85.0)

    def test_it_has_a_value_before_the_first_update(self) -> None:
        follower = FieldFollower(open_region(), (100.0, 180.0))
        self.assertEqual(follower.stop_to_turn_angle, STOP_TO_TURN_ANGLE)


class ItStillDrivesTests(unittest.TestCase):
    def test_a_right_angle_dogleg_is_driven_from_every_start(self) -> None:
        # The cone is the constant most able to stall a drive outright, so the
        # floor is asserted here as well as in evaluate_field_nav: arrivals
        # come before ticks.
        region = open_region()
        goal = (30.0, 170.0)
        follower = FieldFollower(region, goal,
                                 config=FieldFollowerConfig(arrival_radius=4.0))
        for start in [(170.0, 30.0), (30.0, 30.0), (170.0, 170.0), (100.0, 100.0)]:
            with self.subTest(start=start):
                position, heading = start, 0.0
                for _step in range(400):
                    command = follower.update(position, heading)
                    if command.arrived:
                        break
                    position, heading = advance_simulation(position, heading,
                                                           command)
                else:
                    self.fail(f"never arrived from {start}")


if __name__ == "__main__":
    unittest.main()
