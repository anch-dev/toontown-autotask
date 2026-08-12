"""FlowField and FieldFollower: the route as a field, not a line."""

import math
import unittest

from ttbot.navigation.field_follower import FieldFollower, FieldFollowerConfig
from ttbot.navigation.field_planner import FieldUnreachable, FlowField
from ttbot.navigation.navigation import advance_simulation
from ttbot.navigation.world_region import WalkableRegion, available_zones, load_region


def corridor_region(cell=1.0):
    """An L-shaped corridor: 20 wide, turning a corner.  Nothing can cut it."""
    poly = {"exterior": [[0, 0], [100, 0], [100, 100], [80, 100],
                         [80, 20], [0, 20]], "holes": []}
    return WalkableRegion(key="L", polygons=[poly], bounds=[0, 0, 100, 100], cell=cell)


def open_region(size=120.0, cell=1.0):
    poly = {"exterior": [[0, 0], [size, 0], [size, size], [0, size]], "holes": []}
    return WalkableRegion(key="open", polygons=[poly], bounds=[0, 0, size, size], cell=cell)


def pocket_region(cell=1.0):
    """A main body and a separate island, both walkable, no way between.

    The shape the water cut leaves at a shore, and the shape a pocketed door
    has always had: ``contains`` is True on the island and no route exists.
    """
    main = {"exterior": [[0, 0], [60, 0], [60, 60], [0, 60]], "holes": []}
    island = {"exterior": [[70, 20], [90, 20], [90, 40], [70, 40]], "holes": []}
    return WalkableRegion(key="pocket", polygons=[main, island],
                          bounds=[0, 0, 100, 60], cell=cell)


class NearestReachableTests(unittest.TestCase):
    """The snap must ask the FIELD, not the mask -- see FlowField.

    Live 2026-08-09: a wedge recovery left the toon on a pinched-off strip of
    Donald's Dock shore, ``nearest_walkable`` handed the pose back unchanged
    because it WAS walkable, and the leg was refused into a reset.
    """

    def test_a_reachable_pose_is_returned_unchanged(self):
        field = FlowField(open_region(), (60.0, 60.0))
        self.assertEqual(field.nearest_reachable((30.0, 30.0)), (30.0, 30.0))

    def test_the_mask_says_walkable_and_the_field_says_no(self):
        region = pocket_region()
        field = FlowField(region, (10.0, 10.0))
        stranded = (80.0, 30.0)
        # Exactly the trap: walkable, and no route to the goal from it.
        self.assertTrue(region.contains(stranded))
        self.assertFalse(field.reachable(stranded))
        self.assertEqual(region.nearest_walkable(stranded), stranded)

    def test_it_snaps_off_the_island_onto_the_main_body(self):
        region = pocket_region()
        field = FlowField(region, (10.0, 10.0))
        snapped = field.nearest_reachable((70.0, 30.0), max_radius=30.0)
        self.assertIsNotNone(snapped)
        self.assertTrue(field.reachable(snapped))
        # Off the island (which starts at x=70) and onto the body, whose last
        # cell CENTRE is 60.5 -- the half-cell is the raster, not a miss.
        self.assertLess(snapped[0], 65.0)

    def test_it_gives_up_rather_than_teleporting_across_the_zone(self):
        region = pocket_region()
        field = FlowField(region, (10.0, 10.0))
        # The island's far side is more than the radius from anything routable.
        self.assertIsNone(field.nearest_reachable((90.0, 30.0), max_radius=5.0))


class FieldTests(unittest.TestCase):
    def test_cost_falls_toward_the_goal(self):
        region = open_region()
        field = FlowField(region, (60.0, 60.0))
        self.assertLess(field.cost_at((60.0, 70.0)), field.cost_at((60.0, 100.0)))

    def test_every_walkable_cell_has_a_direction(self):
        region = corridor_region()
        field = FlowField(region, (90.0, 90.0))
        for point in [(10.0, 10.0), (50.0, 10.0), (90.0, 10.0), (90.0, 50.0)]:
            self.assertTrue(field.reachable(point), point)
            self.assertIsNotNone(field.bearing_at(point), point)

    def test_remaining_is_a_length_not_a_shaped_cost(self):
        # The runner reads this as distance for its no-progress fail-stop, so
        # it must be geometry.  In an open square with a straight run, the
        # route length is the straight-line distance.
        region = open_region()
        field = FlowField(region, (60.0, 20.0))
        straight = math.dist((60.0, 100.0), (60.0, 20.0))
        self.assertAlmostEqual(field.remaining((60.0, 100.0)), straight, delta=6.0)
        self.assertGreaterEqual(field.cost_at((60.0, 100.0)),
                                field.remaining((60.0, 100.0)) - 1e-6)

    def test_route_bends_around_a_corner_rather_than_through_it(self):
        region = corridor_region()
        field = FlowField(region, (90.0, 90.0))
        # From the far end of the bottom leg, the way out is EAST along the
        # corridor, never north through the wall at y=20.
        bearing = field.bearing_at((10.0, 10.0))
        self.assertLess(abs(((bearing - 0.0) + 180) % 360 - 180), 60.0)

    def test_unreachable_goal_raises(self):
        region = open_region()
        with self.assertRaises(FieldUnreachable):
            FlowField(region, (500.0, 500.0))

    def test_a_walled_off_pocket_is_not_reachable(self):
        poly_a = {"exterior": [[0, 0], [40, 0], [40, 40], [0, 40]], "holes": []}
        poly_b = {"exterior": [[60, 0], [100, 0], [100, 40], [60, 40]], "holes": []}
        region = WalkableRegion("split", [poly_a, poly_b], [0, 0, 100, 40])
        field = FlowField(region, (20.0, 20.0))
        self.assertTrue(field.reachable((30.0, 20.0)))
        self.assertFalse(field.reachable((80.0, 20.0)))

    def test_the_ring_never_aims_across_a_thin_wall(self):
        """A split-level playground in miniature, and the live bug it caused.

        Daisy Gardens' Gag Shop terrace stands over the playground floor, so
        the plan-view region has cheap ground on BOTH sides of a 3-unit
        retaining wall.  Asking ``contains`` only at the ring point and its
        midpoint sees straight over a wall that thin, so the ring answered
        "north" and the toon ground into the wall for six unstick rounds
        (`recordings/20260812-132600-flight` W008 +306..324s).

        The bearing from below must run ALONG the wall toward the way round,
        never into it.
        """
        below = {"exterior": [[0, 0], [100, 0], [100, 20], [0, 20]], "holes": []}
        above = {"exterior": [[0, 23], [100, 23], [100, 60], [0, 60]], "holes": []}
        # The one way up, at the far west end -- as the DG ramp is.
        ramp = {"exterior": [[0, 20], [8, 20], [8, 23], [0, 23]], "holes": []}
        region = WalkableRegion("terrace", [below, above, ramp],
                                [0, 0, 100, 60])
        field = FlowField(region, (60.0, 45.0))
        for x in (30.0, 50.0, 70.0):
            bearing = field.bearing_at((x, 17.0))
            self.assertIsNotNone(bearing)
            north = abs((bearing - 90.0 + 180) % 360 - 180)
            self.assertGreater(north, 60.0,
                               f"x={x} steered {bearing:.0f} deg, into the wall")

    def test_a_ray_stops_at_the_first_blocked_step(self):
        poly_a = {"exterior": [[0, 0], [49, 0], [49, 40], [0, 40]], "holes": []}
        poly_b = {"exterior": [[51, 0], [100, 0], [100, 40], [51, 40]], "holes": []}
        region = WalkableRegion("thinwall", [poly_a, poly_b], [0, 0, 100, 40])
        field = FlowField(region, (20.0, 20.0))
        # Due east from x=45 crosses the 2-unit wall at x=49..51; due west
        # does not.  Both endpoints and both midpoints are walkable.
        self.assertFalse(field._ray_is_clear((45.0, 20.0), 1.0, 0.0, 10.0))
        self.assertTrue(field._ray_is_clear((45.0, 20.0), -1.0, 0.0, 10.0))

    def test_coarsening_never_invents_a_passage(self):
        # A one-unit wall between two rooms must survive down-sampling: a
        # plain stride would sample past it and connect the rooms.
        poly_a = {"exterior": [[0, 0], [49, 0], [49, 40], [0, 40]], "holes": []}
        poly_b = {"exterior": [[51, 0], [100, 0], [100, 40], [51, 40]], "holes": []}
        region = WalkableRegion("thinwall", [poly_a, poly_b], [0, 0, 100, 40])
        for cell in (1.0, 2.0, 4.0):
            field = FlowField(region, (20.0, 20.0), cell=cell)
            self.assertFalse(field.reachable((80.0, 20.0)),
                             f"cell={cell} tunnelled through a 2-unit wall")


class ShapingTests(unittest.TestCase):
    def test_the_cheap_line_avoids_the_wall(self):
        """The whole street stays usable, but the middle is preferred."""
        region = open_region(size=60.0)
        field = FlowField(region, (30.0, 5.0), wall_weight=3.0, wall_comfort=6.0)
        hugging = field.cost_at((1.5, 55.0))
        middle = field.cost_at((30.0, 55.0))
        self.assertLess(middle, hugging)

    def test_wall_weight_one_is_plain_shortest_path(self):
        region = open_region(size=60.0)
        field = FlowField(region, (30.0, 5.0), wall_weight=1.0)
        self.assertAlmostEqual(field.cost_at((30.0, 55.0)),
                               field.remaining((30.0, 55.0)), delta=1e-6)


class FollowerTests(unittest.TestCase):
    def test_arrival(self):
        region = open_region()
        follower = FieldFollower(region, (60.0, 60.0))
        command = follower.update((60.0, 62.0), 0.0)
        self.assertTrue(command.arrived)
        self.assertFalse(command.forward)

    def test_positive_heading_error_means_steer_left(self):
        """The sign convention the whole steering stack shares."""
        region = open_region()
        follower = FieldFollower(region, (60.0, 100.0))
        # Game heading 270 == math 0 (+X).  The goal is north (math +90), so
        # the error should be positive and the left key held.
        command = follower.update((60.0, 40.0), 270.0)
        self.assertGreater(command.heading_error, 0.0)
        self.assertTrue(command.left)
        self.assertFalse(command.right)

    def test_drives_an_l_corridor_from_every_start(self):
        region = corridor_region()
        goal = (90.0, 90.0)
        follower = FieldFollower(region, goal)
        for start in [(10.0, 10.0), (40.0, 5.0), (70.0, 15.0), (90.0, 30.0)]:
            position, heading = start, 0.0
            for _step in range(400):
                command = follower.update(position, heading)
                if command.arrived:
                    break
                position, heading = advance_simulation(position, heading, command)
                self.assertTrue(region.contains(position),
                                f"left the corridor at {position} from {start}")
            else:
                self.fail(f"never arrived from {start} (ended {position})")

    def test_a_lateral_shove_costs_no_correction_urge(self):
        """The point of the field: displacement is free.

        Shoved sideways, the follower must aim at the goal from where it now
        is -- not back toward some line it was previously on.
        """
        region = open_region(size=200.0)
        goal = (100.0, 180.0)
        follower = FieldFollower(region, goal)
        shoved = follower.update((140.0, 100.0), 270.0)
        expected = math.degrees(math.atan2(goal[1] - 100.0, goal[0] - 140.0))
        aimed = (math.degrees(math.atan2(
            shoved.lookahead_point[1] - 100.0, shoved.lookahead_point[0] - 140.0)))
        self.assertLess(abs((aimed - expected + 180) % 360 - 180), 20.0)

    def test_no_opinion_still_emits_a_command(self):
        """Off the field entirely, the follower must not stall the tick."""
        region = open_region()
        follower = FieldFollower(region, (60.0, 60.0))
        command = follower.update((-400.0, -400.0), 0.0)
        self.assertFalse(command.arrived)
        self.assertIsNotNone(command.heading_error)


class ShippedZoneDriveTests(unittest.TestCase):
    """Simulated drives on the real extracted zones."""

    def setUp(self):
        if "sillystreet" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")

    def test_drive_from_a_door_to_the_playground_tunnel(self):
        region = load_region("sillystreet")
        tunnel = region.tunnel_by_label("ttc")
        self.assertIsNotNone(tunnel)
        follower = FieldFollower(region, tunnel.approach,
                                 config=FieldFollowerConfig(arrival_radius=8.0))
        for door in region.doors[:6]:
            position, heading = door.approach, 0.0
            for _step in range(1200):
                command = follower.update(position, heading)
                if command.arrived:
                    break
                position, heading = advance_simulation(position, heading, command)
            else:
                self.fail(f"never reached the tunnel from {door.building!r} "
                          f"(ended {position})")


if __name__ == "__main__":
    unittest.main()


class ProgressMetricTests(unittest.TestCase):
    """``route_distance_remaining`` must never be the straight line.

    The runner's no-progress fail-stop reads it.  A route that leaves before
    it arrives makes the straight line GROW while the toon drives honestly
    down it -- measured on Silly Street heading to The Laughin' Place, the
    field distance fell 918 -> 459 while the straight line went 483 -> 522 ->
    438 -- and 20 s of that is a failed mission and a book reset.
    """

    def test_a_normal_tick_reports_the_field_distance(self):
        region = open_region(size=120.0)
        follower = FieldFollower(region, (100.0, 100.0))
        command = follower.update((10.0, 10.0), 0.0)
        self.assertAlmostEqual(command.route_distance_remaining,
                               follower.field.remaining((10.0, 10.0)), delta=1e-6)

    def test_an_unanswerable_tick_reuses_the_last_route_distance(self):
        region = open_region(size=120.0)
        follower = FieldFollower(region, (100.0, 100.0))
        good = follower.update((10.0, 10.0), 0.0).route_distance_remaining
        stray = follower.update((-500.0, -500.0), 0.0)
        self.assertAlmostEqual(stray.route_distance_remaining, good, delta=1e-6)
        # ... and emphatically NOT the straight line, which is far larger.
        self.assertLess(stray.route_distance_remaining,
                        math.dist((-500.0, -500.0), (100.0, 100.0)) / 2)

    def test_the_metric_never_grows_while_the_route_shortens(self):
        """The failure shape, in miniature: an L route that leaves first."""
        region = corridor_region()
        follower = FieldFollower(region, (90.0, 90.0))
        walk = [(10.0, 10.0), (30.0, 10.0), (50.0, 10.0), (70.0, 10.0),
                (90.0, 20.0), (90.0, 50.0), (90.0, 75.0)]
        reported = [follower.update(p, 0.0).route_distance_remaining for p in walk]
        for earlier, later in zip(reported, reported[1:]):
            self.assertLessEqual(later, earlier + 1e-6,
                                 f"progress metric grew: {reported}")
