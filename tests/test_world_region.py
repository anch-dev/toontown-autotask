"""WalkableRegion: the raster stand-in for a CorridorArea."""

import unittest

from ttbot.navigation.world_region import WalkableRegion, load_region, available_zones


def square_region(key="test", size=100.0, hole=None, cell=1.0):
    poly = {"exterior": [[0, 0], [size, 0], [size, size], [0, size]],
            "holes": [hole] if hole else []}
    return WalkableRegion(key=key, polygons=[poly], bounds=[0, 0, size, size], cell=cell)


class ContainsTests(unittest.TestCase):
    def test_inside_and_outside(self):
        region = square_region()
        self.assertTrue(region.contains((50.0, 50.0)))
        self.assertFalse(region.contains((-10.0, 50.0)))
        self.assertFalse(region.contains((150.0, 50.0)))

    def test_hole_is_not_walkable(self):
        region = square_region(hole=[[40, 40], [60, 40], [60, 60], [40, 60]])
        self.assertTrue(region.contains((10.0, 10.0)))
        self.assertFalse(region.contains((50.0, 50.0)))

    def test_query_far_outside_the_grid_is_false_not_an_error(self):
        # OCR outliers put the toon 600 units away; the steering layers probe
        # blindly and must not have to guard every call.
        region = square_region()
        self.assertFalse(region.contains((10_000.0, -10_000.0)))
        self.assertEqual(region.boundary_margin((10_000.0, -10_000.0)), 0.0)

    def test_contains_accepts_the_corridor_keyword(self):
        # GapPlanner and the follower treat walkable areas as one protocol;
        # a region has no longitudinal axis but must not reject the keyword.
        region = square_region()
        self.assertTrue(region.contains((50.0, 50.0), longitudinal_inset=3.0))


class ClearanceTests(unittest.TestCase):
    def test_margin_grows_toward_the_middle(self):
        region = square_region()
        self.assertGreater(region.boundary_margin((50.0, 50.0)),
                           region.boundary_margin((3.0, 50.0)))

    def test_margin_is_in_world_units(self):
        region = square_region()
        # 5 units in from the edge, the nearest blocked cell is ~5 away.
        self.assertAlmostEqual(region.boundary_margin((5.0, 50.0)), 5.0, delta=1.5)

    def test_clearance_is_the_same_number(self):
        region = square_region()
        self.assertEqual(region.clearance((50.0, 50.0)),
                         region.boundary_margin((50.0, 50.0)))


class NearestWalkableTests(unittest.TestCase):
    def test_returns_the_point_when_already_inside(self):
        region = square_region()
        self.assertEqual(region.nearest_walkable((50.0, 50.0)), (50.0, 50.0))

    def test_pulls_an_outside_point_back_in(self):
        region = square_region()
        found = region.nearest_walkable((-5.0, 50.0))
        self.assertIsNotNone(found)
        self.assertTrue(region.contains(found))
        self.assertLess(abs(found[1] - 50.0), 3.0)

    def test_gives_up_beyond_the_radius(self):
        region = square_region()
        self.assertIsNone(region.nearest_walkable((-500.0, 50.0), max_radius=10.0))


class ShippedZoneTests(unittest.TestCase):
    """The extracted data itself, when it is present."""

    def setUp(self):
        if not available_zones():
            self.skipTest("no data/world/*.json (run tools.extract_world)")

    def test_every_zone_loads(self):
        for key in available_zones():
            region = load_region(key)
            self.assertIsNotNone(region, key)
            self.assertGreater(region.mask.sum(), 1000, key)

    def test_door_and_tunnel_approaches_are_walkable(self):
        for key in available_zones():
            region = load_region(key)
            for door in region.doors:
                self.assertTrue(region.contains(door.approach),
                                f"{key}: door {door.building!r} approach not walkable")
            for tunnel in region.tunnels:
                self.assertTrue(region.contains(tunnel.approach),
                                f"{key}: tunnel {tunnel.label!r} approach not walkable")

    def test_tunnels_carry_the_hand_graph_labels(self):
        region = load_region("sillystreet")
        if region is None:
            self.skipTest("sillystreet not extracted")
        labels = {t.label for t in region.tunnels}
        self.assertIn("ttc", labels)

    def test_building_names_are_findable(self):
        region = load_region("sillystreet")
        if region is None:
            self.skipTest("sillystreet not extracted")
        door = region.door_by_building("All Smiles Tooth Repair")
        self.assertIsNotNone(door)
        self.assertTrue(region.contains(door.approach))


if __name__ == "__main__":
    unittest.main()
