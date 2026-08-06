"""WalkableRegion: the raster stand-in for a CorridorArea."""

import unittest

from ttbot.navigation.world_region import WalkableRegion, load_region, available_zones


def square_region(key="test", size=100.0, hole=None, cell=1.0):
    poly = {"exterior": [[0, 0], [size, 0], [size, size], [0, size]],
            "holes": [hole] if hole else []}
    return WalkableRegion(key=key, polygons=[poly], bounds=[0, 0, size, size], cell=cell)


class LowGroundTests(unittest.TestCase):
    """Ponds: walkable ground the toon should not choose to walk."""

    def pond_region(self):
        poly = {"exterior": [[0, 0], [100, 0], [100, 100], [0, 100]], "holes": []}
        pond = {"depth": -3.5,
                "exterior": [[40, 0], [60, 0], [60, 100], [40, 100]], "holes": []}
        return WalkableRegion(key="pond", polygons=[poly], bounds=[0, 0, 100, 100],
                              low_ground=[pond])

    def test_water_is_still_walkable(self):
        """A COST, never a hole -- a severed zone is an unroutable leg."""
        region = self.pond_region()
        self.assertTrue(region.contains((50.0, 50.0)))
        self.assertTrue(region.is_low_ground((50.0, 50.0)))
        self.assertFalse(region.is_low_ground((10.0, 50.0)))

    def test_a_world_without_low_ground_still_loads(self):
        """Older data/world files have no such key (schema is additive)."""
        region = square_region()
        self.assertEqual(region.low_ground, ())
        self.assertFalse(region.low_mask.any())
        self.assertFalse(region.is_low_ground((50.0, 50.0)))

    def test_off_grid_queries_are_false_not_an_error(self):
        region = self.pond_region()
        self.assertFalse(region.is_low_ground((10_000.0, -10_000.0)))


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

    def test_tunnels_all_carry_a_derived_destination(self):
        """``label`` may be inherited; ``dest_key`` is read off the DNA.

        The inherited label is what left a zone with no hand graph unroutable:
        ``linktunnel_tt_2226`` has always said where it goes.
        """
        for key in available_zones():
            region = load_region(key)
            for tunnel in region.tunnels:
                self.assertTrue(tunnel.dest_key,
                                f"{key}: tunnel to {tunnel.dest_zone} has no dest_key")
                self.assertTrue(tunnel.label,
                                f"{key}: tunnel to {tunnel.dest_zone} has no label")

    def test_a_tunnel_answers_to_either_vocabulary(self):
        """Loopy Lane's graph says ``ttc-tunnel``; the DNA says ``ttc``."""
        region = load_region("loopylane")
        if region is None:
            self.skipTest("loopylane not extracted")
        by_graph = region.tunnel_by_label("ttc-tunnel")
        by_dna = region.tunnel_by_label("ttc")
        self.assertIsNotNone(by_graph)
        self.assertIs(by_graph, by_dna)

    def test_building_names_are_findable(self):
        region = load_region("sillystreet")
        if region is None:
            self.skipTest("sillystreet not extracted")
        door = region.door_by_building("All Smiles Tooth Repair")
        self.assertIsNotNone(door)
        self.assertTrue(region.contains(door.approach))

    def test_the_name_is_the_games_and_the_sign_is_beside_it(self):
        """The sign is artwork; the card prints the NAME.

        ``PAPER AIRPLANES CHEAP!`` is the sign of the building the game calls
        *Paper Airplanes*, and matching a card against the sign is what this
        pair exists to stop.
        """
        region = load_region("sillystreet")
        if region is None:
            self.skipTest("sillystreet not extracted")
        door = region.door_by_building("Paper Airplanes")
        self.assertIsNotNone(door)
        self.assertEqual(door.building, "Paper Airplanes")
        self.assertIn("CHEAP", door.sign)

    def test_two_doors_of_one_building_are_told_apart_by_position(self):
        """Toontown Central's Toon HQ has two door origins 19 units apart.

        A bare name lookup answers with whichever is first in the file, which
        is a 19-unit error on the leg every finished task ends with -- so a
        caller that knows where the door should be says so.
        """
        region = load_region("ttc")
        if region is None:
            self.skipTest("ttc not extracted")
        hq = [d for d in region.doors if d.building == "Toon HQ"]
        self.assertEqual(len(hq), 2)
        for door in hq:
            self.assertIs(region.door_by_building("Toon HQ", near=door.position),
                          door)

    def test_the_playground_names_the_doors_the_graph_never_had(self):
        """The graph gap in CLAUDE.md 0a, closed by data rather than graphing."""
        region = load_region("ttc")
        if region is None:
            self.skipTest("ttc not extracted")
        for building in ("Toontown Library", "Toontown Bank",
                         "Toontown School House", "Clothing Shop",
                         "Toon Hall", "Pet Shop"):
            door = region.door_by_building(building)
            self.assertIsNotNone(door, building)
            self.assertTrue(region.contains(door.approach), building)

    def test_an_unnamed_door_has_nobody_behind_it(self):
        """The whole reason no wiki lookup was needed.

        A building the game gives no name is a building with no NPC in it, so
        no VISIT, DELIVER or COMPLETE card can ever send the toon there.  An
        unnamed door WITH an NPC would be a task the bot could not route.
        """
        for key in available_zones():
            region = load_region(key)
            for door in region.doors:
                if not door.building:
                    self.assertEqual(
                        door.npcs, (),
                        f"{key}: unnamed door at {door.position} has NPCs "
                        f"{door.npcs} -- it needs a name from somewhere")


class HazardPropTests(unittest.TestCase):
    """Named props the router must treat as solid.

    The predecessor read a ``fishing*`` label out of graphs.json and found
    exactly ONE dock, in the TTC playground.  The DNA names four there and
    four more on every street with a pond -- sixteen of seventeen were
    unguarded, and walking onto any of them opens a UI over the F1 panel.
    """

    def setUp(self):
        if not available_zones():
            self.skipTest("no data/world (run tools.extract_world)")

    def test_every_zone_carries_its_hazards(self):
        for key in available_zones():
            region = load_region(key)
            self.assertTrue(region.hazards, f"{key} extracted no hazards")

    def test_the_playground_knows_all_four_docks_and_the_party_gate(self):
        region = load_region("ttc")
        kinds = sorted(h.kind for h in region.hazards)
        self.assertEqual(kinds, ["fishing"] * 4 + ["party_gate"])

    def test_streets_have_docks_too(self):
        """No graph node has ever mentioned these."""
        region = load_region("sillystreet")
        self.assertEqual(sum(1 for h in region.hazards if h.kind == "fishing"), 4)

    def test_a_keepout_makes_a_hazard_unwalkable(self):
        region = load_region("ttc")
        hazard = next(h for h in region.hazards if h.kind == "party_gate")
        near = (hazard.x + 1.0, hazard.y + 1.0)
        self.assertTrue(region.contains(near))
        masked = region.with_keepout([(hazard.x, hazard.y, hazard.r)])
        self.assertFalse(masked.contains(near))
        # ... and the original is untouched: regions are cached and shared.
        self.assertTrue(region.contains(near))

    def test_every_zone_knows_its_pond(self):
        """The water is FLOOR, so the region contains it; it must be marked."""
        for key in available_zones():
            region = load_region(key)
            if key.startswith("indoor"):
                continue
            self.assertTrue(region.low_ground, f"{key}: no low ground extracted")
            self.assertTrue(region.low_mask.any(), key)

    def test_the_toon_waded_here(self):
        """The measured pose from the live wade, marked as what it was.

        ``(-68.627, 24.462, -6.158)`` -- the F1 panel's own reading with the
        toon waist-deep in the TTC pond.  Walkable (the game says so) and low
        ground (the extractor says so).
        """
        region = load_region("ttc")
        self.assertTrue(region.contains((-68.63, 24.46)))
        self.assertTrue(region.is_low_ground((-68.63, 24.46)))
        # ... and the dry ground the toon actually walks is not marked.
        self.assertFalse(region.is_low_ground(
            region.tunnel_by_label("loopylane").approach))

    def test_low_ground_never_leaves_the_walkable_area(self):
        for key in available_zones():
            region = load_region(key)
            stray = int((region.low_mask & ~region.mask.astype(bool)).sum())
            self.assertEqual(stray, 0, key)

    def test_a_keepout_keeps_the_pond_marked(self):
        region = load_region("ttc")
        masked = region.with_keepout([(h.x, h.y, h.r) for h in region.hazards])
        self.assertTrue(masked.low_mask.any())

    def test_cutting_every_hazard_severs_nothing(self):
        from ttbot.navigation.field_planner import FlowField
        for key in available_zones():
            region = load_region(key)
            masked = region.with_keepout(
                [(h.x, h.y, h.r) for h in region.hazards])
            field = FlowField(masked, region.tunnels[0].approach)
            for tunnel in region.tunnels:
                self.assertTrue(field.reachable(tunnel.approach),
                                f"{key}: hazard cut severed tunnel {tunnel.label!r}")


if __name__ == "__main__":
    unittest.main()
