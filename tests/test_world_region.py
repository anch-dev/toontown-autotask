"""WalkableRegion: the raster stand-in for a CorridorArea."""

import unittest

from ttbot.navigation.world_region import WalkableRegion, load_region, available_zones


def square_region(key="test", size=100.0, hole=None, cell=1.0):
    poly = {"exterior": [[0, 0], [size, 0], [size, size], [0, size]],
            "holes": [hole] if hole else []}
    return WalkableRegion(key=key, polygons=[poly], bounds=[0, 0, size, size], cell=cell)


def outdoor_zones():
    """Extracted STREETS and playgrounds -- everything but the interiors.

    ``data/world`` holds both since 2026-08-07 and their invariants are not
    the same thing: a street is thousands of cells with doors, tunnels and a
    fishing dock, while an interior is a 200-cell room with three labelled
    points and no way out but the one door.  Asking a room for its hazards is
    asking the wrong question, not finding a bug.
    """
    return [k for k in available_zones()
            if (load_region(k) or square_region()).kind != "interior"]


def interior_zones():
    return [k for k in available_zones()
            if (load_region(k) or square_region()).kind == "interior"]


def hood_zones():
    """Playgrounds and streets -- everything a HOOD is made of.

    ``outdoor_zones`` one category narrower, and for the same reason its
    docstring gives.  A COG HQ COURTYARD and a MINIGAME HUB are not small
    streets either: the game ships them as props over a terrain model with no
    landmarks and no pond, and the four courtyards carry no ``linktunnel`` at
    all (you enter from Oak Street / Polar Place / Pajama Place / the golf hub,
    and the way back is whatever the courtyard itself provides).  So "every
    zone carries its hazards" and "cutting them severs no tunnel" are questions
    those zones cannot answer, not invariants they break.  They are extracted
    anyway, because a toon can be standing in one -- FM-66 -- and everything
    zone-generic still applies to them.
    """
    return [k for k in outdoor_zones()
            if (load_region(k) or square_region()).kind in ("playground", "street")]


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
        for key in outdoor_zones():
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

    def test_toon_hq_is_approached_from_the_side_the_toon_walks_up(self):
        """FM: the camera baffles, and the door this was blamed on.

        ``hqTT`` has two doorways 18 units apart on the same diagonal FACING
        OPPOSITE WAYS, while a DNA landmark has one heading -- so
        ``door_origins`` hands both doors the same outward normal and
        ``resolve_approaches`` has to flip one of them back.  Along that axis
        the recordings put 191 distinct poses at the flipped standoff and 0 or
        1 per unit across the whole 20 units the nominal normal points down, so
        the flip is the right answer and the two doors having OPPOSITE stored
        normals is correct rather than the bug it looks like.

        Asserted as a separation, not as coordinates: the two approaches must
        end up on opposite sides of the building, both walkable.
        """
        region = load_region("ttc")
        if region is None:
            self.skipTest("ttc not extracted")
        hq = sorted((d for d in region.doors if d.building == "Toon HQ"),
                    key=lambda d: d.x)
        self.assertEqual(len(hq), 2)
        inner, outer = hq
        self.assertLess(inner.nx * outer.nx + inner.ny * outer.ny, 0.0,
                        "the two Toon HQ doors should face opposite ways")
        for door in hq:
            self.assertTrue(region.contains(door.approach), door.approach)
        # The inner door's approach is on the playground side of it, which is
        # where the walk comes from; the door mass is the other way.
        self.assertLess(inner.approach[0], inner.x)
        self.assertGreater(outer.approach[0], outer.x)

    def _door_span(self, region, door, depth):
        """Free walkable span across a doorway, ``depth`` units out from it."""
        rx, ry = -door.ny, door.nx

        def run(side):
            step = 0.0
            while step < 14.0:
                step += 0.25
                point = (door.x + door.nx * depth + rx * step * side,
                         door.y + door.ny * depth + ry * step * side)
                if not region.contains(point):
                    return step - 0.25
            return 14.0

        return run(-1.0) + run(+1.0)

    def test_a_doorway_is_wide_enough_to_walk_through(self):
        """``door_throats``: a landmark's barriers may not seal its own door.

        Toon HQ is the building this exists for.  ``hqTT_inner_sphere_collision``
        is a radius-9 SPHERE approximating the inner courtyard -- a circle does
        not stop where a wall would, so buffered by the toon radius its edge
        overran ``door_origin_0`` and left a **0.75-unit** gap one unit out from
        the door, against the live-tested gag shop's 28 at every depth.  A gap
        narrower than the toon offers a corner and not a middle, and over 99
        recorded approaches to that door the median lateral offset was +4.86
        units with the closest pose never crossing the door plane.
        """
        for key in outdoor_zones():
            region = load_region(key)
            for door in region.doors:
                if not door.building:
                    continue
                spans = [self._door_span(region, door, d) for d in (0.0, 1.0)]
                self.assertGreaterEqual(
                    max(spans), 1.5,
                    f"{key}: {door.building!r} {door.position} has no walkable "
                    f"doorway (spans {spans} at 0 and 1 units out)")

    def test_the_toon_hq_doorway_is_open_and_CENTRED(self):
        """The carve is a disc on the origin, so the throat cannot be lopsided.

        Its midpoint being 0.00 is the half that answers the live report: the
        toon was aiming at a corner because a corner was all the region left.
        """
        region = load_region("ttc")
        if region is None:
            self.skipTest("ttc not extracted")
        door = sorted((d for d in region.doors if d.building == "Toon HQ"),
                      key=lambda d: d.x)[0]
        self.assertGreater(region.clearance(door.position), 1.0)
        rx, ry = -door.ny, door.nx

        def edge(depth, side):
            step = 0.0
            while step < 14.0:
                step += 0.25
                if not region.contains((door.x + door.nx * depth + rx * step * side,
                                        door.y + door.ny * depth + ry * step * side)):
                    return step - 0.25
            return 14.0

        for depth in (0.0, 1.0):
            left, right = edge(depth, -1.0), edge(depth, +1.0)
            self.assertGreaterEqual(left + right, 1.5, f"depth {depth}")
            self.assertAlmostEqual((right - left) / 2.0, 0.0, delta=0.5,
                                   msg=f"the throat is lopsided at depth {depth}")

    def test_a_standoff_never_lands_in_a_NEIGHBOURING_doorway(self):
        """Donald's Dock's two Toon HQ doorways are 10.3 units apart.

        ``_STANDOFFS`` reaches 10, so one door's furthest standoff landed 0.33
        units from the other's origin -- inside the hole the throat carve had
        just opened for it -- and the nominal-first search took it, moving the
        approach 14 units onto the far side of the building.
        """
        for key in outdoor_zones():
            region = load_region(key)
            for door in region.doors:
                for other in region.doors:
                    if other is door:
                        continue
                    gap = ((door.approach[0] - other.x) ** 2
                           + (door.approach[1] - other.y) ** 2) ** 0.5
                    self.assertGreater(
                        gap, 2.0,
                        f"{key}: {door.building!r}'s approach {door.approach} "
                        f"sits in {other.building!r}'s doorway")

    def test_the_gag_shop_detour_is_untouched(self):
        """The live-tested control: the one shop trip the bot has driven.

        Its approach and its normal are pinned because everything about the
        region moved on 2026-08-08 (the camera baffles) and this door is how
        you tell a fix from a reshuffle.
        """
        region = load_region("ttc")
        if region is None:
            self.skipTest("ttc not extracted")
        shop = region.door_by_building("Gag Shop")
        self.assertIsNotNone(shop)
        self.assertEqual((round(shop.nx, 4), round(shop.ny, 4)),
                         (-0.2588, -0.9659))
        self.assertEqual(tuple(shop.approach), (-83.86, -95.47))

    def test_toon_halls_porch_is_walkable(self):
        """The camera baffle that cost a whole door.

        ``camera_collisions``/``camera_collisions_1`` fenced the porch off into
        a 77 sq unit pocket nothing could reach, so the visit resolved and the
        field could not be seeded -- and the main-body preference papered over
        it by pushing the standoff out to 10 units.  With the baffle gone the
        door origin itself is walkable and the ordinary 4-unit standoff works.
        """
        region = load_region("ttc")
        if region is None:
            self.skipTest("ttc not extracted")
        hall = region.door_by_building("Toon Hall")
        self.assertIsNotNone(hall)
        self.assertTrue(region.contains(hall.position),
                        "the door origin is still fenced off")
        self.assertGreater(region.clearance(hall.approach), 2.0)

    def test_an_unnamed_door_has_nobody_behind_it(self):
        """The whole reason no wiki lookup was needed.

        A building the game gives no name is a building with no NPC in it, so
        no VISIT, DELIVER or COMPLETE card can ever send the toon there.  An
        unnamed door WITH an NPC would be a task the bot could not route.

        Goofy Speedway's kart shop is the one exception in the game and is
        excluded by name -- ``tests.test_building_names.KART_SHOP`` has the
        measurement and the reason it is not given one.
        """
        for key in available_zones():
            if key == "goofyspeedway":
                continue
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
        for key in hood_zones():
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

    def test_every_dock_code_variant_is_guarded(self):
        """A board's code carries the HOOD, and four of six add ``_extra``.

        The exact-match table knew ``fishing_spot`` and nothing else, so The
        Brrrgh's ``fishing_spot_BR``, Donald's Dreamland's ``fishing_spot_DL``
        and every ``fishing_spot_extra*`` in the game were unguarded -- four of
        them already sitting in a zone this repo had extracted. Walking onto
        any of them raises the fishing UI over the F1 panel.
        """
        expected = {"donaldsdock": 8, "minniesmelodyland": 7,
                    "thebrrrgh": 7, "donaldsdreamland": 7}
        for key, count in expected.items():
            region = load_region(key)
            if region is None:
                self.skipTest(f"{key} not extracted")
            self.assertEqual(
                sum(1 for h in region.hazards if h.kind == "fishing"), count,
                f"{key} lost a dock variant")

    def test_a_dock_is_a_hazard_AND_a_target(self):
        """Every board a fishing task could drive to is also guarded.

        The two questions are answered off the same props, so they cannot
        disagree -- and a leg that TARGETS a board whitelists its own hazard
        (``navigate_mission._hazard_points_for``), which is what keeps the
        keepout from cutting the destination out of the mask.
        """
        import json
        from ttbot.navigation.world_region import WORLD_DIR
        for key in outdoor_zones():
            region = load_region(key)
            data = json.loads((WORLD_DIR / f"{key}.json").read_text(
                encoding="utf-8"))
            for board in (data.get("fishing") or {}).get("docks") or ():
                point = (board["x"], board["y"])
                self.assertTrue(
                    any(h.kind == "fishing"
                        and (h.x, h.y) == point for h in region.hazards),
                    f"{key}: dock {point} is a target and not a hazard")

    def test_a_keepout_makes_a_hazard_unwalkable(self):
        region = load_region("ttc")
        hazard = next(h for h in region.hazards if h.kind == "party_gate")
        near = (hazard.x + 1.0, hazard.y + 1.0)
        self.assertTrue(region.contains(near))
        masked = region.with_keepout([(hazard.x, hazard.y, hazard.r)])
        self.assertFalse(masked.contains(near))
        # ... and the original is untouched: regions are cached and shared.
        self.assertTrue(region.contains(near))

    def test_the_ttc_pond_is_still_walkable_and_that_is_the_known_gap(self):
        """``(-68.627, 24.462, -6.158)``: the F1 panel with the toon in the water.

        Toontown Central's pond is modelled straight into the terrain mesh
        (``toontown_central/coll_mainFoolr``, sic) and the DNA gives it no node
        of its own, so :data:`extract_world.WATER_FLOORS` -- which is a table
        of NAMES -- cannot see it.  It is left walkable on purpose and the two
        halves of that decision are both measured: pricing it up in the field
        was tried, shipped and did not keep the toon out (CLAUDE.md's pond
        paragraph), and the toon has waded through this pond and walked back
        out of it, which is what makes it cosmetic where Donald's Dock harbour
        was fatal.

        So this asserts a GAP, not a design.  ``extract_world.WATER_UNNAMED``
        is the other half of the record.
        """
        region = load_region("ttc")
        self.assertTrue(region.contains((-68.63, 24.46)))
        self.assertFalse(hasattr(region, "low_mask"))

    def test_the_extracted_low_ground_is_still_on_disk(self):
        """Unused, deliberately kept: whoever retries this needs the polygons.

        Since the named cut it means something narrower than it used to --
        low ground the region still CONTAINS, i.e. the ponds nobody named.
        Toontown Central is one of the two zones that still has any.
        """
        import json
        from ttbot.navigation.world_region import WORLD_DIR
        data = json.loads((WORLD_DIR / "ttc.json").read_text(encoding="utf-8"))
        self.assertTrue(data.get("low_ground"))


    def test_cutting_every_hazard_severs_nothing(self):
        from ttbot.navigation.field_planner import FlowField
        for key in hood_zones():
            region = load_region(key)
            masked = region.with_keepout(
                [(h.x, h.y, h.r) for h in region.hazards])
            field = FlowField(masked, region.tunnels[0].approach)
            for tunnel in region.tunnels:
                self.assertTrue(field.reachable(tunnel.approach),
                                f"{key}: hazard cut severed tunnel {tunnel.label!r}")


class WaterTests(unittest.TestCase):
    """The named water is a HOLE in the region, not a cost over it.

    Live 2026-08-08 the toon walked off the Donald's Dock lip into the harbour
    and could not climb out; the route was dry end to end and the mask was what
    did not know (docs/CROSS_TOONTOWN.md "THE BLOCKER").
    """

    def setUp(self):
        if not available_zones():
            self.skipTest("no data/world/*.json (run tools.extract_world)")

    def _payload(self, key):
        import json
        from ttbot.navigation.world_region import WORLD_DIR
        return json.loads((WORLD_DIR / f"{key}.json").read_text(encoding="utf-8"))

    @staticmethod
    def _inside(poly, x, y):
        """Ray cast, holes included.  No shapely -- the tests stay stdlib.

        ``tools/`` may depend on shapely and panda3d; nothing under ``tests/``
        does, for the same reason ``ttbot`` does not.
        """
        def ring(pts):
            hit = False
            n = len(pts)
            for i in range(n):
                x0, y0 = pts[i]
                x1, y1 = pts[(i + 1) % n]
                if (y0 > y) != (y1 > y):
                    if x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                        hit = not hit
            return hit
        if not ring(poly["exterior"]):
            return False
        return not any(ring(h) for h in poly["holes"])

    def _deep_samples(self, poly, step=2.0, inset=1.5):
        """Grid points well INSIDE a water polygon.

        A vertex is not a useful probe: the mask is a 1-unit raster, so a point
        on the cut's own boundary lands in a cell ``fillPoly`` may have filled
        either way -- 254 of Donald's Dock's water vertices read walkable while
        being 1.19 units outside the region shapely computed.  A sample counts
        only if the four points ``inset`` away are inside the water too, which
        is that quantisation with a unit to spare.
        """
        xs = [p[0] for p in poly["exterior"]]
        ys = [p[1] for p in poly["exterior"]]
        out = []
        y = min(ys)
        while y <= max(ys):
            x = min(xs)
            while x <= max(xs):
                if all(self._inside(poly, x + dx, y + dy)
                       for dx, dy in ((0, 0), (inset, 0), (-inset, 0),
                                      (0, inset), (0, -inset))):
                    out.append((x, y))
                x += step
            y += step
        return out

    # Distinct poses the drowning run recorded with the F1 panel reading
    # z = -12.308, i.e. the toon on the harbour FLOOR.  Hard-coded because
    # recordings are local-only and this is the incident the feature exists
    # for: docs/CROSS_TOONTOWN.md, recordings/20260808-230426.
    DROWNED = [(-92.891, -46.390), (-89.956, -48.347), (-85.609, -51.245),
               (-81.963, -53.675), (-79.969, -55.005), (-71.767, -50.896)]

    # ... and the one pose the cut does NOT reach, kept as the honest limit.
    # It is 11.1 units in from the water's edge and genuinely on dry region:
    # the harbour floor runs UNDER the dock there, so the toon was beneath a
    # walkable surface rather than beside it.  A plan-view mask can stop a toon
    # WALKING IN; it cannot represent one that is already under the floor.
    DROWNED_UNREACHABLE = (-96.941, -58.727)

    def test_the_harbour_is_not_walkable(self):
        """The one that ended a run.  ``underwater_floor_coll``, z -12.33."""
        self.assertTrue(self._payload("donaldsdock").get("water"),
                        "donaldsdock: the harbour is not in the payload at all")
        region = load_region("donaldsdock")
        for point in self.DROWNED:
            self.assertFalse(region.contains(point),
                             f"donaldsdock: {point} read z=-12.308 live and is "
                             f"still walkable")

    def test_the_pose_under_the_dock_is_the_known_limit(self):
        """Documented, not fixed -- see ``DROWNED_UNREACHABLE``."""
        region = load_region("donaldsdock")
        self.assertTrue(region.contains(self.DROWNED_UNREACHABLE))

    def test_every_named_pond_is_cut_out_of_its_region(self):
        """A pond in the payload and in the mask at once would be the old bug."""
        ponds = walkable = 0
        for key in outdoor_zones():
            region = load_region(key)
            for poly in self._payload(key).get("water") or ():
                ponds += 1
                for point in self._deep_samples(poly):
                    if region.contains(point):
                        walkable += 1
                        self.fail(f"{key}: water at {point} is walkable")
        self.assertGreater(ponds, 0, "no zone has any water -- the table is dead")

    def test_the_frozen_pond_is_still_walkable(self):
        """The Brrrgh walks ON its pond, and a HEIGHT rule would have cut it.

        ``col_M_frozenPondFloor_01`` / ``col_M_frozenPondFloorSlippery_01``
        are 640 and 11,966 square units of ice.  Ground more than 3 units
        below The Brrrgh's own modal height takes 11,525 of them -- which is
        the measurement that sent the whole feature at the DNA's names
        instead of at a threshold.
        """
        region = load_region("thebrrrgh")
        if region is None:
            self.skipTest("thebrrrgh not extracted")
        self.assertFalse(self._payload("thebrrrgh").get("water"))
        # The ice is a large connected part of the playground; the region
        # keeping most of its own area is what the height rule would break.
        self.assertGreater(region.mask.sum() * region.cell ** 2, 40_000)

    def test_a_pond_keeps_its_bank(self):
        """``collision_DDpd_pond`` is water, ``collision_DDpd_floor`` is not.

        The bank is where the fishing dock stands and where the street runs
        past, so cutting the pair together would take the street with it.
        """
        region = load_region("barnacleboulevard")
        if region is None:
            self.skipTest("barnacleboulevard not extracted")
        data = self._payload("barnacleboulevard")
        self.assertTrue(data.get("water"))
        for poly in data["water"]:
            xs = [p[0] for p in poly["exterior"]]
            ys = [p[1] for p in poly["exterior"]]
            centre = (sum(xs) / len(xs), sum(ys) / len(ys))
            self.assertFalse(region.contains(centre))
            # ... and the ground a few metres off it still is.
            self.assertTrue(
                any(region.contains((centre[0] + dx, centre[1] + dy))
                    for dx, dy in ((30, 0), (-30, 0), (0, 30), (0, -30))),
                "the pond took its whole bank with it")

    def test_cutting_the_water_severs_no_tunnel(self):
        """The failure CLAUDE.md warns about, asked of the shipped data.

        A keepout big enough to cover a pond can cut a zone in two, and a
        severed zone is an unroutable leg.  Every tunnel has to stay reachable
        from every other one.
        """
        from ttbot.navigation.field_planner import FlowField
        for key in hood_zones():
            data = self._payload(key)
            if not data.get("water"):
                continue
            region = load_region(key)
            if len(region.tunnels) < 2:
                continue
            field = FlowField(region, region.tunnels[0].approach)
            for tunnel in region.tunnels[1:]:
                self.assertTrue(field.reachable(tunnel.approach),
                                f"{key}: the water cut severed tunnel "
                                f"{tunnel.label!r}")



class ShippedInteriorTests(unittest.TestCase):
    """A building's inside, extracted from its own model.

    An interior is not a small street: it has no doors, no tunnels and no
    hazards, and the three things it does have are the labelled points the
    indoor pipeline steers at.  Each assertion here is a way the migration
    could be silently useless -- a label the field cannot be seeded at, a room
    the walk cannot cross, or two rooms whose spawns ``match_interior`` can
    never separate.
    """

    LABELS = ("exit", "npc", "expected-spawn")
    # ``indoor_visit.INTERIOR_ARRIVAL_RADIUS`` -- what the leg calls arrived.
    ARRIVAL = 2.5

    def setUp(self):
        if not interior_zones():
            self.skipTest("no interiors extracted (run tools.extract_world)")

    def test_every_interior_carries_all_three_labels(self):
        for key in interior_zones():
            region = load_region(key)
            for label in self.LABELS:
                self.assertIsNotNone(region.point_by_label(label),
                                     f"{key} has no {label!r}")

    def test_every_label_is_somewhere_the_toon_can_stand(self):
        """A goal off the mask is a field seeded on a blocked cell.

        ``FlowField`` will snap one up to 8 units, which is the point: it
        would drive the toon to a place 8 units from where the leg meant, and
        ``FieldFollower`` measures ARRIVAL against the unsnapped goal, so the
        leg can end somewhere else or never end at all.
        """
        for key in interior_zones():
            region = load_region(key)
            for label in self.LABELS:
                point = region.point_by_label(label)
                self.assertTrue(region.contains(point),
                                f"{key}: {label} {point} is not walkable")

    def test_the_walk_in_and_the_walk_out_both_arrive(self):
        from ttbot.navigation.field_follower import (
            FieldFollower, FieldFollowerConfig)
        from ttbot.navigation.navigation import advance_simulation

        for key in interior_zones():
            region = load_region(key)
            spawn = region.point_by_label("expected-spawn")
            for label in ("npc", "exit"):
                goal = region.point_by_label(label)
                follower = FieldFollower(
                    region, goal,
                    config=FieldFollowerConfig(arrival_radius=self.ARRIVAL))
                position, heading = spawn, 0.0
                for _step in range(600):
                    command = follower.update(position, heading)
                    if command.arrived:
                        break
                    position, heading = advance_simulation(
                        position, heading, command)
                else:
                    self.fail(f"{key}: never arrived at {label} from the spawn")

    def test_the_unnamed_spawns_stay_apart_by_more_than_the_margin(self):
        """What ``match_interior`` has to fit inside, asserted on the data.

        Only the UNNAMED pool: a door that names its interior has already
        answered, which is what keeps ``gagshop`` -- whose derived spawn is the
        SAME POINT as ``indoor0``'s, to the decimal, because the two shells
        share a ``door_origin`` -- from making every NPC building unidentifiable.
        That exclusion is ``graph_io.named_interiors`` and this is the test that
        says why it is load-bearing.
        """
        from pathlib import Path

        from ttbot.navigation.graph_io import named_interiors
        from ttbot.paths import GRAPHS_JSON
        from ttbot.indoor.indoor_visit import DEFAULT_SPAWN_MARGIN

        claimed = named_interiors(Path(GRAPHS_JSON))
        pool = {k: load_region(k).point_by_label("expected-spawn")
                for k in interior_zones() if k not in claimed}
        pool = {k: v for k, v in pool.items() if v}
        for left in pool:
            for right in pool:
                if left >= right:
                    continue
                gap = ((pool[left][0] - pool[right][0]) ** 2
                       + (pool[left][1] - pool[right][1]) ** 2) ** 0.5
                self.assertGreater(gap, DEFAULT_SPAWN_MARGIN,
                                   f"{left} and {right} spawn {gap:.2f} units "
                                   f"apart -- match_interior can never call it")

    def test_an_interior_carries_no_street_furniture(self):
        for key in interior_zones():
            region = load_region(key)
            self.assertEqual(region.doors, ())
            self.assertEqual(region.tunnels, ())
            self.assertEqual(region.hazards, ())

    def test_toon_hqs_npc_stands_at_the_counter_not_in_it(self):
        """FM-84, pinned: the officers' desk is SOLID and the walk stops at it.

        ``HQ_interior`` models the counter as a hole in the floor ringed by
        ``counter_collisions``, and the recordings agree -- the walking poses
        stop at y ~ 19.1 (the counter plane less the toon radius) and the ticks
        inside the ring arrive by a single-tick jump, i.e. the game places the
        toon beside the officer when the conversation starts.  So the derived
        ``npc`` belongs in FRONT of the desk, and the hand graph's node at
        (-11.17, 22.67) -- inside it -- is a spot no walk can reach.
        """
        region = load_region("toonhq")
        if region is None:
            self.skipTest("toonhq not extracted")
        npc = region.point_by_label("npc")
        self.assertLess(npc[1], 21.0, "the npc stand is inside the desk")
        self.assertFalse(region.contains((-11.17, 22.67)),
                         "the hand npc node should not be walkable")


class RegionLabelTests(unittest.TestCase):
    def test_a_street_has_no_labels_and_says_so(self):
        self.assertEqual(square_region().labels, {})
        self.assertIsNone(square_region().point_by_label("npc"))

    def test_labels_survive_a_round_trip_through_from_dict(self):
        region = WalkableRegion.from_dict({
            "key": "room", "walkable": [], "bounds": [0, 0, 10, 10],
            "labels": {"npc": [3.5, 4.5], "exit": [1.0, 0.0]},
        })
        self.assertEqual(region.point_by_label("npc"), (3.5, 4.5))
        self.assertEqual(region.point_by_label("exit"), (1.0, 0.0))
        self.assertIsNone(region.point_by_label("expected-spawn"))


if __name__ == "__main__":
    unittest.main()
