"""The two rules that decide what a zone's walkable ground IS.

``is_camera_wall_kept`` -- which camera-masked barriers survive the drop -- and
``main_body`` -- which walkable component the zone is ABOUT.  Both were
rewritten on 2026-08-09 by Donald's Dock, and they fail in opposite directions,
which is why they are tested together: the first decides how much ground there
is and the second decides which of it counts.

The node names below are real.  They are spelled out rather than read back off
the DNA so the rule is checked against the game's own vocabulary and not
against whatever the extractor happened to see this run.
"""

from __future__ import annotations

import json
import unittest

from shapely.geometry import Polygon
from shapely.ops import unary_union

from tools import extract_world as ew
from ttbot.navigation.world_region import WalkableRegion
from ttbot.paths import DATA

WORLD = DATA / "world"


def _box(x0, y0, x1, y1):
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


class CameraWallExemptionTests(unittest.TestCase):
    """A fence wears the camera bit and is still a fence.

    Every name here is a node the extractor really meets, and the pose counts
    in the comments are the measurement the rule rests on: distinct dry
    recorded poses inside the ``TOON_RADIUS``-buffered wall, over the whole
    corpus (244,580 dry poses across the six zones that have recordings).

    The decisive one is in ``is_camera_wall_kept``: over 256,927 consecutive
    real poses the restored fences are crossed **0** times and the
    camera-masked walls that stay dropped are crossed **82**.
    """

    # 22 (zone, node) instances of 13 distinct nodes, 0 recorded poses between
    # them.  Five pond fence sets, Donald's Dock's three, Daisy Gardens' three,
    # Donald's Dreamland's and Toontown Central's.
    FENCES = [
        ("street_TT_pond", "collision_TTpd_fence"),
        ("street_DG_pond", "colliosion_DGpd_fence"),
        ("street_BR_pond", "col_M_fenceCamBarrier_01"),
        ("street_DD_pond", "collision_DDpd_fence"),
        ("street_DL_pond", "collision_DLpd_fenceCamBarrier"),
        ("donalds_dock", "fence_collision_2"),
        ("donalds_dock", "fence_collision_3"),
        ("donalds_dock", "fence_collision_4"),
        ("daisys_garden", "fence_back_coll"),
        ("daisys_garden", "fence_left_coll"),
        ("daisys_garden", "fence_right_coll"),
        ("donalds_dreamland", "collision_DLpd_fence"),
        ("prop_wood_fence", "coll"),
    ]

    # Camera-masked wall nodes that must go on being dropped.  The number is
    # how many distinct recorded poses sit inside each -- ground the toon
    # demonstrably stood on, which is what makes them baffles.
    BAFFLES = [
        ("donalds_dock", "donalds_dock_wall_collisions"),          # 65
        ("toon_landmark_DD_gag_shop", "collision"),                # 98
        ("toon_landmark_TT_gag_shop", "collision"),                # 46
        ("toon_landmark_hqTT", "hqTT_cambarrier"),                 # 40
        ("toon_landmark_TT_toonhall", "camera_collisions"),        # 23
        ("toon_landmark_TT_pet_shop", "cambarrier"),               # 19
        ("toontown_central", "collision_1"),                       # 58
        ("toontown_central", "coll_hedges"),                       # 11
        ("toon_landmark_DD_clothes_shop", "colthshop_wall_collision"),  # 2
        ("prop_safe_zone_entrance_tunnel", "tunnel_wall_collisions_1"),  # 37
        ("prop_neighborhood_tunnel", "tunnel_wall_collisions"),    # 24
    ]

    def test_every_fence_node_is_kept(self):
        for code, node in self.FENCES:
            with self.subTest(node=f"{code}/{node}"):
                self.assertTrue(ew.is_camera_wall_kept(code, node))

    def test_every_measured_baffle_is_still_dropped(self):
        for code, node in self.BAFFLES:
            with self.subTest(node=f"{code}/{node}"):
                self.assertFalse(ew.is_camera_wall_kept(code, node))

    def test_the_node_name_alone_is_not_enough(self):
        """Toontown Central names its fence in the CODE and nowhere else.

        ``prop_wood_fence/coll`` is 20 units of real fence in the playground
        the whole bot was calibrated in, and a node-only rule misses all of it.
        """
        self.assertTrue(ew.is_camera_wall_kept("prop_wood_fence", "coll"))
        self.assertFalse(ew.is_camera_wall_kept("", "coll"))

    def test_the_code_alone_is_not_enough(self):
        """The pond sets name it in the NODE: 2,700 units across five hoods."""
        self.assertTrue(
            ew.is_camera_wall_kept("street_TT_pond", "collision_TTpd_fence"))
        self.assertFalse(ew.is_camera_wall_kept("street_TT_pond", "collision"))

    def test_it_is_case_insensitive(self):
        self.assertTrue(ew.is_camera_wall_kept("street_BR_pond",
                                               "col_M_fenceCamBarrier_01"))
        self.assertTrue(ew.is_camera_wall_kept("PROP_WOOD_FENCE", "COLL"))

    def test_nothing_is_kept_when_the_table_is_empty(self):
        keep = ew.CAMERA_WALL_KEEP
        try:
            ew.CAMERA_WALL_KEEP = ()
            self.assertFalse(
                ew.is_camera_wall_kept("donalds_dock", "fence_collision_3"))
        finally:
            ew.CAMERA_WALL_KEEP = keep


class MainBodyTests(unittest.TestCase):
    """The zone's body is where its entrances are, not where its area is."""

    def setUp(self):
        # Donald's Dock in miniature: a big slab of terrain nothing can reach
        # and a small playground carrying the tunnels.
        self.phantom = _box(0, 0, 100, 100)          # 10,000
        self.playground = _box(200, 0, 240, 40)      # 1,600
        self.region = unary_union([self.phantom, self.playground])

    def test_the_anchored_component_wins_over_the_bigger_one(self):
        body = ew.main_body(self.region, [(210, 10), (230, 30)])
        self.assertAlmostEqual(body.area, self.playground.area)

    def test_the_most_anchors_wins_not_the_first(self):
        body = ew.main_body(self.region, [(50, 50), (210, 10), (230, 30)])
        self.assertAlmostEqual(body.area, self.playground.area)

    def test_with_no_anchors_it_is_the_largest_as_before(self):
        self.assertAlmostEqual(ew.main_body(self.region).area,
                               self.phantom.area)
        self.assertAlmostEqual(ew.main_body(self.region, []).area,
                               self.phantom.area)

    def test_a_tie_falls_back_to_area(self):
        body = ew.main_body(self.region, [(50, 50), (210, 10)])
        self.assertAlmostEqual(body.area, self.phantom.area)

    def test_an_anchor_further_off_than_the_snap_does_not_vote(self):
        """A door origin is on the façade and a tunnel mouth on the edge, so
        the vote has to reach -- but only ``ANCHOR_SNAP``, or a point in the
        middle of nowhere would elect whatever is nearest it."""
        near = (200 - ew.ANCHOR_SNAP / 2, 20)
        far = (200 - ew.ANCHOR_SNAP * 2, 20)
        self.assertAlmostEqual(ew.main_body(self.region, [near]).area,
                               self.playground.area)
        self.assertAlmostEqual(ew.main_body(self.region, [far]).area,
                               self.phantom.area)

    def test_a_single_component_region_is_returned_whole(self):
        one = _box(0, 0, 10, 10)
        self.assertAlmostEqual(ew.main_body(one, [(5, 5)]).area, one.area)
        self.assertAlmostEqual(ew.main_body(one).area, one.area)


class BodyAnchorsTests(unittest.TestCase):
    """Tunnels vote with their approach, doors with their outward standoff."""

    def test_a_tunnel_votes_with_its_approach(self):
        anchors = ew.body_anchors([], [{"approach": [3.0, 4.0]}])
        self.assertEqual(anchors, [(3.0, 4.0)])

    def test_a_door_votes_from_in_front_of_itself(self):
        door = {"x": 10.0, "y": 0.0, "nx": 1.0, "ny": 0.0}
        (point,) = ew.body_anchors([door], [])
        self.assertAlmostEqual(point[0], 10.0 + ew.DOOR_STANDOFF)
        self.assertAlmostEqual(point[1], 0.0)

    def test_it_does_not_touch_the_door(self):
        """``resolve_approaches`` FLIPS ``nx``/``ny`` on a mirrored door, so
        anything that resolves a door twice flips it back.  This reads."""
        door = {"x": 10.0, "y": 0.0, "nx": 1.0, "ny": 0.0}
        ew.body_anchors([door], [])
        self.assertEqual(door, {"x": 10.0, "y": 0.0, "nx": 1.0, "ny": 0.0})


def _wall_node(name, mask, points):
    """A NodePath carrying one CollisionPolygon, as the DNA models ship them."""
    from panda3d.core import CollisionNode, CollisionPolygon, NodePath, Point3
    node = CollisionNode(name)
    node.add_solid(CollisionPolygon(*[Point3(*p) for p in points]))
    node.set_into_collide_mask(mask)
    root = NodePath("root")
    root.attach_new_node(node)
    return root


class FenceKindTests(unittest.TestCase):
    """``collision_solids`` has to say WHICH walls the exemption kept.

    ``build_region`` asks the water about them (see the shoreline rule) and can
    only do that if they arrive labelled.  A vertical quad, mask ``0x5`` --
    wall AND camera, which is what every fence in the game wears.
    """

    QUAD = [(0, 0, 0), (10, 0, 0), (10, 0, 5), (0, 0, 5)]

    def test_a_fence_comes_back_as_a_fence(self):
        root = _wall_node("collision_TTpd_fence", 0x5, self.QUAD)
        kinds = [k for k, _p in ew.collision_solids(
            root, camera_walls=False, code="street_TT_pond")]
        self.assertEqual(kinds, ["fence"])

    def test_a_baffle_is_still_dropped(self):
        root = _wall_node("hqTT_cambarrier", 0x5, self.QUAD)
        self.assertEqual(ew.collision_solids(root, camera_walls=False,
                                             code="toon_landmark_hqTT"), [])

    def test_camera_walls_true_never_labels_a_fence(self):
        """Indoors keeps every camera-masked wall, and an interior's shell must
        not start arriving under a new kind -- ``extract_interior`` switches on
        'wall' and a room's walls wear ``0x5`` too."""
        root = _wall_node("collision_TTpd_fence", 0x5, self.QUAD)
        kinds = [k for k, _p in ew.collision_solids(
            root, camera_walls=True, code="street_TT_pond")]
        self.assertEqual(kinds, ["wall"])

    def test_an_ordinary_wall_is_unaffected(self):
        root = _wall_node("wall_collision", 0x1, self.QUAD)
        kinds = [k for k, _p in ew.collision_solids(root, camera_walls=False,
                                                    code="donalds_dock")]
        self.assertEqual(kinds, ["wall"])


class ShorelineFenceTests(unittest.TestCase):
    """A fence on the water's edge is the shoreline counted twice.

    Around a harbour the perimeter railing IS the lip: six of Donald's Dock's
    26 fence segments measure **0.00 to 0.69 units** from the cut water, so
    buffering both the fence and the water takes back roughly twice the shore
    the game takes once.  Restoring them closed the south-east pier -- 22
    distinct recorded poses on it, the barnacleboulevard -> lighthouselane
    geodesic 358.6 -> 718.0, and that tunnel UNREACHABLE once the fishing and
    party-gate discs were cut out.

    The threshold is ``water_margin`` itself, which is what makes it a rule
    rather than a fudge, and this is what pins that: the dropped segments all
    lie inside it, the north-west run the live wedge was pressed against lies
    11.21 units inland and is kept.
    """

    HARBOUR_EDGE = (0.00, 0.00, 0.00, 0.01, 0.42, 0.69)
    WEDGE_RUN = 11.21

    def test_the_harbour_edge_segments_fall_inside_the_margin(self):
        for distance in self.HARBOUR_EDGE:
            with self.subTest(distance=distance):
                self.assertLessEqual(distance, ew.WATER_MARGIN)

    def test_the_wedge_fence_is_far_enough_inland_to_survive(self):
        self.assertGreater(self.WEDGE_RUN, ew.WATER_MARGIN)

    def test_the_margin_is_still_the_toon_radius(self):
        """If ``WATER_MARGIN`` ever stops being the toon's own radius, the
        numbers above were measured against a different shore."""
        self.assertEqual(ew.WATER_MARGIN, ew.TOON_RADIUS)


class WaterSliverTests(unittest.TestCase):
    """A crumb left by the subtraction is not a pond.

    ``water_surface`` takes the named water and cuts the dry floors out of it,
    and wherever a bank polygon and its bed share an edge that leaves a sliver
    of floating-point dust.  Donald's Dock returned **147** parts: the harbour
    (14,287.73 sq units) and **146** slivers totalling 0.0066, the biggest
    0.00056.  Both downstream uses treat them as water -- the shore buffer
    painted phantom keep-out through the playground, and the shoreline rule
    dropped 6 of the zone's 26 fence segments as "edge" of a crumb 46 units
    from the harbour.
    """

    # The two numbers ``WATER_MIN_PART`` sits between, measured over every zone
    # the extractor writes.
    LARGEST_SLIVER = 0.056       # Daisy Gardens
    SMALLEST_POND = 0.81         # Maple Street

    def _surface(self, gap):
        """Water in two pieces: a 100 sq unit pond and a strip ``gap`` wide."""
        pond = _box(0, 0, 10, 10)
        edge = _box(20, 0, 30, 10)
        waters = [(0.0, pond), (0.0, edge)]
        # The bank, laid over all of ``edge`` but the last ``gap`` units, the
        # way a real bank overlaps its own bed.
        floors = waters + [(0.0, _box(20, 0, 30 - gap, 10))]
        return ew.water_surface(waters, floors)

    def test_a_sliver_is_not_water(self):
        wet = self._surface(0.005)       # 0.05 sq units, Daisy Gardens' size
        self.assertAlmostEqual(wet.area, 100.0, places=6)
        self.assertFalse(wet.intersects(_box(29.99, 4, 30, 6)))

    def test_a_real_fragment_survives(self):
        wet = self._surface(0.2)         # 2.0 sq units
        self.assertAlmostEqual(wet.area, 102.0, places=6)
        self.assertTrue(wet.intersects(_box(29.9, 4, 30, 6)))

    def test_the_threshold_sits_in_open_space(self):
        self.assertGreater(ew.WATER_MIN_PART, self.LARGEST_SLIVER)
        self.assertLess(ew.WATER_MIN_PART, self.SMALLEST_POND)

    def test_water_that_is_all_slivers_is_no_water_at_all(self):
        """``build_region`` reads ``None`` as "this zone has no water", and a
        zone whose every part is dust must not get a shore or lose a fence."""
        edge = _box(20, 0, 30, 10)
        waters = [(0.0, edge)]
        floors = waters + [(0.0, _box(20, 0, 29.999, 10))]
        self.assertIsNone(ew.water_surface(waters, floors))


class ShippedWorldTests(unittest.TestCase):
    """The extracted data, not the code that wrote it.

    ``data/world/*.json`` is committed, so these are checks on what the bot
    will actually load -- no panda3d, no DNA, no recordings.
    """

    # Live 2026-08-09, ``recordings/20260809-114724-flight`` sheet 7: the toon
    # spent 37 s pressed against ``donalds_dock/fence_collision_3`` here with
    # the forward key held and the pose bit-identical, because the region put
    # the nearest wall 17.1 units away.
    WEDGE = (-81.4, 131.5)

    @classmethod
    def setUpClass(cls):
        cls.dd = WalkableRegion.load("donaldsdock")

    def test_the_donalds_dock_fence_is_in_the_shipped_region(self):
        self.assertTrue(self.dd.contains(self.WEDGE))
        self.assertLessEqual(self.dd.boundary_margin(self.WEDGE), 2.0,
                             "the fence the toon wedged against is missing "
                             "from the region again")

    def test_every_door_and_tunnel_approach_is_walkable(self):
        for key in ("donaldsdock", "ttc", "loopylane"):
            world = json.loads((WORLD / f"{key}.json").read_text(encoding="utf-8"))
            region = WalkableRegion.load(key)
            for door in world["doors"]:
                with self.subTest(zone=key, door=door.get("building") or door["code"]):
                    self.assertTrue(region.contains(tuple(door["approach"])))
            for tunnel in world["tunnels"]:
                with self.subTest(zone=key, tunnel=tunnel.get("label")):
                    self.assertTrue(region.contains(tuple(tunnel["approach"])))

    def test_the_south_east_pier_still_carries_donalds_docks_ring(self):
        """The pier the shoreline rule exists for, and the tunnel it feeds.

        22 distinct recorded poses run between (57.8, -86.6) and (59.8, -82.7)
        on Donald's Dock's south-east corner.  With the harbour-edge fences
        restored the pier was 2.4 units wide and the fence buffer closed it,
        which severed ``lighthouselane`` -- one of that zone's four ways out --
        as soon as ``masked_region`` cut the fishing and party-gate discs.
        """
        from ttbot.navigation.field_planner import FlowField
        region = self.dd
        for point in ((57.8, -86.6), (58.6, -85.2), (59.1, -84.1)):
            with self.subTest(point=point):
                self.assertTrue(region.contains(point))
        masked = region.with_keepout([(h.x, h.y, h.r) for h in region.hazards])
        field = FlowField(masked, region.tunnels[0].approach)
        for tunnel in region.tunnels:
            with self.subTest(tunnel=tunnel.label):
                self.assertTrue(field.reachable(tunnel.approach))

    def test_donalds_docks_water_is_one_piece_and_toon_hq_is_on_the_main_body(self):
        """What the slivers cost, read off the shipped payload.

        147 water parts became 1, the region 40,871 -> 44,511 sq units in 21
        components rather than 44, and ``Toon Headquarters`` came out of the
        walled-off pocket ``validate_world`` reported it in.
        """
        from shapely.geometry import Point, Polygon
        world = json.loads((WORLD / "donaldsdock.json").read_text(encoding="utf-8"))
        self.assertEqual(len(world["water"]), 1)
        parts = [Polygon(p["exterior"], p.get("holes") or [])
                 for p in world["walkable"]]
        self.assertLess(len(parts), 30)
        body = max(parts, key=lambda p: p.area)
        for door in world["doors"]:
            if door.get("building") != "Toon Headquarters":
                continue
            with self.subTest(door=door["code"]):
                self.assertTrue(body.contains(Point(door["approach"])),
                                "Toon HQ's approach is back in a pocket")

    def test_the_phantom_terrain_is_still_shipped_and_that_is_deliberate(self):
        """Donald's Dock's outer slab is walkable ground no toon can reach.

        Cutting it was measured on 2026-08-09 and REFUSED: every component
        filter that removes it also removes ground the recordings say the toon
        stands on -- keeping only the main body costs **1,777** distinct
        recorded poses (946 in Donald's Dock, 830 in Toontown Central, whose
        302 sq unit gag-shop pocket alone holds 674), keeping only
        anchor-bearing components costs **1,258** -- and neither even removes
        the slab, which the Acorn Acres tunnel mouth anchors and connects to
        the playground through.  This test pins the decision so the next
        attempt has to re-argue it.
        """
        self.assertTrue(self.dd.contains((60.0, 180.0)))
